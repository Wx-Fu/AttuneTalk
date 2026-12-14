import math
import wave
import contextlib

import numpy as np
import torch


def audio_envelope(wav_path, fps=25):
    """RMS envelope at video fps, normalized to [0,1]."""
    with contextlib.closing(wave.open(wav_path, "rb")) as f:
        sr, n, ch = f.getframerate(), f.getnframes(), f.getnchannels()
        x = np.frombuffer(f.readframes(n), dtype=np.int16).astype(np.float32)
    if ch > 1:
        x = x.reshape(-1, ch).mean(1)
    hop = max(1, int(sr / fps))
    m = int(math.ceil(len(x) / hop))
    env = np.zeros(m, np.float32)
    for i in range(m):
        s = x[i * hop : (i + 1) * hop]
        env[i] = float(np.sqrt(np.mean(s * s) + 1e-8)) if len(s) else 0.0
    env -= env.min()
    env /= env.max() + 1e-8
    return env


def _resize_1d(x, n):
    if len(x) == n:
        return x.astype(np.float32)
    if len(x) <= 1:
        return np.zeros(n, np.float32)
    return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(
        np.float32
    )


def _mouth_masks(faces, frame_size, h, w):
    """Speaker-wise lower-face ROI masks [N,h,w]. faces are xyxy pixels."""
    FW, FH = frame_size
    masks = []
    for bb in faces:
        m = np.zeros((h, w), np.float32)
        if bb:
            x1, y1, x2, y2 = map(float, bb)
            cx = (x1 + x2) / 2.0
            bw = (x2 - x1) * 1.08
            x1, x2 = cx - bw / 2.0, cx + bw / 2.0
            y1 = y1 + 0.52 * (y2 - y1)
            gx1 = max(0, min(w - 1, int(x1 / FW * w)))
            gx2 = max(0, min(w, int(math.ceil(x2 / FW * w))))
            gy1 = max(0, min(h - 1, int(y1 / FH * h)))
            gy2 = max(0, min(h, int(math.ceil(y2 / FH * h))))
            if gx2 > gx1 and gy2 > gy1:
                m[gy1:gy2, gx1:gx2] = 1.0
        masks.append(m)
    return np.stack(masks, 0) if masks else np.zeros((1, h, w), np.float32)


def map_bboxes_resize_centercrop(faces, src_size, target_size):
    """Map xyxy bboxes from original frame to MultiTalk generated frame coords."""
    SW, SH = map(float, src_size)
    TH, TW = map(float, target_size)  # target_size is [H,W]
    scale = max(TH / SH, TW / SW)
    final_w, final_h = scale * SW, scale * SH
    off_x = max(0.0, (final_w - TW) / 2.0)
    off_y = max(0.0, (final_h - TH) / 2.0)
    out = []
    for bb in faces:
        if not bb:
            out.append(bb)
            continue
        x1, y1, x2, y2 = map(float, bb)
        nb = [
            x1 * scale - off_x,
            y1 * scale - off_y,
            x2 * scale - off_x,
            y2 * scale - off_y,
        ]
        nb = [
            max(0, min(TW, nb[0])),
            max(0, min(TH, nb[1])),
            max(0, min(TW, nb[2])),
            max(0, min(TH, nb[3])),
        ]
        if nb[2] <= nb[0] + 1 or nb[3] <= nb[1] + 1:
            out.append(None)
        else:
            out.append([int(round(v)) for v in nb])
    return out


def multitalk_target_hw(frame_size, size="multitalk-480"):
    """Return generated [H,W] bucket for original [W,H]. Mirrors MultiTalk bucket choice."""
    if size == "multitalk-720":
        buckets = {
            "0.22": ([448, 2048], 1),
            "0.29": ([512, 1792], 1),
            "0.36": ([576, 1600], 1),
            "0.45": ([640, 1408], 1),
            "0.55": ([704, 1280], 1),
            "0.63": ([768, 1216], 1),
            "0.76": ([832, 1088], 1),
            "0.88": ([896, 1024], 1),
            "1.00": ([960, 960], 1),
            "1.14": ([1024, 896], 1),
            "1.31": ([1088, 832], 1),
            "1.50": ([1152, 768], 1),
            "1.58": ([1216, 768], 1),
            "1.82": ([1280, 704], 1),
            "1.91": ([1344, 704], 1),
            "2.20": ([1408, 640], 1),
            "2.30": ([1472, 640], 1),
            "2.67": ([1536, 576], 1),
            "2.89": ([1664, 576], 1),
            "3.62": ([1856, 512], 1),
            "3.75": ([1920, 512], 1),
        }
    else:
        buckets = {
            "0.26": ([320, 1216], 1),
            "0.38": ([384, 1024], 1),
            "0.50": ([448, 896], 1),
            "0.67": ([512, 768], 1),
            "0.82": ([576, 704], 1),
            "1.00": ([640, 640], 1),
            "1.22": ([704, 576], 1),
            "1.50": ([768, 512], 1),
            "1.86": ([832, 448], 1),
            "2.00": ([896, 448], 1),
            "2.50": ([960, 384], 1),
            "2.83": ([1088, 384], 1),
            "3.60": ([1152, 320], 1),
            "3.80": ([1216, 320], 1),
            "4.00": ([1280, 320], 1),
        }
    W, H = frame_size
    ratio = H / W
    return sorted(buckets.keys(), key=lambda x: abs(float(x) - ratio))[0], buckets[
        sorted(buckets.keys(), key=lambda x: abs(float(x) - ratio))[0]
    ][0]


class DistributionAwareMouthGuidance:
    """Small mouth-ROI latent update, then project back to the original norm shell."""

    def __init__(
        self,
        faces,
        frame_size,
        audio_wavs,
        strength=0.015,
        trust=0.025,
        t_lo=0.15,
        t_hi=0.75,
        fps=25,
    ):
        self.faces = faces
        self.frame_size = frame_size
        self.envs = [audio_envelope(w, fps) for w in audio_wavs if w]
        if not self.envs:
            self.envs = [np.zeros(1, np.float32)]
        self.strength, self.trust = float(strength), float(trust)
        self.t_lo, self.t_hi = float(t_lo), float(t_hi)
        self.mask = None

    def __call__(self, latent, arg_c, timestep, step, total):
        if self.strength <= 0 or total <= 1:
            return latent
        frac = step / max(1, total - 1)
        if not (self.t_lo <= frac <= self.t_hi):
            return latent

        C, T, H, W = latent.shape
        dev, dtype = latent.device, latent.dtype
        if self.mask is None or self.mask.shape[-2:] != (H, W):
            self.mask = torch.from_numpy(
                _mouth_masks(self.faces[: len(self.envs)], self.frame_size, H, W)
            )[:, None].to(dev, dtype)
        if float(self.mask.sum()) <= 0:
            return latent

        env = torch.stack([torch.from_numpy(_resize_1d(e, T)) for e in self.envs]).to(
            dev, dtype
        )
        env = (env - env.mean(1, keepdim=True)) / (env.std(1, keepdim=True) + 1e-6)
        ramp = math.sin(math.pi * (frac - self.t_lo) / max(1e-6, self.t_hi - self.t_lo))

        with torch.enable_grad():
            z = latent.detach().float().requires_grad_(True)
            m = self.mask.float()  # [N,1,H,W]
            denom = m.sum(dim=(1, 2, 3)).clamp_min(1.0)  # [N]
            e = ((z[None] * m[:, :, None]) ** 2).sum(
                dim=(1, 3, 4)
            ).sqrt() / denom.sqrt()[:, None]  # [N,T]
            e = (e - e.mean(1, keepdim=True)) / (e.std(1, keepdim=True) + 1e-6)
            # own-sync plus weak inactive suppression via per-speaker envelope.
            loss = ((e - env.float()) ** 2).mean()
            g = torch.autograd.grad(loss, z, retain_graph=False, create_graph=False)[0]

        roi = self.mask.max(0, keepdim=True).values
        upd = -self.strength * ramp * g.to(dtype) * roi
        # trust region: bound update norm relative to latent norm
        zn = latent.norm().clamp_min(1e-6)
        un = upd.norm().clamp_min(1e-6)
        upd = upd * torch.clamp(self.trust * zn / un, max=1.0)
        prop = latent + upd
        # distribution preserving: project back to same Gaussian/noise shell
        prop = prop * (zn / prop.norm().clamp_min(1e-6))
        return prop.detach().to(dtype)
