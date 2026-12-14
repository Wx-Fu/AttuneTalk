from .task_queue import (
    atomic_json,
    qread,
    qappend,
    claim_task,
    mark_task,
    wait_tasks,
    stop_workers,
    visible_devices,
)
import argparse
import contextlib
import fcntl
import hashlib
import inspect
import json
import os
import shutil
import subprocess
import sys
import time
import uuid
import wave
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("DISABLE_ADDMM_CUDA_LT", "1")

ROOT = Path(__file__).resolve().parents[1]
if os.environ.get("ATTUNETALK_MULTITALK_ROOT"):
    sys.path.insert(0, os.environ["ATTUNETALK_MULTITALK_ROOT"])

import numpy as np
import torch

from .reward_multi import (
    accept_candidate,
    final_reward,
    process_reward,
    save_mp4,
    score_preview_x0,
    build_schedule,
    make_windows,
)
from .trajectory_multi import (
    _mouth_masks,
    map_bboxes_resize_centercrop,
    multitalk_target_hw,
)
from .trajectory import visible_face_boxes_from_clip, speaker_plan_from_clip


def emb_frames(clip):
    try:
        with contextlib.closing(wave.open(clip["speakers"][0]["audio_wav"])) as f:
            return int(f.getnframes() / f.getframerate() * 25)
    except Exception:
        return 0


def close_gap(clip):
    boxes = [s.get("bbox_xyxy") for s in clip.get("speakers", [])[:2]]
    if len(boxes) < 2 or any(x is None for x in boxes):
        return 1.0
    left, right = sorted(boxes, key=lambda x: x[0])
    return (right[0] - left[2]) / float(clip.get("frame_size", [1920, 1080])[0])


def hseed(name, idx):
    h = hashlib.sha1(f"{name}:{idx}".encode()).hexdigest()[:8]
    return int(h, 16) % 100000000


def binding_pairs_from_clip(clip):
    return speaker_plan_from_clip(clip)["binding_pairs"]


def raw_bindings_from_clip(clip):
    return speaker_plan_from_clip(clip)["raw_bindings"]


def prep_clip(clip, args, fe, ae, device):
    import soundfile as sf
    from generate_multitalk import (
        audio_prepare_multi,
        audio_prepare_single,
        get_embedding,
    )

    cdir = Path(args.out_dir) / clip["name"]
    adir = cdir / "audio_emb"
    adir.mkdir(parents=True, exist_ok=True)
    meta_p = cdir / "prep_multi.json"
    lock_p = cdir / "prep_multi.lock"

    with open(lock_p, "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if meta_p.exists():
            old = json.loads(meta_p.read_text())
            if old.get("prep_version") == 2 and "speaker_plan" in old:
                return old

        speakers = [dict(x) for x in clip["speakers"]]
        if not speakers:
            raise ValueError("clip has no speaker audio")
        if len(speakers) > 2:
            raise ValueError(
                "The current MultiTalk audio_prepare_multi interface supports at most two speakers; refusing to truncate bindings silently."
            )
        W, H = clip.get("frame_size", [1920, 1080])
        p1 = speakers[0]["audio_wav"]
        p2 = speakers[1].get("audio_wav") if len(speakers) > 1 else None

        if p2:
            s1, s2, mix = audio_prepare_multi(p1, p2, "para")
            e1 = get_embedding(s1, fe, ae, device=f"cuda:{device}")
            e2 = get_embedding(s2, fe, ae, device=f"cuda:{device}")
        else:
            s1 = audio_prepare_single(p1)
            mix = s1
            e1 = get_embedding(s1, fe, ae, device=f"cuda:{device}")
            e2 = None

        if e1 is None or e1.shape[0] <= args.frame_num:
            raise RuntimeError("audio_short")

        sf.write(adir / "sum.wav", mix, 16000)
        torch.save(e1, adir / "person1.pt")

        speaker_plan = {
            "binding_pairs": binding_pairs_from_clip(clip),
            "raw_bindings": raw_bindings_from_clip(clip),
        }
        faces = visible_face_boxes_from_clip(clip, speakers, speaker_plan)
        if not any(faces):
            raise ValueError(
                "clip has no visible face boxes; global person_idx masks cannot be constructed"
            )
        inp = {
            "cond_image": clip["first_frame"],
            "cond_audio": {"person1": str(adir / "person1.pt")},
            "prompt": clip.get("prompt", "People having a conversation."),
        }
        if e2 is not None:
            torch.save(e2, adir / "person2.pt")
            inp["cond_audio"]["person2"] = str(adir / "person2.pt")
        if speaker_plan.get("binding_pairs"):
            inp["bbox"] = {}
            for pair in speaker_plan["binding_pairs"]:
                a, i = int(pair["audio_idx"]), int(pair["person_idx"])
                if i < len(faces) and faces[i]:
                    b = faces[i]
                    inp["bbox"][f"person{a + 1}"] = [b[1], b[0], b[3], b[2]]

        audios = [x for x in (p1, p2) if x]
        frame_cap = min(args.max_frames, int(e1.shape[0]) - 3)
        windows = make_windows(frame_cap)
        schedule = build_schedule(audios, windows, speaker_plan)
        active_frames = [[False] * int(e1.shape[0]) for _ in audios]
        for ow in schedule.get("ownership", []):
            if ow.get("type") != "own" or ow.get("owner_idx") is None:
                continue
            j = int(ow["owner_idx"])
            if j >= len(active_frames):
                continue
            w = windows[int(ow["window_idx"])]
            for t in range(
                max(0, int(w["start_frame"])),
                min(len(active_frames[j]), int(w["end_frame"])),
            ):
                active_frames[j][t] = True
        inp["audio_active_frames"] = active_frames
        inp["same_shape_null_audio"] = True

        bucket, hw = multitalk_target_hw([W, H], args.size)
        meta = {
            "prep_version": 2,
            "input": inp,
            "vocal": str(adir / "sum.wav"),
            "emb_frames": int(e1.shape[0]),
            "faces_model": faces,
            "faces_video": map_bboxes_resize_centercrop(faces, [W, H], hw),
            "frame_size": [W, H],
            "target_hw": hw,
            "audios": audios,
            "speaker_plan": speaker_plan,
            "audio_gate_schedule": {
                "active_frames": active_frames,
                "ownership": schedule.get("ownership", []),
                "windows": schedule.get("windows", []),
            },
            "bucket": bucket,
        }
        atomic_json(meta_p, meta)
        return meta


class TrajectoryRewardEditor:
    velocity_mode = True

    def __init__(self, wanted, prep, args):
        self.wanted = set(wanted)
        self.prep = prep
        self.args = args
        self.history = []
        self.choices = []
        self.person_masks = None
        self.last_diag = []
        self.last_specific_ratios = {}
        self.resume_state = None

    def _person_masks(self, latent):
        if (
            self.person_masks is None
            or self.person_masks.shape[-2:] != latent.shape[-2:]
        ):
            frame_size = [self.prep["target_hw"][1], self.prep["target_hw"][0]]
            masks = _mouth_masks(
                self.prep["faces_video"], frame_size, latent.shape[-2], latent.shape[-1]
            )
            self.person_masks = torch.from_numpy(masks).to(latent.device, latent.dtype)[
                :, None
            ]
        return self.person_masks

    def _temporal_gate(self, audio_idx, T, device, dtype):
        gates = self.prep.get("input", {}).get("audio_active_frames") or []
        if audio_idx >= len(gates) or not gates[audio_idx]:
            return torch.zeros((1, T, 1, 1), device=device, dtype=dtype)
        src = gates[audio_idx]
        vals = []
        for ti in range(T):
            s, e = int(ti * 4), int(min(len(src), ti * 4 + 4))
            vals.append(float(sum(src[s:e])) / max(1, e - s) if s < len(src) else 0.0)
        return torch.tensor(vals, device=device, dtype=dtype)[None, :, None, None]

    def _audio_to_person(self):
        m = {}
        for p in self.prep.get("speaker_plan", {}).get("binding_pairs", []):
            m[int(p["audio_idx"])] = int(p["person_idx"])
        return m

    def _audio_deltas(self, ctx, latent, timestep, pipeline):
        cond = ctx.get("noise_pred_cond")
        arg_c = ctx.get("arg_c")
        if cond is None or arg_c is None or "audio" not in arg_c:
            return {}
        audio = arg_c["audio"]
        out = {}
        with torch.no_grad():
            for a in range(audio.shape[0]):
                if a >= audio.shape[0]:
                    continue
                arg = dict(arg_c)
                ad = audio.clone()
                ad[a] = 0
                arg["audio"] = ad
                drop = pipeline.model([latent.to(pipeline.device)], t=timestep, **arg)[
                    0
                ]
                out[a] = (cond - drop).detach().to(latent.dtype)
        return out

    def _specific_deltas(self, deltas):
        keys = sorted(deltas)
        if len(keys) <= 1:
            self.last_specific_ratios = {int(k): 1.0 for k in keys}
            return deltas
        flats = {k: deltas[k].float().flatten() for k in keys}
        out, ratios = {}, {}
        for k in keys:
            r = flats[k].clone()
            for q in keys:
                if q == k:
                    continue
                u = flats[q]
                r = r - (torch.dot(r, u) / torch.dot(u, u).clamp_min(1e-6)) * u
            rr = r.view_as(deltas[k]).to(deltas[k].dtype)
            ratio = float(rr.norm() / deltas[k].norm().clamp_min(1e-6))
            if ratio < 0.15:
                rr = 0.5 * rr + 0.5 * deltas[k]
            out[k] = rr.detach()
            ratios[int(k)] = ratio
        self.last_specific_ratios = ratios
        return out

    def _smooth_bump(self, T, center, width, device, dtype):
        x = torch.linspace(0, 1, T, device=device, dtype=dtype)
        g = torch.exp(-0.5 * ((x - float(center)) / max(float(width), 1e-3)) ** 2)
        return g / g.max().clamp_min(1e-6)

    def _diagnostic_gate(self, T, device, dtype):
        errs = self.last_diag or []
        windows = self.prep.get("audio_gate_schedule", {}).get("windows", [])
        if not errs or not windows:
            return torch.ones((1, T, 1, 1), device=device, dtype=dtype)
        wi = int(errs[0].get("window_idx", 0))
        if wi >= len(windows):
            return torch.ones((1, T, 1, 1), device=device, dtype=dtype)
        w = windows[wi]
        total = max(1, int(self.args.max_frames))
        center = 0.5 * (float(w["start_frame"]) + float(w["end_frame"])) / total
        width = max(0.15, float(w["end_frame"] - w["start_frame"]) / total)
        return self._smooth_bump(T, center, width, device, dtype)[None, :, None, None]

    def _competitive_edit(self, deltas, latent, mode="global"):
        masks = self._person_masks(latent)
        amap = self._audio_to_person()
        edit = torch.zeros_like(latent)
        roi = masks.max(0, keepdim=False).values.clamp(0, 1)
        dg = (
            self._diagnostic_gate(latent.shape[1], latent.device, latent.dtype)
            if mode == "diagnostic"
            else 1.0
        )
        for a, d in deltas.items():
            i = amap.get(a)
            if i is None:
                # _candidate_velocity negates edit_flow, so a positive
                # leave-one-out contribution here suppresses offscreen audio
                # from every visible mouth.
                edit = edit + d * roi * dg
                continue
            if i >= masks.shape[0]:
                continue
            owner = masks[i]
            non = torch.clamp(masks.sum(0, keepdim=True) - owner, min=0.0, max=1.0)
            beta = (
                float(owner.sum() / non.sum().clamp_min(1.0))
                if float(non.sum()) > 0
                else 0.0
            )
            tg = self._temporal_gate(a, latent.shape[1], latent.device, latent.dtype)
            edit = edit + d * (owner - beta * non) * tg * dg
        if float(edit.norm()) <= 0:
            return None, None
        emask = (roi * dg).clamp(0, 1) if torch.is_tensor(dg) else roi[:, None]
        if emask.dim() == 3:
            emask = emask[:, None]
        return edit, emask

    def _velocity_penalty(self, base_velocity, cand_velocity, edit_mask=None):
        dv = cand_velocity - base_velocity
        rel = float(dv.norm() / base_velocity.norm().clamp_min(1e-6))
        cos = float(
            torch.nn.functional.cosine_similarity(
                cand_velocity.flatten().float(), base_velocity.flatten().float(), dim=0
            )
        )
        nonmouth = 0.0
        if edit_mask is not None and float(dv.norm()) > 0:
            m = edit_mask.to(dv.device, dv.dtype).clamp(0, 1)
            while m.dim() < dv.dim():
                m = m.unsqueeze(0)
            nonmouth = float((dv * (1 - m)).norm() / dv.norm().clamp_min(1e-6))
        return {
            "velocity_rel_norm": rel,
            "velocity_cos": cos,
            "velocity_nonmouth_ratio": nonmouth,
        }

    def _step_scales(self, step_frac):
        if step_frac < 0.20 or step_frac > 0.78:
            return [0.0]
        base = float(self.args.branch_sigma)
        if step_frac > 0.65:
            base *= 0.25
        elif step_frac > 0.45:
            base *= 0.50
        return [0.0] + [
            base * float(s) for s in getattr(self.args, "proposal_scales", [0.5, 1.0])
        ]

    def _preview_flow(self, latent, flow, timestep, pipeline):
        return pipeline.decode_preview_x0(
            pipeline.predict_x0_from_flow(latent.to(flow.device), flow, timestep)
        )

    def _candidate_velocity(self, base_velocity, edit_flow, scale):
        if edit_flow is None or abs(scale) <= 0:
            return base_velocity
        direction = -edit_flow.to(base_velocity.dtype)
        direction = (
            direction
            * (base_velocity.norm().clamp_min(1e-6) / direction.norm().clamp_min(1e-6))
            * abs(float(scale))
        )
        return base_velocity + (direction if scale > 0 else -direction)

    def __call__(self, latent, step, total, timestep, pipeline, context):
        base_velocity = context.get("base_velocity")
        dt = context.get("dt")
        if base_velocity is None or dt is None:
            return latent
        base_next = (latent + base_velocity * dt).detach()
        if step not in self.wanted:
            return base_next

        step_frac = step / max(1, total)
        base_flow = (-base_velocity).detach()
        base_preview = self._preview_flow(latent, base_flow, timestep, pipeline)
        base_reward = score_preview_x0(
            base_preview,
            self.prep["faces_video"],
            self.prep["audios"],
            self.prep["speaker_plan"],
            step_frac,
            self.history,
            base_preview=None,
            sens=None,
        )
        base_reward.update(
            {
                "branch": "noop",
                "accept": True,
                "relative_score": 0.0,
                "velocity_proposal": True,
                "personwise_audio": True,
            }
        )
        scored = [(base_reward["score"], "noop", base_next, base_reward)]

        self.last_diag = base_reward.get("worst_window_errors", [])
        raw_deltas = self._audio_deltas(context, latent, timestep, pipeline)
        deltas = self._specific_deltas(raw_deltas)
        scales = [x for x in self._step_scales(step_frac) if abs(x) > 0]
        actions = []
        if scales:
            edit_flow, edit_mask = self._competitive_edit(deltas, latent, mode="global")
            actions.append(("global", edit_flow, edit_mask, scales[0]))
            edit_flow, edit_mask = self._competitive_edit(
                deltas, latent, mode="diagnostic"
            )
            actions.append(
                (
                    "diagnostic",
                    edit_flow,
                    edit_mask,
                    scales[1] if len(scales) > 1 else scales[0],
                )
            )
        with torch.no_grad():
            for mode, edit_flow, edit_mask, scale in actions:
                if edit_flow is None:
                    continue
                vel = self._candidate_velocity(base_velocity, edit_flow, scale)
                flow = (-vel).detach()
                nxt = (latent + vel * dt).detach()
                preview = self._preview_flow(latent, flow, timestep, pipeline)
                reward = score_preview_x0(
                    preview,
                    self.prep["faces_video"],
                    self.prep["audios"],
                    self.prep["speaker_plan"],
                    step_frac,
                    self.history,
                    base_preview=base_preview,
                    sens=None,
                )
                reward.update(self._velocity_penalty(base_velocity, vel, edit_mask))
                ok, reason = accept_candidate(reward, base_reward, step_frac)
                reward.update(
                    {
                        "branch": f"rto_{mode}_{scale:+.4f}",
                        "accept": bool(ok),
                        "reject_reason": reason,
                        "velocity_proposal": True,
                        "personwise_audio": True,
                        "specific_delta_ratio": self.last_specific_ratios,
                    }
                )
                scored.append(
                    (
                        reward["score"],
                        reward["branch"],
                        nxt if ok else base_next,
                        reward,
                    )
                )

        accepted = [x for x in scored if x[3].get("accept")]
        accepted.sort(key=lambda x: x[3].get("relative_score", x[0]), reverse=True)
        _, name, best, reward = accepted[0]
        self.history.append(reward)
        self.choices.append(
            {
                "step": step,
                "total": total,
                "choice": name,
                "score": reward["score"],
                "ranked": [x[3] for x in scored],
            }
        )
        self.resume_state = {
            "latent": best.detach().to("cpu"),
            "next_step": int(step + 1),
            "total_steps": int(total),
            "timestep": timestep.detach().to("cpu")
            if torch.is_tensor(timestep)
            else timestep,
            "checkpoint_fraction": float(step_frac),
            "parent_history": list(self.history),
            "parent_choices": list(self.choices),
        }
        return best.detach()


def run_candidate(pipe, prep, args, seed, cid, cdir, stage, task_meta=None):
    extra = SimpleNamespace(
        use_teacache=False,
        teacache_thresh=0.2,
        size=args.size,
        use_apg=False,
        apg_momentum=0.5,
        apg_norm_threshold=15.5,
    )
    total = max(1, args.sample_steps - 1)
    resume_path = (task_meta or {}).get("parent_state") if stage == "final" else None
    if stage == "final" and not resume_path:
        raise RuntimeError("final refinement task is missing parent_state")
    if resume_path:
        resume_meta = torch.load(resume_path, map_location="cpu", weights_only=False)
        wanted = [min(total - 1, int(resume_meta["next_step"]))]
        del resume_meta
    else:
        wanted = sorted(
            {max(0, min(total - 1, int(total * x))) for x in args.checkpoints}
        )
    callback = TrajectoryRewardEditor(wanted, prep, args)
    frames = min(args.max_frames, prep["emb_frames"] - 3)
    t0 = time.time()
    generate_kwargs = dict(
        input_data=prep["input"],
        size_buckget=args.size,
        frame_num=args.frame_num,
        shift=7.0 if "480" in args.size else 11.0,
        sampling_steps=args.sample_steps,
        text_guide_scale=5.0,
        audio_guide_scale=args.audio_scale,
        seed=seed,
        offload_model=True,
        max_frames_num=frames,
        extra_args=extra,
        latent_callback=callback,
    )
    # Preserve compatibility with MultiTalk versions whose first argument is
    # positional rather than named input_data.
    input_data = generate_kwargs.pop("input_data")
    if resume_path:
        state = torch.load(resume_path, map_location="cpu", weights_only=False)
        if hasattr(pipe, "generate_from_state"):
            video = pipe.generate_from_state(
                input_data, resume_state=state, **generate_kwargs
            )
        else:
            sig = inspect.signature(pipe.generate)
            if "resume_state" in sig.parameters:
                video = pipe.generate(input_data, resume_state=state, **generate_kwargs)
            elif "initial_latent" in sig.parameters and "start_step" in sig.parameters:
                video = pipe.generate(
                    input_data,
                    initial_latent=state["latent"],
                    start_step=int(state["next_step"]),
                    **generate_kwargs,
                )
            else:
                raise RuntimeError(
                    "MultiTalk sampler has no stored-state resume interface"
                )
    else:
        video = pipe.generate(input_data, **generate_kwargs)
    mp4 = save_mp4(video, cdir / f"{stage}_{cid:03d}_s{seed}.mp4", prep["vocal"])
    met = final_reward(
        mp4,
        prep["faces_video"],
        prep["audios"],
        args.syncnet_dir,
        prep["speaker_plan"],
        callback.history,
        reference_mp4=(task_meta or {}).get("parent_mp4"),
    )
    state_path = None
    if callback.resume_state is not None:
        state_path = str(cdir / f"{stage}_{cid:03d}_s{seed}.state.pt")
        torch.save(callback.resume_state, state_path)
    row = {
        "cid": cid,
        "stage": stage,
        "seed": seed,
        "mp4": mp4,
        "state_path": state_path,
        "seconds": round(time.time() - t0, 1),
        "gpu": os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
        "process_history": callback.history,
        "branch_choices": callback.choices,
        **(
            {
                k: v
                for k, v in (task_meta or {}).items()
                if k.startswith("parent") or k == "mutation_id"
            }
        ),
        **met,
    }
    with open(cdir / "search_partial.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return row


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", required=True)
    ap.add_argument("--dataset", default="hq", choices=["easycom", "hq", "all"])
    ap.add_argument("--case", default="all")
    ap.add_argument("--names", default="")
    ap.add_argument("--close_gap", type=float, default=0.05)
    ap.add_argument("--min_frames", type=int, default=81)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out_dir", default="output/rto_search")
    ap.add_argument("--size", default="multitalk-480")
    ap.add_argument("--frame_num", type=int, default=81)
    ap.add_argument("--max_frames", type=int, default=81)
    ap.add_argument("--sample_steps", type=int, default=40)
    ap.add_argument("--candidates", type=int, default=4)
    ap.add_argument("--final_topk", type=int, default=2)
    ap.add_argument("--audio_scale", type=float, default=4.0)
    ap.add_argument("--branch_sigma", type=float, default=0.0)
    ap.add_argument("--final_branch_sigma", type=float, default=0.0)
    ap.add_argument("--final_local_refine", action="store_true")
    ap.add_argument("--branches", type=int, default=0)
    ap.add_argument("--proposal_scales", type=float, nargs="+", default=[0.5, 1.0])
    ap.add_argument("--branch_mode", default="noise", choices=["none", "noise"])
    ap.add_argument("--checkpoints", type=float, nargs="+", default=[])
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--gpus", "--gpu", type=int, default=1)
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--queue", default="")
    ap.add_argument("--ckpt_dir", required=True)
    ap.add_argument("--wav2vec_dir", required=True)
    ap.add_argument("--syncnet_dir", required=True)
    return ap


def load_clips(args):
    cp = Path(args.clips)
    cp = cp if cp.is_absolute() else ROOT / cp
    from .trajectory_search import normalize_clip_paths

    clips = [
        normalize_clip_paths(c, cp.resolve().parent) for c in json.loads(cp.read_text())
    ]
    if args.dataset != "all":
        clips = [c for c in clips if c.get("source") == args.dataset]
    clips = [
        c
        for c in clips
        if args.case == "all"
        or c.get("case", "normal") == args.case
        or (args.case == "close" and close_gap(c) <= args.close_gap)
    ]
    if args.names:
        names = {x.strip() for x in args.names.split(",") if x.strip()}
        clips = [c for c in clips if c.get("name") in names]
    if args.min_frames > 0:
        clips = [c for c in clips if emb_frames(c) >= args.min_frames]
    if args.limit:
        clips = clips[: args.limit]
    return clips


def init_models(args):
    from wan.configs import WAN_CONFIGS
    from wan.multitalk import MultiTalkPipeline
    from src.audio_analysis.wav2vec2 import Wav2Vec2Model
    import transformers

    fe = transformers.Wav2Vec2FeatureExtractor.from_pretrained(
        args.wav2vec_dir, local_files_only=True
    )
    cfg = transformers.Wav2Vec2Config.from_pretrained(
        args.wav2vec_dir, local_files_only=True
    )
    cfg._attn_implementation = "eager"
    cfg.output_attentions = False
    ae = Wav2Vec2Model.from_pretrained(
        args.wav2vec_dir,
        config=cfg,
        local_files_only=True,
        attn_implementation="eager",
    ).to("cuda:0")
    ae.feature_extractor._freeze_parameters()
    pipe = MultiTalkPipeline(
        config=WAN_CONFIGS["multitalk-14B"],
        checkpoint_dir=args.ckpt_dir,
        device_id=0,
        rank=0,
        t5_fsdp=False,
        dit_fsdp=False,
        use_usp=False,
        t5_cpu=False,
    )
    return pipe, fe, ae


def worker_main(args):
    pipe, fe, ae = init_models(args)
    out = Path(args.out_dir)
    while True:
        task = claim_task(args.queue)
        if task is None:
            break
        if task == "wait":
            time.sleep(2)
            continue
        try:
            cdir = out / task["clip"]["name"]
            cdir.mkdir(parents=True, exist_ok=True)
            prep = prep_clip(task["clip"], args, fe, ae, 0)
            rargs = SimpleNamespace(**vars(args))
            if task.get("branch_sigma") is not None:
                rargs.branch_sigma = float(task["branch_sigma"])
            if task.get("audio_scale") is not None:
                rargs.audio_scale = float(task["audio_scale"])
            row = run_candidate(
                pipe,
                prep,
                rargs,
                task["seed"],
                task["cid"],
                cdir,
                task["stage"],
                task_meta=task,
            )
            mark_task(args.queue, task["task_id"], "done", {"row": row})
        except Exception as e:
            mark_task(args.queue, task["task_id"], "error", {"error": str(e)})
            edir = out / task["clip"]["name"]
            edir.mkdir(parents=True, exist_ok=True)
            (edir / f"error_{task['task_id']}.txt").write_text(str(e))


def make_tasks(clip, seeds, stage, start, parents=None, branch_sigma=None):
    tasks = []
    parents = parents or [None] * len(seeds)
    for i, seed in enumerate(seeds):
        cid = start + i
        tid = f"{clip['name']}_{stage}_{cid:03d}_{seed}"
        task = {
            "task_id": tid,
            "clip": clip,
            "stage": stage,
            "cid": cid,
            "seed": seed,
            "status": "pending",
        }
        if parents[i]:
            task.update(parents[i])
        if branch_sigma is not None and branch_sigma > 0:
            task["branch_sigma"] = float(branch_sigma)
        tasks.append(task)
    return tasks


def make_final_tasks(clip, top_rows, start, args):
    seeds, parents = [], []
    bs = (
        args.final_branch_sigma
        if args.final_branch_sigma > 0
        else float(args.branch_sigma) * 1.5
    )
    for i, row in enumerate(top_rows):
        seed = (
            int(row.get("seed"))
            if args.final_local_refine
            else hseed(f"{clip['name']}:final:{row.get('cid')}:{row.get('seed')}", i)
        )
        seeds.append(seed)
        if not row.get("state_path"):
            raise RuntimeError(
                f"stage-one candidate {row.get('cid')} has no stored checkpoint state"
            )
        parents.append(
            {
                "parent_cid": row.get("cid"),
                "parent_seed": row.get("seed"),
                "parent_reward": row.get("reward"),
                "parent_state": row.get("state_path"),
                "parent_mp4": row.get("mp4"),
                "mutation_id": i,
                "branch_sigma": float(bs),
            }
        )
    return make_tasks(clip, seeds, "final", start, parents=parents, branch_sigma=bs)


def rows_for(data, ids):
    ids = set(ids)
    rows = []
    for task in data["tasks"]:
        if task["task_id"] in ids and task.get("status") == "done" and task.get("row"):
            rows.append(task["row"])
    return rows


def start_workers(args, qpath, out):
    base = [
        sys.executable,
        "-m",
        "run_evolve.trajectory_search_multi",
        "--worker",
        "--queue",
        str(qpath),
        "--clips",
        args.clips,
        "--dataset",
        args.dataset,
        "--case",
        args.case,
        "--out_dir",
        str(out),
        "--size",
        args.size,
        "--frame_num",
        str(args.frame_num),
        "--max_frames",
        str(args.max_frames),
        "--sample_steps",
        str(args.sample_steps),
        "--audio_scale",
        str(args.audio_scale),
        "--branch_sigma",
        str(args.branch_sigma),
        "--final_branch_sigma",
        str(args.final_branch_sigma),
        "--branches",
        str(args.branches),
        "--branch_mode",
        args.branch_mode,
        "--proposal_scales",
        *[str(x) for x in args.proposal_scales],
        "--ckpt_dir",
        args.ckpt_dir,
        "--wav2vec_dir",
        args.wav2vec_dir,
        "--syncnet_dir",
        args.syncnet_dir,
    ]
    if args.final_local_refine:
        base += ["--final_local_refine"]
    if args.checkpoints:
        base += ["--checkpoints", *[str(x) for x in args.checkpoints]]
    procs = []
    for gid, dev in enumerate(visible_devices(args.gpus)):
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = dev
        log = open(out / f"log_gpu{gid}.txt", "ab")
        proc = subprocess.Popen(
            base, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT
        )
        procs.append((gid, proc, log))
    return procs


def planner_main(args):
    if args.candidates < 1 or not 0 <= args.final_topk <= args.candidates:
        raise ValueError("Require candidates >= 1 and 0 <= final_topk <= candidates")
    visible_devices(args.gpus)
    clips = load_clips(args)
    for clip in clips:
        if (
            not clip.get("name")
            or Path(clip["name"]).name != clip["name"]
            or clip["name"] in (".", "..")
        ):
            raise ValueError("Clip name must be a single safe directory name")
        from .trajectory import speaker_plan_from_clip

        speaker_plan_from_clip(clip)
    out = Path(args.out_dir)
    out = out if out.is_absolute() else ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    if args.resume:
        clips = [
            c
            for c in clips
            if not (
                (out / c["name"] / "best.mp4").exists()
                and (out / c["name"] / "search.json").exists()
            )
        ]
    if not clips:
        atomic_json(out / "summary.json", {"status": "nothing_to_do", "stats": []})
        return

    qpath = out / "task_queue.json"
    atomic_json(qpath, {"stop": False, "tasks": []})
    procs = start_workers(args, qpath, out)
    stats = []
    try:
        for clip in clips:
            cdir = out / clip["name"]
            cdir.mkdir(parents=True, exist_ok=True)
            seeds = [hseed(clip["name"], i) for i in range(args.candidates)]
            stage1 = make_tasks(clip, seeds, "stage1", 0)
            qappend(qpath, stage1)
            data = wait_tasks(qpath, [t["task_id"] for t in stage1], procs)
            rows = rows_for(data, [t["task_id"] for t in stage1])
            top = sorted(rows, key=lambda r: r.get("reward", -1e9), reverse=True)[
                : args.final_topk
            ]
            final = make_final_tasks(clip, top, args.candidates, args)
            qappend(qpath, final)
            data = wait_tasks(qpath, [t["task_id"] for t in final], procs)
            final_rows = rows_for(data, [t["task_id"] for t in final])
            improved_final = []
            for r in final_rows:
                parent_reward = r.get("parent_reward", -1e9)
                if r.get("reward", -1e9) >= parent_reward:
                    improved_final.append(r)
            pool = rows + improved_final
            ranked = sorted(pool, key=lambda r: r.get("reward", -1e9), reverse=True)
            if ranked:
                shutil.copyfile(ranked[0]["mp4"], cdir / "best.mp4")
            rec = {
                "name": clip["name"],
                "stage1": rows,
                "final": final_rows,
                "best": ranked[0] if ranked else None,
            }
            atomic_json(cdir / "search.json", rec)
            stats.append(rec)
            atomic_json(out / "summary.json", {"status": "running", "stats": stats})
    finally:
        failed = stop_workers(qpath, procs)
    atomic_json(
        out / "summary.json",
        {
            "status": "ok"
            if not failed and all(item["best"] for item in stats)
            else "failed",
            "failed_gpus": failed,
            "stats": stats,
        },
    )
    if failed or any(not item["best"] for item in stats):
        raise SystemExit(1)


def resolve_required_paths(args):
    args.ckpt_dir = (
        args.ckpt_dir or os.environ.get("CK", "") or os.environ.get("CKPT_DIR", "")
    )
    args.wav2vec_dir = (
        args.wav2vec_dir
        or os.environ.get("WV", "")
        or os.environ.get("WAV2VEC_DIR", "")
    )
    args.syncnet_dir = args.syncnet_dir or os.environ.get("SYNCNET_DIR", "")
    missing = []
    for name in ("ckpt_dir", "wav2vec_dir", "syncnet_dir"):
        value = getattr(args, name, "")
        if not value:
            missing.append(f"--{name}")
        elif not Path(value).exists():
            raise SystemExit(f"invalid --{name}: {value}")
    if missing:
        raise SystemExit("missing required path: " + ", ".join(missing))
    return args


def main():
    args = resolve_required_paths(build_parser().parse_args())
    if not args.checkpoints:
        args.checkpoints = [0.25, 0.45, 0.60, 0.72]
    if args.branches <= 0:
        args.branches = 3
    if args.branch_sigma <= 0:
        args.branch_sigma = 0.008
    args.out_dir = str(
        Path(args.out_dir) if Path(args.out_dir).is_absolute() else ROOT / args.out_dir
    )
    if args.worker:
        worker_main(args)
    else:
        planner_main(args)


if __name__ == "__main__":
    main()
