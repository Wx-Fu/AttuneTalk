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
import argparse, fcntl, inspect, json, os, random, shutil, subprocess, sys, time, uuid
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

ROOT = Path(__file__).resolve().parents[1]

if os.environ.get("ATTUNETALK_ADAPTER_ROOT"):
    sys.path.insert(0, os.environ["ATTUNETALK_ADAPTER_ROOT"])

import numpy as np
import torch

from .hva_prep import prep_clip_hva, wav_frames
from .reward import accept_candidate, final_reward, frames_from_video, score_preview_x0
from .trajectory import mouth_masks


def resolve_data_path(path, base_dir):
    if not path:
        return path
    p = Path(path).expanduser()
    return str((p if p.is_absolute() else Path(base_dir) / p).resolve())


def normalize_clip_paths(clip, base_dir):
    c = dict(clip)
    if c.get("first_frame"):
        c["first_frame"] = resolve_data_path(c["first_frame"], base_dir)
    speakers = []
    for s in c.get("speakers", []):
        ss = dict(s)
        if ss.get("audio_wav"):
            ss["audio_wav"] = resolve_data_path(ss["audio_wav"], base_dir)
        speakers.append(ss)
    c["speakers"] = speakers
    return c


def hseed(name, idx):
    import hashlib

    return int(hashlib.sha1(f"{name}:{idx}".encode()).hexdigest()[:8], 16) % 100000000


def close_gap(clip):
    boxes = [s.get("bbox_xyxy") for s in clip.get("speakers", [])[:2]]
    if len(boxes) < 2 or any(x is None for x in boxes):
        return 1.0
    a, b = sorted(boxes, key=lambda x: x[0])
    return (b[0] - a[2]) / float(clip.get("frame_size", [1920, 1080])[0])


class HunyuanTrajectoryRewardEditor:
    velocity_mode = True

    def __init__(self, wanted, prep, args):
        self.wanted = set(wanted)
        self.prep = prep
        self.args = args
        self.history = []
        self.choices = []
        self._masks = None
        self.last_diag = []
        self.last_specific_ratios = {}
        self.resume_state = None
        self.amap = {
            int(p["audio_idx"]): int(p["person_idx"])
            for p in prep.get("speaker_plan", {}).get("binding_pairs", [])
        }

    def _person_masks(self, latent):
        if self._masks is None or self._masks.shape[-2:] != latent.shape[-2:]:
            mm = mouth_masks(
                self.prep["faces_video"],
                [self.prep["target_hw"][1], self.prep["target_hw"][0]],
                latent.shape[-2],
                latent.shape[-1],
            )
            self._masks = torch.from_numpy(mm).to(latent.device, latent.dtype)[
                :, None, None
            ]
        return self._masks

    def _temporal_gate(self, audio_idx, T, device, dtype, offset_frames=0):
        gates = self.prep.get("audio_active_frames") or []
        if audio_idx >= len(gates) or not gates[audio_idx]:
            return torch.zeros((1, 1, T, 1, 1), device=device, dtype=dtype)
        src = gates[audio_idx]
        vals = []
        for ti in range(T):
            s = int(offset_frames + ti * 4)
            e = int(min(len(src), s + 4))
            vals.append(float(sum(src[s:e])) / max(1, e - s) if s < len(src) else 0.0)
        return torch.tensor(vals, device=device, dtype=dtype)[None, None, :, None, None]

    def _forward_pred(self, pipeline, latent, timestep, ctx, audio, face_mask):
        tr = pipeline.transformer
        saved = getattr(tr, "cache_out", None)
        try:
            with torch.autocast(
                device_type="cuda",
                dtype=ctx["target_dtype"],
                enabled=ctx["autocast_enabled"],
            ):
                out = tr(
                    latent,
                    timestep.repeat(latent.shape[0]),
                    ref_latents=ctx["ref_latents_cond"],
                    text_states=ctx["prompt_embeds_cond"],
                    text_mask=ctx.get("prompt_mask_cond"),
                    text_states_2=ctx.get("prompt_embeds_2_cond"),
                    freqs_cos=ctx["freqs_cis"][0],
                    freqs_sin=ctx["freqs_cis"][1],
                    guidance=None,
                    return_dict=True,
                    is_cache=False,
                    motion_exp=ctx["motion_exp_cond"],
                    motion_pose=ctx["motion_pose_cond"],
                    fps=ctx["fps_cond"],
                    audio_prompts=audio,
                    face_mask=face_mask,
                )["x"]
            return out.detach()
        finally:
            if saved is not None:
                tr.cache_out = saved

    def _audio_deltas(self, ctx, latent, timestep, pipeline):
        evo = ctx.get("evolve_context") or {}
        auds, fms = evo.get("speaker_audio_prompts"), evo.get("speaker_face_masks")
        if not auds or fms is None:
            return {}
        out = {}
        z = latent.to(pipeline._execution_device)
        # HunyuanVideo-Avatar exposes one audio-prompt tensor and one spatial
        # mask per forward.  Compose the complete multi-speaker condition in
        # prompt space, then obtain each speaker contribution with a genuine
        # leave-one-speaker-out ablation.  All other speaker prompts, the union
        # face mask, and the remaining backbone conditions stay fixed.
        joint_audio = torch.stack(
            [au.to(z.device, dtype=ctx["target_dtype"]) for au in auds], dim=0
        ).sum(dim=0)
        joint_mask = (
            fms.to(z.device, dtype=ctx["target_dtype"])
            .sum(dim=0, keepdim=True)
            .clamp(0, 1)
        )
        full = self._forward_pred(pipeline, z, timestep, ctx, joint_audio, joint_mask)
        for a in range(len(auds)):
            if a >= fms.shape[0]:
                continue
            au = auds[a].to(z.device, dtype=ctx["target_dtype"])
            muted = self._forward_pred(
                pipeline, z, timestep, ctx, joint_audio - au, joint_mask
            )
            out[a] = (full - muted).to(latent.dtype)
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

    def _diagnostic_gate(self, T, device, dtype, offset_frames=0):
        errs = self.last_diag or []
        windows = self.prep.get("audio_gate_schedule", {}).get("windows", [])
        if not errs or not windows:
            return torch.ones((1, 1, T, 1, 1), device=device, dtype=dtype)
        wi = int(errs[0].get("window_idx", 0))
        if wi >= len(windows):
            return torch.ones((1, 1, T, 1, 1), device=device, dtype=dtype)
        w = windows[wi]
        total = max(1, int(self.args.sample_n_frames))
        center = (
            0.5 * (float(w["start_frame"]) + float(w["end_frame"]))
            - float(offset_frames)
        ) / total
        width = max(0.15, float(w["end_frame"] - w["start_frame"]) / total)
        return self._smooth_bump(T, center, width, device, dtype)[
            None, None, :, None, None
        ]

    def _competitive_edit(self, deltas, latent, ctx, mode="global"):
        masks = self._person_masks(latent)
        edit = torch.zeros_like(latent)
        offset = int(ctx.get("window_start_frame", 0))
        roi = masks.max(0, keepdim=True).values.clamp(0, 1)
        dg = (
            self._diagnostic_gate(latent.shape[2], latent.device, latent.dtype, offset)
            if mode == "diagnostic"
            else 1.0
        )
        for a, d in deltas.items():
            i = self.amap.get(a)
            if i is None:
                # A semantic null/offscreen edge removes this audio's motion
                # contribution from every visible mouth.  It remains editable
                # in the all-null case instead of degenerating to no-op search.
                edit = edit - d * roi * dg
                continue
            if i >= masks.shape[0]:
                continue
            owner = masks[i]
            non = torch.clamp(masks.sum(0, keepdim=True) - owner, 0, 1)
            beta = (
                float(owner.sum() / non.sum().clamp_min(1.0))
                if float(non.sum()) > 0
                else 0.0
            )
            tg = self._temporal_gate(
                a, latent.shape[2], latent.device, latent.dtype, offset
            )
            edit = edit + d * (owner - beta * non) * tg * dg
        if float(edit.norm()) <= 0:
            return None, None
        emask = (roi * dg).clamp(0, 1) if torch.is_tensor(dg) else roi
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
            nonmouth = float((dv * (1 - m)).norm() / dv.norm().clamp_min(1e-6))
        return {
            "velocity_rel_norm": rel,
            "velocity_cos": cos,
            "velocity_nonmouth_ratio": nonmouth,
        }

    def _scales(self, frac):
        if frac < 0.18 or frac > 0.80:
            return [0.0]
        base = float(self.args.branch_sigma)
        if frac > 0.65:
            base *= 0.25
        elif frac > 0.45:
            base *= 0.5
        return [0.0] + [base * float(x) for x in self.args.proposal_scales]

    def _candidate_velocity(self, base, edit, scale):
        if edit is None or abs(scale) <= 0:
            return base
        d = edit.to(base.dtype)
        d = (
            d
            * (base.norm().clamp_min(1e-6) / d.norm().clamp_min(1e-6))
            * abs(float(scale))
        )
        return base + (d if scale > 0 else -d)

    def _preview(self, pipeline, latent, vel, timestep):
        return pipeline.decode_preview_x0(
            pipeline.predict_x0_from_flow(latent, vel, timestep)
        )

    def __call__(self, latent, step, total, timestep, pipeline, context):
        base_v, dt = context.get("base_velocity"), context.get("dt")
        if base_v is None or dt is None:
            return latent
        base_next = (latent + base_v * dt).detach()
        if step not in self.wanted:
            return base_next
        frac = step / max(1, total)
        audio_start = float(context.get("window_start_frame", 0)) / 25.0
        base_prev = self._preview(pipeline, latent, base_v, timestep)
        base_r = score_preview_x0(
            base_prev,
            self.prep["faces_video"],
            self.prep["audios"],
            self.prep["speaker_plan"],
            frac,
            self.history,
            audio_start_sec=audio_start,
        )
        base_r.update({"branch": "noop", "accept": True, "relative_score": 0.0})
        scored = [(base_r["score"], "noop", base_next, base_r)]
        self.last_diag = base_r.get("worst_window_errors", [])
        raw_deltas = self._audio_deltas(context, latent, timestep, pipeline)
        deltas = self._specific_deltas(raw_deltas)
        scales = [x for x in self._scales(frac) if abs(x) > 0]
        actions = []
        if scales:
            edit, emask = self._competitive_edit(deltas, latent, context, mode="global")
            actions.append(("global", edit, emask, scales[0]))
            edit, emask = self._competitive_edit(
                deltas, latent, context, mode="diagnostic"
            )
            actions.append(
                ("diagnostic", edit, emask, scales[1] if len(scales) > 1 else scales[0])
            )
        with torch.no_grad():
            for mode, edit, emask, scale in actions:
                if edit is None:
                    continue
                vel = self._candidate_velocity(base_v, edit, scale)
                nxt = (latent + vel * dt).detach()
                prev = self._preview(pipeline, latent, vel, timestep)
                rew = score_preview_x0(
                    prev,
                    self.prep["faces_video"],
                    self.prep["audios"],
                    self.prep["speaker_plan"],
                    frac,
                    self.history,
                    base_preview=base_prev,
                    audio_start_sec=audio_start,
                )
                rew.update(self._velocity_penalty(base_v, vel, emask))
                ok, reason = accept_candidate(rew, base_r, frac)
                rew.update(
                    {
                        "branch": f"hva_v2_{mode}_{scale:+.4f}",
                        "accept": bool(ok),
                        "reject_reason": reason,
                        "specific_delta_ratio": self.last_specific_ratios,
                    }
                )
                scored.append(
                    (rew["score"], rew["branch"], nxt if ok else base_next, rew)
                )
        acc = [x for x in scored if x[3].get("accept")]
        acc.sort(key=lambda x: x[3].get("relative_score", x[0]), reverse=True)
        _, name, best, rew = acc[0]
        self.history.append(rew)
        self.choices.append(
            {
                "step": step,
                "choice": name,
                "score": rew["score"],
                "ranked": [x[3] for x in scored],
            }
        )
        # Persist the post-decision latent at the latest checkpoint.  A final
        # refinement must resume from this state; it must never silently rerun
        # the complete diffusion trajectory from the parent seed.
        self.resume_state = {
            "latent": best.detach().to("cpu"),
            "next_step": int(step + 1),
            "total_steps": int(total),
            "timestep": timestep.detach().to("cpu")
            if torch.is_tensor(timestep)
            else timestep,
            "checkpoint_fraction": float(frac),
            "parent_history": list(self.history),
            "parent_choices": list(self.choices),
        }
        return best.detach()


def save_video(sample, wav, out, fps=25, max_frames=None):
    from infer.worker import mux_frames
    from einops import rearrange

    out = Path(out)
    if isinstance(sample, dict):
        sample = sample["samples"]
    if torch.is_tensor(sample):
        if sample.ndim == 5:
            sample = sample[0]
        if max_frames is not None:
            sample = sample[:, : int(max_frames)]
        v = rearrange(sample[:, :, :], "c f h w -> f h w c").float().cpu()
        video = frames_from_video(v.numpy())
    else:
        video = frames_from_video(sample)
        if max_frames is not None:
            video = video[: int(max_frames)]
    mux_frames(np.stack(list(video), 0), wav, out, fps)
    return str(out)


def _predict_hva(sampler, hargs, prep, wav2vec, feat, align, cb, resume_path=None):
    base_args = (hargs, prep["batch"], wav2vec, feat, align)
    common = {"evolve_prep": prep, "latent_callback": cb}
    if not resume_path:
        return sampler.predict(*base_args, **common)
    state = torch.load(resume_path, map_location="cpu", weights_only=False)
    if hasattr(sampler, "predict_from_state"):
        return sampler.predict_from_state(*base_args, resume_state=state, **common)
    sig = inspect.signature(sampler.predict)
    if "resume_state" in sig.parameters:
        return sampler.predict(*base_args, resume_state=state, **common)
    if "initial_latent" in sig.parameters and "start_step" in sig.parameters:
        return sampler.predict(
            *base_args,
            initial_latent=state["latent"],
            start_step=int(state["next_step"]),
            **common,
        )
    raise RuntimeError(
        "Stored-state refinement requested, but the Hunyuan sampler exposes no "
        "predict_from_state, resume_state, or initial_latent/start_step interface."
    )


def run_candidate(hva, prep, args, seed, cid, cdir, stage, task_meta=None):
    hargs, sampler, wav2vec, feat, align = hva
    hargs.seed = int(seed)
    resume_path = (task_meta or {}).get("parent_state") if stage == "final" else None
    if stage == "final" and not resume_path:
        raise RuntimeError("final refinement task is missing parent_state")
    if resume_path:
        resume_meta = torch.load(resume_path, map_location="cpu", weights_only=False)
        wanted = [min(args.infer_steps - 1, int(resume_meta["next_step"]))]
        del resume_meta
    else:
        wanted = sorted(
            {
                max(0, min(args.infer_steps - 1, int((args.infer_steps - 1) * x)))
                for x in args.checkpoints
            }
        )
    cb = HunyuanTrajectoryRewardEditor(wanted, prep, args)
    t0 = time.time()
    samples = _predict_hva(sampler, hargs, prep, wav2vec, feat, align, cb, resume_path)
    mp4 = save_video(
        samples,
        prep["mix_wav"],
        cdir / f"{stage}_{cid:03d}_s{seed}.mp4",
        max_frames=args.sample_n_frames,
    )
    met = final_reward(
        mp4,
        prep["faces_video"],
        prep["audios"],
        args.syncnet_dir,
        prep["speaker_plan"],
        cb.history,
        reference_mp4=(task_meta or {}).get("parent_mp4"),
    )
    state_path = None
    if cb.resume_state is not None:
        state_path = str(cdir / f"{stage}_{cid:03d}_s{seed}.state.pt")
        torch.save(cb.resume_state, state_path)
    row = {
        "cid": cid,
        "stage": stage,
        "seed": seed,
        "mp4": mp4,
        "state_path": state_path,
        "seconds": round(time.time() - t0, 1),
        "gpu": os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
        "process_history": cb.history,
        "branch_choices": cb.choices,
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


def hva_load_args(a):
    ns = SimpleNamespace(
        model_base=a.model_base,
        ckpt=a.ckpt,
        out_dir=a.out_dir,
        sample_n_frames=a.sample_n_frames,
        seed=a.seed,
        image_size=a.image_size,
        cfg_scale=a.cfg_scale,
        infer_steps=a.infer_steps,
        use_deepcache=a.use_deepcache,
        flow_shift_eval_video=a.flow_shift_eval_video,
        use_fp8=a.use_fp8,
        cpu_offload=a.cpu_offload,
        infer_min=a.infer_min,
    )
    from infer.worker import load_hva

    return load_hva(ns)


def init_models(args):
    return hva_load_args(args)


def worker_main(args):
    hva = init_models(args)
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
            prep = prep_clip_hva(task["clip"], args, hva[1], hva[3])
            rargs = SimpleNamespace(**vars(args))
            if task.get("branch_sigma") is not None:
                rargs.branch_sigma = float(task["branch_sigma"])
            row = run_candidate(
                hva, prep, rargs, task["seed"], task["cid"], cdir, task["stage"], task
            )
            mark_task(args.queue, task["task_id"], "done", {"row": row})
        except Exception as e:
            import traceback

            tb = traceback.format_exc()
            edir = out / task["clip"]["name"]
            edir.mkdir(parents=True, exist_ok=True)
            (edir / f"error_{task['task_id']}.txt").write_text(tb)
            mark_task(
                args.queue, task["task_id"], "error", {"error": str(e), "traceback": tb}
            )


def make_tasks(clip, seeds, stage, start, parents=None, branch_sigma=None):
    tasks = []
    parents = parents or [None] * len(seeds)
    for i, seed in enumerate(seeds):
        cid = start + i
        tid = f"{clip['name']}_{stage}_{cid:03d}_{seed}"
        t = {
            "task_id": tid,
            "clip": clip,
            "stage": stage,
            "cid": cid,
            "seed": int(seed),
            "status": "pending",
        }
        if parents[i]:
            t.update(parents[i])
        if branch_sigma is not None and branch_sigma > 0:
            t["branch_sigma"] = float(branch_sigma)
        tasks.append(t)
    return tasks


def make_final_tasks(clip, rows, start, args):
    seeds, parents = [], []
    bs = (
        args.final_branch_sigma
        if args.final_branch_sigma > 0
        else args.branch_sigma * 1.5
    )
    for i, r in enumerate(rows):
        seeds.append(hseed(f"{clip['name']}:final:{r.get('cid')}:{r.get('seed')}", i))
        if not r.get("state_path"):
            raise RuntimeError(
                f"stage-one candidate {r.get('cid')} has no stored checkpoint state"
            )
        parents.append(
            {
                "parent_cid": r.get("cid"),
                "parent_seed": r.get("seed"),
                "parent_reward": r.get("reward"),
                "parent_state": r.get("state_path"),
                "parent_mp4": r.get("mp4"),
                "mutation_id": i,
            }
        )
    return make_tasks(clip, seeds, "final", start, parents, bs)


def rows_for(data, ids):
    ids = set(ids)
    return [
        t["row"]
        for t in data["tasks"]
        if t["task_id"] in ids and t.get("status") == "done" and t.get("row")
    ]


def start_workers(args, qpath, out):
    base = [
        sys.executable,
        "-m",
        "run_evolve.trajectory_search",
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
        "--model_base",
        args.model_base,
        "--ckpt",
        args.ckpt,
        "--image_size",
        str(args.image_size),
        "--sample_n_frames",
        str(args.sample_n_frames),
        "--infer_steps",
        str(args.infer_steps),
        "--cfg_scale",
        str(args.cfg_scale),
        "--seed",
        str(args.seed),
        "--flow_shift_eval_video",
        str(args.flow_shift_eval_video),
        "--use_deepcache",
        str(args.use_deepcache),
        "--syncnet_dir",
        args.syncnet_dir,
        "--branch_sigma",
        str(args.branch_sigma),
        "--final_branch_sigma",
        str(args.final_branch_sigma),
        "--face_expand",
        str(args.face_expand),
        "--proposal_scales",
        *[str(x) for x in args.proposal_scales],
    ]
    if args.cpu_offload:
        base.append("--cpu_offload")
    if args.use_fp8:
        base.append("--use_fp8")
    if args.infer_min:
        base.append("--infer_min")
    if args.checkpoints:
        base += ["--checkpoints", *[str(x) for x in args.checkpoints]]
    procs = []
    devs = visible_devices(args.gpus)
    for gid, dev in enumerate(devs):
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(dev)
        env["PYTHONPATH"] = "." + os.pathsep + env.get("PYTHONPATH", "")
        log = open(out / f"log_gpu{gid}.txt", "ab")
        p = subprocess.Popen(
            base, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT
        )
        procs.append((gid, p, log))
    return procs


def load_clips(args):
    manifest = Path(args.clips).resolve()
    clips = [
        normalize_clip_paths(c, manifest.parent)
        for c in json.loads(manifest.read_text())
    ]
    if args.dataset != "all":
        clips = [c for c in clips if c.get("source") == args.dataset]
    if args.case == "close":
        clips = [c for c in clips if close_gap(c) <= args.close_gap]
    elif args.case != "all":
        clips = [c for c in clips if c.get("case", "normal") == args.case]
    clips = [
        c
        for c in clips
        if c.get("first_frame")
        and Path(c["first_frame"]).exists()
        and len(c.get("speakers", [])) >= 2
    ]
    if args.names:
        ns = {x.strip() for x in args.names.split(",") if x.strip()}
        clips = [c for c in clips if c.get("name") in ns]
    if args.min_frames > 0:
        kept = []
        for c in clips:
            frames = [
                wav_frames(s["audio_wav"])
                for s in c.get("speakers", [])
                if s.get("audio_wav")
            ]
            if frames and min(frames) >= args.min_frames:
                kept.append(c)
        clips = kept
    if args.limit:
        clips = clips[: args.limit]
    return clips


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
    args.out_dir = str(out)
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
            stage1 = make_tasks(
                clip,
                [hseed(clip["name"], i) for i in range(args.candidates)],
                "stage1",
                0,
            )
            qappend(qpath, stage1)
            data = wait_tasks(qpath, [t["task_id"] for t in stage1], procs)
            rows = rows_for(data, [t["task_id"] for t in stage1])
            top = sorted(rows, key=lambda r: r.get("reward", -1e9), reverse=True)[
                : args.final_topk
            ]
            final = make_final_tasks(clip, top, args.candidates, args)
            qappend(qpath, final)
            data = wait_tasks(qpath, [t["task_id"] for t in final], procs)
            finals = rows_for(data, [t["task_id"] for t in final])
            pool = rows + [
                r
                for r in finals
                if r.get("reward", -1e9) >= r.get("parent_reward", -1e9)
            ]
            ranked = sorted(pool, key=lambda r: r.get("reward", -1e9), reverse=True)
            if ranked:
                shutil.copyfile(ranked[0]["mp4"], cdir / "best.mp4")
            rec = {
                "name": clip["name"],
                "stage1": rows,
                "final": finals,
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


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", required=True)
    ap.add_argument("--dataset", default="all")
    ap.add_argument("--case", default="all")
    ap.add_argument("--names", default="")
    ap.add_argument("--close_gap", type=float, default=0.05)
    ap.add_argument("--min_frames", type=int, default=129)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out_dir", default="run_evolve/output/trajectory_search")
    ap.add_argument("--gpus", type=int, default=1)
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--queue", default="")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--model_base", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--syncnet_dir", required=True)
    ap.add_argument("--image_size", type=int, default=704)
    ap.add_argument("--sample_n_frames", type=int, default=129)
    ap.add_argument("--infer_steps", type=int, default=50)
    ap.add_argument("--cfg_scale", type=float, default=7.5)
    ap.add_argument("--seed", type=int, default=128)
    ap.add_argument("--flow_shift_eval_video", type=float, default=5.0)
    ap.add_argument("--use_deepcache", type=int, default=0)
    ap.add_argument("--cpu_offload", action="store_true")
    ap.add_argument("--use_fp8", action="store_true")
    ap.add_argument("--infer_min", action="store_true")
    ap.add_argument("--candidates", type=int, default=4)
    ap.add_argument("--final_topk", type=int, default=2)
    ap.add_argument("--branch_sigma", type=float, default=0.006)
    ap.add_argument("--final_branch_sigma", type=float, default=0.0)
    ap.add_argument("--proposal_scales", type=float, nargs="+", default=[0.5, 1.0])
    ap.add_argument(
        "--checkpoints", type=float, nargs="+", default=[0.25, 0.45, 0.60, 0.72]
    )
    ap.add_argument("--face_expand", type=float, default=1.4)
    return ap


def main():
    args = build_parser().parse_args()
    args.out_dir = str(
        Path(args.out_dir) if Path(args.out_dir).is_absolute() else ROOT / args.out_dir
    )
    if args.worker:
        worker_main(args)
    else:
        planner_main(args)


if __name__ == "__main__":
    main()
