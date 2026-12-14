# Integration guide

## Setup

This guide covers preprocessing configuration, the manifest schema, backbone adapter contracts, and evaluation interfaces. Use separate environments for the two backbones and install their matching PyTorch/torchaudio, CUDA, and attention libraries first. Then install this repository's utility requirements. The utility requirements use NumPy 1.x for compatibility with the backbone and face stacks.

## Preprocessing

1. Install [FFmpeg](https://ffmpeg.org/), [DiariZen](https://github.com/BUTSpeechFIT/DiariZen), [WhisperX](https://github.com/m-bain/whisperX), and [WeSpeaker](https://github.com/wenet-e2e/wespeaker) following their upstream guides. Set `ATTUNETALK_DIARIZEN_ROOT` to a DiariZen source checkout if it is not importable. Install `speaker/requirements.txt` after matching torch/torchaudio to the backbone environment.
2. Install the binding dependencies in `memory/requirements.txt`. The default ONNX dependency is for GPU use; for `--cpu` use `onnxruntime` instead of `onnxruntime-gpu`. Put InsightFace's `buffalo_l` pack under the configured root and a complete WeSpeaker source checkout under `models.wespeaker_repo`. The incomplete vendored WeSpeaker metadata from the research snapshot is not included in this release.
3. Copy the YAML examples to ignored `*.local.yaml` files. Replace every `/path/to/...` with your own dataset or checkpoint location. Match HQ JSON `video_path` entries to local media. Use `memory/pipeline.yaml` as the canonical binding configuration; `memory/config.yaml` is a legacy example with the same settings.
4. Obtain DiariZen, its voice embedding checkpoint, Faster-Whisper, WhisperX alignment, Qwen2-Audio, and InsightFace checkpoints from their upstream providers. `speaker/download_models.sh` downloads only diarization, voice embedding, and English alignment assets. It requires `MODELS_DIR` and does not download Whisper or Qwen2-Audio. The supplied alignment checkpoint is English; other languages require the appropriate WhisperX alignment model and explicit language configuration.
5. Supply the API key via `ATTUNETALK_API_KEY` or change `vlm.api_key_env` to another environment-variable name. Keys embedded as `vlm.api_key` are not read. No API requests are made by tests. Binding inference sends original/annotated first frames and speaker evidence to the configured provider.

With `whisperx.language: auto`, the alignment model is selected after Whisper detects the language and reused for that language. Install the corresponding alignment checkpoints before offline runs. If alignment is unavailable, the inherited segment-timing fallback emits a warning; word-based backchannel refinement will have less evidence. Legacy serialized upstream checkpoints may require a version-specific upstream loader; this release does not disable `torch.load` protections globally.

Both datasets use speaker extraction → acoustic captions → semantic binding. HQ evidence is written to `speaker.data.output_root/hq`. EasyCom ASR runs on the concatenated session, consolidates voice fragments, and exports per-video evidence to `speaker.data.output_root/easycom_clips` using the recorded audio offsets and word timestamps. The caption script enriches those same per-video files. Point `memory.paths.easycom.speaker_json_root` at that directory. Ground-truth transcriptions are used only by the optional `--check` diagnostic or the standalone annotation utility.

```bash
python -m speaker.pipeline --source easycom --config speaker/config.local.yaml
python -m speaker.qwen2_audio_caption --source easycom --config speaker/config.local.yaml
python -m memory.run_memory --source easycom --cfg memory/pipeline.local.yaml
```

Voice-fragment consolidation uses `speaker_merge.cosine_threshold` (default `0.90`). Reference utterances use `speaker_merge.min_utterance_duration` (default `0.5` seconds). Short speakers are retained. Merging requires pairwise voice agreement across each group and no simultaneous speech between its members. The original IDs are preserved in `speaker_aliases` and diarization records.

`memory.run_memory --cpu` runs face and voice evidence on CPU and still calls the configured VLM API. `qwen_fuse_bind.py` is a compatibility entry point for the same canonical binder, not a second Qwen VLM implementation.

## Manifest contract

[The example](../examples/clips.example.json) describes the RTO input. Its referenced media files must be supplied by the user.

- A manifest is a JSON array; `name` is a unique single directory name.
- `first_frame` and each `audio_wav` resolve relative to the manifest file.
- `frame_size` is `[width, height]`; face boxes are `[x1, y1, x2, y2]` in source-image pixels.
- `person_idx` is a zero-based index into the global face set. Keep face indexing fixed across the plan, masks, and evaluation. Source paper notation uses a different mathematical null index; JSON uses `null`/`"offscreen"` to avoid confusing a null assignment with face zero.
- Every speaker needs a unique `sid`, a timeline-preserving audio stream, and one explicit visible/offscreen decision. Visible assignments must be one-to-one. Valid low-confidence assignments remain in the plan. Parsing/implementation failures must be resolved before generation.
- Each separated speaker track must retain all silence and the same timeline. Representative concatenated voice clips are only for semantic evidence, not RTO generation.
- `memory.run_memory` produces `.bind.json` evidence packages. This snapshot does not include an automatic compiler from those packages plus separated generation audio into the RTO manifest.
- MultiTalk preparation currently supports at most two speaker audio streams. The three-stream schema example is intended for the Hunyuan interface.

## Backbone integration

### HunyuanVideo-Avatar

Install [the upstream backbone](https://github.com/Tencent-Hunyuan/HunyuanVideo-Avatar). Set `ATTUNETALK_ADAPTER_ROOT` to an adapter checkout that provides:

```text
infer.worker.load_hva(namespace) -> (hargs, sampler, wav2vec, feature_extractor, align)
infer.worker.mux_frames(rgb_frames, audio_path, output_path, fps)
```

The sampler must accept `evolve_prep` and `latent_callback`. Its callback receives `(latent, step, total, timestep, pipeline, context)` with `base_velocity`, `dt`, and the conditions used by `_forward_pred`. The pipeline must provide `predict_x0_from_flow` and `decode_preview_x0`. `evolve_context` provides `full_audio_prompts`, a `speaker_muted_audio_prompts` sequence, and `conditioning_face_mask`. The full tensor must be the actual condition used by the base sampler; each muted tensor is produced by muting exactly one speaker and preserves the full tensor shape. The conditioning mask and all non-audio conditions are unchanged. This uses the actual complete condition rather than summing separately encoded speaker embeddings, which need not be equivalent for a nonlinear audio encoder.

Refinement requires `predict_from_state`, a `resume_state` argument, or `initial_latent` plus `start_step`. Restore the saved scheduler/conditioning/RNG state needed by your sampler in addition to the released latent record. An unsupported resume path raises an error; fresh sampling must not be substituted.

After providing the adapters and evaluator, the launch interface is:

```bash
python -m run_evolve.trajectory_search \
  --clips /path/to/clips.json \
  --model_base /path/to/hunyuan/models \
  --ckpt /path/to/hunyuan/checkpoint \
  --syncnet_dir /path/to/syncnet \
  --candidates 4 --final_topk 2 --gpus 1 \
  --out_dir outputs/hunyuan
```

The top-level `run_evolve_trajectory_search.py` is a compatibility alias. Generated seeds are deterministic hashes of clip name and candidate index; they are recorded in `search.json`. The inherited `--seed` argument seeds initial loader setup, while per-candidate seeds are assigned by the coordinator.

### MultiTalk

Install [the upstream backbone](https://github.com/MeiGen-AI/MultiTalk) and set `ATTUNETALK_MULTITALK_ROOT` to the checkout containing `wan`, `src`, and `generate_multitalk`. The pipeline needs callback, preview, and resume hooks analogous to the Hunyuan interface. Its conditional prediction and same-shape muted audio tensors must be available to the editor. These patches are not supplied by this snapshot.

```bash
python -m run_evolve.trajectory_search_multi \
  --clips /path/to/two_stream_clips.json \
  --ckpt_dir /path/to/multitalk/checkpoints \
  --wav2vec_dir /path/to/wav2vec \
  --syncnet_dir /path/to/syncnet \
  --candidates 4 --final_topk 2 --gpus 1 \
  --out_dir outputs/multitalk
```

Use `CUDA_VISIBLE_DEVICES` to choose GPUs. Each worker sees its selected device as local CUDA device zero. POSIX file locking protects queue transactions. Attention behavior is controlled by your installed backbone; this code does not force global math attention or register fake distributed modules.

## Evaluation

Complete-video ranking requires an external wrapper on the Python path:

```python
control.metrics.eval_clip_windowed(
    mp4,
    faces,
    audios,
    syncnet_dir=...,
    win_sec=0.8,
    stride_sec=0.3,
    min_track=8,
    speaker_plan=...,
)
```

It must return `cross_matrix` and `cross_offset` shaped `[faces, speakers]`, `windows` with frame/second bounds, `audio_activity`, and `ownership` with dominant-owner/overlap/silent/offscreen labels consistent with the released scheduler. Matrix entries summarize the appropriate speaker-dominant windows; these are not full-clip BindAcc matrices. The reward applies a lag penalty, binding margins, the global gap, leakage, and visual penalties. Checkpoint proxies never call this wrapper.

The paper's **BindAcc (Eq. 9)** uses full-clip fixed-box face/audio cross-pairing for both source and generated videos, confidence threshold 0.5, partial one-to-one Hungarian assignment, and clip-level per-speaker agreement including null decisions. Source bindings are never passed to the generator. This full evaluator, FID/FVD wrappers, and user-study materials are not included.

`memory/eval_binding.py` instead matches detected faces to EasyCom participant annotations using IoU. Its `binding_accuracy` is an annotation diagnostic, not the paper's generated-video BindAcc. It requires a complete speaker list, reports missing annotation coverage, and counts malformed/missing predictions as incorrect.

```bash
python -m memory.eval_binding \
  --cfg memory/pipeline.local.yaml \
  --easycom_root /path/to/EasyCom/Main \
  --out outputs/easycom/annotation_check.json
```

Sync-C and Sync-D use identical face/audio pairs and windows but measure relative temporal confidence and absolute feature distance, respectively. They must both be reported when reproducing the tables. Shared SyncNet evidence does not make the ranking reward and BindAcc identical or establish evaluator independence; the paper also reports a source-referenced human study.
