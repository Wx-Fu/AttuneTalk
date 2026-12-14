<div align="center">

# AttuneTalk

### VLM-Guided Semantic Binding and Reward-Based Trajectory Optimization for Multi-Person Talking Video Generation

**AAAI 2027 · Accepted**

Wenxin Fu · Wenbing Yang · Yizhong Geng · Tuo Hao · Keqin Tang · Yingming Gao · Ya Li

Beijing University of Posts and Telecommunications

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Core checks](https://github.com/Wx-Fu/AttuneTalk/actions/workflows/ci.yml/badge.svg)](https://github.com/Wx-Fu/AttuneTalk/actions/workflows/ci.yml)

**Make the intended person respond to the right voice, at the right time.**

[Method](#method) · [Results](#results) · [Getting started](#getting-started) · [Integration](docs/INTEGRATION.md) · [Implementation notes](docs/IMPLEMENTATION_NOTES.md) · [Citation](#citation)

</div>

![AttuneTalk overview: semantic speaker–face binding followed by reward-based trajectory optimization.](assets/overview.png)

AttuneTalk is a **training-free** framework for multi-person talking video generation. Given a reference image and a conversation, it addresses speaker–face misbinding, mouth-motion leakage between people, and unintended responses to offscreen speech. A VLM first infers who should drive each visible face. That binding then guides both denoising proposals and the decision to retain them.

> **Release status:** This repository contains the method's core implementation and preprocessing scripts. It is a **partial research release**, not a complete end-to-end reproduction package. Backbone callback/resume adapters and the windowed SyncNet evaluation wrapper are not included. Core rewards and regression tests run independently; full video generation requires the interfaces described in [Integration](docs/INTEGRATION.md).

## Method

1. **Semantic binding.** Diarized speech, ASR, acoustic captions, and labeled face evidence produce an explicit partial one-to-one speaker–face plan. Offscreen speakers remain unbound; uncertain visible assignments carry lower weight.
2. **Binding-aware feedback.** Local margins compare each intended pair with mismatches; a global gap compares the full binding with alternative assignments. Leakage and visual penalties complete the reward. Default weights are **(4, 2, 3, 1, 8)** across datasets and backbones.
3. **Speaker-specific trajectory search.** Full and speaker-muted predictions provide denoising directions. Edits are decorrelated and localized to the assigned mouth and speaking interval. Short previews determine branch acceptance; **checkpoint branching does not query SyncNet**.
4. **Selection and refinement.** Complete trajectories are rescored with SyncNet-derived binding evidence. The default search explores **four seeds**, refines the **top two from saved states**, and returns the highest-reward initial or refined candidate.

The implementation follows the camera-ready method: binding provides feedback throughout generation, and the backbone parameters remain frozen. Overlapping audio still conditions generation; targeted edits require a dominant visible speaker. Joint optimization of simultaneous speakers is outside the current implementation.

## Results

Selected paper results on **290 EasyCom / 310 HQ-OpenHumanVid clips**. These are reported research results, not measurements rerun by the repository's CPU tests.

| Method | BindAcc ↑ EasyCom / HQ | Sync-C ↑ EasyCom / HQ | FVD ↓ EasyCom / HQ | Consistency MOS ↑ |
| --- | --- | --- | --- | --- |
| MultiTalk | 0.312 / 0.491 | 0.376 / 1.213 | 147.882 / 112.157 | 2.561 |
| **AttuneTalk + MultiTalk** | **0.683 / 0.764** | **1.215 / 1.517** | **103.599 / 93.270** | **3.897** |
| HunyuanVideo-Avatar | 0.375 / 0.395 | 0.426 / 1.281 | 143.971 / 106.198 | 2.258 |
| **AttuneTalk + HunyuanVideo-Avatar** | **0.700 / 0.883** | **1.316 / 1.790** | **109.999 / 93.220** | **4.453** |

The user study used 20 raters and 126 anonymized outputs, with source videos as references. BindAcc evaluates realized speaker attribution; generic lip synchronization alone does not establish that the correct person speaks. See [Evaluation](docs/INTEGRATION.md#evaluation) for the distinction between the released annotation checker and the paper's generation metrics.

## Getting started

### 1. Run the core on CPU

Use Python **3.10 or 3.11**. No model weights, GPU, or API key are needed for the matrix-level reward demo and core tests.

```bash
git clone https://github.com/Wx-Fu/AttuneTalk.git
cd AttuneTalk
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m scripts.demo_reward
python -m pytest -q
```

Tests cover exact assignment gaps against exhaustive search, PCM audio, explicit/offscreen plans, annotation failures, and concurrent queue updates. Tensor/callback tests run when PyTorch is installed; otherwise they are skipped. Install a compatible PyTorch build to include them.

```bash
ruff check .
python -m scripts.check_release
```

### 2. Configure speaker evidence and semantic binding

Full preprocessing additionally needs FFmpeg, matching PyTorch/torchaudio builds, DiariZen, WhisperX, WeSpeaker, InsightFace, and Qwen2-Audio. Follow [the configuration guide](docs/INTEGRATION.md#preprocessing) before running these stages.

```bash
cp speaker/config.yaml speaker/config.local.yaml
cp memory/pipeline.yaml memory/pipeline.local.yaml
# Edit the local copies with your dataset and checkpoint locations.
```

Credentials are environment-only. Set `ATTUNETALK_API_KEY` through your shell or secret manager. `ATTUNETALK_API_BASE_URL` optionally selects a compatible endpoint; `vlm.api_model` selects the model. The configuration follows the paper's GPT-5.5 setting.

```bash
python -m speaker.pipeline --source hq --config speaker/config.local.yaml --device cuda:0
python -m speaker.qwen2_audio_caption --source hq --config speaker/config.local.yaml
python -m memory.run_memory --source hq --cfg memory/pipeline.local.yaml --ngpus 1
```

For EasyCom, the semantic binding script builds stage-one evidence from provided participant transcripts. The ASR session pipeline is a separate path; automatic transfer of session captions into the per-clip binding inputs is not included.

### 3. Integrate a generation backbone

The search coordinators require **patched backbone interfaces**. Upstream backbones alone do not supply the missing adapters. Configure them as described in [Integration](docs/INTEGRATION.md#backbone-integration), then inspect the arguments:

```bash
python -m run_evolve.trajectory_search --help
python -m run_evolve.trajectory_search_multi --help
```

Prepare a manifest following [examples/clips.example.json](examples/clips.example.json). It is a schema example; its media files are not bundled. Paths are relative to the manifest. Faces use **zero-based global `person_idx`**; `"offscreen"`/`null` means no visible face. Every speaker's generation audio must retain the original timeline, including silence; do not concatenate speaking turns.

The Hunyuan coordinator uses four initial seeds and two saved-state refinements by default. The MultiTalk preparation path currently accepts at most two audio streams, including offscreen streams. Outputs include `best.mp4`, `search.json`, candidate scores, and refinement states.

## Repository layout

```text
speaker/                 Diarization, ASR, alignment, acoustic captioning
memory/                  Face evidence, VLM binding, annotation checker
run_evolve/              Rewards, trajectory editors, preparation, task queue
examples/                Clip-manifest schema example
tests/                   CPU and optional PyTorch regression tests
scripts/                 Reward demo and privacy checks
docs/                    Integration contracts and implementation audit
assets/                  Method overview from the camera-ready paper
```

## Citation

```bibtex
@inproceedings{fu2027attunetalk,
  title     = {AttuneTalk: VLM-Guided Semantic Binding and Reward-Based Trajectory Optimization for Multi-Person Talking Video Generation},
  author    = {Fu, Wenxin and Yang, Wenbing and Geng, Yizhong and Hao, Tuo and Tang, Keqin and Gao, Yingming and Li, Ya},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027},
  note      = {Accepted}
}
```

## Acknowledgments and licensing

We thank the authors of [MultiTalk](https://github.com/MeiGen-AI/MultiTalk), [HunyuanVideo-Avatar](https://github.com/Tencent-Hunyuan/HunyuanVideo-Avatar), [DiariZen](https://github.com/BUTSpeechFIT/DiariZen), [WeSpeaker](https://github.com/wenet-e2e/wespeaker), [WhisperX](https://github.com/m-bain/whisperX), [InsightFace](https://github.com/deepinsight/insightface), [Qwen2-Audio](https://huggingface.co/Qwen/Qwen2-Audio-7B-Instruct), and [SyncNet](https://github.com/joonson/syncnet_python).

AttuneTalk source code uses the [MIT License](LICENSE). External code, checkpoints, datasets, and paper figures retain their respective terms. Model weights and dataset media are not bundled.

Please report reproducible issues with commands, dependency versions, and sanitized logs. Remove credentials, personal paths, and private media before sharing.
