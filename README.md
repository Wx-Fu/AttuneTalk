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


## Method

1. **Semantic binding.** Diarized speech, ASR, acoustic captions, and labeled face evidence produce an explicit partial one-to-one speaker–face plan. Offscreen speakers remain unbound; uncertain visible assignments carry lower weight.
2. **Binding-aware feedback.** Local margins compare each intended pair with mismatches; a global gap compares the full binding with alternative assignments. Leakage and visual penalties complete the reward. Default weights are **(4, 2, 3, 1, 8)** across datasets and backbones.
3. **Speaker-specific trajectory search.** Full and speaker-muted predictions provide denoising directions. Edits are decorrelated and localized to the assigned mouth and speaking interval. Short previews determine branch acceptance; **checkpoint branching does not query SyncNet**.
4. **Selection and refinement.** Complete trajectories are rescored with SyncNet-derived binding evidence. The default search explores **four seeds**, refines the **top two from saved states**, and returns the highest-reward initial or refined candidate.

Binding provides feedback throughout generation while the backbone parameters remain frozen. Speaker-dominant windows guide targeted edits; all audio streams, including overlapping speech, remain in the backbone input.

## Results

Results on **290 EasyCom / 310 HQ-OpenHumanVid clips**.

| Method | BindAcc ↑ EasyCom / HQ | Sync-C ↑ EasyCom / HQ | FVD ↓ EasyCom / HQ | Consistency MOS ↑ |
| --- | --- | --- | --- | --- |
| MultiTalk | 0.312 / 0.491 | 0.376 / 1.213 | 147.882 / 112.157 | 2.561 |
| **AttuneTalk + MultiTalk** | **0.683 / 0.764** | **1.215 / 1.517** | **103.599 / 93.270** | **3.897** |
| HunyuanVideo-Avatar | 0.375 / 0.395 | 0.426 / 1.281 | 143.971 / 106.198 | 2.258 |
| **AttuneTalk + HunyuanVideo-Avatar** | **0.700 / 0.883** | **1.316 / 1.790** | **109.999 / 93.220** | **4.453** |

The user study used 20 raters and 126 anonymized outputs, with source videos as references. BindAcc evaluates realized speaker attribution; generic lip synchronization alone does not establish that the correct person speaks. See [Evaluation](docs/INTEGRATION.md#evaluation) for the distinction between the released annotation checker and the paper's generation metrics.

## Getting started

Use Python **3.10 or 3.11**. The reward demo runs on CPU without model weights or an API key:

```bash
git clone https://github.com/Wx-Fu/AttuneTalk.git
cd AttuneTalk
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m scripts.demo_reward
```

The demo compares intended and swapped speaker–face bindings using the local margin and global identifiability gap.

For speaker evidence, semantic binding, and backbone integration, follow the [installation and integration guide](docs/INTEGRATION.md). Configuration templates are in `speaker/config.yaml` and `memory/pipeline.yaml`; API credentials are supplied through `ATTUNETALK_API_KEY`.

The processing stages are:

```text
Reference image + conversation
  → diarization, ASR, alignment, and acoustic captions
  → face evidence and VLM speaker–face binding
  → speaker-specific denoising proposals and preview selection
  → multi-seed ranking and saved-state refinement
  → output video
```

[examples/clips.example.json](examples/clips.example.json) illustrates the RTO input format. Each speaker's audio retains the original timeline, including silence. Face IDs use zero-based global indices; `"offscreen"`/`null` indicates no visible target.

Search entry points:

```bash
python -m run_evolve.trajectory_search --help        # HunyuanVideo-Avatar
python -m run_evolve.trajectory_search_multi --help  # MultiTalk
```

See [Integration](docs/INTEGRATION.md) for the required backbone interfaces, generation commands, and evaluation protocol, and [Implementation notes](docs/IMPLEMENTATION_NOTES.md) for code details.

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
