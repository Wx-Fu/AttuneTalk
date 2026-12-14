<div align="center">

# AttuneTalk

### VLM-Guided Semantic Binding and Reward-Based Trajectory Optimization<br>for Multi-Person Talking Video Generation

Wenxin Fu · Wenbing Yang · Yizhong Geng · Tuo Hao<br>
Keqin Tang · Yingming Gao · Ya Li

Beijing University of Posts and Telecommunications

[![AAAI 2027](https://img.shields.io/badge/AAAI_2027-Accepted-7C5CBF?style=flat-square)](#citation)
[![Video Demo](https://img.shields.io/badge/Video_Demo-Watch_comparisons-7C5CBF?style=flat-square)](https://wx-fu.github.io/AttuneTalk/)
[![MIT License](https://img.shields.io/badge/License-MIT-4388CC?style=flat-square)](LICENSE)

[Demo](https://wx-fu.github.io/AttuneTalk/) · [Overview](#overview) · [Method](#method) · [Results](#results) · [Quick start](#quick-start) · [Citation](#citation)

</div>

## Overview

**Who speaks matters as much as how well the lips synchronize.**

AttuneTalk is a **training-free** framework that connects semantic speaker–face binding with generation-time feedback. Given a reference image and a conversation, a VLM infers which visible face, if any, corresponds to each speaker. Reward-based trajectory optimization then uses this plan to guide speaker-specific denoising edits and select continuations that better realize the intended binding.

The framework addresses **misbinding**, **cross-speaker mouth-motion leakage**, and **offscreen speech spill**, and is evaluated on **MultiTalk** and **HunyuanVideo-Avatar**.

**[Watch the video comparisons →](https://wx-fu.github.io/AttuneTalk/)** Browse eight conversations with GT references, synchronized playback, and side-by-side or all-method views.

<p align="center">
  <img src="assets/overview.png" width="100%" alt="AttuneTalk: VLM-guided speaker–face binding and reward-based trajectory optimization.">
  <br>
  <sub>Semantic binding guides both the denoising proposals and the feedback used to select them.</sub>
</p>

## Method

1. **Establish the binding.** Combine dialogue content, acoustic descriptions, turn structure, and face evidence into a partial one-to-one speaker–face plan, including offscreen decisions and confidence scores.
2. **Propose localized edits.** Compare full and speaker-muted predictions to estimate each speaker's denoising contribution. Decorrelate these directions and localize edits to the assigned mouth and speaking interval.
3. **Select better continuations.** Score previews using intended synchronization, local and global binding margins, mouth-motion leakage, and visual quality. Retain improvements that satisfy the visual and perturbation constraints.
4. **Search and refine.** Rank complete trajectories with the binding-aware reward. Explore four seeds, refine the top two from saved states, and return the highest-reward candidate.

The backbone parameters remain frozen throughout this process. All audio streams condition generation; targeted edits follow windows with a dominant visible speaker.

## Results

Selected backbone comparisons from **Table 1** of the paper. Higher is better for BindAcc and Sync-C; lower is better for Sync-D, FID, and FVD.

### EasyCom · 290 clips

| Method | BindAcc ↑ | Sync-C ↑ | Sync-D ↓ | FID ↓ | FVD ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| MultiTalk | 0.312 | 0.376 | 7.893 | 140.509 | 147.882 |
| **MultiTalk + AttuneTalk** | 0.683 | 1.215 | 10.640 | 122.402 | 103.599 |
| HunyuanVideo-Avatar | 0.375 | 0.426 | 7.553 | 134.388 | 143.971 |
| **HunyuanVideo-Avatar + AttuneTalk** | 0.700 | 1.316 | 10.867 | 123.236 | 109.999 |

### HQ-OpenHumanVid · 310 clips

| Method | BindAcc ↑ | Sync-C ↑ | Sync-D ↓ | FID ↓ | FVD ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| MultiTalk | 0.491 | 1.213 | 10.505 | 128.139 | 112.157 |
| **MultiTalk + AttuneTalk** | 0.764 | 1.517 | 10.153 | 112.610 | 93.270 |
| HunyuanVideo-Avatar | 0.395 | 1.281 | 10.933 | 124.149 | 106.198 |
| **HunyuanVideo-Avatar + AttuneTalk** | 0.883 | 1.790 | 10.321 | 112.880 | 93.220 |

### Human evaluation

**20 raters · 126 anonymized outputs · 5-point MOS**, with source videos as references. Consistency measures speaker–face agreement; naturalness measures facial motion quality and temporal stability.

| Method | Consistency ↑ | Naturalness ↑ |
| :--- | ---: | ---: |
| MultiTalk | 2.561 | 2.461 |
| **MultiTalk + AttuneTalk** | 3.897 | 3.736 |
| HunyuanVideo-Avatar | 2.258 | 3.392 |
| **HunyuanVideo-Avatar + AttuneTalk** | 4.453 | 4.222 |

## Quick start

### Install

Use **Python 3.10 or 3.11**.

```bash
git clone https://github.com/Wx-Fu/AttuneTalk.git
cd AttuneTalk
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Explore the binding reward

```bash
python -m scripts.demo_reward
```

This CPU example compares intended and swapped speaker–face assignments through the local margin and global identifiability gap.

### Generate videos

Follow the [usage guide](docs/INTEGRATION.md) for model setup, speaker evidence extraction, semantic binding, and generation commands. The [input example](examples/clips.example.json) illustrates the speaker tracks and binding plan used by RTO.

```bash
python -m run_evolve.trajectory_search --help        # HunyuanVideo-Avatar
python -m run_evolve.trajectory_search_multi --help  # MultiTalk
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

## Acknowledgments

Built on the work of [MultiTalk](https://github.com/MeiGen-AI/MultiTalk), [HunyuanVideo-Avatar](https://github.com/Tencent-Hunyuan/HunyuanVideo-Avatar), [DiariZen](https://github.com/BUTSpeechFIT/DiariZen), [WeSpeaker](https://github.com/wenet-e2e/wespeaker), [WhisperX](https://github.com/m-bain/whisperX), [InsightFace](https://github.com/deepinsight/insightface), [Qwen2-Audio](https://huggingface.co/Qwen/Qwen2-Audio-7B-Instruct), and [SyncNet](https://github.com/joonson/syncnet_python). We thank their authors for sharing their research and code.

AttuneTalk source code is available under the [MIT License](LICENSE). Third-party code, models, data, and figures retain their respective licenses.
