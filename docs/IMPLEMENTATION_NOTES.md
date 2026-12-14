# Implementation notes

This release was checked against the accepted camera-ready paper. CPU tests validate isolated behavior; the full GPU experiments have not been rerun in this repository.

## Paper-to-code mapping

| Component | Implementation |
| --- | --- |
| Partial semantic binding, Eqs. (1)–(2) | `memory/run_memory.py`; `trajectory.py:speaker_plan_from_clip` |
| Local binding margin, Eq. (3) | `binding_margin_reward` in both reward modules |
| Global gap, Eq. (4) | Shared `run_evolve/assignment.py` |
| Composite reward, Eq. (5) | `score_preview_x0` and `final_reward` |
| Speaker-muted directions, Eq. (6) | Each editor's `_audio_deltas` |
| Mouth competition and temporal gates, Eq. (7) | `_competitive_edit` and `_temporal_gate` |
| Branch selection, Eq. (8) | Editor `__call__` and `accept_candidate` |
| Multi-seed search and refinement | Both coordinators and the shared task queue |
| Generated BindAcc, Eq. (9) | External evaluator, not bundled |

## Corrections

- **Queue:** append, claim, completion, and stop now share a lock and atomic replacement. Premature clean worker exits are errors too.
- **Global matching:** replaced small-group enumeration and the large-group local approximation with an exact solver for alternative partial one-to-one assignments. It solves one assignment problem per forbidden intended edge; zero-score null choices remain available. Tests compare small groups against exhaustive search and prevent missing active edges from being dropped.
- **Audio:** finite short/empty envelopes; PCM 8/16/24/32-bit decoding on a common scale; clearing partially decoded tracks before an audio-mixing fallback.
- **Plans:** absent, duplicate, malformed, or failed bindings cannot silently become ordered bindings or legitimate offscreen labels. Valid uncertain edges remain weighted; explicit null/offscreen decisions remain supported.
- **Annotation evaluation:** missing annotations, missed face detections, missing predictions, and parse failures are distinguished from correct offscreen decisions. A wrong visible assignment counts as both a false positive and a false negative for pair retrieval. This checker is distinct from the paper's SyncNet BindAcc.
- **Scoring failures:** quality/leakage and muxing errors no longer waive penalties or report a silent video as a complete result.
- **Runtime isolation:** removed fake `xfuser` modules, global disabling of CUDA SDPA fast paths, and the preprocessing import's global override of `torch.load`. The audio encoder's supplied eager implementation remains.
- **Inputs:** manifest-relative paths, package imports, respect for `CUDA_VISIBLE_DEVICES`, and inclusion of exact minimum-length clips. Missing activity gates do not activate Hunyuan edits.
- **Captions:** Qwen2-Audio receives waveform arrays at its sampling rate; EasyCom session captioning uses all clips; numeric/string speaker IDs compare consistently.
- **Release privacy:** environment-only credentials, placeholder paths, ignored local configs/checkpoints/outputs, and a release scanner that never prints matched credentials.

## Preserved settings

Reward weights remain `(mean, worst, matching, leakage, visual) = (4, 2, 3, 1, 8)`. Preview branches use the motion/audio proxy; completed videos use SyncNet-derived evidence. Both editors retain speaker-muted proposals, decorrelation, mouth competition, temporal/diagnostic gates, and visual/velocity limits. Overlap audio stays in the input; windows without a dominant owner are excluded from targeted sync/leakage attribution. Refinement resumes saved states and never silently substitutes fresh full sampling when resume support is missing.

## Remaining integration work

The snapshot omits patched backbone samplers, `infer.worker`, `control.metrics`, the dataset-to-manifest compiler, and complete per-backbone environment locks. Supply these before full generation or paper-metric reproduction. `memory/eval_binding.py` is an annotation/IoU check, not Eq. (9).

Historical tables have not been recomputed after these fixes. Invalid-input handling and large-group matching can change affected cases. GPU validation should compare seeds, checkpoint states, accepted branches, and reported metrics in the original evaluation environment.
