# Implementation notes

Paper-to-code mapping and implementation details for the accepted camera-ready method.

## Paper-to-code mapping

| Component | Implementation |
| --- | --- |
| Partial semantic binding, Eqs. (1)–(2) | `memory/run_memory.py`; `trajectory.py:speaker_plan_from_clip` |
| Local binding margin, Eq. (3) | `binding_margin_reward` in both reward modules |
| Global gap, Eq. (4) | Shared `run_evolve/assignment.py` |
| Composite reward, Eq. (5) | `score_preview_x0` and `final_reward` |
| Speaker-muted directions, Eq. (6) | Each editor's `_audio_deltas` |
| Mouth competition and temporal gates, Eq. (7) | `_competitive_edit` and `_temporal_gate` |
| Branch selection, Eq. (8) | Shared `run_evolve/selection.py` and editor `__call__` |
| Multi-seed search and refinement | Both coordinators and the shared task queue |
| Generated BindAcc, Eq. (9) | Full-clip evaluator contract in the integration guide |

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

## Paper-aligned data flow and search

- `speaker/consolidation.py` combines non-overlapping fragments with consistent voice evidence before semantic binding, retaining original ID provenance.
- `speaker/evidence.py` localizes session ASR, diarization, and aligned words to each EasyCom video. Acoustic captions and memory read the same per-video evidence.
- `run_evolve/selection.py` accepts improvements in the unified preview reward under visual/velocity limits and selects its argmax. No separate term must improve monotonically, and velocity is not subtracted a second time for ranking.
- `run_evolve/directions.py` projects each speaker direction away from the span of the others. Correlated three-speaker directions use a joint projection; discarded correlated components are not added back.
- Window ownership and frame-level gates exclude ambiguous overlap, including near-tied visible/offscreen speech. Old MultiTalk preparation caches are invalidated by a version change.
- Hunyuan ablations use actual full and speaker-muted audio conditions with the same conditioning mask.

## Preserved settings

Reward weights remain `(mean, worst, matching, leakage, visual) = (4, 2, 3, 1, 8)`. Preview branches use the motion/audio proxy; completed videos use SyncNet-derived evidence. Both editors retain speaker-muted proposals, decorrelation, mouth competition, temporal/diagnostic gates, and visual/velocity limits. Overlap audio stays in the input; windows without a dominant owner are excluded from targeted sync/leakage attribution. Refinement resumes saved states and never silently substitutes fresh full sampling when resume support is missing.

## Backbone interfaces

The search coordinators use backbone callback/resume adapters, `infer.worker`, and `control.metrics`. See [Integration](INTEGRATION.md) for their contracts, manifest preparation, and the distinction between the annotation checker and generated-video BindAcc.
