#!/usr/bin/env bash
set -euo pipefail
: "${MODELS_DIR:?Set MODELS_DIR to the checkpoint destination}"
export MODELS_DIR
"${PYTHON:-python}" - <<'PYTHON'
import os
from pathlib import Path
from huggingface_hub import snapshot_download
import torchaudio
root = Path(os.environ["MODELS_DIR"]).expanduser()
for repo in ("BUT-FIT/diarizen-wavlm-large-s80-md", "pyannote/wespeaker-voxceleb-resnet34-LM"):
    snapshot_download(repo_id=repo, local_dir=str(root / repo.rsplit("/", 1)[-1]))
align = root / "wav2vec2-align"
align.mkdir(parents=True, exist_ok=True)
torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H.get_model(dl_kwargs={"model_dir": str(align)})
print("Downloaded diarization, voice embedding, and English alignment checkpoints.")
print("Whisper and Qwen2-Audio checkpoints must be installed separately.")
PYTHON
