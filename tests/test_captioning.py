from types import SimpleNamespace

import numpy as np
import pytest

from speaker.qwen2_audio_caption import Qwen2AudioCaptioner, caption_json, speaker_audio


def test_numeric_speaker_ids_are_not_dropped():
    result = speaker_audio(
        np.ones(16000), 16000, [dict(speaker=1, start=0, end=0.5)], "1", 12
    )
    assert len(result) == 8000


def test_session_caption_uses_all_clips(tmp_path, monkeypatch):
    import json
    from speaker import qwen2_audio_caption as module

    # The selected turn is in the second clip, not the first.
    path = tmp_path / "session.json"
    path.write_text(
        json.dumps(dict(speakers=["s"], diar=[dict(speaker="s", start=1, end=2)]))
    )
    monkeypatch.setattr(
        module,
        "decode_audio",
        lambda path, sr: np.full(sr, int(path), dtype=np.float32),
    )
    observed = []

    class Captioner:
        def caption(self, wav, sr):
            observed.append(wav)
            return "second speaker"

    caption_json(path, [1, 2], dict(audio=dict(sample_rate=16000)), Captioner())
    np.testing.assert_array_equal(observed[0], np.full(16000, 2))


def test_processor_receives_waveform_not_a_file_path():
    torch = pytest.importorskip("torch")

    class Processor:
        feature_extractor = SimpleNamespace(sampling_rate=16000)

        def apply_chat_template(self, *args, **kwargs):
            return "prompt"

        def __call__(self, **kwargs):
            assert isinstance(kwargs["audios"][0], np.ndarray)
            assert kwargs["sampling_rate"] == 16000
            return dict(input_ids=torch.ones((1, 2), dtype=torch.long))

        def batch_decode(self, *args, **kwargs):
            return ["description"]

    captioner = Qwen2AudioCaptioner.__new__(Qwen2AudioCaptioner)
    captioner.processor = Processor()
    captioner.model = SimpleNamespace(
        generate=lambda **kwargs: torch.ones((1, 4), dtype=torch.long)
    )
    captioner.prompt, captioner.device = "Describe the voice.", "cpu"
    captioner.max_new_tokens, captioner.temperature = 16, 0
    assert captioner.caption(np.ones(8000, np.float32), 8000) == "description"
