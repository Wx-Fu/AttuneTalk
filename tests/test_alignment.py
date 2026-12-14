import pytest
from speaker.alignment import ensure_alignment


def test_alignment_follows_detected_language_and_reuses_current_model():
    calls = []

    def loader(**kwargs):
        calls.append(kwargs["language_code"])
        return object(), dict(language=kwargs["language_code"])

    models = {}
    en = ensure_alignment(models, "en", "cpu", "cache", loader)
    assert ensure_alignment(models, "en", "cpu", "cache", loader)[0] is en[0]
    ensure_alignment(models, "zh", "cpu", "cache", loader)
    assert calls == ["en", "zh"]
    with pytest.raises(ValueError):
        ensure_alignment(models, "auto", "cpu", "cache", loader)
