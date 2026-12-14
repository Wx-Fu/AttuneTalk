import wave

import numpy as np
import pytest

from run_evolve import reward, reward_multi
from run_evolve.audio import read_wav, wav_env
from run_evolve.trajectory import speaker_plan_from_clip


def write_pcm(path, values, width=2):
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(width)
        f.setframerate(16000)
        dtype = {1: np.uint8, 2: "<i2", 4: "<i4"}[width]
        f.writeframes(np.asarray(values, dtype=dtype).tobytes())


@pytest.mark.parametrize(
    "width,values,expected",
    [
        (1, [0, 128, 255], [-32768, 0, 32512]),
        (2, [-32768, 0, 32767], [-32768, 0, 32767]),
        (4, [-2147483648, 0, 2147418112], [-32768, 0, 32767]),
    ],
)
def test_pcm_width_preserves_activity_scale(tmp_path, width, values, expected):
    wav = tmp_path / "audio.wav"
    write_pcm(wav, values, width)
    np.testing.assert_allclose(read_wav(wav)[0], expected)


def test_short_audio_and_empty_envelopes_stay_finite(tmp_path):
    wav = tmp_path / "audio.wav"
    write_pcm(wav, [0, 10])
    assert np.isfinite(wav_env(wav, 20)).all()
    assert wav_env(wav, 0).shape == (0,)
    np.testing.assert_array_equal(wav_env(wav, 5, start=10), np.zeros(5))


@pytest.mark.parametrize("module", [reward, reward_multi])
def test_overlap_is_excluded_but_offscreen_motion_is_penalized(module):
    windows = [
        dict(window_idx=0, type="overlap", owner_idx=None),
        dict(window_idx=1, type="offscreen", owner_idx=None),
    ]
    schedule = dict(ownership=windows)
    motion = np.array([[100.0, 0.25]], dtype=np.float32)
    leak, _ = module.schedule_leakage(
        motion, schedule, [dict(person_idx=0, audio_idx=0)]
    )
    assert leak == pytest.approx(0.25)
    all_null, _ = module.all_null_leakage(motion, schedule)
    assert all_null == pytest.approx(0.25)


def test_zero_confidence_missing_pair_cannot_create_nan():
    pairs = [
        dict(person_idx=0, audio_idx=0, confidence=1.0),
        dict(person_idx=1, audio_idx=1, confidence=0.0),
    ]
    for module in (reward, reward_multi):
        result = module.binding_margin_reward([[1, 0], [0, np.nan]], pairs)
        assert np.isfinite(result["score"])


def test_explicit_offscreen_preserves_global_face_index():
    clip = dict(
        speakers=[dict(sid="a"), dict(sid="b")],
        bindings=[dict(sid="a", person_idx=3), dict(sid="b", person_idx="offscreen")],
    )
    plan = speaker_plan_from_clip(clip)
    assert plan["binding_pairs"][0]["person_idx"] == 3
    assert plan["raw_bindings"][1]["person_idx"] is None


@pytest.mark.parametrize(
    "bindings",
    [
        [],
        [dict(sid="a", person_idx=-1)],
        [dict(sid="a", person_idx=True)],
        [dict(sid="a", person_idx=0, implementation_failure=True)],
        [dict(sid="a", person_idx=0, confidence=float("nan"))],
    ],
)
def test_invalid_plans_cannot_become_ordered_or_offscreen_bindings(bindings):
    with pytest.raises(ValueError):
        speaker_plan_from_clip(dict(speakers=[dict(sid="a")], bindings=bindings))
