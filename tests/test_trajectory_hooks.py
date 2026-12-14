from types import SimpleNamespace
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from run_evolve.reward import frames_from_video
from run_evolve.trajectory_search import HunyuanTrajectoryRewardEditor
from run_evolve.trajectory_search_multi import TrajectoryRewardEditor


def test_hunyuan_missing_temporal_gate_never_edits_overlap():
    editor = HunyuanTrajectoryRewardEditor([], dict(speaker_plan={}), SimpleNamespace())
    gate = editor._temporal_gate(0, 8, torch.device("cpu"), torch.float32)
    assert gate.sum().item() == 0


def test_multitalk_import_does_not_inject_fake_xfuser():
    assert "xfuser" not in sys.modules or getattr(
        sys.modules["xfuser"], "__file__", None
    )


def test_uint8_rgb_video_preserves_values():
    frames = np.full((8, 10, 12, 3), 128, np.uint8)
    np.testing.assert_array_equal(frames_from_video(frames), frames)


def test_non_finite_preview_rejected():
    with pytest.raises(ValueError, match="non-finite"):
        frames_from_video(np.full((8, 10, 12, 3), np.nan))


@pytest.mark.parametrize("backbone", ["hunyuan", "multitalk"])
def test_competitive_edits_stay_inside_mouth_regions(backbone):
    plan = dict(binding_pairs=[dict(person_idx=1, audio_idx=0)])
    prep = dict(
        faces_video=[[0, 0, 6, 6], [10, 0, 16, 6]],
        target_hw=[16, 16],
        speaker_plan=plan,
        audio_active_frames=[[True] * 32],
        input=dict(audio_active_frames=[[True] * 32]),
    )
    args = SimpleNamespace(sample_n_frames=32, max_frames=32)
    if backbone == "hunyuan":
        editor = HunyuanTrajectoryRewardEditor([], prep, args)
        latent = torch.zeros((1, 4, 8, 16, 16))
        edit, _ = editor._competitive_edit({0: torch.ones_like(latent)}, latent, {})
    else:
        editor = TrajectoryRewardEditor([], prep, args)
        latent = torch.zeros((4, 8, 16, 16))
        edit, _ = editor._competitive_edit({0: torch.ones_like(latent)}, latent)
    assert edit.shape == latent.shape
    assert edit[..., 10:, :].abs().sum().item() == 0
    assert edit[..., :6, 10:].sum().item() > 0
    assert edit[..., :6, :6].sum().item() < 0
