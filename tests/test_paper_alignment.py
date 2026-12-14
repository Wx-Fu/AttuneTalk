import json
from types import SimpleNamespace

import numpy as np
import pytest

from run_evolve import reward, reward_multi
from run_evolve.selection import select_preview_branch
from run_evolve.gating import schedule_frame_gates
from speaker.consolidation import consolidate_speaker_ids
from speaker.evidence import split_session_evidence, export_easycom_clips


@pytest.mark.parametrize("module", [reward, reward_multi])
def test_aggregate_gain_can_compensate_a_declining_individual_term(module):
    base = dict(
        score=1.0,
        binding_positive=1.0,
        binding_margin=0.8,
        matching_margin=0.5,
        binding_worst_margin=0.5,
    )
    proposal = dict(
        score=1.01,
        binding_positive=0.9,
        binding_margin=0.7,
        matching_margin=0.6,
        binding_worst_margin=0.4,
        velocity_rel_norm=0.01,
    )
    assert module.accept_candidate(proposal, base, 0.4) == (True, None)
    assert proposal["relative_score"] == pytest.approx(0.01)


@pytest.mark.parametrize("module", [reward, reward_multi])
def test_hard_velocity_limit_still_rejects_large_reward_gain(module):
    assert (
        module.accept_candidate(
            dict(score=10.0, velocity_rel_norm=0.1), dict(score=1.0), 0.4
        )[0]
        is False
    )


def test_branch_argmax_uses_reward_even_when_auxiliary_scores_disagree():
    noop = (1.0, "base", None, dict(accept=True, relative_score=0.0))
    first = (2.0, "a", None, dict(accept=True, relative_score=100.0))
    second = (3.0, "b", None, dict(accept=True, relative_score=0.001))
    rejected = (100.0, "rejected", None, dict(accept=False))
    assert select_preview_branch([noop, first, second, rejected])[1] == "b"


@pytest.mark.parametrize("module", [reward, reward_multi])
def test_near_tied_offscreen_and_visible_voices_remain_overlap(module, monkeypatch):
    stats = [
        dict(dbfs=[-10.0], rms=[0.3], active=[False]),
        dict(dbfs=[-11.0], rms=[0.28], active=[False]),
    ]
    monkeypatch.setattr(
        reward, "audio_activity_windows", lambda path, windows: stats[int(path)]
    )
    plan = dict(
        binding_pairs=[dict(audio_idx=1, person_idx=0)],
        raw_bindings=[dict(audio_idx=0, person_idx=None)],
    )
    schedule = module.build_schedule(
        ["0", "1"], [dict(start_frame=0, end_frame=8)], plan
    )
    assert schedule["ownership"][0]["type"] == "overlap"


def test_overlap_frames_cannot_be_reactivated_by_neighboring_owned_windows():
    schedule = dict(
        windows=[dict(start_frame=0, end_frame=8), dict(start_frame=4, end_frame=12)],
        ownership=[
            dict(window_idx=0, type="own", owner_idx=0),
            dict(window_idx=1, type="overlap", owner_idx=None),
        ],
    )
    active, owners, allowed = schedule_frame_gates(schedule, 12, 1)
    assert active[0] == [True] * 4 + [False] * 8
    assert owners == [0] * 4 + [-1] * 8
    assert allowed == [True] * 4 + [False] * 8


def test_voice_fragments_merge_but_simultaneous_voices_never_merge():
    diar = [
        dict(speaker="a", start=0, end=1),
        dict(speaker="b", start=2, end=3),
        dict(speaker="c", start=0.5, end=2.5),
    ]
    refs = {sid: np.array([1.0, 0.0]) for sid in "abc"}
    merged, aliases = consolidate_speaker_ids(diar, refs)
    assert aliases == dict(a="a", b="a", c="c")
    assert merged[1]["speaker"] == "a" and merged[1]["original_speaker"] == "b"


def test_similarity_chain_does_not_collapse_distinct_voices():
    angles = np.deg2rad([0, 20, 40])
    refs = {sid: np.array([np.cos(a), np.sin(a)]) for sid, a in zip("abc", angles)}
    diar = [
        dict(speaker=sid, start=i * 2, end=i * 2 + 1) for i, sid in enumerate("abc")
    ]
    _, aliases = consolidate_speaker_ids(diar, refs, cosine_threshold=0.9)
    assert len(set(aliases.values())) == 2


def session():
    return dict(
        name="Session_1",
        session_duration=10.0,
        clip_offsets=dict(first=0.0, second=5.0),
        diar=[dict(speaker="s", start=4.0, end=7.0)],
        segments=[
            dict(
                speaker="s",
                start=4.0,
                end=7.0,
                text="hello there",
                words=[
                    dict(word="hello", start=4.0, end=4.5),
                    dict(word="there", start=6.0, end=6.5),
                ],
            )
        ],
    )


def test_session_split_rebases_audio_and_words_on_each_clip():
    clips = split_session_evidence(session())
    first, second = clips["Session_1__first"], clips["Session_1__second"]
    assert first["segments"][0]["text"] == "hello"
    assert second["segments"][0]["text"] == "there"
    assert second["diar"][0]["start"] == 0.0
    assert second["diar"][0]["end"] == 2.0
    assert second["segments"][0]["words"][0]["start"] == 1.0
    assert second["evidence_source"] == "asr"


def test_export_preserves_matching_captions_but_invalidates_changed_evidence(tmp_path):
    source, output = tmp_path / "sessions", tmp_path / "clips"
    source.mkdir()
    (source / "Session_1").mkdir()
    (source / "Session_1" / "session.json").write_text(json.dumps(session()))
    export_easycom_clips(source, output)
    path = output / "Session_1__first.json"
    payload = json.loads(path.read_text())
    payload["audio_captions"] = dict(s="voice description")
    path.write_text(json.dumps(payload))
    export_easycom_clips(source, output)
    assert json.loads(path.read_text())["audio_captions"]["s"] == "voice description"
    changed = session()
    changed["diar"][0]["start"] = 3.0
    (source / "Session_1" / "session.json").write_text(json.dumps(changed))
    export_easycom_clips(source, output)
    assert "audio_captions" not in json.loads(path.read_text())


def test_easycom_caption_uses_the_matching_clip(tmp_path):
    from speaker.qwen2_audio_caption import find_video_for_json

    video = tmp_path / "Session_1" / "second.mp4"
    video.parent.mkdir()
    video.touch()
    cfg = dict(data=dict(easycom_video_root=str(tmp_path)))
    assert (
        find_video_for_json(
            cfg, "easycom", dict(name="Session_1__second"), tmp_path / "input.json"
        )
        == video
    )


def test_memory_consumes_existing_asr_without_accessing_annotations(
    tmp_path, monkeypatch
):
    from memory import run_memory

    source, output = tmp_path / "clips", tmp_path / "bindings"
    source.mkdir()
    output.mkdir()
    (source / "clip.json").write_text("{}")
    (output / "clip.bind.json").write_text("{}")
    cfg = dict(
        paths=dict(
            easycom=dict(
                speaker_json_root=str(source),
                output_root=str(output),
                video_root=str(tmp_path / "Video_Compressed"),
            )
        )
    )
    monkeypatch.setattr(run_memory, "load_cfg", lambda _: cfg)
    monkeypatch.setattr("sys.argv", ["run_memory", "--source", "easycom"])
    run_memory.main()


def test_projection_is_orthogonal_to_all_other_speaker_directions():
    torch = pytest.importorskip("torch")
    from run_evolve.directions import decorrelate_speaker_directions

    deltas = {
        0: torch.tensor([1.0, 1.0, 0.0]),
        1: torch.tensor([1.0, 0.0, 0.0]),
        2: torch.tensor([0.0, 1.0, 1.0]),
    }
    result, _ = decorrelate_speaker_directions(deltas)
    for key, direction in result.items():
        for other, original in deltas.items():
            if key != other:
                assert float(torch.dot(direction, original)) == pytest.approx(
                    0.0, abs=1e-5
                )


def test_hunyuan_ablation_uses_actual_full_and_muted_conditions():
    torch = pytest.importorskip("torch")
    from run_evolve.trajectory_search import HunyuanTrajectoryRewardEditor

    editor = HunyuanTrajectoryRewardEditor(
        [], dict(audios=["a", "b"], speaker_plan={}), SimpleNamespace()
    )
    observed = []

    def predict(pipeline, latent, timestep, ctx, audio, mask):
        observed.append((float(audio.item()), mask))
        return audio.expand_as(latent)

    editor._forward_pred = predict
    mask = torch.ones(1)
    context = dict(
        target_dtype=torch.float32,
        evolve_context=dict(
            full_audio_prompts=torch.tensor([9.0]),
            speaker_muted_audio_prompts=[torch.tensor([4.0]), torch.tensor([1.0])],
            conditioning_face_mask=mask,
        ),
    )
    result = editor._audio_deltas(
        context,
        torch.zeros(1),
        torch.tensor(0),
        SimpleNamespace(_execution_device="cpu"),
    )
    assert [float(result[i].item()) for i in (0, 1)] == [5.0, 8.0]
    assert all(actual_mask is mask for _, actual_mask in observed)
    assert [a for a, _ in observed] == [9.0, 4.0, 1.0]


@pytest.mark.parametrize("module", [reward, reward_multi])
@pytest.mark.parametrize("all_null", [False, True])
def test_preview_reward_has_exact_equation_five_composition(
    module, all_null, monkeypatch
):
    pairs = [] if all_null else [dict(person_idx=i, audio_idx=i) for i in range(2)]
    schedule = dict(
        audio_activity=[dict(active=[True]), dict(active=[True])],
        ownership=[],
        windows=[],
    )
    monkeypatch.setattr(module, "build_schedule", lambda *args: schedule)
    matrix = np.array([[0.9, 0.1], [0.1, 0.8]], dtype=np.float32)
    monkeypatch.setattr(
        module,
        "windowed_proxy_cross",
        lambda *args: (matrix, np.zeros_like(matrix), []),
    )
    monkeypatch.setattr(module, "schedule_leakage", lambda *args: (0.2, []))
    monkeypatch.setattr(module, "all_null_leakage", lambda *args: (0.2, []))
    monkeypatch.setattr(
        module,
        "visual_stats",
        lambda *args: dict(visual_noise=0.1, temporal_jitter=0.01, visual_shift=0.1),
    )
    frames = np.zeros((8, 8, 8, 3), dtype=np.uint8)
    result = module.score_preview_x0(
        frames,
        [[0, 0, 3, 3], [4, 0, 7, 3]],
        ["a", "b"],
        dict(binding_pairs=pairs),
        0.4,
        [],
    )
    expected = -0.2 - 8 * (0.025 + 0.04)
    if not all_null:
        expected += 0.85 + 4 * 0.75 + 2 * 0.7 + 3 * 0.4
    assert result["score"] == pytest.approx(expected, abs=1e-5)


def test_memory_filters_clip_duration_rather_than_speech_span(tmp_path, monkeypatch):
    from memory import run_memory

    source = tmp_path / "evidence"
    source.mkdir()
    payload = dict(
        name="clip",
        duration=5.0,
        speakers=["s"],
        diar=[dict(speaker="s", start=1.0, end=2.0)],
    )
    (source / "clip.json").write_text(json.dumps(payload))
    monkeypatch.setattr(run_memory, "find_video", lambda *args: tmp_path / "clip.mp4")
    monkeypatch.setattr(run_memory, "extract_first_frame", lambda *args: True)
    monkeypatch.setattr(run_memory, "extract_audio_clip", lambda *args: True)
    cfg = dict(
        run=dict(min_video_dur=3.3),
        audio=dict(
            sample_rate=16000, rep_top_k=3, min_utt_dur=0.5, max_concat_dur=12.0
        ),
    )
    result = run_memory.prefetch_one(
        "clip",
        dict(speaker_json_root=str(source), video_root=str(tmp_path)),
        cfg,
        tmp_path,
    )
    assert isinstance(result, dict) and result["speakers"] == ["s"]
