import json

from memory.eval_binding import evaluate_one


def prediction(tmp_path, bindings, faces=None, annotated=True):
    root = tmp_path / "Main"
    if annotated:
        path = root / "Face_Bounding_Boxes" / "Session_1" / "clip.json"
        path.parent.mkdir(parents=True)
        path.write_text(
            json.dumps(
                [
                    dict(
                        Frame_Number=1,
                        Participants=[
                            dict(Participant_ID="visible", x1=0, y1=0, x2=10, y2=10)
                        ],
                    )
                ]
            )
        )
    pred = tmp_path / "clip.bind.json"
    pred.write_text(
        json.dumps(
            dict(
                name="Session_1__clip",
                speakers=["visible", "off"],
                faces=faces or [],
                bindings=bindings,
            )
        )
    )
    return pred, root


def test_missing_annotations_are_not_scored_as_offscreen(tmp_path):
    pred, root = prediction(tmp_path, [], annotated=False)
    assert evaluate_one(pred, 0.4, root) is None


def test_missing_prediction_and_missed_detection_are_incorrect(tmp_path):
    pred, root = prediction(tmp_path, [dict(sid="visible", person_idx="offscreen")])
    rows = evaluate_one(pred, 0.4, root)["rows"]
    assert len(rows) == 2
    assert rows[0]["visible"] and not rows[0]["correct"]
    assert not rows[1]["correct"]


def test_parse_failure_does_not_earn_offscreen_credit(tmp_path):
    pred, root = prediction(
        tmp_path,
        [
            dict(sid="visible", person_idx=0),
            dict(sid="off", person_idx="offscreen", implementation_failure=True),
        ],
        faces=[dict(person_idx=0, bbox=[0, 0, 10, 10])],
    )
    rows = evaluate_one(pred, 0.4, root)["rows"]
    assert rows[0]["correct"]
    assert not rows[1]["correct"]
