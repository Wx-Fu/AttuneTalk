import multiprocessing as mp

import pytest

from run_evolve.task_queue import (
    atomic_json,
    claim_task,
    mark_task,
    qappend,
    qread,
    visible_devices,
    wait_tasks,
)


def append_and_complete(path, worker):
    for i in range(20):
        qappend(path, [dict(task_id=f"{worker}-{i}", status="pending")])
        task = claim_task(path)
        assert isinstance(task, dict)
        mark_task(path, task["task_id"], "done", {})


def test_concurrent_append_claim_and_finish_do_not_lose_updates(tmp_path):
    path = str(tmp_path / "queue.json")
    atomic_json(path, dict(tasks=[], stop=False))
    ctx = mp.get_context("spawn")
    processes = [
        ctx.Process(target=append_and_complete, args=(path, i)) for i in range(6)
    ]
    try:
        for proc in processes:
            proc.start()
        for proc in processes:
            proc.join(timeout=30)
            assert proc.exitcode == 0
    finally:
        for proc in processes:
            if proc.is_alive():
                proc.terminate()
                proc.join()
    tasks = qread(path)["tasks"]
    assert len(tasks) == len({t["task_id"] for t in tasks}) == 120
    assert all(t["status"] == "done" for t in tasks)


def test_clean_worker_exit_is_detected(tmp_path):
    class Exited:
        def poll(self):
            return 0

    path = tmp_path / "queue.json"
    atomic_json(path, dict(tasks=[dict(task_id="pending", status="running")]))
    with pytest.raises(RuntimeError, match="exited"):
        wait_tasks(path, ["pending"], [(0, Exited(), None)], poll_interval=0)


def test_gpu_selection_respects_visibility(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,7")
    assert visible_devices(2) == ["3", "7"]
    with pytest.raises(ValueError):
        visible_devices(3)
