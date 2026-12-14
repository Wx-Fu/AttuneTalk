"""Atomic, process-safe queue shared by both backbone runners (POSIX)."""

import fcntl
import json
import os
import subprocess
import time
import uuid
from pathlib import Path


def atomic_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def qread(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def update_queue(path, update):
    path = Path(path)
    with path.with_suffix(path.suffix + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        data = qread(path)
        result = update(data)
        atomic_json(path, data)
        return result


def qappend(path, tasks):
    def append(data):
        ids = {task["task_id"] for task in data["tasks"]}
        new_ids = [task["task_id"] for task in tasks]
        if len(new_ids) != len(set(new_ids)) or ids.intersection(new_ids):
            raise ValueError("Duplicate task IDs in queue")
        data["tasks"].extend(tasks)

    update_queue(path, append)


def claim_task(path):
    def claim(data):
        if data.get("stop"):
            return None
        for task in data["tasks"]:
            if task.get("status") == "pending":
                task.update(
                    status="running",
                    gpu=os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
                    start=time.time(),
                )
                return task
        return "wait"

    return update_queue(path, claim)


def mark_task(path, task_id, status, extra):
    def mark(data):
        for task in data["tasks"]:
            if task["task_id"] == task_id:
                task.update(extra)
                task.update(status=status, end=time.time())
                return
        raise KeyError(f"Unknown task: {task_id}")

    update_queue(path, mark)


def request_stop(path):
    update_queue(path, lambda data: data.update(stop=True))


def stop_workers(path, procs, timeout=30):
    request_stop(path)
    failed = []
    for gid, proc, log in procs:
        try:
            rc = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                rc = proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                rc = proc.wait()
            failed.append(gid)
        finally:
            if log is not None:
                log.close()
        if rc and gid not in failed:
            failed.append(gid)
    return failed


def wait_tasks(path, ids, procs, poll_interval=2.0):
    ids = set(ids)
    if not ids:
        return qread(path)
    while True:
        data = qread(path)
        tasks = [t for t in data["tasks"] if t["task_id"] in ids]
        if len(tasks) == len(ids) and all(
            t.get("status") in ("done", "error") for t in tasks
        ):
            return data
        # A clean exit is also unexpected while work is still outstanding.
        dead = [gid for gid, proc, _ in procs if proc.poll() is not None]
        if not procs or dead:
            raise RuntimeError(f"Workers exited before completing tasks: {dead}")
        time.sleep(poll_interval)


def visible_devices(count):
    if count < 1:
        raise ValueError("--gpus must be positive")
    raw = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = raw.split(",") if raw is not None else [str(i) for i in range(count)]
    devices = [d.strip() for d in devices if d.strip() and d.strip() != "-1"]
    if len(devices) < count:
        raise ValueError("--gpus exceeds the devices in CUDA_VISIBLE_DEVICES")
    return devices[:count]
