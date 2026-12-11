"""Run SITE51 sessions in independent processes on the same dedicated engine."""

import os
import signal
import subprocess
import sys
from threading import Event, Thread
import time
from uuid import uuid4

from ndt_runner.io import lock

from common import BASE, read


def verify_no_workers(batch):
    for path in (batch / "runs").glob("*/.worker.lock"):
        with lock(path):
            pass


def attempt_directories(batch, run):
    return set((batch / "runs" / run["run_id"]).glob("attempt-*"))


def attempt_result(batch, run, previous):
    created = attempt_directories(batch, run) - previous
    if len(created) != 1:
        return None, {}
    path = next(iter(created)) / "result.json"
    if path.is_file():
        return path, read(path)
    return None, {}


def child(batch, plan, run_id, parent_pid, concurrency):
    from runner import execute_run, stop_signals
    from site51_runtime import register

    def monitor():
        while not done.wait(1):
            if os.getppid() != parent_pid:
                os.kill(os.getpid(), signal.SIGTERM)
                return

    if os.getppid() != parent_pid:
        raise RuntimeError("SITE51 supervisor exited before the worker started")
    run, = [r for r in plan["runs"] if r["run_id"] == run_id]
    case, = [c for c in plan["cases"] if c["case_id"] == run["case_id"]]
    register(batch, plan["config"])
    done = Event()
    watcher = Thread(target=monitor, daemon=True)
    with stop_signals(), lock(batch / "runs" / run_id / ".worker.lock"):
        watcher.start()
        try:
            output = execute_run(batch, plan, case, run, concurrency=concurrency)
        except Exception as error:
            print(f"failed: {error}", flush=True)
            return 1
        finally:
            done.set()
    print(f"passed: {output.relative_to(batch)}", flush=True)
    return 0


def results(batch, pending, workers, fail_fast, update):
    from Kathara.manager.Kathara import Kathara

    if not pending:
        return
    # Initialize the shared VDE plugin before the individual workers do so.
    Kathara.get_instance()
    directory = batch / "worker-logs" / uuid4().hex[:10]
    directory.mkdir(parents=True)
    queue = iter(pending)
    active = {}
    more = True
    try:
        while more or active:
            while more and len(active) < workers:
                run = next(queue, None)
                if run is None:
                    more = False
                    break
                run_id = run["run_id"]
                path = directory / (run_id + ".log")
                before = attempt_directories(batch, run)
                command = [sys.executable, str(BASE / "main.py"), "_worker", "--batch", str(batch),
                           "--run-id", run_id, "--parent", str(os.getpid()), "--workers", str(workers)]
                with path.open("wb") as log:
                    process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                               stdin=subprocess.DEVNULL, start_new_session=True)
                active[run_id] = (run, process, path, before)
                print(f"  launched: {run_id}", flush=True)
            update(tuple(active))
            for run_id, (run, process, path, before) in list(active.items()):
                if process.poll() is None:
                    continue
                del active[run_id]
                detail = None
                attempt, result = attempt_result(batch, run, before)
                if process.returncode != 0:
                    detail = path.read_text(errors="replace").strip().splitlines()
                    detail = f"Worker exit {process.returncode}: " + (detail[-1] if detail else "no output")
                elif result.get("status") != "passed" or not result.get("session_closed"):
                    detail = "Worker exited successfully, but the validated attempt and cleanup were not recorded"
                if detail and (fail_fast or not result.get("session_closed")):
                    more = False
                yield run, detail, path, attempt, result
                update(tuple(active))
            if active:
                time.sleep(0.5)
    finally:
        for _, process, _, _ in active.values():
            if process.poll() is None:
                process.terminate()
        stop = time.monotonic() + 120
        for _, process, _, _ in active.values():
            try:
                process.wait(timeout=max(0, stop - time.monotonic()))
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
