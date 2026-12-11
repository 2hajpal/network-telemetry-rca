"""Run a prepared four-worker campaign with local failure and completion alerts."""

from base64 import b64encode
from collections import deque
import os
from pathlib import Path
import signal
import subprocess
import tempfile

from ndt_runner.io import lock

from common import BASE, read, stamp, write

WORKERS = 4
POWERSHELL = Path("/mnt/c/WINDOWS/System32/WindowsPowerShell/v1.0/powershell.exe")
LINUX_DESKTOP_NOTIFY = "/usr/bin/notify-send"


def first_four(plan):
    """Exercise the two flap policies and other timed actions using campaign runs."""
    cases = {c["case_id"]: c for c in plan["cases"]}
    jobs = []
    for fault, level, parameters in (
        ("link_flap", "mild", {"hold_s": 7}),
        ("link_flap", "strong", {"hold_s": 15}),
        ("link_packet_corruption", "strong", {}),
        ("cpu_overload", "strong", {"remaining_fraction": 0.5}),
    ):
        job = next((r for r in plan["runs"] if cases[r["case_id"]]["fault"] == fault
                    and cases[r["case_id"]]["severity"]["level"] == level
                    and r["action"]["id"] != "none" and r["action"]["parameters"] == parameters), None)
        if job is None:
            raise ValueError(f"Missing initial production check for {fault}, {level}, {parameters}")
        jobs.append(job["run_id"])
    return jobs


def read_progress(batch):
    path = batch / "progress.json"
    return read(path) if path.is_file() else {}


def notify(title, message, delivery_log):
    """Request a local desktop message without waiting for the user to close it."""
    with delivery_log.open("ab", buffering=0) as log:
        if POWERSHELL.is_file():
            text = message.replace("'", "''")
            caption = title.replace("'", "''")
            script = ("$ErrorActionPreference = 'Stop'; $shell = New-Object -ComObject WScript.Shell; "
                      f"[void]$shell.Popup('{text}', 0, '{caption}', 4096+64)")
            encoded = b64encode(script.encode("utf-16-le")).decode("ascii")
            command = [str(POWERSHELL), "-NoProfile", "-NonInteractive", "-WindowStyle", "Hidden", "-EncodedCommand", encoded]
        elif Path(LINUX_DESKTOP_NOTIFY).is_file() and os.environ.get("DBUS_SESSION_BUS_ADDRESS"):
            command = [LINUX_DESKTOP_NOTIFY, title, message]
        else:
            log.write(b"Local desktop notification is unavailable. See production-notice.txt.\n")
            return
        try:
            subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                             start_new_session=True)
        except OSError as error:
            log.write(f"Local notification launch failed: {error}\n".encode())


def transient_failures(batch, progress):
    """Retry narrowly identified Docker API connection failures after cleanup."""
    errors = progress.get("errors", [])
    if not errors:
        return False
    for error in errors:
        attempts = (batch / "runs" / error["run_id"]).glob("attempt-*/result.json")
        latest = max((read(path) for path in attempts), key=lambda x: x["started"]["wall_ns"], default={})
        trace = latest.get("error", "").lower()
        if latest.get("status") != "failed" or not latest.get("session_closed"):
            return False
        docker_api = "/docker/api/" in trace or "docker.errors." in trace
        read_timeout = "requests.exceptions.readtimeout" in trace or "urllib3.exceptions.readtimeouterror" in trace
        reset = "connection reset by peer" in trace and "requests.exceptions.connectionerror" in trace
        if not docker_api or not (read_timeout or reset):
            return False
    return True


def tail(path, count=12):
    with path.open(errors="replace") as stream:
        return "".join(deque(stream, maxlen=count)).strip()


def stage(batch, directory, name, run_ids, observe, *, priority_ids=(), continue_on_error=False):
    before = read_progress(batch)
    log = directory / (name + ".log")
    args = [str(BASE / "run.sh"), "run", "--batch", str(batch), "--workers", str(WORKERS)]
    if not continue_on_error:
        args.append("--fail-fast")
    for run_id in run_ids:
        args.extend(("--run-id", run_id))
    for run_id in priority_ids:
        args.extend(("--priority-run-id", run_id))
    with log.open("w", buffering=1) as stream:
        process = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)
        try:
            while process.poll() is None:
                progress = read_progress(batch)
                if progress != before:
                    observe(progress, log)
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    pass
        except KeyboardInterrupt:
            process.terminate()
            process.wait()
            raise
    progress = read_progress(batch)
    return process.returncode, progress if progress != before else {}, log


def launch(batch, plan, *, continue_on_error=False):
    from runner import passed_attempt

    if plan["mode"] != "training":
        raise ValueError("Launch expects a prepared training plan")
    checks = first_four(plan)
    all_runs = {r["run_id"]: r for r in plan["runs"]}
    training_count = len(all_runs)
    with lock(batch / ".production.lock"):
        directory = Path(tempfile.mkdtemp(prefix="production-", dir=batch))
        status_path = batch / "production-status.json"
        notice_path = batch / "production-notice.txt"
        notification_log = directory / "notifications.log"
        last_notice = None
        retry_used = False

        def update(status, phase, **info):
            write(status_path, dict(status=status, phase=phase, workers=WORKERS,
                  planned_runs=training_count, logs=str(directory), **info, **stamp()))

        def notice(title, lines):
            nonlocal last_notice
            last_notice = dict(title=title, message="\n".join(lines))
            summary = f"{title}\n" + last_notice["message"] + "\n"
            temporary = notice_path.with_suffix(".tmp")
            temporary.write_text(summary, encoding="utf-8")
            temporary.replace(notice_path)
            notify(title, last_notice["message"], notification_log)

        def report_failure(progress, log, *, continuing=False):
            errors = progress.get("errors", [])
            if errors:
                error = errors[0]
                if not continuing:
                    error = next((item for item in reversed(errors) if not item.get("session_closed")), error)
                details = [error["run_id"], error["error"][:700],
                           f"실행 기록 {error.get('result_file') or error.get('log') or log}"]
            else:
                details = [tail(log)[-1200:] or "실행 로그에 종료 사유가 없습니다.", f"실행 로그 {log}"]
            title = "SITE51 개별 실행 오류 · 배치 계속" if continuing else "SITE51 실행 오류"
            notice(title, [batch.name, *details])

        def run_phase(phase, run_ids=(), priorities=()):
            nonlocal retry_used

            def observe(progress, log):
                errors = progress.get("errors", [])
                if errors and last_notice is None and (
                    continue_on_error or retry_used or not transient_failures(batch, progress)
                ):
                    report_failure(progress, log, continuing=continue_on_error and errors[0].get("session_closed") is True)

            update("running", phase)
            code, progress, log = stage(batch, directory, phase, run_ids, observe, priority_ids=priorities,
                                        continue_on_error=continue_on_error)
            if code and not continue_on_error and not retry_used and transient_failures(batch, progress):
                retry_used = True
                update("retrying_connection_failure", phase, original_log=str(log))
                code, progress, log = stage(batch, directory, phase + "-retry", run_ids, observe)
            completed_partially = continue_on_error and progress.get("status") == "completed_with_errors"
            if code and not completed_partially:
                if last_notice is None or continue_on_error:
                    report_failure(progress, log)
                update("failed", phase, exit_code=code, notice=str(notice_path), log=str(log))
            return code, progress

        def interrupted(_sig, _frame):
            raise KeyboardInterrupt

        signal_before = signal.signal(signal.SIGTERM, interrupted)
        try:
            if not continue_on_error and any(
                passed_attempt(batch, all_runs[run_id], plan["plan_hash"]) is None for run_id in checks
            ):
                code, _ = run_phase("initial-four", checks)
                if code:
                    return code
            code, progress = run_phase("training", priorities=checks if continue_on_error else ())
            if code and not (continue_on_error and progress.get("status") == "completed_with_errors"):
                return code
            info = read(batch / "dataset/latest.json")
            note = f"RCA {info['rca_rows']:,}개, What-if {info['whatif_rows']:,}개"
            completed = progress.get("completed_runs", training_count)
            failures = len(progress.get("errors", []))
            title = "SITE51 실행 완료 · 일부 오류 기록" if code else "SITE51 실행 완료"
            details = [batch.name, f"실행 통과 {completed:,}/{training_count:,}, 실행 오류 {failures:,}건", note,
                       f"데이터 경로 {batch / info['directory']}"]
            if failures:
                details.append(f"오류 목록 {batch / 'run-failures.jsonl'}")
            if info.get("whatif_skipped_missing_baseline"):
                details.append(f"무조치 기준 부재로 제외한 What-if {info['whatif_skipped_missing_baseline']:,}개")
            notice(title, details)
            update("completed_with_errors" if code else "completed", "training",
                   completed_runs=completed, failed_runs=failures, dataset=info)
            return code
        except KeyboardInterrupt:
            update("interrupted", "stopped")
            return 130
        except Exception as error:
            notice("SITE51 실행 오류", [batch.name, str(error), f"실행 로그 {directory}"])
            update("failed", "launcher", error=repr(error), notice=str(notice_path))
            raise
        finally:
            signal.signal(signal.SIGTERM, signal_before)
