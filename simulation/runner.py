"""Execute a single isolated NIKA session per branch of each case."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
import os
from pathlib import Path
import io
import signal
import tarfile
from threading import Event
import time
import traceback
from types import SimpleNamespace
from uuid import uuid4

from ndt_collect.collector import Config
from ndt_collect.data import rows
from ndt_runner.batch import Daemon, assert_idle
from ndt_runner.io import lock
from ndt_runner.worker import trace_path, validate_owner
from nika.runtime.factory import runtime_for_session
from nika.utils.session_id import make_session_id
from nika.utils.session_store import SessionStore
from nika.workflows.env.start import start_net_env
from nika.workflows.session.close import close_session
from ops import execute, put_bytes, put_json
from routing_restore import verify_route_ownership

from collector_adapter import SiteCollector
from common import LEGACY, NIKA, SCENARIO, append, deadline, durations, read, stamp, write
from faults import Fault, flap_schedule, materialize
from flap_gate_agent import isis_drop_rule
from plan import runtime_router
from site51_runtime import register

SCOPE = SimpleNamespace(scenario=SimpleNamespace(name=SCENARIO, backend="kathara"))


def wait_until(ns):
    while remaining := max(0.0, (ns - time.monotonic_ns()) / 1e9):
        time.sleep(min(remaining, 0.25))


def wait_path(collector, profile, timeout):
    stop = time.monotonic() + timeout
    forward = list(map(runtime_router, profile["path"]))
    expected = [(profile["source"], profile["destination"], forward),
                (profile["destination"], profile["source"], forward[::-1])]
    last = "no path read completed"
    while time.monotonic() < stop:
        try:
            paths = [trace_path(collector, a, b) for a, b, _ in expected]
            for path, (_, _, nodes) in zip(paths, expected, strict=True):
                if [h["node"] for h in path if h["node"].startswith("n_")] != nodes:
                    raise RuntimeError("Observed FIB differs from the sealed unique shortest normal path")
            return dict(forward=paths[0], reverse=paths[1], **stamp())
        except (RuntimeError, ValueError, KeyError, IndexError) as error:
            last = repr(error)
            time.sleep(1)
    raise RuntimeError(f"Normal forwarding did not settle within {timeout}s: {last}")


def close_owned(owner, runtime=None):
    try:
        live = SessionStore().get_session(owner["session_id"])
    except FileNotFoundError:
        live = None
    if live:
        validate_owner(live, owner, SCOPE)
        if live.get("status") not in {"closed", "stopped"}:
            close_session(session_id=owner["session_id"])
    if runtime is not None and (runtime._machine_count(running_only=False) or runtime.has_leftover_resources()):
        raise RuntimeError("Owned resources remain after closing the session")


def download(container, name, path):
    blocks, _ = container.get_archive("/tmp/" + name)
    with tarfile.open(fileobj=io.BytesIO(b"".join(blocks)), mode="r:*") as archive:
        member, = archive.getmembers()
        if not member.isfile():
            raise ValueError("Expected one regular probe log")
        path.write_bytes(archive.extractfile(member).read())


def start_agents(collector, case, fault, pool, action, config):
    runtime = collector.runtime
    profile = case["profile"]
    source, destination = profile["source"], profile["destination"]
    hosts = {name: runtime.get_container(name) for name in (source, destination)}
    ip = {p["node_name"]: p["address"].split("/")[0] for p in collector.graph["ports"] if p["node_name"] in hosts}
    for c in hosts.values():
        execute(c, ["python3", "--version"])
        put_bytes(c, "site51_probe.py", (LEGACY / "probe.py").read_bytes())
    start = deadline(time.monotonic_ns(), 15)
    traffic = case["traffic"]
    reverse_bps = config["traffic"]["reverse_bps"]
    pairs = [("forward", source, destination, traffic["port"], traffic["requested_bps"]),
             ("reverse", destination, source, traffic["port"] + 1, [reverse_bps] * len(traffic["requested_bps"]))]
    tasks = {}
    readiness = []
    for label, a, b, port, rates in pairs:
        filename = f"site51-{label}.json"
        data = dict(start_monotonic_ns=start, port=port, requested_bps=rates,
                    destination_ip=ip[b], payload_bytes=traffic["payload_bytes"])
        for role, node in [("receiver", b), ("sender", a)]:
            container = hosts[node]
            put_json(container, filename, data)
            name = f"{label}-{role}.jsonl"
            command = ["python3", "/tmp/site51_probe.py", role, "/tmp/" + filename, "/tmp/" + name]
            tasks[name] = (container, pool.submit(execute, container, command))
            if role == "receiver":
                readiness.append((name, container))
    if fault.kind == "cpu_overload":
        command = ["python3", "/tmp/site51_cpu.py", "/tmp/site51-cpu.json", "/tmp/cpu-worker.jsonl"]
        tasks["cpu-worker.jsonl"] = (fault.container, pool.submit(execute, fault.container, command))
    for node, iface, container in fault.gate_nodes:
        _, action_s, end_s = durations(config)
        put_json(container, "site51-flap-gate.json", dict(interface=iface, action_ns=deadline(start, action_s),
                 end_ns=deadline(start, end_s), hold_s=action["parameters"]["hold_s"]))
        name = f"isis-gate-{node}.jsonl"
        command = ["python3", "/tmp/site51-flap-gate.py", "/tmp/site51-flap-gate.json", "/tmp/" + name]
        tasks[name] = (container, pool.submit(execute, container, command))
        readiness.append((name, container))
    for name, container in readiness:
        while time.monotonic_ns() < start:
            if tasks[name][1].done():
                tasks[name][1].result()
                raise RuntimeError(f"{name} exited before the start")
            if container.exec_run(["test", "-f", "/tmp/" + name + ".ready"]).exit_code == 0:
                break
            time.sleep(0.1)
        else:
            raise TimeoutError(f"{name} was not ready before the common traffic start")
    if time.monotonic_ns() >= start:
        raise TimeoutError("Agent preparation overran the common traffic start")
    return start, tasks


def sample_paths(collector, profile, start, end, output, stop):
    offset = 0
    while offset < end:
        wait = max(0.0, (deadline(start, offset) - time.monotonic_ns()) / 1e9)
        if stop.wait(wait):
            break
        began = stamp()
        record = {}
        for label, a, b in [("forward", "source", "destination"), ("reverse", "destination", "source")]:
            try:
                record[label] = trace_path(collector, profile[a], profile[b])
            except Exception as error:
                record[label] = {"error": repr(error)}
        append(output / "route-traces.jsonl", dict(started=began, completed=stamp(), **record))
        offset = max(offset + 5, (time.monotonic_ns() - start) // 5_000_000_000 * 5 + 5)


def timeline(config, run, fault, start, event):
    inject, action, end = durations(config)
    entries = [(action, "act", None)] if fault.kind != "normal" and not fault.gate_nodes else []
    if fault.kind == "link_flap":
        entries += [(offset, "physical", state) for offset, state in flap_schedule(fault.severity, inject)]
    elif fault.kind != "normal":
        entries.append((inject, "inject", None))
    entries.sort(key=lambda row: (row[0], row[1] == "act"))
    entries.append((end, "end", None))
    wait_until(start)
    event("traffic_start", scheduled_ns=start)
    marks = dict(start_ns=start, scheduled_inject_ns=deadline(start, inject),
                 scheduled_action_ns=deadline(start, action), end_ns=deadline(start, end),
                 injection=None, action=None)
    for offset, operation, parameter in entries:
        scheduled = deadline(start, offset)
        wait_until(scheduled)
        if operation == "end":
            event("observation_end", scheduled_ns=scheduled)
            break
        begin = event(operation + "_started", scheduled_ns=scheduled, action=run["action"] if operation == "act" else None)
        limit = config["max_event_lateness_s"]
        delay = (begin["monotonic_ns"] - scheduled) / 1e9
        if delay > limit:
            raise RuntimeError(f"{operation} started {delay:.3f}s after its scheduled time, tolerance {limit}s")
        if operation == "act":
            mark = fault.act(run["action"], scheduled)
            marks["action"] = dict(started=begin, completed=mark)
        else:
            mark = fault.physical(parameter, scheduled) if operation == "physical" else fault.inject(scheduled)
            if marks["injection"] is None:
                marks["injection"] = dict(started=begin, completed=mark)
        delay = (mark["monotonic_ns"] - scheduled) / 1e9
        if delay > limit:
            raise RuntimeError(f"{operation} completed {delay:.3f}s after its scheduled time, tolerance {limit}s")
    return marks


def verify_isis_gate(output, fault, marks, action, config):
    action_ns = marks["scheduled_action_ns"]
    limit = config["max_event_lateness_s"]
    hold_ns = action["parameters"]["hold_s"] * 1_000_000_000
    endpoints = {}
    for node, iface, _ in fault.gate_nodes:
        records = list(rows(output / "raw" / f"isis-gate-{node}.jsonl"))
        if not records or records[0]["allowed"] or not records[-1]["allowed"]:
            raise RuntimeError(f"Incomplete IS-IS hold on {node}:{iface}")
        initial = records[0]
        lag = (initial["completed"]["monotonic_ns"] - action_ns) / 1e9
        if initial["started"]["monotonic_ns"] < action_ns or lag > limit:
            raise RuntimeError(f"IS-IS gate on {node}:{iface} applied after {lag:.3f}s, tolerance {limit}s")
        blocked_packets = 0
        for record in records:
            if not record["allowed"]:
                continue
            if record["started"]["monotonic_ns"] - record["up_since_ns"] < hold_ns:
                raise RuntimeError(f"IS-IS gate opened before the stable Up hold on {node}:{iface}")
            for rule in record["previous_filter_stats"]:
                if isis_drop_rule(rule):
                    blocked_packets += sum(a.get("stats", {}).get("packets", 0)
                                           for a in rule["options"]["actions"])
        if not blocked_packets:
            raise RuntimeError(f"No observed IS-IS frames matched the control traffic gate on {node}:{iface}")
        endpoints[node] = dict(interface=iface, blocked_packets=blocked_packets, action_delay_s=lag, **initial)
    key = lambda item: item["monotonic_ns"]
    return dict(started=min((r["started"] for r in endpoints.values()), key=key),
                completed=max((r["completed"] for r in endpoints.values()), key=key),
                endpoints=endpoints)


def check_raw(output, case, run, marks, target):
    for direction in ("forward", "reverse"):
        sender = list(rows(output / "raw" / f"{direction}-sender.jsonl"))
        receiver = list(rows(output / "raw" / f"{direction}-receiver.jsonl"))
        if not sender or not receiver:
            raise RuntimeError(f"Unobserved {direction} UDP agent traffic")
        normal_end = marks["scheduled_inject_ns"]
        mid_baseline = marks["start_ns"] + (normal_end - marks["start_ns"]) // 2
        if not any(r["received_ns"] < normal_end and r["received_ns"] >= mid_baseline for r in receiver):
            raise RuntimeError(f"No {direction} UDP delivery in the latter half of the normal period")
        if sender[-1]["sent_ns"] < marks["end_ns"] - 2_000_000_000:
            raise RuntimeError(f"{direction} UDP sender stopped before the observation window ended")
    if case["fault"] != "cpu_overload":
        return
    measured = list(rows(output / "raw/cpu-worker.jsonl"))
    duty = case["severity"]["parameters"]["worker_duty_fraction"]
    parameters = run["action"]["parameters"]
    expected = [0, duty] if not parameters else [0, duty, duty * parameters["remaining_fraction"]]
    if [row["duty"] for row in measured] != expected:
        raise RuntimeError("CPU worker did not apply the complete duty sequence")
    for event, record in zip((marks["injection"], marks["action"]), measured[1:]):
        lag = record["monotonic_ns"] - event["started"]["monotonic_ns"]
        if not 0 <= lag <= 2_000_000_000:
            raise RuntimeError("CPU worker did not apply a requested duty within two seconds")
        event["worker_confirmed_ns"] = record["monotonic_ns"]
    stats = [x for x in rows(output / "collection/observations/site51_cpu.jsonl")
             if x["node_name"] == target["node"] and x["counters"]]
    if len(stats) < 2 or not any(marks["scheduled_inject_ns"] <= r["end_ns"] < marks["scheduled_action_ns"] for r in stats):
        raise RuntimeError("No valid CPU-load telemetry for the target during the fault")


def execute_run(batch, plan, case, run, *, concurrency=1):
    output = batch / "runs" / run["run_id"] / ("attempt-" + uuid4().hex[:10])
    (output / "raw").mkdir(parents=True)
    owner = dict(session_id=make_session_id(session_tag="site51"), instance_tag="s51-" + uuid4().hex[:10],
                 plan_hash=plan["plan_hash"], run_id=run["run_id"])
    write(output / "owner.json", owner)
    result = dict(status="failed", started=stamp(), session_closed=False, concurrency=concurrency, **owner)
    config, profile = plan["config"], case["profile"]
    runtime = collector = pool = None
    stop_paths = Event()

    def event(name, **details):
        row = dict(event=name, **stamp(), **details)
        append(output / "events.jsonl", row)
        return row

    phase = "deploy"
    try:
        start_net_env(SCENARIO, None, backend="kathara", static_validation=False, instance_tag=owner["instance_tag"],
                      session_id=owner["session_id"], result_dir=str(output / "sessions"))
        meta = SessionStore().get_session(owner["session_id"])
        validate_owner(meta, owner, SCOPE)
        write(output / "session.json", meta)
        runtime = runtime_for_session(meta)
        phase = "normal_path"
        collect_cfg = Config(**config["collector"], include_hosts=True, probe_source=profile["source"],
                             probe_destination=profile["destination"])
        collector = SiteCollector(runtime, meta, output / "collection", collect_cfg)
        if (len(collector.graph["nodes"]), len(collector.graph["links"])) != (42, 49):
            raise RuntimeError("The live graph does not match the 42-node, 49-link plan")
        initial = wait_path(collector, profile, config["path_settle_timeout_s"])
        target = materialize(collector.graph, case, initial["forward"])
        write(output / "path-initial.json", initial)
        write(output / "target.json", target)
        fault = Fault(runtime, case, target, event)
        phase = "fault_preparation"
        fault.prepare(run["action"])
        if fault.proxy is not None:
            write(output / "path-ready.json", wait_path(collector, profile, config["path_settle_timeout_s"]))
        write(output / "routing-ownership.json", verify_route_ownership(runtime, collector.routers, collector.graph))
        phase = "agent_start"
        collector.start()
        pool = ThreadPoolExecutor(max_workers=7 if fault.gate_nodes else 6)
        start, agents = start_agents(collector, case, fault, pool, run["action"], config)
        path_future = pool.submit(sample_paths, collector, profile, start, durations(config)[-1], output, stop_paths)
        phase = "timeline"
        marks = timeline(config, run, fault, start, event)
        phase = "collection"
        if fault.proxy is not None:
            fault.qdisc()
        if fault.container is not None:
            fault.cpu(0, stop=True)
        for name, (container, job) in agents.items():
            job.result(timeout=15)
            download(container, name, output / "raw" / name)
        path_future.result(timeout=15)
        collector.stop()
        collector = None
        phase = "raw_validation"
        check_raw(output, case, run, marks, target)
        if fault.gate_nodes:
            marks["action"] = verify_isis_gate(output, fault, marks, run["action"], config)
            event("isis_gate_validated", scheduled_ns=marks["scheduled_action_ns"], **marks["action"])
        write(output / "timeline.json", marks)
        result["status"] = "passed"
    except BaseException as error:
        result["error"] = traceback.format_exc()
        result["failure"] = dict(phase=phase, error_type=type(error).__name__, message=str(error))
        raise
    finally:
        stop_paths.set()
        try:
            if collector is not None:
                try:
                    collector.stop()
                except Exception as error:
                    result["collector_stop_error"] = repr(error)
            close_owned(owner, runtime)
            result["session_closed"] = True
        except Exception as error:
            result["status"] = "failed"
            result["cleanup_error"] = traceback.format_exc()
            result["cleanup_failure"] = dict(phase="cleanup", error_type=type(error).__name__, message=str(error))
            raise
        finally:
            if pool is not None:
                pool.shutdown(wait=True, cancel_futures=True)
            result["finished"] = stamp()
            write(output / "result.json", result)
    return output


def passed_attempt(batch, run, fingerprint):
    for attempt in sorted((batch / "runs" / run["run_id"]).glob("attempt-*")):
        file = attempt / "result.json"
        if file.is_file():
            result = read(file)
            if result["status"] == "passed" and result["session_closed"] and result["plan_hash"] == fingerprint:
                return attempt
    return None


def recover_owned(batch, plan):
    live = {s["session_id"]: s for s in SessionStore().list_running_sessions()}
    for path in (batch / "runs").glob("*/attempt-*/owner.json"):
        owner = read(path)
        if owner["plan_hash"] == plan["plan_hash"] and owner["session_id"] in live:
            close_owned(owner)


@contextmanager
def stop_signals():
    def stopped(signum, _frame):
        raise KeyboardInterrupt(f"received signal {signum}")

    previous = signal.signal(signal.SIGTERM, stopped)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


def run_batch(batch, plan, *, fail_fast=False, workers=1, selected_ids=(), priority_ids=()):
    from exporter import export
    from parallel_runs import attempt_directories, attempt_result, results, verify_no_workers

    register(batch, plan["config"])
    cases = {c["case_id"]: c for c in plan["cases"]}
    run_ids = {r["run_id"] for r in plan["runs"]}
    if (set(selected_ids) | set(priority_ids)) - run_ids:
        raise ValueError("Requested run ID is outside this batch")
    selected = [r for r in plan["runs"] if not selected_ids or r["run_id"] in selected_ids]
    priorities = {run_id: index for index, run_id in enumerate(priority_ids)}
    selected.sort(key=lambda r: priorities.get(r["run_id"], len(priorities)))
    errors = []
    blocked = False
    with stop_signals(), lock(batch / ".lock"), lock(Path(os.environ["NIKA_RESULT_DIR"]) / "runner.lock"), Daemon(batch):
        verify_no_workers(batch)
        recover_owned(batch, plan)
        assert_idle()
        pending = [r for r in selected if passed_attempt(batch, r, plan["plan_hash"]) is None]
        complete = len(selected) - len(pending)
        previous = None

        def progress(status, active_runs=()):
            nonlocal previous
            state = (status, complete, active_runs, len(errors))
            if state != previous:
                previous = state
                write(batch / "progress.json", dict(status=status, completed_runs=complete, workers=workers,
                      planned_runs=len(selected), active_run=active_runs[0] if active_runs else None,
                      active_runs=active_runs, errors=errors, **stamp()))

        def serial_results():
            for run in pending:
                assert_idle()
                progress("running", (run["run_id"],))
                print(f"[{complete + 1}/{len(selected)}] {run['run_id']}")
                before = attempt_directories(batch, run)
                try:
                    output = execute_run(batch, plan, cases[run["case_id"]], run)
                except Exception as error:
                    attempt, result = attempt_result(batch, run, before)
                    yield run, repr(error), None, attempt, result
                    if fail_fast or not result.get("session_closed"):
                        break
                else:
                    print(f"  passed: {output.relative_to(batch)}")
                    yield run, None, None, None, {}
                progress("running")

        progress("running")
        try:
            events = serial_results() if workers == 1 else results(
                batch, pending, workers, fail_fast, lambda active: progress("running", active),
            )
            with closing(events):
                for run, error, log, attempt, result in events:
                    if error is None:
                        complete += 1
                    else:
                        case = cases[run["case_id"]]
                        failure = result.get("failure", {})
                        closed_session = result.get("session_closed") is True
                        record = dict(run_id=run["run_id"], case_id=run["case_id"], fault=case["fault"],
                                      severity=case["severity"], action=run["action"], plan_hash=plan["plan_hash"],
                                      error=failure.get("message", error), phase=failure.get("phase", "worker"),
                                      error_type=failure.get("error_type"), log=str(log) if log else None,
                                      result_file=str(attempt) if attempt else None, session_closed=closed_session,
                                      cleanup_failure=result.get("cleanup_failure"), **stamp())
                        append(batch / "run-failures.jsonl", record)
                        errors.append(record)
                        blocked |= not closed_session
                        print(f"  failed: {run['run_id']}: {error}")
            if blocked:
                recover_owned(batch, plan)
            assert_idle()
            if not selected_ids:
                progress("exporting")
            summary = dict(errors=[], completed_runs=complete) if selected_ids else export(batch, plan)
        except BaseException:
            verify_no_workers(batch)
            recover_owned(batch, plan)
            progress("interrupted")
            raise
        status = "completed_with_errors" if errors or summary["errors"] else "validated" if selected_ids else "completed"
        progress("blocked" if blocked else "failed" if fail_fast and errors else status)
    print(summary)
    return 1 if errors or summary["errors"] else 0
