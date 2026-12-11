"""Plan, offline-check, run and export the local SITE51 experiment."""

import argparse
from collections import Counter
import fcntl
import json
from pathlib import Path
from unittest.mock import patch

from common import BASE, SCENARIO, bootstrap, durations, read
from plan import load, prepare, runtime_router


def describe(batch, plan):
    result = dict(batch=str(batch), mode=plan["mode"], profiles=plan["seeds"],
                  cases=len(plan["cases"]), runs=len(plan["runs"]),
                  cases_by_fault=dict(Counter(c["fault"] for c in plan["cases"])),
                  cases_by_split=dict(Counter(c["profile"]["split"] for c in plan["cases"])),
                  observations_per_run_s=durations(plan["config"])[-1])
    if plan["mode"] == "training":
        backgrounds = {}
        for case in plan["cases"]:
            if case["fault"] == "normal":
                profile = case["profile"]
                backgrounds.setdefault(profile["split"], []).append(profile)
        result["coverage_by_split"] = {}
        for split, profiles in backgrounds.items():
            links = Counter(p["link_id"] for p in profiles)
            result["coverage_by_split"][split] = dict(
                backgrounds=len(profiles), host_pairs=len({frozenset((p["source"], p["destination"])) for p in profiles}),
                fault_links=len(links), cpu_targets=len({p["router_id"] for p in profiles}),
                backgrounds_per_fault_link=[min(links.values()), max(links.values())],
            )
    return result


def read_status(batch, plan):
    file = batch / "progress.json"
    result = read(file) if file.is_file() else {"status": "prepared", **describe(batch, plan), "completed_runs": 0}
    production = batch / "production-status.json"
    if production.is_file():
        status = read(production)
        if status["status"] in {"running", "retrying_connection_failure"}:
            with (batch / ".production.lock").open("r") as handle:
                try:
                    fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
                except BlockingIOError:
                    pass
                else:
                    status["status"] = "interrupted"
        result["runner_status"] = result["status"]
        result["status"] = status["status"]
        result["production"] = status
        return result
    latest = batch / "background-latest"
    if not latest.is_file():
        return result
    attempt = Path(latest.read_text().strip())
    exit_file = attempt / "exit-code"
    with (batch / ".background.lock").open("r") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            running = True
        else:
            running = False
    code = int(exit_file.read_text()) if exit_file.is_file() else None
    state = "running" if running and code is None else "exited" if code is not None else "lost"
    result["background"] = dict(state=state, exit_code=code, log=str(attempt / "run.log"))
    waiting = attempt / "waiting-for"
    if waiting.is_file() and not (attempt / "run-started-at").is_file():
        result["background"]["waiting_for"] = waiting.read_text().strip()
        if state == "running":
            result["status"] = "waiting"
    if state == "lost" or (code and result["status"] in {"prepared", "running", "completed"}):
        result["status"] = "interrupted"
    return result


def offline_check(batch, plan):
    from ndt_collect.topology import from_session
    from nika.net_env.net_env_pool import get_net_env_instance
    from nika.remote.config import is_remote_enabled
    from nika.runtime.factory import runtime_for_session
    from site51_runtime import lab, register
    from runner import SCOPE, validate_owner
    from faults import materialize

    if is_remote_enabled():
        raise RuntimeError("SITE51 needs this machine's NIKA installation; disable NIKA remote mode")
    register(batch, plan["config"])
    owner = dict(session_id="offline", instance_tag="offline")
    lab_name = SCENARIO + "__offline-check"
    with patch.object(lab.Kathara, "get_instance", return_value=object()):
        env = get_net_env_instance(SCENARIO, backend="kathara", lab_name=lab_name)
        env.load_machines()
        metadata = dict(session_id="offline", scenario_name=SCENARIO, lab_name=lab_name, backend="kathara",
                        scenario_params=dict(lab_name=lab_name, backend="kathara"),
                        metadata=dict(machine_identities=env.metadata["machine_identities"]))
        validate_owner(metadata, owner, SCOPE)
        runtime = runtime_for_session(metadata)
        graph = from_session(runtime, metadata)
    if (len(graph["nodes"]), len(graph["links"]), len(graph["directed_edges"])) != (42, 49, 98):
        raise ValueError("Compiled NIKA graph does not match the documented SITE51 graph")
    port_hop = {(p["node_name"], p["peer_port_id"].split("/")[1]): p for p in graph["ports"]}
    for case in plan["cases"]:
        names = [case["profile"]["source"], *map(runtime_router, case["profile"]["path"]),
                 case["profile"]["destination"]]
        path = [dict(node=a, peer=b, **{k: port_hop[a, b][k] for k in ("link_id", "outgoing_edge_id")})
                for a, b in zip(names, names[1:])]
        target = materialize(graph, case, path)
        if target and target["kind"] == "link":
            original, = [r for r in plan["topology"]["links"] if r["id"] == target["original_id"]]
            if set(original["ends"]) != set(target["original_direction"]):
                raise ValueError("Original link and planned fault direction do not match")
    return describe(batch, plan) | dict(offline_check="passed", infrastructure_nodes=34, traffic_hosts=8,
                                        infrastructure_links=41, access_links=8, directed_edges=98)


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    create = commands.add_parser("prepare", help="Write a deterministic plan without starting Docker")
    create.add_argument("--output", required=True, type=Path)
    create.add_argument("--mode", choices=("smoke", "pilot", "training"), default="pilot")
    create.add_argument("--seeds", type=int)
    create.add_argument("--seed-start", type=int, default=51510)
    create.add_argument("--config", type=Path, default=BASE / "config.json")
    for name, help_text in (("check", "Validate the compiled topology without starting Docker"),
                            ("run", "Start NIKA, run or resume the batch, and export the datasets"),
                            ("status", "Read progress from disk"),
                            ("export", "Build datasets from already completed runs")):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("--batch", required=True, type=Path)
        if name == "run":
            command.add_argument("--fail-fast", action="store_true", help="Stop after recording the first failed run")
            command.add_argument("--workers", type=int, choices=range(1, 9), default=1, help="Concurrent NIKA sessions")
            command.add_argument("--run-id", action="append", default=[], help="Validate only these runs without exporting a dataset")
            command.add_argument("--priority-run-id", action="append", default=[], help="Run these branches first within the same batch")
    worker = commands.add_parser("_worker", help=argparse.SUPPRESS)
    worker.add_argument("--batch", required=True, type=Path)
    worker.add_argument("--run-id", required=True)
    worker.add_argument("--parent", required=True, type=int)
    worker.add_argument("--workers", required=True, type=int)
    launch = commands.add_parser("launch", help="Run a prepared training batch with four local workers and alerts")
    launch.add_argument("--batch", required=True, type=Path)
    launch.add_argument("--continue-on-error", action="store_true",
                        help="Record cleaned-up failures, then run the remaining branches and export valid data")
    return cli


def main():
    cli = parser()
    args = cli.parse_args()
    bootstrap()
    try:
        if args.command == "prepare":
            batch = args.output.resolve()
            default_seeds = {"smoke": 1, "pilot": 3, "training": 60}[args.mode]
            seeds = args.seeds if args.seeds is not None else default_seeds
            plan = prepare(batch, mode=args.mode, seeds=seeds, seed_start=args.seed_start, config_path=args.config)
            result = describe(batch, plan)
        else:
            batch = args.batch.resolve()
            plan = load(batch)
            if args.command == "check":
                result = offline_check(batch, plan)
            elif args.command == "status":
                result = read_status(batch, plan)
            elif args.command == "run":
                from runner import run_batch

                offline_check(batch, plan)
                return run_batch(batch, plan, fail_fast=args.fail_fast, workers=args.workers,
                                 selected_ids=args.run_id, priority_ids=args.priority_run_id)
            elif args.command == "_worker":
                from parallel_runs import child

                return child(batch, plan, args.run_id, args.parent, args.workers)
            elif args.command == "launch":
                from production import launch

                return launch(batch, plan, continue_on_error=args.continue_on_error)
            else:
                from exporter import export
                from ndt_runner.io import lock

                with lock(batch / ".lock"):
                    result = export(batch, plan)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return int(bool(args.command == "export" and result["errors"]))
    except (OSError, RuntimeError, ValueError) as error:
        cli.exit(1, f"SITE51: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
