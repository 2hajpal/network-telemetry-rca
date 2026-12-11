"""Export causal graph inputs, RCA targets, and matched What-if targets."""

from collections import defaultdict
import json
from uuid import uuid4

import numpy as np
from ndt_collect.data import rows
from ndt_dataset.features import Config, build_inputs
from ndt_dataset.source import Dataset

from common import FAULTS, deadline, durations, read, write
from plan import runtime_router

FLOW_FEATURES = [
    ("offered_bps", "bit/s"), ("sent_payload_bps", "bit/s"), ("received_payload_bps", "bit/s"),
    ("mean_one_way_delay_ms", "ms"), ("sender_error_count", "count/s"),
]
CPU_FEATURES = [("usage_cores", "core"), ("utilization_pct_of_quota", "percent"), ("throttled_seconds_per_second", "s/s")]


def save_arrays(path, arrays):
    temporary = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def save_rows(path, items):
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for item in items:
            stream.write(json.dumps(item, allow_nan=False) + "\n")
    temporary.replace(path)


def cpu_frames(dataset, ends):
    values = np.full((len(ends), len(dataset.nodes), len(CPU_FEATURES)), np.nan, dtype=np.float32)
    by_node = defaultdict(list)
    for row in rows(dataset.root / "observations/site51_cpu.jsonl"):
        by_node[row["node_name"]].append(row)
    for node, records in by_node.items():
        idx = dataset.node_index["node/" + node]
        records.sort(key=lambda r: r["end_ns"])
        recorded = np.array([r["end_ns"] for r in records], dtype=np.int64)
        for t, cutoff in enumerate(ends):
            pos = np.searchsorted(recorded, cutoff, side="right") - 1
            if pos < 1 or cutoff - recorded[pos] > 2_500_000_000:
                continue
            a, b = records[pos - 1]["counters"], records[pos]["counters"]
            span = (recorded[pos] - recorded[pos - 1]) / 1e9
            if not a or not b or not 0 < span <= 3 or b["usage_ns"] < a["usage_ns"]:
                continue
            usage = (b["usage_ns"] - a["usage_ns"]) / (span * 1e9)
            values[t, idx, 0] = usage
            if b["capacity_cores"] and a["capacity_cores"] == b["capacity_cores"]:
                values[t, idx, 1] = 100 * usage / b["capacity_cores"]
            if b["throttled_ns"] >= a["throttled_ns"]:
                values[t, idx, 2] = (b["throttled_ns"] - a["throttled_ns"]) / (span * 1e9)
    return values


def flow_frames(attempt, start, case, config):
    offered = case["traffic"]["requested_bps"]
    shape = len(offered), 2, len(FLOW_FEATURES)
    values = np.zeros(shape, dtype=np.float32)
    values[:, :, 3] = np.nan
    values[:, 0, 0], values[:, 1, 0] = offered, config["traffic"]["reverse_bps"]
    traces = []
    for d, label in enumerate(("forward", "reverse")):
        send = list(rows(attempt / "raw" / f"{label}-sender.jsonl"))
        recv = list(rows(attempt / "raw" / f"{label}-receiver.jsonl"))
        traces.append((send, recv))
        delay = np.zeros((len(offered), 2), dtype=np.float64)
        for packet in send:
            t = (packet["sent_ns"] - start) // 1_000_000_000
            if 0 <= t < len(offered):
                values[t, d, 1] += 8 * packet.get("bytes", 0)
                values[t, d, 4] += "error" in packet
        for packet in recv:
            t = (packet["received_ns"] - start) // 1_000_000_000
            if 0 <= t < len(offered):
                values[t, d, 2] += 8 * packet["bytes"]
                delay[t] += ((packet["received_ns"] - packet["sent_ns"]) / 1e6, 1)
        valid = delay[:, 1] > 0
        values[valid, d, 3] = delay[valid, 0] / delay[valid, 1]
    return values, traces


def mean_frames(values, mask):
    count = mask.sum(axis=0)
    total = np.where(mask, values, 0).sum(axis=0, dtype=np.float64)
    mean = np.full(count.shape, np.nan, dtype=np.float32)
    np.divide(total, count, out=mean, where=count > 0)
    return mean, count.astype(np.int32)


def cohort(traces, start, end):
    result = np.full((2, 3), np.nan, dtype=np.float32)
    for direction, (sent, received) in enumerate(traces):
        seq = {r["seq"] for r in sent if start <= r["sent_ns"] < end and "bytes" in r}
        delivered = {r["seq"] for r in received if r["seq"] in seq and r["received_ns"] < end}
        result[direction, :2] = len(seq), len(delivered)
        if seq:
            result[direction, 2] = 100 * (1 - len(delivered) / len(seq))
    return result


def original_mapping(plan, dataset):
    nodes = {runtime_router(node["id"]): node for node in plan["topology"]["nodes"]}
    links = {frozenset(map(runtime_router, link["ends"])): link for link in plan["topology"]["links"]}
    mapped_nodes = [dict(runtime_id=node["node_id"], original=nodes.get(node["name"])) for node in dataset.nodes]
    mapped_links = []
    for link in dataset.links:
        pair = frozenset(endpoint.split(":", 1)[0] for endpoint in link["endpoints"])
        original = links.get(pair)
        if (original is not None) != (link["kind"] == "isp"):
            raise ValueError("Original and emulated topology links do not align")
        mapped_links.append(dict(runtime_id=link["link_id"], emulated_ports=link["endpoints"], original=original))
    return dict(nodes=mapped_nodes, links=mapped_links)


def derive(batch, root, attempt, plan, case):
    config = plan["config"]
    marks = read(attempt / "timeline.json")
    _, action, end = durations(config)
    start = marks["start_ns"]
    dataset = Dataset(attempt / "collection")
    if dataset.origin_ns >= start or dataset.last_ns < deadline(start, end):
        raise ValueError("Collection does not cover both ends of the planned observation")
    dataset.origin_ns, dataset.last_ns = start, deadline(start, end)
    arrays, refs, catalog, definitions, mapping = build_inputs(dataset, Config())
    arrays["cpu_features"] = cpu_frames(dataset, arrays["frame_end_monotonic_ns"])
    arrays["flow_features"], traces = flow_frames(attempt, start, case, config)
    for prefix in ("cpu", "flow"):
        arrays[prefix + "_mask"] = np.isfinite(arrays[prefix + "_features"])
    profile = case["profile"]
    a, b = [dataset.node_index["node/" + profile[k]] for k in ("source", "destination")]
    arrays["site51_flow_pair_index"] = np.array([[a, b], [b, a]], dtype=np.int64)
    definitions |= {"cpu": CPU_FEATURES, "flow": FLOW_FEATURES,
                    "flow_cohort": [("sent_packets", "count"), ("received_by_window_end", "count"), ("loss_pct_at_window_end", "percent")]}
    if not arrays["edge_mask"].any() or not arrays["node_mask"].any():
        raise ValueError("No usable port or routing telemetry")
    directory = root / "features" / attempt.parent.name
    directory.mkdir(parents=True)
    save_arrays(directory / "inputs.npz", arrays)
    save_arrays(directory / "provenance.npz", refs)
    save_rows(directory / "source-catalog.jsonl", catalog.rows)
    write(directory / "index.json", dict(**mapping, feature_definitions=definitions,
          source_attempt=str(attempt.relative_to(batch)), source_scope="collection/",
          original_to_emulated=original_mapping(plan, dataset)))
    future = {}
    for name in ("edge", "node", "cpu", "flow"):
        windows = []
        counts = []
        for horizon in config["forecast_seconds"]:
            selection = slice(action, action + horizon)
            average, count = mean_frames(arrays[name + "_features"][selection], arrays[name + "_mask"][selection])
            windows.append(average)
            counts.append(count)
        future[name] = np.stack(windows)
        future[name + "_valid_counts"] = np.stack(counts)
    future["flow_cohort"] = np.stack([cohort(traces, deadline(start, action), deadline(start, action + h))
                                      for h in config["forecast_seconds"]])
    pre = slice(action - config["history_frames"], action)
    pre_flow, _ = mean_frames(arrays["flow_features"][pre], arrays["flow_mask"][pre])
    return dict(future=future, mapping=mapping, marks=marks, input_file=str((directory / "inputs.npz").relative_to(root)),
                attempt=attempt, target=read(attempt / "target.json"), pre_flow=pre_flow,
                normal_path=read(attempt / "path-initial.json"))


def rca_rows(data, case, run, config):
    marks, target, mapping = [data[k] for k in ("marks", "target", "mapping")]
    fault, censor, end = durations(config)
    history = config["history_frames"]
    is_normal = case["fault"] == "normal"
    if not is_normal and run["action"]["id"] != "none":
        return
    active_after = None
    if not is_normal:
        injected = marks["injection"]
        active_after = max(injected["completed"]["monotonic_ns"], injected.get("worker_confirmed_ns", 0))
    for index in range(history, end + 1 if is_normal else censor + 1):
        if is_normal or index <= fault:
            sample_fault, cause, severity = "normal", None, None
        elif deadline(marks["start_ns"], index - 1) >= active_after:
            sample_fault, cause, severity = case["fault"], target, case["severity"]
        else:
            continue
        cause_index = None
        if cause is not None:
            kind = cause["kind"]
            cause_index = mapping[kind + "_ids"].index(cause[kind + "_id"])
        yield dict(case_id=case["case_id"], run_id=run["run_id"], split=case["profile"]["split"],
                   inputs=data["input_file"], frame_slice=[index - history, index], fault_type=sample_fault,
                   target=cause, target_index=cause_index, severity=severity)


def whatif_row(root, config, case, run, baseline, treated):
    if baseline["target"] != treated["target"] or baseline["mapping"] != treated["mapping"]:
        raise ValueError("Branch graph index or target differs from the no-action run")
    for label in ("forward", "reverse"):
        a, b = [data["normal_path"][label] for data in (baseline, treated)]
        identity = lambda path: [(hop["node"], hop["peer"], hop["link_id"]) for hop in path]
        if identity(a) != identity(b):
            raise ValueError("Branch forwarding path differs before fault injection")
    action = durations(config)[1]
    directory = root / "whatif_targets"
    directory.mkdir(exist_ok=True)
    path = directory / (run["run_id"] + ".npz")
    arrays = {}
    for name, arr in treated["future"].items():
        control = baseline["future"][name]
        arrays["treated_" + name] = arr
        arrays["no_action_" + name] = control
        if not name.endswith("_valid_counts"):
            arrays["treated_" + name + "_mask"] = np.isfinite(arr)
            arrays["no_action_" + name + "_mask"] = np.isfinite(control)
            arrays["delta_" + name] = arr - control
            arrays["delta_" + name + "_mask"] = np.isfinite(arr) & np.isfinite(control)
    save_arrays(path, arrays)
    pre_gap = treated["pre_flow"] - baseline["pre_flow"]
    audit = [[float(v) if np.isfinite(v) else None for v in row] for row in pre_gap]
    return dict(case_id=case["case_id"], run_id=run["run_id"], split=case["profile"]["split"],
                inputs=baseline["input_file"], treated_pre_action_inputs=treated["input_file"],
                frame_slice=[action - config["history_frames"], action], action=run["action"],
                action_target=treated["target"], label_file=str(path.relative_to(root)),
                forecast_seconds=config["forecast_seconds"], pre_action_flow_gap_for_audit=audit)


def export(batch, plan):
    from runner import passed_attempt

    root = batch / "dataset" / ("export-" + uuid4().hex[:10])
    root.mkdir(parents=True)
    errors, rca, whatif, skipped = [], [], [], []
    groups = defaultdict(list)
    for run in plan["runs"]:
        groups[run["case_id"]].append(run)
    config = plan["config"]
    for case in plan["cases"]:
        baseline = None
        for run in groups[case["case_id"]]:
            attempt = passed_attempt(batch, run, plan["plan_hash"])
            if attempt is None:
                continue
            try:
                data = derive(batch, root, attempt, plan, case)
                if run["action"]["id"] == "none":
                    baseline = data
                    rca.extend(rca_rows(data, case, run, config))
                elif baseline is not None:
                    whatif.append(whatif_row(root, config, case, run, baseline, data))
                else:
                    skipped.append(dict(run_id=run["run_id"], case_id=case["case_id"],
                                        reason="No valid no-action branch for this What-if pair"))
            except (OSError, ValueError, RuntimeError, KeyError) as error:
                errors.append(dict(run_id=run["run_id"], error=repr(error)))
    save_rows(root / "rca.jsonl", rca)
    save_rows(root / "whatif.jsonl", whatif)
    if skipped:
        save_rows(root / "whatif-skipped.jsonl", skipped)
    summary = dict(plan_hash=plan["plan_hash"], directory=str(root.relative_to(batch)),
                   rca_rows=len(rca), whatif_rows=len(whatif), errors=errors,
                   whatif_skipped_missing_baseline=len(skipped),
                   classes=["normal", *FAULTS])
    write(root / "summary.json", summary)
    write(root.parent / "latest.json", summary)
    return summary
