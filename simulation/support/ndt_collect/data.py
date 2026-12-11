"""Append-only JSONL, real sample clocks, and separate annotation windows."""

from __future__ import annotations

import json
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from pydantic import TypeAdapter

from .models import Model, RECORD_MODELS, SampleLabel, Stamp, Window


def utc(ns: int | None = None) -> str:
    value = time.time_ns() if ns is None else ns
    seconds, nanos = divmod(value, 1_000_000_000)
    return (
        datetime.fromtimestamp(seconds, UTC).strftime("%Y-%m-%dT%H:%M:%S")
        + f".{nanos:09d}+00:00"
    )


def clock() -> tuple[int, int]:
    return time.time_ns(), time.monotonic_ns()


def stamp(start: tuple[int, int], end: tuple[int, int]) -> Stamp:
    return Stamp(
        start_utc=utc(start[0]),
        end_utc=utc(end[0]),
        midpoint_utc=utc((start[0] + end[0]) // 2),
        start_unix_ns=start[0],
        end_unix_ns=end[0],
        start_monotonic_ns=start[1],
        end_monotonic_ns=end[1],
        midpoint_monotonic_ns=(start[1] + end[1]) // 2,
        duration_seconds=(end[1] - start[1]) / 1e9,
    )


def save(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = value.model_dump(mode="json") if isinstance(value, Model) else value
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


def rows(path: Path):
    if path.exists():
        with path.open() as stream:
            for line in stream:
                if line.strip():
                    yield json.loads(line)


class Writer:
    def __init__(self, root: Path):
        self.root = root
        self.lock = threading.Lock()
        self.files = {}

    def append(self, relative: str, value) -> None:
        if isinstance(value, Model):
            value = value.model_dump(mode="json")
        line = json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n"
        with self.lock:
            if relative not in self.files:
                path = self.root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                self.files[relative] = path.open("x", buffering=1)
            self.files[relative].write(line)

    def close(self):
        with self.lock:
            for stream in self.files.values():
                stream.close()
            self.files.clear()


def export_schemas(root: Path):
    for name, model in RECORD_MODELS.items():
        save(root / "schemas" / f"{name}.schema.json", model.model_json_schema())
    save(
        root / "schemas/windows-array.schema.json",
        TypeAdapter(list[Window]).json_schema(),
    )


def classify_interval(start: str, end: str, windows: list[Window]):
    # Parse UTC instants, never lexicographically compare variable precision strings.
    a, b = datetime.fromisoformat(start), datetime.fromisoformat(end)
    if b < a:
        return "unknown", None
    for window in windows:
        if datetime.fromisoformat(
            window.start_utc
        ) <= a and b <= datetime.fromisoformat(window.end_utc):
            return window.state, window.window_id
    overlaps = any(
        datetime.fromisoformat(w.start_utc) <= b
        and a <= datetime.fromisoformat(w.end_utc)
        for w in windows
    )
    return ("transition" if overlaps else "unknown"), None


def annotate(root: Path, windows: list[Window]):
    """Labels are an explicit join, never added to observation features."""
    save(root / "labels" / "windows.json", [w.model_dump(mode="json") for w in windows])
    output = root / "labels/sample_labels.jsonl"
    with output.open("x") as stream:
        for kind in ["node_samples", "ports", "control", "probes", "traffic"]:
            for row in rows(root / "observations" / f"{kind}.jsonl"):
                if "timing" in row:
                    a, b = row["timing"]["start_utc"], row["timing"]["end_utc"]
                else:
                    a, b = row["start_utc"], row["end_utc"]
                state, window_id = classify_interval(a, b, windows)
                delta_state = delta_window_id = None
                if kind == "ports" and row.get("delta_interval_start_utc"):
                    delta_state, delta_window_id = classify_interval(
                        row["delta_interval_start_utc"],
                        row["delta_interval_end_utc"],
                        windows,
                    )
                label = SampleLabel(
                    sample_id=row["sample_id"],
                    record_type=kind,
                    state=state,
                    window_id=window_id,
                    interval_start_utc=a,
                    interval_end_utc=b,
                    delta_state=delta_state,
                    delta_window_id=delta_window_id,
                )
                stream.write(label.model_dump_json() + "\n")
