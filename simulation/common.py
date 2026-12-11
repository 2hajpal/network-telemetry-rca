"""Stable plan, event record and integration paths."""

from hashlib import sha256
from pathlib import Path
import json
import sys
import time

BASE = Path(__file__).resolve().parent
NIKA = BASE / "support"
LEGACY = NIKA
SCENARIO = "site51_lab"
FAULTS = ("link_down", "link_flap", "link_packet_corruption", "cpu_overload")


def bootstrap():
    for path in (NIKA,):
        directory = str(path)
        if directory not in sys.path:
            sys.path.append(directory)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def append(path, row):
    with Path(path).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def stamp():
    return dict(monotonic_ns=time.monotonic_ns(), wall_ns=time.time_ns())


def deadline(start_ns, seconds):
    return start_ns + round(seconds * 1e9)


def durations(config):
    timing = config["phases"]
    inject = timing["normal_s"]
    act = inject + timing["fault_s"]
    return inject, act, act + timing["post_action_s"]
