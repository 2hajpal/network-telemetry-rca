"""Integer UTC parsing and conservative UTC-to-monotonic clock brackets."""

from __future__ import annotations

import calendar
import re
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from datetime import UTC, datetime

NS = 1_000_000_000
_UTC = re.compile(r"^(.+T\d{2}:\d{2}:\d{2})(?:\.(\d{1,9}))?(Z|[+-]\d{2}:\d{2})$")


def utc_ns(value: str) -> int:
    match = _UTC.fullmatch(value)
    if match is None:
        raise ValueError("Expected timezone-aware ISO timestamp: " + value)
    base, fraction, zone = match.groups()
    parsed = datetime.fromisoformat(base + ("+00:00" if zone == "Z" else zone))
    seconds = calendar.timegm(parsed.astimezone(UTC).timetuple())
    return seconds * NS + int((fraction or "").ljust(9, "0"))


def format_utc(value: int) -> str:
    seconds, fraction = divmod(int(value), NS)
    return (
        datetime.fromtimestamp(seconds, UTC).strftime("%Y-%m-%dT%H:%M:%S")
        + f".{fraction:09d}+00:00"
    )


@dataclass(frozen=True)
class Bounds:
    lower: int | None
    upper: int | None


class ClockMap:
    def __init__(self, timings: list[dict], margin_ns: int = 1_000_000):
        if margin_ns < 0:
            raise ValueError("Clock margin cannot be negative")
        anchors = set()
        for timing in timings:
            for side in ("start", "end"):
                anchors.add(
                    (
                        int(timing[side + "_monotonic_ns"]),
                        int(timing[side + "_unix_ns"]),
                    )
                )
        self.anchors = sorted(anchors)
        if len(self.anchors) < 2:
            raise ValueError("At least two observation clock anchors are required")
        self.margin = margin_ns
        self.monotonic = [m for m, _ in self.anchors]

    def monotonic_bounds(self, value: str) -> Bounds:
        """No linear extrapolation through clock steps or outside observation bounds."""
        target = utc_ns(value)
        candidates = []
        for (ma, ua), (mb, ub) in zip(self.anchors, self.anchors[1:]):
            if min(ua, ub) <= target <= max(ua, ub):
                candidates.append((ma, mb))
        if candidates:
            return Bounds(
                min(a for a, _ in candidates) - self.margin,
                max(b for _, b in candidates) + self.margin,
            )
        below = [m for m, u in self.anchors if u < target]
        above = [m for m, u in self.anchors if u > target]
        if not below:
            return Bounds(None, min(above) + self.margin)
        if not above:
            return Bounds(max(below) - self.margin, None)
        return Bounds(min(below) - self.margin, max(above) + self.margin)

    def wall_bounds(self, monotonic_ns: int) -> dict:
        a = max(0, bisect_right(self.monotonic, monotonic_ns) - 1)
        b = min(len(self.anchors) - 1, bisect_left(self.monotonic, monotonic_ns))
        values = [self.anchors[a][1], self.anchors[b][1]]
        return {
            "lower_utc": format_utc(min(values)),
            "upper_utc": format_utc(max(values)),
        }

    def quality(self) -> dict:
        changes = []
        # Use consecutive per-query clock pairs and round-spaced anchors. Multiple
        # simultaneous node reads can observe the same wall-clock adjustment.
        for (ma, ua), (mb, ub) in zip(self.anchors, self.anchors[1:]):
            step = (ub - ua) - (mb - ma)
            if abs(step) > 250_000_000:
                changes.append(
                    {
                        "monotonic_lower_ns": ma,
                        "monotonic_upper_ns": mb,
                        "offset_change_seconds": step / NS,
                    }
                )
        return {
            "anchor_count": len(self.anchors),
            "utc_mapping_margin_ns": self.margin,
            "clock_adjustment_brackets": changes,
            "rule": "Rates/grid use monotonic time. UTC-only records use observation brackets; availability uses the upper bound.",
        }
