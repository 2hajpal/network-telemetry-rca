"""One controlled busy worker confined to the selected lab router."""

import json
from pathlib import Path
import sys
import time


def run(config_path, output):
    path = Path(config_path)
    with Path(output).open("w", buffering=1) as stream:
        previous = None
        while True:
            begin = time.monotonic()
            goal = json.loads(path.read_text())
            if goal["stop"]:
                break
            duty = goal["duty"]
            if duty != previous:
                stream.write(json.dumps(dict(monotonic_ns=time.monotonic_ns(), duty=duty)) + "\n")
                previous = duty
            busy_until = begin + 0.1 * duty
            while time.monotonic() < busy_until:
                pass
            time.sleep(max(0.0, begin + 0.1 - time.monotonic()))


if __name__ == "__main__":
    run(*sys.argv[1:])
