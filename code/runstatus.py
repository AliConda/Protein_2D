"""
runstatus.py  -  the small status file every run writes, so a monitor can watch it
(added 2026-12-19, for the author's live Jupyter monitor)

A training run writes results/<run folder>/status.json after every epoch, and the preflight
checks write one after every stage. The monitor only ever READS these files, so watching a run
cannot slow it down or interrupt it.

The file holds what a person wants to see while a run is going: which experiment, which stage,
which epoch of how many, the seed, the learning rate and the rest of the configuration, when it
started, when it last moved, and the most recent message or error.

Writing is atomic (write a temporary file, then replace), so a monitor reading at the wrong
moment sees the previous version rather than half a file.
"""
import json, os, time
from pathlib import Path


def write(folder, **fields):
    """Update the status file in `folder`, keeping any fields not given this time."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / "status.json"
    cur = {}
    if p.exists():
        try:
            cur = json.loads(p.read_text())
        except Exception:
            cur = {}
    cur.update(fields)
    cur["updated_at"] = time.time()
    cur.setdefault("started_at", cur["updated_at"])
    cur["pid"] = os.getpid()
    tmp = folder / "status.json.tmp"
    tmp.write_text(json.dumps(cur, indent=1, default=str))
    os.replace(tmp, p)
    return cur


def note(folder, message, level="info", **fields):
    """Record a one-line message, warning or error for the monitor to show.

    Extra keyword fields are stored alongside it, so a caller can attach the numbers behind the
    message (for example why a run stopped) without a second call.
    """
    return write(folder, message=message, level=level, **fields)
