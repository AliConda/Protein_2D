"""
monitor_live.py  -  live display of whatever is training, for a Jupyter cell
(asked for by the author, 2026-12-19)

One command in a notebook, refreshing in place:

    %run "code/monitor_live.py"

That is all. It finds whichever run is active, shows it, and refreshes every 10 seconds until
you interrupt the cell (the stop button, or Kernel > Interrupt).

Options, if wanted:
    %run "code/monitor_live.py" --every 5          refresh every 5 s
    %run "code/monitor_live.py" --all              show every recent run
    %run "code/monitor_live.py" --once             print once, no refresh
    %run "code/monitor_live.py" --epochs 15        show 15 epochs of history

It only READS files, and only ever reads: results/*/status.json, results/*/training_log.csv,
results/preflight_*.csv, and nvidia-smi. It never writes anything, never touches the GPU, and
cannot slow a run down or interrupt it. Safe to start and stop at any time, including in the
middle of training.

Where each field comes from, so nothing here is invented:
  experiment, stage, epoch, seed,
  learning rate, normalisation,     results/<run>/status.json, written by the training script
  precision, batch                  after every epoch (see code/runstatus.py)
  training and validation loss,     results/<run>/training_log.csv, one row an epoch
  training and validation Fmax
  GPU use, temperature, VRAM        nvidia-smi, queried fresh each refresh
  elapsed and remaining             measured minutes an epoch so far, times the epochs left
  errors and warnings               the status file's message, plus the monitor's own checks

A note on one field: training Fmax is measured on a fixed sample of training chains the same
size as the validation set, not on all 11,300 - scoring every training chain each epoch would
add about a third to the epoch time. It is the same chains every epoch, so it is comparable
across epochs, but it is a sample.
"""
import sys, os, json, time, subprocess
from pathlib import Path

from research_paths import ROOT  # resolved from PROTEIN_RESEARCH_ROOT or the clone layout
RESULTS = ROOT / "results"

BAR = "=" * 78
FRESH_SECONDS = 15 * 60          # a status file older than this is treated as not running


def arg(name, default=None, cast=str):
    a = sys.argv[1:]
    return cast(a[a.index(name) + 1]) if name in a else default


EVERY = arg("--every", 10, int)
N_EPOCHS = arg("--epochs", 10, int)
SHOW_ALL = "--all" in sys.argv[1:]
ONCE = "--once" in sys.argv[1:]


def gpu():
    """GPU use, temperature and memory. Returns None if nvidia-smi cannot be reached."""
    try:
        q = ("utilization.gpu,temperature.gpu,memory.used,memory.total,"
             "power.draw,clocks.current.sm")
        out = subprocess.run(["nvidia-smi", f"--query-gpu={q}",
                              "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=8)
        if out.returncode:
            return None
        v = [x.strip() for x in out.stdout.strip().splitlines()[0].split(",")]
        return {"util": v[0], "temp": v[1], "used": float(v[2]), "total": float(v[3]),
                "power": v[4], "clock": v[5]}
    except Exception:
        return None


def runs():
    """Every run folder with a status file, most recently updated first."""
    out = []
    for p in RESULTS.glob("*/status.json"):
        try:
            s = json.loads(p.read_text())
        except Exception:
            continue
        s["folder"] = p.parent
        s["age"] = time.time() - s.get("updated_at", 0)
        out.append(s)
    for p in RESULTS.glob("*/*/status.json"):           # quick_test subfolders
        try:
            s = json.loads(p.read_text())
        except Exception:
            continue
        s["folder"] = p.parent
        s["age"] = time.time() - s.get("updated_at", 0)
        out.append(s)
    return sorted(out, key=lambda s: s["age"])


def read_log(folder, n):
    """The last n epochs from training_log.csv, as a list of dicts. No pandas needed."""
    f = Path(folder) / "training_log.csv"
    if not f.exists():
        return [], []
    try:
        lines = f.read_text().strip().splitlines()
    except Exception:
        return [], []
    if len(lines) < 2:
        return [], []
    head = lines[0].split(",")
    rows = []
    for l in lines[1:]:
        parts = l.split(",")
        if len(parts) == len(head):
            rows.append(dict(zip(head, parts)))
    return head, rows[-n:]


def hhmm(minutes):
    if minutes is None:
        return "?"
    minutes = float(minutes)
    if minutes < 90:
        return f"{minutes:.0f} min"
    return f"{minutes / 60:.1f} h"


def preflight_rows():
    """The newest preflight report, if there is one."""
    files = sorted(RESULTS.glob("preflight_*.csv"), key=lambda p: p.stat().st_mtime)
    if not files:
        return None, []
    f = files[-1]
    lines = f.read_text().strip().splitlines()
    head = lines[0].split(",")
    rows = [dict(zip(head, l.split(",", len(head) - 1))) for l in lines[1:]]
    return f, rows


def render():
    out = []
    now = time.strftime("%H:%M:%S")
    g = gpu()
    rs = runs()
    active = [s for s in rs if s["age"] < FRESH_SECONDS and s.get("stage") != "finished"]
    show = rs if SHOW_ALL else (active or rs[:1])

    out.append(BAR)
    out.append(f" PROTEIN RESEARCH - live run monitor            {time.strftime('%Y-%m-%d')} {now}")
    out.append(BAR)

    # ---- GPU
    if g:
        pct = g["used"] / g["total"] * 100
        bar = "#" * int(pct / 4) + "." * (25 - int(pct / 4))
        out.append(f" GPU   {g['util']:>3} % busy   {g['temp']:>3} C   "
                   f"{g['power']:>5} W   {g['clock']:>4} MHz")
        out.append(f" VRAM  [{bar}] {g['used']:,.0f} of {g['total']:,.0f} MB ({pct:.0f} %)")
    else:
        out.append(" GPU   nvidia-smi could not be reached, so GPU figures are unavailable")
    out.append("")

    if not show:
        out.append(" No run has reported yet. A training run writes its status after its first")
        out.append(" epoch, so a run that has just started will appear here shortly.")
        f, rows = preflight_rows()
        if f:
            out.append("")
            out.append(f" Most recent preflight report: {f.name}")
            for r in rows:
                out.append(f"   [{r.get('result','?'):>4}] stage {r.get('stage','?')}: "
                           f"{r.get('title','?')}")
        out.append(BAR)
        return "\n".join(out)

    for s in show:
        name = Path(s["folder"]).name
        live = s["age"] < FRESH_SECONDS and s.get("stage") not in ("finished",)
        mark = "RUNNING" if live else ("FINISHED" if s.get("stage") == "finished" else "STALLED")
        model = str(s.get("model", "?")).upper()
        kind = {"3d": "3D voxel grid", "2d": "2D depth maps"}.get(str(s.get("model")), "?")
        task = {"cc": "cell location (CC)", "mf": "function (MF)"}.get(str(s.get("task")), "?")
        out.append(f" [{mark}] {name}")
        out.append(f"   experiment      {model} - {kind}, {task}")
        out.append(f"   stage           {s.get('stage','?')}"
                   + (f", epoch {s.get('epoch','?')} of {s.get('total_epochs','?')}"
                      if s.get("epoch") is not None else ""))
        out.append(f"   seed            {s.get('seed')}"
                   + ("   (no seed set - this run cannot be reproduced)"
                      if s.get("seed") in (None, "None") else ""))
        out.append(f"   learning rate   {s.get('lr','?')}   (constant, no schedule)")
        out.append(f"   configuration   {s.get('norm','?')} normalisation, "
                   f"{'mixed' if s.get('amp') else 'float32'} precision, "
                   f"{s.get('accum','?')} x {s.get('micro','?')} = "
                   f"{s.get('effective_batch','?')} a update")
        if s.get("train_chains"):
            out.append(f"   data            {s.get('train_chains'):,} train / "
                       f"{s.get('valid_chains'):,} valid chains")

        # ---- losses and Fmax, from the log
        head, rows = read_log(s["folder"], N_EPOCHS)
        if rows:
            out.append("")
            out.append(f"   {'epoch':>5} {'train loss':>11} {'valid loss':>11} "
                       f"{'train Fmax':>11} {'valid Fmax':>11} {'spread':>9} {'min':>6} {'GPU MB':>8}")
            for r in rows:
                tf_ = r.get("train_fmax", "")
                sp = r.get("pred_diversity", "")
                flag = ""
                try:
                    if sp and float(sp) < 1e-4:
                        flag = "  <- predictions barely vary"
                except ValueError:
                    pass
                out.append(f"   {r.get('epoch',''):>5} {r.get('train_loss',''):>11} "
                           f"{r.get('valid_loss',''):>11} {tf_ if tf_ else '-':>11} "
                           f"{r.get('valid_fmax',''):>11} {sp if sp else '-':>9} "
                           f"{r.get('minutes',''):>6} {float(r.get('gpu_peak_MB') or 0):>8,.0f}"
                           f"{flag}")
        else:
            out.append("")
            out.append("   No epoch has completed yet, so there are no loss or Fmax rows to show.")

        # ---- best so far, timing
        out.append("")
        if s.get("best_fmax") is not None:
            out.append(f"   best valid Fmax {s.get('best_fmax')}"
                       f"   ({s.get('epochs_since_best','?')} epochs since, stops at "
                       f"{s.get('patience','?')})")
        elapsed = (s.get("updated_at", 0) - s.get("started_at", 0)) / 60
        out.append(f"   elapsed         {hhmm(elapsed)}"
                   f"   |   {s.get('min_per_epoch','?')} min an epoch"
                   f"   |   about {hhmm(s.get('est_minutes_left'))} left")
        out.append(f"   last update     {s['age']:.0f} s ago"
                   + ("" if live or s.get("stage") == "finished"
                      else "   <- nothing new; the run may have ended or died"))

        # ---- messages
        lvl = str(s.get("level", "info")).upper()
        msg = s.get("message", "")
        if msg:
            out.append(f"   {lvl:<8}       {msg}")
        if s.get("spill"):
            out.append("   ERROR          peak memory is over the spill line: this run is using "
                       "system RAM and is several times slower than it should be")
        out.append("")

    f, prows = preflight_rows()
    if f and any(r.get("result") != "PASS" for r in prows):
        out.append(f" Preflight report {f.name} has a stage that did not pass:")
        for r in prows:
            if r.get("result") != "PASS":
                out.append(f"   [{r.get('result'):>4}] stage {r.get('stage')}: {r.get('title')}")
        out.append("")

    out.append(BAR)
    out.append(" Reading only. Interrupt the cell to stop; training is unaffected.")
    return "\n".join(out)


def watch(every=None, once=None):
    every = EVERY if every is None else every
    once = ONCE if once is None else once
    try:
        from IPython.display import clear_output
        in_notebook = True
    except ImportError:
        in_notebook = False
    try:
        while True:
            text = render()
            if in_notebook:
                clear_output(wait=True)
            else:
                os.system("cls" if os.name == "nt" else "clear")
            print(text, flush=True)
            if once:
                return
            time.sleep(every)
    except KeyboardInterrupt:
        print("\nMonitor stopped. Training is unaffected.")


if __name__ == "__main__":
    watch()
