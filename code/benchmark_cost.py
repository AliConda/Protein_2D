"""Computational cost of the two representations, measured rather than estimated.

The author asked for training time, inference time, GPU memory and the other real costs, so this
measures each on the same machine with the same data. It TRAINS NOTHING: inference timings use
the weights each configuration already produced, and the training figures are read out of the
logs of runs that have already finished. No 3D experiment is started here.

  python code/benchmark_cost.py --cc1 --inference
  python code/benchmark_cost.py --cc1 --preprocessing
  python code/benchmark_cost.py --cc1 --report
"""
import os, sys, time, json
os.environ.setdefault("MPLBACKEND", "Agg")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pathlib import Path
import numpy as np, pandas as pd

from research_paths import ROOT, RESULTS
OUT = RESULTS / "benchmark_cost.json"
WHICH = [a for a in sys.argv[1:] if a.startswith("--")]


def gpu_free_mb():
    import subprocess
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=20)
        return int(q.stdout.strip().split("\n")[0])
    except Exception:
        return None


def load(path):
    return json.loads(path.read_text()) if path.exists() else {}


def save(d):
    OUT.write_text(json.dumps(d, indent=1))
    print(f"\nsaved {OUT}")


# ---------------------------------------------------------------- inference ---
# The author's conditions: both models measured on the same GPU, at the same batch size wherever it
# fits, with the same warm-up and the same methodology, and any forced difference in batch size
# reported plainly. So each model is timed at a common ladder of batch sizes rather than at its
# own convenient one, and a size that does not fit is recorded as not fitting rather than skipped.

BATCHES = [1, 8, 32]          # the same ladder for both models
WARMUP_CALLS = 3              # discarded, identical for both
TIMED_CALLS = 20              # timed, identical for both
COMPILED = "--eager" not in sys.argv[1:]   # graph mode unless --eager is asked for


def time_one(m, pf, tf, X, batch, n_rows):
    """Time `batch`-sized forward passes, after an identical warm-up, and read peak GPU memory.

    Peak memory comes from TensorFlow's own allocator rather than nvidia-smi, because TF holds on
    to memory it has allocated and an nvidia-smi delta therefore measures the allocator's growth
    rather than what the forward pass actually needed.
    """
    if batch > n_rows:
        return {"fits": False, "why": f"only {n_rows} chains loaded"}
    feed = lambda i: pf.feed([tf.constant(a[i:i + batch]) for a in X])
    # Eager Keras pays a fixed per-call Python cost for every layer, which at these batch sizes
    # dominates the arithmetic: the 2D model took ~141 ms a call whether the batch held 1 protein
    # or 32. Timing it that way measures the framework, not the representation. Wrapping the call
    # in tf.function compiles it into one graph, which is how a model is actually served, and is
    # applied identically to both models so the comparison stays matched.
    call = tf.function(lambda xb: m(xb, training=False),
                       input_signature=None, jit_compile=False) if COMPILED else \
        (lambda xb: m(xb, training=False))
    try:
        for _ in range(WARMUP_CALLS):
            _ = call(feed(0)).numpy()
        tf.config.experimental.reset_memory_stats("GPU:0")
        times = []
        for k in range(TIMED_CALLS):
            i = (k * batch) % max(1, n_rows - batch)
            xb = feed(i)
            t0 = time.perf_counter()
            _ = call(xb).numpy()                   # .numpy() forces the device to finish
            times.append(time.perf_counter() - t0)
        peak = tf.config.experimental.get_memory_info("GPU:0")["peak"] / 1e6
    except tf.errors.ResourceExhaustedError:
        return {"fits": False, "why": "out of GPU memory"}
    med = float(np.median(times))
    return {"fits": True,
            "ms_per_batch": round(med * 1000, 2),
            "ms_per_protein": round(med / batch * 1000, 3),
            "proteins_per_second": round(batch / med, 1),
            "peak_gpu_MB": round(peak, 1),
            "timed_calls": TIMED_CALLS}


def inference(kind, n=64):
    sys.argv = ["preflight.py", "--model", kind, "--cc1", "--stages", "0",
                "--norm", "group", "--amp",
                "--lr", "1e-4" if kind == "2d" else "5e-4",
                *(["--micro", "8"] if kind == "2d" else [])]
    import importlib
    import preflight as pf
    importlib.reload(pf)
    s = pf.setup()
    m = pf.build(s)
    tf = s["tf"]

    weights = {"2d": "cc_nov3d_run1_group_amp_micro8_lr0.0001_seed1",
               "3d": "voxel3d_cc_group_amp_lr0.0005_ep100_warm350_n1000_seed1"}[kind]
    h5 = RESULTS / weights / "best_model.h5"
    if h5.exists():
        m.load_weights(str(h5))
    print(f"weights: {weights}/best_model.h5" if h5.exists() else "untrained weights")

    rows = s["va"].iloc[:n]
    t0 = time.perf_counter()
    X = pf.inputs_for(s, rows)
    read_s = time.perf_counter() - t0
    print(f"read {len(rows)} chains from disk in {read_s:.1f} s "
          f"({read_s / len(rows) * 1000:.1f} ms a chain)")

    res = {"mode": "tf.function (graph)" if COMPILED else "eager",
           "weights_count": int(sum(int(np.prod(v.shape)) for v in m.trainable_variables)),
           "input_MB_per_protein": round(sum(a[0].nbytes for a in X) / 1e6, 3),
           "read_ms_per_chain": round(read_s / len(rows) * 1000, 2),
           "n_chains_loaded": len(rows),
           "by_batch": {}}
    for b in BATCHES:
        r = time_one(m, pf, tf, X, b, len(rows))
        res["by_batch"][str(b)] = r
        if r["fits"]:
            print(f"  batch {b:>3}: {r['ms_per_batch']:>8.2f} ms a batch, "
                  f"{r['ms_per_protein']:>7.3f} ms a protein, "
                  f"{r['proteins_per_second']:>7.1f} proteins a second, "
                  f"peak {r['peak_gpu_MB']:,.0f} MB")
        else:
            print(f"  batch {b:>3}: does not fit - {r['why']}")
    print(json.dumps({k: v for k, v in res.items() if k != "by_batch"}, indent=1))
    d = load(OUT); d.setdefault("inference", {})[kind] = res; save(d)


# ------------------------------------------------------------ preprocessing ---
def preprocessing():
    """One-off cost of turning a PDB chain into model input, and what it costs to store."""
    res = {}
    for kind, folder, builder in (("2d", "depth_maps_192", "build_depth_maps_192.py"),
                                  ("3d", "voxels_192", "build_voxels_192.py")):
        p = ROOT / "data" / folder
        if not p.exists():
            continue
        files = list(p.rglob("*.npz"))
        total = sum(f.stat().st_size for f in files)
        # index.csv lists every chain once; the per-chunk csvs list the same chains again, so
        # counting both double-counts. Prefer the index.
        idx = p / "index.csv"
        n = (len(pd.read_csv(idx)) if idx.exists()
             else sum(len(pd.read_csv(f)) for f in (p / "chunks").glob("*.csv")))
        res[kind] = {"files": len(files), "disk_GB": round(total / 1e9, 4),
                     "chains": n, "KB_per_chain": round(total / 1e3 / n, 1) if n else None,
                     "builder": builder}
        print(f"{kind}: {len(files)} files, {total/1e9:.3f} GB, {n:,} chains, "
              f"{total/1e3/n:.1f} KB a chain" if n else f"{kind}: {len(files)} files")
    d = load(OUT); d["storage"] = res; save(d)


# -------------------------------------------------------------------- report ---
def report():
    """Training cost, read out of the logs of runs that have already finished."""
    runs = {
        "2d": sorted(RESULTS.glob("cc_nov3d_run1_group_amp_micro8_lr0.0001_seed[1-5]")),
        "3d": [RESULTS / "voxel3d_cc_group_amp_lr0.0005_ep10_warm350_seed1",
               RESULTS / "voxel3d_cc_group_amp_lr0.0002_ep10_seed1"],
    }
    res = {}
    for kind, folders in runs.items():
        rows = []
        for f in folders:
            log = f / "training_log.csv"
            if not log.exists():
                continue
            d = pd.read_csv(log)
            rows.append({"run": f.name, "epochs": len(d),
                         "min_per_epoch": round(d.minutes.mean(), 2),
                         "total_hours": round(d.minutes.sum() / 60, 2),
                         "gpu_peak_MB": int(d.gpu_peak_MB.max()),
                         "spilled_epochs": int(d.spill.sum()),
                         "best_valid_fmax": round(d.valid_fmax.max(), 4),
                         "sec_per_update": round(d.minutes.mean() * 60 / int(np.ceil(11300 / 32)), 3)})
        res[kind] = rows
        for r in rows:
            print(f"{kind}: {r['run']}")
            print(f"     {r['epochs']} epochs, {r['min_per_epoch']} min/epoch, "
                  f"{r['total_hours']} h, peak {r['gpu_peak_MB']} MB, "
                  f"valid Fmax {r['best_valid_fmax']}")
    d = load(OUT); d["training"] = res; save(d)


if "--inference" in WHICH:
    for k in ("2d", "3d"):
        print(f"\n===== inference, {k} =====")
        inference(k)
if "--preprocessing" in WHICH:
    print("\n===== storage =====")
    preprocessing()
if "--report" in WHICH:
    print("\n===== training cost =====")
    report()
