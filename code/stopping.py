"""When is a run allowed to stop?

The 3D pilot was early-stopped at epoch 31 while its predictions were still collapsed onto the
base rates: the plain "no better valid Fmax for 15 epochs" rule counted patience during the
plateau the model had not yet escaped, and killed the run before learning began. The overfit
tests showed the 3D model leaves that plateau only after roughly 200-280 updates, and its loss
falls smoothly throughout, so the loss cannot tell you where you are.

This module splits stopping into two phases, so patience can never expire inside the plateau:

  Phase 1, escape. The run is not eligible to stop at all until it has demonstrably left the
  base-rate region: its validation Fmax must beat the frequency floor by `escape_margin`, AND the
  between-protein prediction spread must reach `spread_factor` times the lowest value it has hit.
  Until both hold, patience does not count.

  Phase 2, plateau. Once escaped, stop when the best validation Fmax has not improved by more
  than `min_delta` for `patience` epochs and the straight-line trend through the last `patience`
  validation Fmax values is not rising.

A run that reaches max_epochs while still improving is reported as "budget, still improving"
rather than "converged", because the two mean very different things for a comparison.
"""


def _slope(ys):
    """Least-squares slope of ys against 0..n-1. Positive means still rising."""
    n = len(ys)
    if n < 2:
        return 0.0
    mx = (n - 1) / 2
    my = sum(ys) / n
    den = sum((i - mx) ** 2 for i in range(n))
    return sum((i - mx) * (y - my) for i, y in enumerate(ys)) / den if den else 0.0


def verdict(log, floor, patience=15, min_delta=0.002, escape_margin=0.01, spread_factor=10.0,
            max_epochs=None):
    """Decide whether a run may stop. `log` is the per-epoch list of dicts the training scripts
    build; it needs valid_fmax and, where available, pred_diversity.

    Returns (stop, reason, info). `stop` False means keep training.
    """
    if not log:
        return False, "no epochs yet", {}

    fs = [e["valid_fmax"] for e in log]
    spreads = [e.get("pred_diversity") for e in log]
    spreads = [s for s in spreads if s is not None and s > 0]

    best = max(fs)
    best_i = fs.index(best)
    since_best = len(fs) - 1 - best_i

    beat_floor = best >= floor + escape_margin
    if spreads:
        spread_ok = spreads[-1] >= spread_factor * min(spreads)
        spread_detail = f"spread {spreads[-1]:.5f} vs floor {min(spreads):.5f}"
    else:
        # no spread recorded (an older log): fall back to the Fmax test alone
        spread_ok, spread_detail = True, "spread not recorded"
    escaped = beat_floor and spread_ok

    tail = fs[-patience:] if len(fs) >= patience else fs
    trend = _slope(tail)
    improved = best - max(fs[:best_i] or [0.0]) if best_i else best
    info = {"best_fmax": round(best, 5), "best_epoch": best_i + 1, "epochs_since_best": since_best,
            "escaped_plateau": escaped, "beat_floor": beat_floor, "spread_ok": spread_ok,
            "spread_detail": spread_detail, "fmax_trend_per_epoch": round(trend, 6),
            "floor": round(floor, 5), "last_improvement": round(improved, 5)}

    if max_epochs is not None and len(fs) >= max_epochs:
        still = trend > 0 or since_best < patience // 2
        return True, ("budget reached, STILL IMPROVING - not converged" if still
                      else "budget reached, converged"), info

    if not escaped:
        why = []
        if not beat_floor:
            why.append(f"valid Fmax {best:.4f} has not beaten the floor {floor:.4f} "
                       f"by {escape_margin}")
        if not spread_ok:
            why.append(f"predictions still collapsed ({spread_detail})")
        return False, "still on the plateau: " + "; ".join(why), info

    if since_best >= patience and trend <= 0:
        return True, (f"converged: no gain above {min_delta} for {since_best} epochs "
                      f"and the trend over the last {len(tail)} is {trend:+.2e}"), info

    if since_best >= patience and trend > 0:
        return False, (f"{since_best} epochs since the best, but the trend is still rising "
                       f"({trend:+.2e}) - keeping going"), info

    return False, f"improving: best at epoch {best_i + 1}, {since_best} since", info


def frequency_floor(Ytr, Yva, fmax):
    """Fmax of the no-skill model: every chain scored at each term's rate in the training set.
    A run that cannot beat this has learnt nothing about individual proteins."""
    import numpy as np
    P = np.tile(Ytr.mean(axis=0, dtype=np.float32), (len(Yva), 1))
    f, _ = fmax(Yva, P)
    return float(f)
