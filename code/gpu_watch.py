"""
gpu_watch.py  -  where this machine starts using system RAM instead of failing
(added 2026-12-18 for the 3D voxel control)

Measured on 2026-12-18: when a run's peak GPU memory gets close to what is actually free on the
card, the Windows driver does not raise an out-of-memory error. It quietly backs part of the
allocation with ordinary system RAM and carries on about four times slower. A 3D run can
therefore look fine and take four times as long, which would wreck a timing comparison without
ever printing a warning.

The line is not a fixed number of megabytes: it depends on how much of the card is free when the
run starts. With the whole 16 GB card free, 9.3 GB was comfortable; with 5.1 GB held by another
process, 11.9 GB spilled and steps went from 0.68 s to 2.89 s. So the line is set here from what
is actually free, less a margin for the display and the driver.

Both training files import spill_line_mb() so they judge it the same way, and both log the peak
and the median step time every epoch, so a spill shows up as a step-time jump even if the
threshold is slightly off.
"""


def gpu_free_mb():
    """Megabytes actually free on GPU 0 right now, or None if it cannot be read."""
    try:
        import subprocess
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free",
                              "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10)
        if out.returncode == 0 and out.stdout.strip():
            return float(out.stdout.strip().splitlines()[0])
    except Exception:
        pass
    return None


def spill_line_mb(margin_mb=1200, default=9000, announce=True):
    """Peak GPU memory above which this run is probably spilling into system RAM.

    margin_mb is left for the display, the driver and allocator fragmentation. If the free
    memory cannot be read, `default` is returned - the conservative line measured on 2026-12-18
    with about 11 GB free.
    """
    free = gpu_free_mb()
    if free is None:
        if announce:
            print(f"Could not read free GPU memory; using the conservative spill line "
                  f"{default:,} MB.")
        return float(default)
    line = max(free - margin_mb, 1000.0)
    if announce:
        print(f"GPU free at start: {free:,.0f} MB. Peak memory above about {line:,.0f} MB means "
              f"the run is probably using system RAM and will be several times slower.")
        if free < 14000:
            print(f"  Note: {16376 - free:,.0f} MB of the card is held by something else. "
                  f"Close it to get the full card, or expect the smaller ceiling.")
    return line
