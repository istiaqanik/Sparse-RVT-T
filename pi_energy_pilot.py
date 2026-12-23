import subprocess
import threading
import re
import csv
import time
import statistics
import sys
from pathlib import Path

import numpy as np
import torch

# Reuse the existing benchmark initialization.
source = Path("pi_checks.py").read_text()
marker = "\ndef trial(v, profiling=False):"
assert marker in source

sys.argv = ["pi_checks.py", "latency"]
exec(compile(source.split(marker)[0], "pi_checks.py", "exec"))

INTERVAL = 0.2
IDLE_POWER = 1.9478
LOG = Path("experiments/logs")

def read_power():
    output = subprocess.check_output(
        ["vcgencmd", "pmic_read_adc"],
        text=True,
        timeout=3
    )

    currents, voltages = {}, {}

    for line in output.splitlines():
        match = re.search(
            r'(\S+)_([AV])\s+\w+\(\d+\)=([\d.]+)', line
        )
        if match:
            name, unit, value = match.groups()
            if unit == "A":
                currents[name] = float(value)
            else:
                voltages[name] = float(value)

    rails = currents.keys() & voltages.keys()

    if len(rails) != 12:
        raise RuntimeError(f"Unexpected rails: {rails}")

    return {
        name: currents[name] * voltages[name]
        for name in sorted(rails)
    }


class PowerMonitor:
    def __init__(self):
        self.rows = []
        self.stop_event = threading.Event()
        self.error = None
        self.thread = threading.Thread(
            target=self.sample,
            daemon=True
        )

    def sample(self):
        target = time.perf_counter()

        try:
            while not self.stop_event.is_set():
                t0 = time.perf_counter()
                power = read_power()
                t1 = time.perf_counter()

                self.rows.append({
                    "time_s": (t0 + t1) / 2,
                    "total_W": sum(power.values()),
                    **power
                })

                target += INTERVAL

                if target < t1:
                    target = t1 + INTERVAL

                self.stop_event.wait(
                    max(0, target - time.perf_counter())
                )

        except Exception as exc:
            self.error = exc

    def start(self):
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        self.thread.join()

        if self.error:
            raise self.error


def run_trial(monitoring, trial_id):
    select("global100")
    state = None
    samples = []

    assert len(frames) == 120

    print(
        f"\nTrial {trial_id} | Monitoring: {monitoring}",
        flush=True
    )
    print("Initial thermal:", thermal(), flush=True)

    monitor = PowerMonitor() if monitoring else None

    if monitor:
        monitor.start()

    try:
        # Twenty recurrent warm-up frames.
        for x in frames[:20]:
            out, _, state = model(
                x, previous_states=state
            )

        start = time.perf_counter()

        # One hundred measured frames.
        for x in frames[20:120]:
            t0 = time.perf_counter()

            out, _, state = model(
                x, previous_states=state
            )

            samples.append(
                (time.perf_counter() - t0) * 1000
            )

        end = time.perf_counter()

        assert torch.isfinite(out).all()

        if monitor:
            # Obtain a sample after the measurement boundary.
            time.sleep(0.45)

    finally:
        if monitor:
            monitor.stop()

    duration = end - start

    result = {
        "trial": trial_id,
        "monitoring": monitoring,
        "median_ms": statistics.median(samples),
        "mean_ms": statistics.mean(samples),
        "duration_s": duration
    }

    print(f"Median latency: {result['median_ms']:.3f} ms")
    print(f"Mean latency:   {result['mean_ms']:.3f} ms")

    if monitor:
        rows = monitor.rows

        timestamps = np.array([
            r["time_s"] for r in rows
        ])

        watts = np.array([
            r["total_W"] for r in rows
        ])

        assert timestamps[0] <= start
        assert timestamps[-1] >= end

        inside = (
            (timestamps > start) &
            (timestamps < end)
        )

        t = np.concatenate((
            [start],
            timestamps[inside],
            [end]
        ))

        p = np.interp(t, timestamps, watts)

        energy = float(np.sum(
            np.diff(t) * (p[1:] + p[:-1]) / 2
        ))

        mean_power = energy / duration
        energy_frame = energy / len(samples)

        dynamic_frame = (
            energy - IDLE_POWER * duration
        ) / len(samples)

        print(f"Power samples:  {inside.sum()}")
        print(f"Mean power:     {mean_power:.4f} W")
        print(f"Energy/frame:   {energy_frame:.4f} J")
        print(f"Above idle:     {dynamic_frame:.4f} J/frame")
        print(f"Max sample gap: {np.diff(t).max():.4f} s")

        result.update({
            "mean_power_W": mean_power,
            "energy_frame_J": energy_frame,
            "above_idle_frame_J": dynamic_frame
        })

        path = LOG / f"energy_pilot_trial_{trial_id}.csv"

        with path.open("w", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=rows[0].keys()
            )
            writer.writeheader()

            for row in rows:
                writer.writerow({
                    **row,
                    "time_s": row["time_s"] - start
                })

    print("Final thermal:", thermal(), flush=True)

    return result


print("\n===== SPARSE RVT-T ENERGY PILOT =====")
print("Configuration: global100")
print("CPU threads:", torch.get_num_threads())
print("Sampling frequency: 5 Hz")
print("Warm-up frames: 20")
print("Measured frames: 100")

results = []

with torch.inference_mode():
    for i, enabled in enumerate(
        [False, True, True, False], 1
    ):
        results.append(run_trial(enabled, i))

off = statistics.mean(
    r["median_ms"] for r in results
    if not r["monitoring"]
)

on = statistics.mean(
    r["median_ms"] for r in results
    if r["monitoring"]
)

overhead = 100 * (on / off - 1)

print("\n===== MONITORING OVERHEAD =====")
print(f"Without monitoring: {off:.3f} ms")
print(f"With monitoring:    {on:.3f} ms")
print(f"Latency difference: {overhead:+.3f}%")

print("\n===== POWER SUMMARY =====")

for key in [
    "mean_power_W",
    "energy_frame_J",
    "above_idle_frame_J"
]:
    values = [
        r[key] for r in results if key in r
    ]
    print(f"{key}: {statistics.mean(values):.5f}")

with (LOG / "energy_pilot_summary.csv").open(
    "w", newline=""
) as f:
    fields = list(dict.fromkeys(
        key for row in results for key in row
    ))
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(results)

print("\nPilot completed successfully.")
