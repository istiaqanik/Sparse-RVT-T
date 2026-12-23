"""Interleaved PMIC energy benchmark for Sparse RVT-T."""

import random
import json
import datetime

# Reuse validated model initialization and power sampler.
from pathlib import Path

pilot_source = Path("pi_energy_pilot.py").read_text()
marker = "\ndef run_trial(monitoring, trial_id):"
assert marker in pilot_source

exec(compile(
    pilot_source.split(marker)[0],
    "pi_energy_pilot.py",
    "exec"
))

TRIALS = 5
WARMUP = 20
MEASURED = 100
IDLE_SECONDS = 60

RUN_ID = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
OUT = Path("experiments/logs") / f"energy_{RUN_ID}"
OUT.mkdir(parents=True, exist_ok=False)

RAILS = ["total_W", "VDD_CORE"]

print("Results directory:", OUT, flush=True)


def save_csv(path, rows):
    assert rows
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys()),
            lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def throttled():
    return subprocess.check_output(
        ["vcgencmd", "get_throttled"],
        text=True
    ).strip()


def integrate(rows, start, end, key):
    timestamps = np.array([
        r["time_s"] for r in rows
    ])

    watts = np.array([
        r[key] for r in rows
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

    return energy, int(inside.sum()), float(np.diff(t).max())


def wait_for_sample(monitor, boundary=None):
    deadline = time.perf_counter() + 5

    while time.perf_counter() < deadline:
        if monitor.error:
            raise monitor.error

        if monitor.rows:
            if boundary is None:
                return

            if monitor.rows[-1]["time_s"] >= boundary:
                return

        time.sleep(0.01)

    raise RuntimeError("Power sample timeout")


def measure_idle(label):
    print(f"\nMeasuring idle power: {label}", flush=True)

    monitor = PowerMonitor()
    monitor.start()

    try:
        wait_for_sample(monitor)
        start = time.perf_counter()
        time.sleep(IDLE_SECONDS)
        end = time.perf_counter()
        wait_for_sample(monitor, end)
    finally:
        monitor.stop()

    baseline = {}

    for key in RAILS:
        energy, _, _ = integrate(
            monitor.rows, start, end, key
        )
        baseline[key] = energy / (end - start)

    save_csv(
        OUT / f"idle_{label}.csv",
        [
            {**r, "time_s": r["time_s"] - start}
            for r in monitor.rows
        ]
    )

    print("Idle power:", baseline, flush=True)

    return baseline


def verify_token_counts():
    print("\n===== TOKEN COUNT VERIFICATION =====")

    counts = {}
    original = SelfAttentionCl.forward_sparse

    for variant in variants:
        select(variant)
        frame_counts = []
        calls = []

        def counted(module, x, mask):
            calls.append(int(mask.sum().item()))
            return original(module, x, mask)

        SelfAttentionCl.forward_sparse = counted

        try:
            state = None

            for x in frames[:6]:
                calls.clear()

                out, _, state = model(
                    x, previous_states=state
                )

                if variant == "dense":
                    assert not calls
                    # Dense geometry: two attention
                    # operations at each of four stages.
                    frame_counts.append(13600)
                else:
                    assert len(calls) == 8
                    frame_counts.append(sum(calls))

        finally:
            SelfAttentionCl.forward_sparse = original

        expected = (
            13600
            if variant in ("dense", "global100")
            else 6800
        )

        assert all(
            n == expected for n in frame_counts
        ), (variant, frame_counts)

        counts[variant] = expected

        print(
            variant,
            "tokens/frame:", expected,
            "verified frames:", len(frame_counts),
            flush=True
        )

    return counts


def run_trial(variant, trial_id, order, tokens):
    select(variant)
    state = None
    samples = []

    thermal_start = thermal()
    throttle_start = throttled()

    print(
        f"\nTrial {trial_id} | Order {order} | {variant}",
        flush=True
    )
    print("Initial thermal:", thermal_start, flush=True)

    monitor = PowerMonitor()
    monitor.start()

    try:
        wait_for_sample(monitor)

        for x in frames[:WARMUP]:
            out, _, state = model(
                x, previous_states=state
            )

        start = time.perf_counter()

        for x in frames[WARMUP:WARMUP + MEASURED]:
            t0 = time.perf_counter()

            out, _, state = model(
                x, previous_states=state
            )

            samples.append(
                (time.perf_counter() - t0) * 1000
            )

        end = time.perf_counter()

        wait_for_sample(monitor, end)

    finally:
        monitor.stop()

    assert torch.isfinite(out).all()
    assert len(samples) == MEASURED

    duration = end - start

    energy, sample_count, max_gap = integrate(
        monitor.rows, start, end, "total_W"
    )

    core_energy, _, _ = integrate(
        monitor.rows, start, end, "VDD_CORE"
    )

    thermal_end = thermal()
    throttle_end = throttled()

    result = {
        "variant": variant,
        "trial": trial_id,
        "order": order,
        "frames": len(samples),
        "attention_tokens_per_frame": tokens,
        "duration_s": duration,
        "median_ms": statistics.median(samples),
        "mean_ms": statistics.mean(samples),
        "sd_ms": statistics.stdev(samples),
        "p95_ms": float(np.percentile(samples, 95)),
        "fps": len(samples) / duration,
        "mean_power_W": energy / duration,
        "energy_total_J": energy,
        "energy_frame_J": energy / len(samples),
        "energy_token_uJ":
            energy * 1e6 / (len(samples) * tokens),
        "core_power_W": core_energy / duration,
        "core_energy_total_J": core_energy,
        "core_energy_frame_J":
            core_energy / len(samples),
        "core_energy_token_uJ":
            core_energy * 1e6 / (len(samples) * tokens),
        "power_samples": sample_count,
        "max_sample_gap_s": max_gap,
        "temp_start_mC": thermal_start[0],
        "temp_end_mC": thermal_end[0],
        "freq_start_kHz": thermal_start[1],
        "freq_end_kHz": thermal_end[1],
        "governor_start": thermal_start[2],
        "governor_end": thermal_end[2],
        "throttled_start": throttle_start,
        "throttled_end": throttle_end
    }

    prefix = f"trial_{trial_id}_{variant}"

    save_csv(
        OUT / f"{prefix}_power.csv",
        [
            {**r, "time_s": r["time_s"] - start}
            for r in monitor.rows
        ]
    )

    save_csv(
        OUT / f"{prefix}_latency.csv",
        [
            {"frame": i + 1, "latency_ms": value}
            for i, value in enumerate(samples)
        ]
    )

    print(f"Median latency: {result['median_ms']:.3f} ms")
    print(f"Mean power:     {result['mean_power_W']:.4f} W")
    print(f"Energy/frame:   {result['energy_frame_J']:.4f} J")
    print(f"Energy/token:   {result['energy_token_uJ']:.3f} uJ")
    print(f"Core power:     {result['core_power_W']:.4f} W")
    print(f"Power samples:  {sample_count}")
    print(f"Max sample gap: {max_gap:.4f} s")
    print("Final thermal:", thermal_end)
    print("Throttling:", throttle_end, flush=True)

    if max_gap > 0.4:
        print("WARNING: Large power sampling gap", flush=True)

    if throttle_end != "throttled=0x0":
        print("WARNING: Throttling flags detected", flush=True)

    return result


print("\n===== SPARSE RVT-T ENERGY BENCHMARK =====")
print("PyTorch:", torch.__version__)
print("CPU threads:", torch.get_num_threads())
print("Trials/configuration:", TRIALS)
print("Sampling frequency: 5 Hz")
print("Initial throttling:", throttled())

assert len(frames) >= WARMUP + MEASURED

results = []
rng = random.Random(42)

with torch.inference_mode():

    token_counts = verify_token_counts()

    idle_before = measure_idle("before")

    for trial_id in range(1, TRIALS + 1):
        order = rng.sample(variants, len(variants))

        for position, variant in enumerate(order, 1):

            result = run_trial(
                variant,
                trial_id,
                position,
                token_counts[variant]
            )

            results.append(result)

            # Preserve completed measurements even
            # if the experiment is interrupted.
            save_csv(
                OUT / "energy_trials_raw.csv",
                results
            )

    idle_after = measure_idle("after")


# Use the mean of the two measured idle baselines.
idle = {
    key: (idle_before[key] + idle_after[key]) / 2
    for key in RAILS
}

for row in results:
    duration = row["duration_s"]
    n = row["frames"]
    tokens = row["attention_tokens_per_frame"]

    net = (
        row["energy_total_J"] -
        idle["total_W"] * duration
    )

    core_net = (
        row["core_energy_total_J"] -
        idle["VDD_CORE"] * duration
    )

    row.update({
        "idle_power_W": idle["total_W"],
        "idle_core_power_W": idle["VDD_CORE"],
        "net_energy_frame_J": net / n,
        "net_energy_token_uJ": net * 1e6 / (n * tokens),
        "net_core_energy_frame_J": core_net / n,
        "net_core_energy_token_uJ":
            core_net * 1e6 / (n * tokens)
    })

save_csv(OUT / "energy_interleaved.csv", results)

metadata = {
    "run_id": RUN_ID,
    "pytorch": torch.__version__,
    "threads": torch.get_num_threads(),
    "sampling_hz": 5,
    "warmup_frames": WARMUP,
    "measured_frames": MEASURED,
    "trials_per_variant": TRIALS,
    "random_seed": 42,
    "idle_before_W": idle_before,
    "idle_after_W": idle_after,
    "idle_used_W": idle,
    "attention_tokens_per_frame": token_counts,
    "final_throttling": throttled()
}

(OUT / "metadata.json").write_text(
    json.dumps(metadata, indent=2)
)

summary = []

metrics = [
    "median_ms",
    "mean_power_W",
    "energy_frame_J",
    "net_energy_frame_J",
    "energy_token_uJ",
    "net_energy_token_uJ",
    "core_power_W",
    "core_energy_frame_J",
    "core_energy_token_uJ",
    "net_core_energy_frame_J",
    "net_core_energy_token_uJ"
]

print("\n===== FINAL ENERGY RESULTS =====")

for variant in variants:
    rows = [
        r for r in results
        if r["variant"] == variant
    ]

    assert len(rows) == TRIALS

    record = {
        "variant": variant,
        "trials": len(rows),
        "attention_tokens_per_frame":
            token_counts[variant]
    }

    for metric in metrics:
        values = [r[metric] for r in rows]

        record[f"{metric}_mean"] = statistics.mean(values)
        record[f"{metric}_sd"] = statistics.stdev(values)
        record[f"{metric}_median"] = statistics.median(values)

    summary.append(record)

    print(
        variant,
        f"power={record['mean_power_W_mean']:.4f} W",
        f"energy/frame={record['energy_frame_J_mean']:.4f} J",
        f"energy/token={record['energy_token_uJ_mean']:.3f} uJ",
        f"net/frame={record['net_energy_frame_J_mean']:.4f} J",
        flush=True
    )

save_csv(OUT / "energy_summary.csv", summary)

print("\nIdle before:", idle_before)
print("Idle after:", idle_after)
print("Idle used:", idle)
print("Final throttling:", throttled())
print("Results saved to:", OUT)
print("Benchmark completed successfully.")
