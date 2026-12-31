#!/usr/bin/env python3
"""Controlled benchmark runner for Lab 05 (Tasks A, B, and C).

Executes 1 warm-up round followed by 6 randomized measured rounds for:
- Task A: V0, V1, V2, V3, V4(p=1) at N=M=L=1024
- Task B: V1 and V3 across N in {128, 256, 512, 1024, 2048}
- Task C: V4 at N=M=L=1024 across p in {1, 2, 4, 8, 16, 32}

Preserves verbatim raw stdout for every trial, records timestamped memory/swap/load
evidence before and after each trial and each series, verifies 'Result - correct'
on every trial, and writes results/raw_measurements.csv and results/measured_trials.csv.
"""

import csv
import datetime
import os
import random
import re
import socket
import subprocess
import sys
import time
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent.parent
BUILD_DIR = LAB_DIR / "build"
RESULTS_DIR = LAB_DIR / "results"
RAW_OUT_DIR = RESULTS_DIR / "raw_outputs"
LOAD_LOG_DIR = RESULTS_DIR / "load_logs"

RAW_OUT_DIR.mkdir(parents=True, exist_ok=True)
LOAD_LOG_DIR.mkdir(parents=True, exist_ok=True)

HOST = socket.gethostname()
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
RANDOM_SEED = 202605
NUM_MEASURED_ROUNDS = 6


def now_iso() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def read_meminfo() -> dict:
    info = {}
    with open("/proc/meminfo", "r", encoding="utf-8") as f:
        for line in f:
            parts = line.split(":")
            if len(parts) == 2:
                key = parts[0].strip()
                val_tokens = parts[1].strip().split()
                if val_tokens:
                    try:
                        info[key] = int(val_tokens[0])
                    except ValueError:
                        pass
    return info


def read_loadavg_1m() -> str:
    with open("/proc/loadavg", "r", encoding="utf-8") as f:
        return f.read().strip().split()[0]


def top_non_bench_proc() -> tuple[str, float]:
    """Return ('comm:pct%', pct) of highest-CPU non-benchmark process."""
    try:
        out = subprocess.check_output(
            ["ps", "-eo", "pcpu,comm", "--no-headers", "--sort=-pcpu"],
            text=True,
            timeout=5,
        )
        for line in out.splitlines():
            parts = line.strip().split(None, 1)
            if len(parts) != 2:
                continue
            pcpu_s, comm = parts
            if comm.startswith("lab05_") or comm in ("ps", "python3"):
                continue
            try:
                pcpu = float(pcpu_s)
            except ValueError:
                continue
            return f"{comm}:{pcpu:.1f}%", pcpu
    except Exception:
        pass
    return "unknown:0.0%", 0.0


def save_series_snapshot(task_name: str, phase: str) -> None:
    out_path = LOAD_LOG_DIR / f"{task_name}_{phase}_series.txt"
    blocks = []
    blocks.append(f"=== {task_name} {phase} snapshot at {now_iso()} ===\n")
    for label, cmd in [
        ("loadavg", ["cat", "/proc/loadavg"]),
        ("meminfo_key", ["grep", "-E", "^(MemTotal|MemFree|MemAvailable|Buffers|Cached|SwapTotal|SwapFree):", "/proc/meminfo"]),
        ("swapon", ["swapon", "--show"]),
        ("cpufreq_cpu0", ["bash", "-c", "for f in scaling_driver scaling_governor energy_performance_preference scaling_cur_freq; do p=/sys/devices/system/cpu/cpu0/cpufreq/$f; [ -r $p ] && echo \"$f: $(cat $p)\"; done; [ -r /sys/devices/system/cpu/cpufreq/boost ] && echo \"boost: $(cat /sys/devices/system/cpu/cpufreq/boost)\""]),
        ("top_batch", ["bash", "-c", "top -b -n 1 | head -n 25"]),
    ]:
        blocks.append(f"--- {label} ---\n")
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
            blocks.append(res.stdout)
            if res.stderr:
                blocks.append(res.stderr)
        except Exception as exc:
            blocks.append(f"error: {exc}\n")
        blocks.append("\n")
    out_path.write_text("".join(blocks), encoding="utf-8")


def parse_lab05_output(raw_text: str) -> dict:
    clean = ANSI_RE.sub("", raw_text)
    m_res = re.search(r"Result\s*-\s*(correct|error)", clean)
    m_time = re.search(r"The matMul\(\) function executed in\s+([0-9eE.+-]+)\s+\[s\]", clean)
    m_ops = re.search(r"Executed\s+([0-9eE.+-]+)\s+billion operations", clean)
    m_eff = re.search(r"Efficiency\s+([0-9eE.+-]+)\s+\[Gflop/s\]", clean)
    m_size = re.search(r"Size:\s+(\d+)x(\d+)x(\d+)", clean)
    if not (m_res and m_time and m_ops and m_eff and m_size):
        raise RuntimeError(f"Failed to parse lab05 output:\n{clean}")
    return {
        "correctness": m_res.group(1),
        "matmul_time_str": m_time.group(1),
        "matmul_time_s": float(m_time.group(1)),
        "billion_ops_str": m_ops.group(1),
        "printed_gflops_str": m_eff.group(1),
        "N": int(m_size.group(1)),
        "M": int(m_size.group(2)),
        "L": int(m_size.group(3)),
    }


def run_trial(trial_id: int, task: str, round_num: int, order_in_round: int, is_warmup: int, cfg: dict) -> dict:
    env = os.environ.copy()
    if cfg["requested_threads"] != "NA":
        env["OMP_NUM_THREADS"] = str(cfg["requested_threads"])
        env["OMP_DYNAMIC"] = "FALSE"
    else:
        env.pop("OMP_NUM_THREADS", None)
        env.pop("OMP_DYNAMIC", None)

    mem_pre = read_meminfo()
    load_pre = read_loadavg_1m()
    ts = now_iso()

    t0 = time.perf_counter()
    proc = subprocess.run(
        [str(cfg["binary"])],
        cwd=str(LAB_DIR),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    wall_s = time.perf_counter() - t0

    mem_post = read_meminfo()
    top_proc_str, top_proc_cpu = top_non_bench_proc()

    raw_out_path = RAW_OUT_DIR / f"trial_{trial_id:04d}.txt"
    raw_out_path.write_text(proc.stdout + ("\n--- STDERR ---\n" + proc.stderr if proc.stderr else ""), encoding="utf-8")

    if proc.returncode != 0:
        raise RuntimeError(f"Trial {trial_id} failed with exit code {proc.returncode}: {proc.stderr}")

    parsed = parse_lab05_output(proc.stdout)
    if parsed["correctness"] != "correct":
        raise RuntimeError(f"VALIDATION FAILED on trial {trial_id} ({cfg['variant']}, N={cfg['N']})!")

    swap_drop_kb = mem_pre.get("SwapFree", 0) - mem_post.get("SwapFree", 0)
    mem_avail_kb = mem_post.get("MemAvailable", 0)
    cached_kb = mem_post.get("Cached", 0)
    swap_free_kb = mem_post.get("SwapFree", 0)

    env_disturbance_reasons = []
    if swap_drop_kb > 10240:
        env_disturbance_reasons.append(f"swap_drop_kb={swap_drop_kb}")
    if mem_avail_kb < 524288:
        env_disturbance_reasons.append(f"low_mem_kb={mem_avail_kb}")
    if top_proc_cpu > 25.0:
        env_disturbance_reasons.append(f"ext_cpu={top_proc_str}")

    return {
        "trial_id": trial_id,
        "task": task,
        "timestamp_iso": ts,
        "round": round_num,
        "order_in_round": order_in_round,
        "host": HOST,
        "source_file": cfg["source_file"],
        "binary_id": cfg["binary_id"],
        "build_cmd": cfg["build_cmd"],
        "variant": cfg["variant"],
        "N": parsed["N"],
        "M": parsed["M"],
        "L": parsed["L"],
        "compiler_flags": cfg["compiler_flags"],
        "requested_threads": cfg["requested_threads"],
        "omp_dynamic": "FALSE" if cfg["requested_threads"] != "NA" else "NA",
        "is_warmup": is_warmup,
        "matmul_time_s": parsed["matmul_time_str"],
        "wall_exec_time_s": f"{wall_s:.6f}",
        "billion_ops": parsed["billion_ops_str"],
        "printed_gflops": parsed["printed_gflops_str"],
        "correctness": parsed["correctness"],
        "loadavg_1m": load_pre,
        "mem_available_kb": mem_avail_kb,
        "swap_free_kb": swap_free_kb,
        "swap_drop_kb": swap_drop_kb,
        "cached_kb": cached_kb,
        "top_cpu_proc": top_proc_str,
        "env_disturbance_evidence": ";".join(env_disturbance_reasons) if env_disturbance_reasons else "none",
        "raw_output_file": str(raw_out_path.relative_to(LAB_DIR)),
    }


def main() -> None:
    rng = random.Random(RANDOM_SEED)
    rows = []
    trial_id = 0

    # --- Task A: V0, V1, V2, V3, V4(p=1) at N=1024 ---
    task_a_cfgs = [
        {
            "variant": "V0",
            "source_file": "src/lab05_v0.cpp",
            "binary_id": "build/lab05_v0",
            "binary": BUILD_DIR / "lab05_v0",
            "compiler_flags": "-W -Wall -pedantic -pipe -O0",
            "build_cmd": "g++ src/lab05_v0.cpp -o build/lab05_v0 -W -Wall -pedantic -pipe -O0",
            "requested_threads": "NA",
            "N": 1024,
        },
        {
            "variant": "V1",
            "source_file": "src/lab05_v0.cpp",
            "binary_id": "build/lab05_v1",
            "binary": BUILD_DIR / "lab05_v1",
            "compiler_flags": "-W -Wall -pedantic -pipe -O3",
            "build_cmd": "g++ src/lab05_v0.cpp -o build/lab05_v1 -W -Wall -pedantic -pipe -O3",
            "requested_threads": "NA",
            "N": 1024,
        },
        {
            "variant": "V2",
            "source_file": "src/lab05_v2.cpp",
            "binary_id": "build/lab05_v2",
            "binary": BUILD_DIR / "lab05_v2",
            "compiler_flags": "-W -Wall -pedantic -pipe -O3",
            "build_cmd": "g++ src/lab05_v2.cpp -o build/lab05_v2 -W -Wall -pedantic -pipe -O3",
            "requested_threads": "NA",
            "N": 1024,
        },
        {
            "variant": "V3",
            "source_file": "src/lab05_v3.cpp",
            "binary_id": "build/lab05_v3",
            "binary": BUILD_DIR / "lab05_v3",
            "compiler_flags": "-W -Wall -pedantic -pipe -O3",
            "build_cmd": "g++ src/lab05_v3.cpp -o build/lab05_v3 -W -Wall -pedantic -pipe -O3",
            "requested_threads": "NA",
            "N": 1024,
        },
        {
            "variant": "V4",
            "source_file": "src/lab05_v4.cpp",
            "binary_id": "build/lab05_v4",
            "binary": BUILD_DIR / "lab05_v4",
            "compiler_flags": "-W -Wall -pedantic -pipe -O3 -fopenmp",
            "build_cmd": "g++ src/lab05_v4.cpp -o build/lab05_v4 -W -Wall -pedantic -pipe -O3 -fopenmp",
            "requested_threads": 1,
            "N": 1024,
        },
    ]

    # --- Task B: V1 and V3 across N in {128, 256, 512, 1024, 2048} ---
    task_b_cfgs = []
    for size in [128, 256, 512, 1024, 2048]:
        for var, tag in [("V1", "v1"), ("V3", "v3")]:
            src_rel = f"src/size_sweep/lab05_{tag}_n{size}.cpp"
            bin_rel = f"build/size_sweep/lab05_{tag}_n{size}"
            task_b_cfgs.append(
                {
                    "variant": var,
                    "source_file": src_rel,
                    "binary_id": bin_rel,
                    "binary": LAB_DIR / bin_rel,
                    "compiler_flags": "-W -Wall -pedantic -pipe -O3",
                    "build_cmd": f"g++ {src_rel} -o {bin_rel} -W -Wall -pedantic -pipe -O3",
                    "requested_threads": "NA",
                    "N": size,
                }
            )

    # --- Task C: V4 at N=1024 across p in {1, 2, 4, 8, 16, 32} ---
    task_c_cfgs = []
    for p in [1, 2, 4, 8, 16, 32]:
        task_c_cfgs.append(
            {
                "variant": "V4",
                "source_file": "src/lab05_v4.cpp",
                "binary_id": "build/lab05_v4",
                "binary": BUILD_DIR / "lab05_v4",
                "compiler_flags": "-W -Wall -pedantic -pipe -O3 -fopenmp",
                "build_cmd": "g++ src/lab05_v4.cpp -o build/lab05_v4 -W -Wall -pedantic -pipe -O3 -fopenmp",
                "requested_threads": p,
                "N": 1024,
            }
        )

    for task_name, cfgs in [("Task_A", task_a_cfgs), ("Task_B", task_b_cfgs), ("Task_C", task_c_cfgs)]:
        print(f"=== Starting {task_name} ({len(cfgs)} configs x (1 warmup + {NUM_MEASURED_ROUNDS} rounds)) ===", flush=True)
        save_series_snapshot(task_name, "pre")
        for round_num in range(0, NUM_MEASURED_ROUNDS + 1):
            is_warmup = 1 if round_num == 0 else 0
            order_cfgs = list(cfgs)
            if not is_warmup:
                rng.shuffle(order_cfgs)
            for idx, cfg in enumerate(order_cfgs, start=1):
                trial_id += 1
                row = run_trial(trial_id, task_name, round_num, idx, is_warmup, cfg)
                rows.append(row)
                tag_w = "WARMUP" if is_warmup else f"R{round_num}.{idx}"
                print(
                    f"[{task_name} {tag_w}] id={trial_id:03d} {row['variant']} N={row['N']} p={row['requested_threads']} "
                    f"t={row['matmul_time_s']}s ({row['printed_gflops']} Gflop/s) {row['correctness']} "
                    f"load={row['loadavg_1m']} ext={row['top_cpu_proc']}",
                    flush=True,
                )
        save_series_snapshot(task_name, "post")
        print(f"=== Finished {task_name} ===", flush=True)

    fieldnames = list(rows[0].keys())
    raw_csv = RESULTS_DIR / "raw_measurements.csv"
    with open(raw_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    meas_csv = RESULTS_DIR / "measured_trials.csv"
    with open(meas_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows([r for r in rows if r["is_warmup"] == 0])

    print(f"All experiments complete: {len(rows)} total rows ({sum(1 for r in rows if r['is_warmup']==0)} measured).", flush=True)


if __name__ == "__main__":
    main()
