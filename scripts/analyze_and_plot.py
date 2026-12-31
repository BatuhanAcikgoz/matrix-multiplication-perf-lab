#!/usr/bin/env python3
"""Statistical analysis, sensitivity check, and publication-grade IEEE vector PDF plots for Lab 05."""

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LAB_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = LAB_DIR / "results"
FIG_DIR = LAB_DIR / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

MEAS_CSV = RESULTS_DIR / "measured_trials.csv"
RAW_CSV = RESULTS_DIR / "raw_measurements.csv"


def load_csv(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def calc_stats(times: list[float], N: int, M: int, L: int) -> dict:
    arr = np.array(times, dtype=float)
    n = len(arr)
    sorted_vals = np.sort(arr)
    med = float(np.median(sorted_vals))
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if n >= 2 else 0.0
    cv = (100.0 * sd / mean) if mean > 0 else 0.0
    mad = float(np.median(np.abs(arr - med)))
    F = 2.0 * N * M * L
    p_med = F / (med * 1e9)
    p_mean = F / (mean * 1e9)
    p_avg_recip = float(np.mean(F / (arr * 1e9)))
    return {
        "n": n,
        "raw_times_s": [float(x) for x in times],
        "sorted_times_s": [float(x) for x in sorted_vals],
        "min_s": float(sorted_vals[0]),
        "max_s": float(sorted_vals[-1]),
        "median_s": med,
        "mean_s": mean,
        "sd_s": sd,
        "cv_pct": cv,
        "mad_s": mad,
        "flops": F,
        "gflops_from_median": p_med,
        "gflops_from_mean": p_mean,
        "gflops_avg_of_reciprocals": p_avg_recip,
    }


def main() -> None:
    meas_rows = load_csv(MEAS_CSV)
    raw_rows = load_csv(RAW_CSV)

    # Verify all rows passed validation
    all_correct = all(r["correctness"] == "correct" for r in raw_rows)
    if not all_correct:
        raise RuntimeError("Found a non-correct trial in raw_measurements.csv!")

    # Group measured rows
    groups = defaultdict(list)
    for r in meas_rows:
        key = (r["task"], r["variant"], int(r["N"]), r["requested_threads"])
        groups[key].append(r)

    summary = {
        "total_rows_raw": len(raw_rows),
        "total_rows_measured": len(meas_rows),
        "all_correct": all_correct,
        "task_a": {},
        "task_b": {},
        "task_c": {},
        "disturbance_and_sensitivity": {},
    }

    # --- Task A ---
    task_a_order = [
        ("V0", "NA"),
        ("V1", "NA"),
        ("V2", "NA"),
        ("V3", "NA"),
        ("V4", "1"),
    ]
    for var, p in task_a_order:
        rows = groups[("Task_A", var, 1024, p)]
        times = [float(r["matmul_time_s"]) for r in rows]
        st = calc_stats(times, 1024, 1024, 1024)
        st["variant"] = var
        st["requested_threads"] = p
        st["trial_ids"] = [int(r["trial_id"]) for r in rows]
        st["env_evidence"] = [r["env_disturbance_evidence"] for r in rows]
        label = f"{var}" if p == "NA" else f"{var}_p{p}"
        summary["task_a"][label] = st

    t_v0 = summary["task_a"]["V0"]["median_s"]
    for label, st in summary["task_a"].items():
        st["speedup_vs_v0"] = t_v0 / st["median_s"]

    # Incremental speedups in Task A
    summary["task_a_incremental"] = {
        "V1_over_V0": summary["task_a"]["V0"]["median_s"] / summary["task_a"]["V1"]["median_s"],
        "V2_over_V1": summary["task_a"]["V1"]["median_s"] / summary["task_a"]["V2"]["median_s"],
        "V3_over_V2": summary["task_a"]["V2"]["median_s"] / summary["task_a"]["V3"]["median_s"],
        "V4p1_over_V3": summary["task_a"]["V3"]["median_s"] / summary["task_a"]["V4_p1"]["median_s"],
    }

    # --- Task B ---
    sizes = [128, 256, 512, 1024, 2048]
    for size in sizes:
        for var in ["V1", "V3"]:
            rows = groups[("Task_B", var, size, "NA")]
            times = [float(r["matmul_time_s"]) for r in rows]
            st = calc_stats(times, size, size, size)
            st["variant"] = var
            st["N"] = size
            st["storage_3mat_bytes"] = 24 * size * size
            st["storage_4mat_bytes"] = 32 * size * size
            st["trial_ids"] = [int(r["trial_id"]) for r in rows]
            summary["task_b"][f"{var}_N{size}"] = st
        s_v3_v1 = summary["task_b"][f"V1_N{size}"]["median_s"] / summary["task_b"][f"V3_N{size}"]["median_s"]
        summary["task_b"][f"V3_N{size}"]["speedup_over_v1"] = s_v3_v1

    # --- Task C ---
    threads_list = [1, 2, 4, 8, 16, 32]
    for p in threads_list:
        rows = groups[("Task_C", "V4", 1024, str(p))]
        times = [float(r["matmul_time_s"]) for r in rows]
        st = calc_stats(times, 1024, 1024, 1024)
        st["variant"] = "V4"
        st["p"] = p
        st["trial_ids"] = [int(r["trial_id"]) for r in rows]
        st["env_evidence"] = [r["env_disturbance_evidence"] for r in rows]
        summary["task_c"][f"p{p}"] = st

    t_v4_1 = summary["task_c"]["p1"]["median_s"]
    for p in threads_list:
        st = summary["task_c"][f"p{p}"]
        sp = t_v4_1 / st["median_s"]
        ep = (sp / p) * 100.0
        st["speedup_sp"] = sp
        st["efficiency_ep_pct"] = ep

    # --- Task D: Disturbance & Sensitivity Analysis at N=1024 ---
    # Evaluate pre-declared evidence-based exclusion rule on ALL N=1024 measured groups
    disturbed_details = []
    for (task, var, N, p), rows in groups.items():
        if N != 1024:
            continue
        times = [float(r["matmul_time_s"]) for r in rows]
        med = float(np.median(times))
        mad = float(np.median(np.abs(np.array(times) - med)))
        for r in rows:
            ti = float(r["matmul_time_s"])
            stat_flag = (ti > med + 3.0 * mad) and ((ti - med) / med > 0.10)
            env_flag = (r["env_disturbance_evidence"] != "none")
            if stat_flag and env_flag:
                disturbed_details.append({
                    "trial_id": int(r["trial_id"]),
                    "task": task,
                    "variant": var,
                    "p": p,
                    "time_s": ti,
                    "group_median_s": med,
                    "group_mad_s": mad,
                    "env_evidence": r["env_disturbance_evidence"],
                })

    # Choose target N=1024 configuration for sensitivity table:
    # If any group had a rule-excluded trial, pick the first such group; otherwise pick highest-CV N=1024 group in Task A/C
    if disturbed_details:
        d0 = disturbed_details[0]
        target_key = (d0["task"], d0["variant"], 1024, d0["p"])
        excl_ids = {d["trial_id"] for d in disturbed_details if (d["task"], d["variant"], 1024, d["p"]) == target_key}
        rule_triggered = True
    else:
        # Pick highest CV among Task A & Task C N=1024 groups
        best_cv = -1.0
        target_key = None
        for (task, var, N, p), rows in groups.items():
            if N == 1024 and task in ("Task_A", "Task_C"):
                st = calc_stats([float(r["matmul_time_s"]) for r in rows], 1024, 1024, 1024)
                if st["cv_pct"] > best_cv:
                    best_cv = st["cv_pct"]
                    target_key = (task, var, N, p)
        excl_ids = set()
        rule_triggered = False

    t_rows = groups[target_key]
    all_times = [float(r["matmul_time_s"]) for r in t_rows]
    st_all = calc_stats(all_times, 1024, 1024, 1024)

    if rule_triggered:
        filt_times = [float(r["matmul_time_s"]) for r in t_rows if int(r["trial_id"]) not in excl_ids]
        st_filt = calc_stats(filt_times, 1024, 1024, 1024)
    else:
        st_filt = st_all

    # Also compute a clearly labeled hypothetical leave-max-out check on highest-CV Task A config (V2 or V1)
    best_a_label = max(summary["task_a"].keys(), key=lambda k: summary["task_a"][k]["cv_pct"])
    a_times = summary["task_a"][best_a_label]["raw_times_s"]
    a_all = calc_stats(a_times, 1024, 1024, 1024)
    a_no_max = sorted(a_times)[:-1]
    a_lmo = calc_stats(a_no_max, 1024, 1024, 1024)

    def pct_chg(filt_v: float, all_v: float) -> float:
        return 100.0 * (filt_v - all_v) / all_v if all_v != 0 else 0.0

    summary["disturbance_and_sensitivity"] = {
        "rule_triggered": rule_triggered,
        "rule_excluded_trials": disturbed_details,
        "primary_target": {
            "task": target_key[0],
            "variant": target_key[1],
            "N": target_key[2],
            "p": target_key[3],
            "excluded_trial_ids": sorted(list(excl_ids)),
            "all": st_all,
            "filtered": st_filt,
            "pct_change_vs_all": {
                "median_s": pct_chg(st_filt["median_s"], st_all["median_s"]),
                "mean_s": pct_chg(st_filt["mean_s"], st_all["mean_s"]),
                "sd_s": pct_chg(st_filt["sd_s"], st_all["sd_s"]),
                "cv_pct": pct_chg(st_filt["cv_pct"], st_all["cv_pct"]),
                "gflops_from_median": pct_chg(st_filt["gflops_from_median"], st_all["gflops_from_median"]),
            },
        },
        "leave_max_out_task_a_highest_cv": {
            "label": best_a_label,
            "all": a_all,
            "leave_max_out": a_lmo,
            "pct_change_vs_all": {
                "median_s": pct_chg(a_lmo["median_s"], a_all["median_s"]),
                "mean_s": pct_chg(a_lmo["mean_s"], a_all["mean_s"]),
                "sd_s": pct_chg(a_lmo["sd_s"], a_all["sd_s"]),
                "cv_pct": pct_chg(a_lmo["cv_pct"], a_all["cv_pct"]),
                "gflops_from_median": pct_chg(a_lmo["gflops_from_median"], a_all["gflops_from_median"]),
            },
        },
    }

    with open(RESULTS_DIR / "summary_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Write human-readable markdown tables
    md = []
    md.append("# Lab 05 Statistical Summary Tables\n")
    md.append("Primary timing statistic: **Median** (`n = 6` valid measured trials after 1 warm-up). Headline `P = F / (t_med * 10^9)`.\n")

    md.append("## Task A — Variant Comparison at N = M = L = 1024 (Baseline: V0)\n")
    md.append("| Variant / p | Size | n | Min [s] | Max [s] | Median [s] | Mean ± SD [s] | CV [%] | P [GFLOP/s] | Speedup |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for label in ["V0", "V1", "V2", "V3", "V4_p1"]:
        st = summary["task_a"][label]
        disp = "V4 / 1" if label == "V4_p1" else label
        md.append(
            f"| {disp} | 1024^3 | {st['n']} | {st['min_s']:.6f} | {st['max_s']:.6f} | "
            f"{st['median_s']:.6f} | {st['mean_s']:.6f} ± {st['sd_s']:.6f} | {st['cv_pct']:.2f} | "
            f"{st['gflops_from_median']:.4f} | {st['speedup_vs_v0']:.2f}x |"
        )

    md.append("\n## Task B — Matrix Size Sweep (V1 vs V3, -O3)\n")
    md.append("| Variant | Size | 24N^2 [MiB] | n | Min [s] | Max [s] | Median [s] | Mean ± SD [s] | CV [%] | P [GFLOP/s] | V3/V1 Speedup |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for size in sizes:
        for var in ["V1", "V3"]:
            st = summary["task_b"][f"{var}_N{size}"]
            sp_str = f"{st['speedup_over_v1']:.2f}x" if var == "V3" else "1.00x"
            md.append(
                f"| {var} | {size}^3 | {st['storage_3mat_bytes']/1048576:.2f} | {st['n']} | "
                f"{st['min_s']:.6f} | {st['max_s']:.6f} | {st['median_s']:.6f} | "
                f"{st['mean_s']:.6f} ± {st['sd_s']:.6f} | {st['cv_pct']:.2f} | "
                f"{st['gflops_from_median']:.4f} | {sp_str} |"
            )

    md.append("\n## Task C — OpenMP Thread Scaling (V4 at N = 1024, Baseline: V4 / p=1)\n")
    md.append("| Threads p | n | Min [s] | Max [s] | Median [s] | Mean ± SD [s] | CV [%] | P [GFLOP/s] | Sp | Ep [%] |")
    md.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for p in threads_list:
        st = summary["task_c"][f"p{p}"]
        md.append(
            f"| {p} | {st['n']} | {st['min_s']:.6f} | {st['max_s']:.6f} | {st['median_s']:.6f} | "
            f"{st['mean_s']:.6f} ± {st['sd_s']:.6f} | {st['cv_pct']:.2f} | "
            f"{st['gflops_from_median']:.4f} | {st['speedup_sp']:.2f}x | {st['efficiency_ep_pct']:.2f} |"
        )

    md.append("\n## Task D — Disturbance & Sensitivity Analysis (N = 1024)\n")
    ds = summary["disturbance_and_sensitivity"]
    md.append(f"- Evidence-based rule triggered: **{ds['rule_triggered']}** ({len(ds['rule_excluded_trials'])} trial(s) flagged)\n")
    pt = ds["primary_target"]
    md.append(f"- Target config: `{pt['task']} / {pt['variant']} (N={pt['N']}, p={pt['p']})`, excluded IDs: `{pt['excluded_trial_ids']}`")
    for k, v in pt["pct_change_vs_all"].items():
        md.append(f"  - `{k}`: all={pt['all'][k]:.6f}, filtered={pt['filtered'][k]:.6f}, change={v:+.2f}% (denom: statistic_all)")

    (RESULTS_DIR / "summary_tables.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # =====================================================================
    # PLOTTING (IEEE-style clean vector PDFs)
    # =====================================================================
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.5,
        "axes.titlesize": 10,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    C_NAVY = "#1A365D"
    C_TEAL = "#2B6CB0"
    C_CORAL = "#C53030"
    C_GREEN = "#2F855A"
    C_GRAY = "#4A5568"
    C_GOLD = "#B7791F"

    # --- Fig 1: Variant Comparison at N=1024 ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.6))
    labels_a = ["V0\n(-O0)", "V1\n(-O3)", "V2\n(i-k-j)", "V3\n(Manual)", "V4\n(p=1)"]
    keys_a = ["V0", "V1", "V2", "V3", "V4_p1"]
    meds_a = [summary["task_a"][k]["median_s"] for k in keys_a]
    x_pos = np.arange(len(labels_a))
    colors_a = [C_CORAL, C_GOLD, C_TEAL, C_NAVY, C_GREEN]

    ax1.bar(x_pos, meds_a, width=0.58, color=colors_a, alpha=0.82, edgecolor="black", linewidth=0.6, zorder=2)
    for i, k in enumerate(keys_a):
        pts = summary["task_a"][k]["raw_times_s"]
        jitter = np.linspace(-0.14, 0.14, len(pts))
        ax1.scatter(np.full(len(pts), i) + jitter, pts, color="black", s=14, zorder=4, label="Individual trials (n=6)" if i == 0 else None)
        ax1.text(i, meds_a[i] * 1.28, f"{meds_a[i]:.3f} s", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax1.set_yscale("log")
    ax1.set_ylim(0.08, 55.0)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(labels_a)
    ax1.set_ylabel("Kernel Runtime [s] (log scale)")
    ax1.set_title("(a) All Variants at N = 1024 (Median + Raw Trials)")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.9)

    # Panel (b): Zoom on V2, V3, V4(p=1)
    zoom_keys = ["V2", "V3", "V4_p1"]
    zoom_labels = ["V2\n(i-k-j, -O3)", "V3\n(const+Aik+unroll)", "V4 (p=1)\n(OpenMP 1 thr)"]
    zx = np.arange(len(zoom_keys))
    z_means = [summary["task_a"][k]["mean_s"] for k in zoom_keys]
    z_sds = [summary["task_a"][k]["sd_s"] for k in zoom_keys]
    z_meds = [summary["task_a"][k]["median_s"] for k in zoom_keys]
    z_gflops = [summary["task_a"][k]["gflops_from_median"] for k in zoom_keys]

    ax2.bar(zx, z_means, yerr=z_sds, capsize=4, width=0.52, color=[C_TEAL, C_NAVY, C_GREEN],
            alpha=0.78, edgecolor="black", linewidth=0.6, error_kw={"elinewidth": 1.1, "ecolor": "black"}, zorder=2, label="Mean ± SD")
    ax2.scatter(zx, z_meds, marker="D", s=34, color="white", edgecolor="black", linewidth=1.0, zorder=5, label="Median")
    for i, k in enumerate(zoom_keys):
        pts = summary["task_a"][k]["raw_times_s"]
        jitter = np.linspace(-0.14, 0.14, len(pts))
        ax2.scatter(np.full(len(pts), i) + jitter, pts, color="black", s=13, alpha=0.85, zorder=4)
        ax2.text(i, max(pts) + 0.012, f"{z_gflops[i]:.2f} GFLOP/s", ha="center", va="bottom", fontsize=8, fontweight="bold", color=C_NAVY)
    ax2.set_ylim(0.0, max(summary["task_a"]["V2"]["raw_times_s"]) * 1.24)
    ax2.set_xticks(zx)
    ax2.set_xticklabels(zoom_labels)
    ax2.set_ylabel("Kernel Runtime [s] (linear scale)")
    ax2.set_title("(b) Zoom on Fast Variants (Mean ± SD, Median, Rate)")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.9)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_variant_comparison_1024.pdf", bbox_inches="tight")
    plt.close(fig)

    # --- Fig 2: Matrix Size Sweep (Runtime + GFLOP/s) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.7))
    sizes_arr = np.array(sizes, dtype=float)
    v1_meds = np.array([summary["task_b"][f"V1_N{s}"]["median_s"] for s in sizes])
    v3_meds = np.array([summary["task_b"][f"V3_N{s}"]["median_s"] for s in sizes])
    v1_gf = np.array([summary["task_b"][f"V1_N{s}"]["gflops_from_median"] for s in sizes])
    v3_gf = np.array([summary["task_b"][f"V3_N{s}"]["gflops_from_median"] for s in sizes])

    # Panel (a): Runtime vs N (log-log)
    ax1.plot(sizes_arr, v1_meds, "-o", color=C_CORAL, linewidth=1.8, markersize=5.5, label="V1 (i-j-k, -O3)")
    ax1.plot(sizes_arr, v3_meds, "-s", color=C_NAVY, linewidth=1.8, markersize=5.5, label="V3 (i-k-j + manual, -O3)")
    # O(N^3) constant-rate reference line anchored at V3(N=512)
    p_ref = v3_gf[2]
    t_ref = (2.0 * (sizes_arr ** 3)) / (p_ref * 1e9)
    ax1.plot(sizes_arr, t_ref, ":", color=C_GRAY, linewidth=1.2, label=f"Constant-rate ref ({p_ref:.1f} GFLOP/s)")
    # Cache boundaries: 24*N^2 = 1 MiB -> N=209; 24*N^2 = 16 MiB -> N=836; 8*N^2 = 16 MiB -> N=1448
    ax1.axvline(209, color=C_GOLD, linestyle="--", linewidth=0.9, alpha=0.8)
    ax1.axvline(836, color=C_GREEN, linestyle="--", linewidth=0.9, alpha=0.8)
    ax1.text(218, 0.0007, "3 mat = L2\n(1 MiB)", fontsize=7.3, color=C_GOLD)
    ax1.text(870, 0.0007, "3 mat = L3\n(16 MiB)", fontsize=7.3, color=C_GREEN)

    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log")
    ax1.set_xticks(sizes)
    ax1.set_xticklabels([str(s) for s in sizes])
    ax1.set_xlabel("Square Matrix Dimension N (log2 scale)")
    ax1.set_ylabel("Median Kernel Runtime [s] (log scale)")
    ax1.set_title("(a) Runtime Scaling vs. Matrix Size")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.9)

    # Panel (b): GFLOP/s vs N (log2 x-axis)
    ax2.plot(sizes_arr, v1_gf, "-o", color=C_CORAL, linewidth=1.8, markersize=5.5, label="V1 (i-j-k, -O3)")
    ax2.plot(sizes_arr, v3_gf, "-s", color=C_NAVY, linewidth=1.8, markersize=5.5, label="V3 (i-k-j + manual, -O3)")
    for s in sizes:
        pts_v1 = [2.0 * (s**3) / (t * 1e9) for t in summary["task_b"][f"V1_N{s}"]["raw_times_s"]]
        pts_v3 = [2.0 * (s**3) / (t * 1e9) for t in summary["task_b"][f"V3_N{s}"]["raw_times_s"]]
        ax2.scatter(np.full(len(pts_v1), s), pts_v1, color=C_CORAL, s=11, alpha=0.45)
        ax2.scatter(np.full(len(pts_v3), s), pts_v3, color=C_NAVY, s=11, alpha=0.45)
    ax2.axvline(209, color=C_GOLD, linestyle="--", linewidth=0.9, alpha=0.8)
    ax2.axvline(836, color=C_GREEN, linestyle="--", linewidth=0.9, alpha=0.8)
    ax2.axvline(1448, color=C_GRAY, linestyle=":", linewidth=0.9, alpha=0.8)
    ax2.text(218, 0.5, "L2 (1 MiB)", fontsize=7.3, color=C_GOLD)
    ax2.text(865, 0.5, "L3 (3 mat)", fontsize=7.3, color=C_GREEN)
    ax2.text(1490, 2.3, "L3 (1 mat)", fontsize=7.3, color=C_GRAY)

    ax2.set_xscale("log", base=2)
    ax2.set_xticks(sizes)
    ax2.set_xticklabels([str(s) for s in sizes])
    ax2.set_ylim(0, max(v3_gf) * 1.28)
    ax2.set_xlabel("Square Matrix Dimension N (log2 scale)")
    ax2.set_ylabel("Computational Rate P [GFLOP/s]")
    ax2.set_title("(b) Computational Rate vs. Matrix Size")
    ax2.legend(loc="center left", frameon=True, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_size_sweep.pdf", bbox_inches="tight")
    plt.close(fig)

    # --- Fig 3: OpenMP Thread Scaling (V4 at N=1024) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.6))
    p_arr = np.array(threads_list, dtype=float)
    sp_arr = np.array([summary["task_c"][f"p{p}"]["speedup_sp"] for p in threads_list])
    ep_arr = np.array([summary["task_c"][f"p{p}"]["efficiency_ep_pct"] for p in threads_list])

    # Panel (a): Sp vs p
    ax1.plot(p_arr, p_arr, "--", color=C_GRAY, linewidth=1.2, label="Ideal linear (Sp = p)")
    ax1.plot(p_arr, sp_arr, "-o", color=C_NAVY, linewidth=2.0, markersize=6, label="Observed Sp (V4, N=1024)")
    for p, sp in zip(threads_list, sp_arr):
        offset_y = 0.55 if p != 8 else 0.7
        ax1.annotate(f"{sp:.2f}x", (p, sp), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8, fontweight="bold", color=C_NAVY)
    ax1.axvline(8, color=C_GREEN, linestyle=":", linewidth=1.1, label="8 physical cores")
    ax1.axvline(16, color=C_CORAL, linestyle=":", linewidth=1.1, label="16 logical CPUs (SMT)")
    ax1.set_xscale("log", base=2)
    ax1.set_xticks(threads_list)
    ax1.set_xticklabels([str(p) for p in threads_list])
    ax1.set_ylim(0, max(12.0, max(sp_arr) * 1.45))
    ax1.set_xlabel("Requested OpenMP Threads p (log2 scale)")
    ax1.set_ylabel("Parallel Speedup Sp = t(1) / t(p)")
    ax1.set_title("(a) OpenMP Parallel Speedup vs. Threads")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.9, fontsize=7.8)

    # Panel (b): Ep vs p
    ax2.axhline(100.0, color=C_GRAY, linestyle="--", linewidth=1.1, label="Ideal efficiency (100%)")
    ax2.plot(p_arr, ep_arr, "-s", color=C_TEAL, linewidth=2.0, markersize=6, label="Observed Ep = (Sp / p) x 100%")
    for p, ep in zip(threads_list, ep_arr):
        dx = 10 if p == 1 else (-14 if p == 8 else (12 if p == 16 else 0))
        ax2.annotate(f"{ep:.1f}%", (p, ep), textcoords="offset points", xytext=(dx, 7), ha="center", fontsize=8, fontweight="bold", color=C_TEAL)
    ax2.axvline(8, color=C_GREEN, linestyle=":", linewidth=1.1)
    ax2.axvline(16, color=C_CORAL, linestyle=":", linewidth=1.1)
    ax2.text(8.4, 88, "Physical\ncores (8)", fontsize=7.5, color=C_GREEN)
    ax2.text(16.8, 88, "SMT (16) ->\nOversub. (32)", fontsize=7.5, color=C_CORAL)
    ax2.set_xscale("log", base=2)
    ax2.set_xticks(threads_list)
    ax2.set_xticklabels([str(p) for p in threads_list])
    ax2.set_ylim(0, 118)
    ax2.set_xlabel("Requested OpenMP Threads p (log2 scale)")
    ax2.set_ylabel("Parallel Efficiency Ep [%]")
    ax2.set_title("(b) OpenMP Parallel Efficiency vs. Threads")
    ax2.legend(loc="lower left", frameon=True, framealpha=0.9, fontsize=7.8)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_openmp_scaling.pdf", bbox_inches="tight")
    plt.close(fig)

    print("Analysis and figures completed successfully.")
    print((RESULTS_DIR / "summary_tables.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
