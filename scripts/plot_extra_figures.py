#!/usr/bin/env python3
"""Generate additional visual-focused IEEE vector PDF figures (Fig. 4 and Fig. 5) from summary_metrics.json."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

LAB_DIR = Path(__file__).resolve().parent.parent
SUMMARY_JSON = LAB_DIR / "results" / "summary_metrics.json"
FIG_DIR = LAB_DIR / "paper" / "figures"

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.5,
    "axes.titlesize": 9.2,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_RED = "#C0392B"
C_ORANGE = "#D68910"
C_BLUE = "#2471A3"
C_NAVY = "#1B4F72"
C_GREEN = "#1E8449"
C_GRAY = "#7F8C8D"


def make_fig4(summary: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(10.2, 3.85), gridspec_kw={"width_ratios": [1.05, 1.15]}
    )

    # --- Panel (a): Conceptual Memory Access Pattern Diagram ---
    ax1.set_xlim(0, 10)
    ax1.set_ylim(0, 6.4)
    ax1.axis("off")
    ax1.set_title("(a) Row-Major Memory Access: i-j-k vs. i-k-j", fontweight="bold", pad=6)

    def draw_grid(ax, x0, y0, cell, title, color, mode):
        ax.text(x0 + 2 * cell, y0 + 4 * cell + 0.35, title,
                ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=color)
        for r in range(4):
            for c in range(4):
                rx = x0 + c * cell
                ry = y0 + (3 - r) * cell
                fc = "#F8F9F9"
                if mode == "col" and c == 1:
                    fc = "#FADBD8"
                elif mode == "row" and r == 1:
                    fc = "#D4E6F1"
                rect = patches.Rectangle((rx, ry), cell, cell, linewidth=0.8,
                                         edgecolor="#566573", facecolor=fc)
                ax.add_patch(rect)
            # Row-major memory hint on left
            ax.text(x0 - 0.14, y0 + (3 - r) * cell + cell / 2, f"r{r}",
                    ha="right", va="center", fontsize=6.8, color="#566573")

        if mode == "col":
            # Vertical jumps across separate heap rows in B[k][j]
            cx = x0 + 1.5 * cell
            for r in range(3):
                y_start = y0 + (3 - r) * cell + 0.25 * cell
                y_end = y0 + (2 - r) * cell + 0.75 * cell
                ax.annotate("", xy=(cx, y_end), xytext=(cx, y_start),
                            arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.6))
            ax.text(x0 + 2 * cell, y0 - 0.35,
                    "Inner loop k: jumps across rows\n8 B used per 64 B line fetched (1/8)",
                    ha="center", va="top", fontsize=7.4, color=C_RED)
        else:
            # Horizontal sequential scan along one contiguous row in B[k][j] & C[i][j]
            ry = y0 + 2.5 * cell
            ax.annotate("", xy=(x0 + 3.82 * cell, ry), xytext=(x0 + 0.18 * cell, ry),
                        arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=2.0))
            ax.text(x0 + 2 * cell, y0 - 0.35,
                    "Inner loop j: unit-stride row scan\n8 iterations share one 64 B line (8/8)",
                    ha="center", va="top", fontsize=7.4, color=C_NAVY)

    draw_grid(ax1, 0.75, 1.55, 0.85, "V1: i-j-k  (B[k][j])", C_RED, "col")
    draw_grid(ax1, 5.65, 1.55, 0.85, "V2/V3: i-k-j  (B[k][j], C[i][j])", C_NAVY, "row")

    ax1.text(5.0, -0.25,
             "Each std::vector row is contiguous in RAM;\ndifferent rows sit in separate heap blocks.",
             ha="center", va="bottom", fontsize=7.1, style="italic", color="#4A5568")

    # --- Panel (b): Cumulative Optimization Speedup Waterfall (N=1024) ---
    ta = summary["task_a"]
    tc = summary["task_c"]
    t_v0 = ta["V0"]["median_s"]
    t_v1 = ta["V1"]["median_s"]
    t_v2 = ta["V2"]["median_s"]
    t_v3 = ta["V3"]["median_s"]
    t_v4_16 = tc["p16"]["median_s"]

    labels = [
        "V0\n(-O0)",
        "V1\n(-O3)",
        "V2\n(i-k-j)",
        "V3\n(Manual)",
        "V4\n(16 thr.)",
    ]
    speedups = [
        1.0,
        t_v0 / t_v1,
        t_v0 / t_v2,
        t_v0 / t_v3,
        t_v0 / t_v4_16,
    ]
    step_factors = [
        t_v0 / t_v1,
        t_v1 / t_v2,
        t_v2 / t_v3,
        t_v3 / t_v4_16,
    ]
    colors = [C_RED, C_ORANGE, C_BLUE, C_NAVY, C_GREEN]

    x = np.arange(len(labels))
    bars = ax2.bar(x, speedups, width=0.58, color=colors, edgecolor="#2C3E50", linewidth=0.7, alpha=0.92)
    ax2.set_yscale("log")
    ax2.set_ylim(0.7, 2600)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Cumulative Speedup vs. V0 (log scale)")
    ax2.set_title("(b) Step-by-Step Optimization Gain at N = 1024", fontweight="bold", pad=6)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    for idx, (bar, val) in enumerate(zip(bars, speedups)):
        txt = f"{val:.1f}×" if val < 10 else (f"{val:.2f}×" if val < 100 else f"{val:.0f}×")
        ax2.text(bar.get_x() + bar.get_width() / 2, val * 1.18, txt,
                 ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#1C2833")

    # Annotate step-to-step multipliers between consecutive bars
    step_labels = [
        f"×{step_factors[0]:.1f}",
        f"×{step_factors[1]:.2f}",
        f"×{step_factors[2]:.2f}",
        f"×{step_factors[3]:.2f}",
    ]
    for i in range(4):
        x_mid = (x[i] + x[i + 1]) / 2
        y_top = max(speedups[i], speedups[i + 1]) * 1.85
        ax2.annotate(
            step_labels[i],
            xy=(x[i + 1] - 0.12, speedups[i + 1] * 1.65),
            xytext=(x_mid - 0.08, y_top * 1.25 if i < 2 else y_top * 1.05),
            ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#2E4053",
            bbox=dict(boxstyle="round,pad=0.18", fc="#F4F6F7", ec="#BDC3C7", lw=0.6),
        )

    fig.tight_layout(w_pad=2.0)
    out = FIG_DIR / "fig4_locality_and_waterfall.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def make_fig5(summary: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(10.2, 3.85), gridspec_kw={"width_ratios": [1.25, 1.0]}
    )

    # --- Panel (a): Normalized Run-to-Run Variability (t_i / median) ---
    ta = summary["task_a"]
    tc = summary["task_c"]

    entries = [
        ("V0 (-O0)", ta["V0"], C_RED),
        ("V1 (-O3)", ta["V1"], C_ORANGE),
        ("V2 (i-k-j)", ta["V2"], C_BLUE),
        ("V3 (Manual)", ta["V3"], C_NAVY),
        ("V4 (p=1)", tc["p1"], C_GREEN),
        ("V4 (p=2)", tc["p2"], C_GREEN),
        ("V4 (p=4)", tc["p4"], C_GREEN),
        ("V4 (p=8)", tc["p8"], C_RED),
        ("V4 (p=16)", tc["p16"], C_GREEN),
        ("V4 (p=32)", tc["p32"], C_GREEN),
    ]

    y_pos = np.arange(len(entries))[::-1]
    ax1.axvline(1.0, color="#7F8C8D", linestyle="--", linewidth=0.9, zorder=1)
    ax1.axvspan(0.95, 1.05, color="#EAECEE", alpha=0.65, zorder=0, label="±5% band around median")

    for yp, (lbl, rec, col) in zip(y_pos, entries):
        med = rec["median_s"]
        norm = [t / med for t in rec["raw_times_s"]]
        lo, hi = min(norm), max(norm)
        ax1.hlines(yp, lo, hi, color=col, linewidth=2.0, alpha=0.75, zorder=2)
        ax1.scatter(norm, [yp] * len(norm), color=col, s=20, edgecolor="white", linewidth=0.4, zorder=3)
        ax1.text(1.44, yp, f"CV {rec['cv_pct']:.1f}%", va="center", ha="left",
                 fontsize=7.3, fontweight="bold" if rec["cv_pct"] > 10 else "normal",
                 color=C_RED if rec["cv_pct"] > 10 else "#2C3E50")

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([e[0] for e in entries])
    ax1.set_xlim(0.75, 1.63)
    ax1.set_xlabel("Trial Runtime / Configuration Median  (tᵢ / t*)")
    ax1.set_title("(a) Trial Spread Across N = 1024 Configurations", fontweight="bold", pad=6)
    ax1.grid(axis="x", linestyle=":", alpha=0.4)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.9)

    # --- Panel (b): V3 / V1 Speedup Ratio Across Matrix Sizes ---
    tb = summary["task_b"]
    sizes = [128, 256, 512, 1024, 2048]
    ratios = [tb[f"V1_N{n}"]["median_s"] / tb[f"V3_N{n}"]["median_s"] for n in sizes]
    x_idx = np.arange(len(sizes))

    ax2.plot(x_idx, ratios, marker="o", markersize=6.5, linewidth=2.2, color=C_NAVY, label="Observed V3 / V1 speedup")
    ax2.fill_between(x_idx, 3.0, ratios, color=C_BLUE, alpha=0.10)

    for xi, r in zip(x_idx, ratios):
        ax2.text(xi, r + 0.16, f"{r:.2f}×", ha="center", va="bottom",
                 fontsize=8.0, fontweight="bold", color=C_NAVY)

    # Cache boundary markers
    ax2.axvline(0.7, color=C_ORANGE, linestyle=":", linewidth=1.2)
    ax2.text(0.75, 3.25, "3 mats > L2\n(1 MiB)", fontsize=7.0, color=C_ORANGE, va="bottom")
    ax2.axvline(2.7, color=C_GREEN, linestyle=":", linewidth=1.2)
    ax2.text(2.75, 3.25, "3 mats > L3\n(16 MiB)", fontsize=7.0, color=C_GREEN, va="bottom")

    ax2.set_xticks(x_idx)
    ax2.set_xticklabels([f"{n}\n({24*n*n/(1024**2):.1f} MiB)" if n >= 256 else f"{n}\n(0.4 MiB)" for n in sizes],
                        fontsize=7.4)
    ax2.set_xlim(-0.28, 4.28)
    ax2.set_ylim(3.0, 7.2)
    ax2.set_xlabel("Square Matrix Size N  (3-Matrix Footprint)")
    ax2.set_ylabel("Speedup Ratio  (Median V1 / Median V3)")
    ax2.set_title("(b) Locality Advantage (V3 / V1) vs. Size", fontweight="bold", pad=6)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.9)

    fig.tight_layout(w_pad=2.0)
    out = FIG_DIR / "fig5_variability_and_ratio.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def main() -> None:
    with open(SUMMARY_JSON, "r", encoding="utf-8") as f:
        summary = json.load(f)
    make_fig4(summary)
    make_fig5(summary)


if __name__ == "__main__":
    main()
