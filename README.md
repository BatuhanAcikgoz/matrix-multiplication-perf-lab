# Matrix Multiplication Performance Experiment (Lab 05)

**Author:** Batuhan Açıkgöz (`eras-1984`)  
**Course:** Methodology of Scientific Research — Częstochowa University of Technology

Controlled C++ performance study of double-precision matrix multiplication ($C = A \cdot B$) evaluating compiler optimization (`-O0` vs. `-O3`), loop interchange (`i-j-k` vs. `i-k-j`), combined manual edits (`const`, cached `Aik`, 4-way unrolling), matrix size scaling ($N \in \{128\dots2048\}$), and OpenMP parallelism ($p \in \{1\dots32\}$).

## Platform & Headline Results

Tested on **AMD Ryzen 7 7840HS** (8 physical cores / 16 logical CPUs, L2 8×1 MiB, L3 16 MiB, boost disabled at 3.80 GHz), **CachyOS Linux 7.4.0**, **GCC 16.2.1**.  
All **147 runs** (21 warm-ups + 126 measured trials) passed validation (`Result - correct`). Primary metric: **Median** ($n=6$).

| Task | Variant / Threads | Median [s] | Rate [GFLOP/s] | Speedup |
| :--- | :--- | ---: | ---: | ---: |
| Task A ($N=1024$) | `V0` (`-O0`, `i-j-k`) | 20.8882 | 0.1028 | 1.00× |
| Task A ($N=1024$) | `V1` (`-O3`, `i-j-k`) | 1.4264 | 1.5055 | 14.64× |
| Task A ($N=1024$) | `V2` (`-O3`, `i-k-j`) | 0.2669 | 8.0447 | 78.25× |
| Task A ($N=1024$) | `V3` (`-O3`, manual bundle) | 0.1875 | 11.4553 | 111.42× |
| Task A ($N=1024$) | `V4` (`-O3 -fopenmp`, $p=1$) | 0.1891 | 11.3559 | 110.46× |
| Task B ($N=2048$) | `V1` vs. `V3` | 19.8994 vs. 3.0864 | 0.8633 vs. 5.5664 | 6.45× (`V3/V1`) |
| Task C ($N=1024$) | `V4` ($p=16$, peak OpenMP) | 0.0260 | 82.7435 | 7.18× vs. `V4(1)` (805× vs. `V0`) |

## Reproduce

```bash
git clone https://github.com/BatuhanAcikgoz/matrix-multiplication-perf-lab.git
cd matrix-multiplication-perf-lab
bash scripts/env_inventory.sh && bash scripts/build.sh
python3 scripts/run_experiments.py
uv run --with matplotlib --with numpy scripts/analyze_and_plot.py
uv run --with matplotlib --with numpy scripts/plot_extra_figures.py
```

## Repository Layout

- `lab_v0.cpp`, `lab_v1.cpp` — Baseline (`V0`) and final OpenMP-optimized (`V4`) implementations
- `src/` — All variants (`lab05_v0..v4.cpp`), size-sweep sources (`size_sweep/`), and OpenMP team check
- `scripts/` — Environment capture, build, randomized trial runner, statistical analysis, and plotting scripts
- `analysis/hypotheses_and_protocol.md` — Pre-measurement hypotheses (H1–H4) and exclusion rule
- `results/` — Build logs, environment inventory, load logs, raw CSVs, and JSON/Markdown summaries
- `paper/` — IEEE LaTeX report (`report.tex`, `report.pdf`) and vector PDF figures (`figures/fig1..fig5.pdf`)
