# Laboratory 05 — Pre-Measurement Hypotheses and Experimental Protocol

**Timestamp:** Written and committed before compiling or executing any benchmark trial.  
**Platform:** `hplaptop16` — CachyOS Linux (`7.4.0-6-cachyos`), AMD Ryzen 7 7840HS (8 physical cores / 16 logical CPUs, L1d 256 KiB [8x32 KiB], L2 8 MiB [8x1 MiB], L3 16 MiB shared), `31.5G` RAM, `amd-pstate-epp` (`powersave`, `boost=0`, 3.80 GHz cap), GCC `16.2.1 20261122`.

---

## 1. Research Questions and Pre-Measurement Hypotheses

### RQ1: How does compiler optimization affect the baseline implementation?
- **Hypothesis H1 (`V0` `-O0` vs `V1` `-O3`, `i-j-k` baseline at `N=1024`):**
  - **Expected direction:** `V1` (`-O3`) will run significantly faster than `V0` (`-O0`), achieving a speedup `S_V1 = t_V0 / t_V1 > 2.5x` (`t_V1 < 0.40 * t_V0`).
  - **Plausible mechanism:** At `-O0`, GCC does not inline `std::vector::operator[]`, spills loop counters and temporary values to stack memory, and emits unscheduled scalar instructions. At `-O3`, GCC inlines vector indexing, keeps loop indices and the `C[i][j]` accumulator in registers across the `k` loop, and schedules instructions more efficiently, although strided column traversal of `B[k][j]` still limits memory locality.
  - **Contradiction / falsification criterion:** H1 is contradicted if `t_V1 >= t_V0` or if `S_V1 < 1.1x` under identical `N=1024` inputs and passing validation.

### RQ2: How does changing the loop order affect runtime?
- **Hypothesis H2 (`V1` `i-j-k` vs `V2` `i-k-j`, both `-O3` at `N=1024`):**
  - **Expected direction:** `V2` (`i-k-j`) will substantially outperform `V1` (`i-j-k`), achieving a speedup `> 3.0x` over `V1`.
  - **Plausible mechanism:** Both implementations execute the same `2 N^3` floating-point operations. Because each matrix row is a contiguous `std::vector<double>` (8,192 bytes at `N=1024`), the inner `k` loop in `V1` jumps across separate heap-allocated row vectors `B[k][j]`, causing poor spatial cache locality and blocking SIMD vectorization. In `V2`, the inner `j` loop traverses `B[k][j]` and `C[i][j]` sequentially with unit stride (8 bytes), using all 8 doubles per 64-byte cache line, aiding hardware prefetching, and allowing GCC `-O3` auto-vectorization (SIMD FMA).
  - **Contradiction / falsification criterion:** H2 is contradicted if `t_V2 >= t_V1` (no runtime reduction from loop interchange).

### RQ3: Does the combined manual optimization improve performance beyond loop interchange?
- **Hypothesis H3 (`V2` vs `V3`, both `-O3` at `N=1024`):**
  - **Expected direction:** `V3` (`const` qualifiers, cached `const double Aik = A[i][k]`, and 4-way manual unrolling of `j`) will produce a modest additional runtime reduction of at least 3% (`t_V3 <= 0.97 * t_V2`) relative to `V2`, much smaller than the `V1 -> V2` jump.
  - **Plausible mechanism:** Explicitly hoisting `A[i][k]` removes repeated nested-vector indirection, `const` helps compiler alias analysis, and 4-way unrolling reduces loop-control instructions and exposes instruction-level parallelism. However, modern GCC 16 `-O3` may already hoist `A[i][k]` and auto-vectorize `V2` effectively, so manual unrolling could yield minimal gain or slightly interfere with auto-vectorization heuristics. Because `V3` combines three edits at once, this experiment estimates only their combined effect.
  - **Contradiction / falsification criterion:** H3 is contradicted if `(t_V2 - t_V3) / t_V2 < 0.03` (less than 3% improvement) or if `t_V3 > t_V2`.

### RQ4: How do matrix size and the number of OpenMP threads affect computational rate and scaling?
- **Hypothesis H4a (Matrix size sweep on `V1` and `V3`, `N in {128, 256, 512, 1024, 2048}`):**
  - **Expected direction:** `V1` (`i-j-k`) computational rate (`P [GFLOP/s]`) will drop sharply as matrix storage crosses per-core L2 (`1 MiB`, around `N = 256..512`) and shared L3 (`16 MiB`, at `N = 2048` where `B` alone is `32 MiB`). `V3` (`i-k-j` + manual opts) will sustain much higher `GFLOP/s` at every size, with only a moderate decline as working sets exceed L2 and L3 toward DRAM bandwidth.
  - **Contradiction / falsification criterion:** H4a is contradicted if `V1` maintains flat `GFLOP/s` across `128..2048` or outperforms `V3` at large `N`.

- **Hypothesis H4b (OpenMP thread scaling on `V4` at `N=1024`, `p in {1, 2, 4, 8, 16, 32}`):**
  - **Expected direction:** Parallel speedup `S_p = t_{V4,1} / t_{V4,p}` will increase sub-linearly for `p = 2, 4, 8` (up to the 8 physical Zen 4 cores) while parallel efficiency `E_p = (S_p / p) * 100%` declines gradually due to shared L3/memory bandwidth and OpenMP fork-join/barrier overhead. At `p = 16` (2-way SMT across 8 physical cores), speedup will plateau or slightly drop (`E_16 << E_8`) because sibling threads share FP/SIMD pipelines and L1d/L2 caches. At `p = 32` (oversubscription beyond 16 logical CPUs), speedup will stagnate or degrade (`S_32 <= S_16`) due to OS context switching and contention.
  - **Contradiction / falsification criterion:** H4b is contradicted if near-linear scaling (`E_p >= 95%`) persists through `p = 16` and `p = 32`, or if `p = 2..8` yields `S_p <= 1.05`.

---

## 2. Controlled Experimental Protocol

- **Data layout and precision:** Nested `std::vector<std::vector<double>>` (contiguous rows, non-guaranteed global contiguity), `double` precision, deterministic `init()`, `validate()` threshold `0.001` outside timed region, `TimeCPU` (`gettimeofday`) unchanged.
- **Controlled conditions:** Same host (`hplaptop16`), same `g++ 16.2.1` compiler, fixed power policy (`amd-pstate-epp`, `powersave`, `boost=0`), full system CPU affinity (`0-15`), `OMP_DYNAMIC=FALSE`, no concurrent heavy workloads.
- **Warm-up and repetitions:** 1 warm-up execution (logged separately as `is_warmup=1`, excluded from summary statistics) followed by `n = 6` measured executions per configuration.
- **Run ordering:** Within each measurement round (`r = 1..6`), configurations are executed in a seeded random order (`seed = 202605`) recorded in `results/raw_measurements.csv` to reduce systematic time-order drift.
- **Validation rule:** Every trial must print `Result - correct`. Any `Result - error` halts the experiment for diagnosis and is never treated as a timing outlier.

---

## 3. Primary Timing Statistic and Disturbance Exclusion Rule

- **Primary timing statistic:** **Median (`t_med`)** of all valid measured trials (`n = 6`, average of the 3rd and 4th sorted times). Because OS runtime noise is right-skewed (bounded below by hardware limits, unbounded above by interrupts or daemon activity), the median resists isolated positive spikes. We also report `n`, `min`, `max`, arithmetic `mean`, sample standard deviation `s` (`ddof = 1`), and `CV = 100 * s / mean [%]`.
- **Headline computational rate:** Always computed from the primary summary time as `P = F / (t_med * 10^9)` [GFLOP/s], where `F = 2 * N * M * L`, never by averaging individual per-trial GFLOP/s reciprocals.
- **Pre-declared evidence-based disturbance exclusion rule:**
  - Before and after each trial, record timestamp, `/proc/loadavg` (1-min load), `/proc/meminfo` (`MemAvailable`, `Cached`, `SwapFree`), and top non-benchmark CPU process (`ps`). Before and after each series, record `top -b -n 1`.
  - A valid trial is flagged as disturbed and excluded from the secondary filtered sensitivity summary (while retained in raw data) **only if BOTH** conditions hold:
    1. Statistical anomaly: `t_i > median + 3 * MAD` AND `(t_i - median) / median > 0.10`, **AND**
    2. Timestamped system disturbance evidence: either `SwapFree` drops by `> 10 MB`, `MemAvailable < 512 MB`, or an unrelated non-benchmark process uses `> 25%` CPU during that trial window.
  - Percentage change in sensitivity analysis is calculated as `100 * (statistic_filtered - statistic_all) / statistic_all` (denominator: `statistic_all`). If zero trials satisfy the exclusion rule, that fact is reported honestly without manufacturing an outlier.
