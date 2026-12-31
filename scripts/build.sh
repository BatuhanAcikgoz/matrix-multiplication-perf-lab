#!/usr/bin/env bash
set -euo pipefail

LAB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$LAB_DIR"

mkdir -p build/size_sweep results
LOG="results/build.log"
: > "$LOG"

compile_one() {
  local cmd="$*"
  echo "\$ $cmd" | tee -a "$LOG"
  eval "$cmd" 2>&1 | tee -a "$LOG"
}

echo "=== Lab 05 Build Log ($(date -Is)) ===" | tee -a "$LOG"
g++ --version | head -n 1 | tee -a "$LOG"
echo "" | tee -a "$LOG"

# Task A & C variants (N=1024); V0 and V1 compile identical baseline source src/lab05_v0.cpp
compile_one g++ src/lab05_v0.cpp -o build/lab05_v0 -W -Wall -pedantic -pipe -O0
compile_one g++ src/lab05_v0.cpp -o build/lab05_v1 -W -Wall -pedantic -pipe -O3
compile_one g++ src/lab05_v2.cpp -o build/lab05_v2 -W -Wall -pedantic -pipe -O3
compile_one g++ src/lab05_v3.cpp -o build/lab05_v3 -W -Wall -pedantic -pipe -O3
compile_one g++ src/lab05_v4.cpp -o build/lab05_v4 -W -Wall -pedantic -pipe -O3 -fopenmp

# Task B size-sweep variants (V1 and V3 across N = 128, 256, 512, 1024, 2048)
for S in 128 256 512 1024 2048; do
  compile_one g++ "src/size_sweep/lab05_v1_n${S}.cpp" -o "build/size_sweep/lab05_v1_n${S}" -W -Wall -pedantic -pipe -O3
  compile_one g++ "src/size_sweep/lab05_v3_n${S}.cpp" -o "build/size_sweep/lab05_v3_n${S}" -W -Wall -pedantic -pipe -O3
done

# Standalone OpenMP team-size verification helper
compile_one g++ src/omp_team_check.cpp -o build/omp_team_check -W -Wall -pedantic -pipe -O3 -fopenmp

echo "" | tee -a "$LOG"
echo "All targets compiled cleanly." | tee -a "$LOG"
