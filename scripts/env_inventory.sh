#!/usr/bin/env bash
set -euo pipefail

LAB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_DIR="$LAB_DIR/results/env"
mkdir -p "$ENV_DIR"

echo "Recording environment inventory to $ENV_DIR ..."

date -Is > "$ENV_DIR/date.txt"
hostname > "$ENV_DIR/hostname.txt"
uname -a > "$ENV_DIR/uname.txt"
cat /etc/os-release > "$ENV_DIR/os-release.txt"
lscpu > "$ENV_DIR/lscpu.txt"
lscpu -e > "$ENV_DIR/lscpu_extended.txt"
cat /proc/cpuinfo > "$ENV_DIR/cpuinfo.txt"
lsmem > "$ENV_DIR/lsmem.txt"
cat /proc/meminfo > "$ENV_DIR/meminfo.txt"
gcc --version > "$ENV_DIR/gcc_version.txt"
g++ --version > "$ENV_DIR/gpp_version.txt"

# Virtualization & power/frequency governance details
{
  echo "=== systemd-detect-virt ==="
  systemd-detect-virt 2>&1 || true
  echo "=== cpufreq policy (cpu0) ==="
  for f in scaling_driver scaling_governor energy_performance_preference \
           cpuinfo_min_freq cpuinfo_max_freq scaling_min_freq scaling_max_freq \
           scaling_cur_freq amd_pstate_max_freq amd_pstate_lowest_nonlinear_freq; do
    p="/sys/devices/system/cpu/cpu0/cpufreq/$f"
    if [[ -r "$p" ]]; then
      echo "$f: $(cat "$p")"
    fi
  done
  if [[ -r /sys/devices/system/cpu/cpufreq/boost ]]; then
    echo "global_boost: $(cat /sys/devices/system/cpu/cpufreq/boost)"
  fi
  echo "=== loadavg ==="
  cat /proc/loadavg
  echo "=== swapon ==="
  swapon --show 2>&1 || true
} > "$ENV_DIR/power_and_virt.txt"

# Combined full appendix log of the 10 mandatory commands
{
  for cmd in "date -Is" "hostname" "uname -a" "cat /etc/os-release" \
             "lscpu" "cat /proc/cpuinfo" "lsmem" "cat /proc/meminfo" \
             "gcc --version" "g++ --version"; do
    echo "========================================================================"
    echo "\$ $cmd"
    echo "========================================================================"
    eval "$cmd"
    echo ""
  done
} > "$ENV_DIR/full_environment_inventory.txt"

echo "Environment inventory complete."
