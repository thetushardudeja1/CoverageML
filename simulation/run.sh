#!/bin/bash
# run.sh MEASURE CONFIGURATION WORKLOAD DIVISOR : one simulation in its own folder with a new coverage file.
#   DIVISOR   1 for the default input, 4 or 8 for a reduced input
#   LIMIT=s   time limit in seconds (default 1800)
# The result is one line in status.csv. A finished simulation is not repeated.
source "$(dirname "$0")/settings.sh"
measure="$1"; name="$2"; workload="$3"; divisor="$4"
build="$SIM_ROOT/builds/$measure/$name"; out="$SIM_ROOT/runs/$measure/$name/$workload/d$divisor"
[ -f "$build/BUILD_OK" ] || { echo "$measure $name is not built"; exit 1; }
[ -f "$out/status.csv" ] && exit 0
IFS=, read -r _ type _ pattern < <(grep "^$workload," "$SCRIPTS/workloads.csv" | tr -d '\r')
[ -n "$type" ] || { echo "unknown workload $workload"; exit 1; }

# replace every [size] by size / divisor; skip inputs that would become empty
options="$pattern"
if [ "$divisor" != 1 ] && [[ "$pattern" != *"["* ]]; then exit 0; fi
while [[ "$options" =~ \[([0-9]+)\] ]]; do
  size=$(( BASH_REMATCH[1] / divisor )); [ "$size" -ge 1 ] || exit 0
  options="${options/"[${BASH_REMATCH[1]}]"/$size}"
done

mkdir -p "$out"; cd "$out"
export VORTEX_COVERAGE_FILE="$out/coverage.dat"
[ "$measure" = post_reset ] && export VORTEX_COVERAGE_AFTER_RESET=1

if [ "$type" = Kernel ]; then
  folder="$build/tests/regression/$workload"; cp "$folder/kernel.vxbin" .
  export VORTEX_DRIVER=rtlsim LD_LIBRARY_PATH="$build/runtime:$LD_LIBRARY_PATH"
  start=$(date +%s.%N)
  timeout "${LIMIT:-1800}" "$folder/$workload" $options > run.log 2>&1; code=$?
else
  program="${workload#ocl_}"; folder="$build/tests/opencl/$program"; mkdir -p cache
  export CONFIGS="$(cat "$build/BUILD_OK")"
  export LDFLAGS="-Wl,--allow-shlib-undefined -Wl,-rpath-link,$TOOLDIR/llvm-vortex/lib -Wl,-rpath-link,$SIM_ROOT/env/lib"
  # the kernel library and the program are built once; the lock keeps parallel runs from building them together
  (flock 9; [ -f "$build/kernel/libvortex.a" ] || make -C "$build/kernel"; make -C "$folder" "$program") \
    9> "$build/opencl.lock" > build.log 2>&1
  [ -f "$build/kernel/libvortex.a" ] && [ -x "$folder/$program" ] \
    || { echo "$workload was not built, see $out/build.log"; exit 1; }
  flags="$(make -n -C "$folder" run-rtlsim 2>/dev/null | grep -o 'LLVM_PREFIX=.*VORTEX_DRIVER' | sed 's/ VORTEX_DRIVER$//')"
  input=(); [ "$divisor" != 1 ] && input=("OPTS=$options")     # default inputs come from the makefile
  start=$(date +%s.%N)
  POCL_CACHE_DIR="$out/cache" timeout "${LIMIT:-1800}" make -C "$folder" run-rtlsim \
    "POCL_CC_FLAGS=LD_PRELOAD=$SIM_ROOT/close_device.so POCL_VORTEX_XLEN=32 $flags" "${input[@]}" > run.log 2>&1; code=$?
fi

if grep -q "error while loading shared libraries" run.log; then     # a setup problem, not a test result
  echo "$workload did not start, see $out/run.log"; exit 1
fi
seconds=$(awk "BEGIN{printf \"%.2f\", $(date +%s.%N) - $start}")
case $code in 0) outcome=PASS;; 124) outcome=TIMEOUT;; *) outcome=FAIL;; esac
cycles=$(grep -o 'cycles=[0-9]*' run.log | tail -n 1 | cut -d= -f2)
rm -f kernel.vxbin; [ -s coverage.dat ] && gzip -nf coverage.dat
echo "$measure,$name,$workload,$divisor,$options,$outcome,$code,$seconds,$cycles" > status.tmp
mv status.tmp status.csv; cat status.csv
