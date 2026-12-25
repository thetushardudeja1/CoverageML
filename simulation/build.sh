#!/bin/bash
# build.sh MEASURE CONFIGURATION : compile one simulator in its own folder.
#   MEASURE        total or post_reset
#   CONFIGURATION  a name from ../data/configurations.csv
#   THREADS=n      compiler threads (default 4)
#   SPLIT=1        faster build flow: smaller C++ files, start-up code without optimization
set -e
source "$(dirname "$0")/settings.sh"
measure="$1"; name="$2"; build="$SIM_ROOT/builds/$measure/$name"
[ -f "$build/BUILD_OK" ] && { echo "$measure $name is already built"; exit 0; }
flags="$(python - "$name" "$SCRIPTS/../data/configurations.csv" <<'PY'
import csv, sys
print(next(r["vortex_flags"] for r in csv.DictReader(open(sys.argv[2])) if r["configuration"] == sys.argv[1]))
PY
)"
[ "$measure" = post_reset ] && flags="$flags -DVERILATOR_RESET_VALUE=0"
export CONFIGS="$flags"
mkdir -p "$build"; cd "$build"; start=$(date +%s)

if [ "${SPLIT:-0}" = 1 ]; then     # add the options to the Verilator call that builds the simulator
  verilator="$(command -v verilator)"; mkdir -p wrapper
  cat > wrapper/verilator <<WRAP
#!/bin/bash
case " \$* " in
  *" --build "*) exec "$verilator" "\$@" --output-split 6000 --output-split-cfuncs 600 -MAKEFLAGS OPT_SLOW=-O0;;
  *) exec "$verilator" "\$@";;
esac
WRAP
  chmod +x wrapper/verilator; export PATH="$build/wrapper:$PATH"
fi

compile() {
  "$SIM_ROOT/vortex/configure" --xlen=32 --tooldir="$TOOLDIR" --osversion="$OS_VERSION"
  make -C hw config
  make -C runtime/stub
  COVERAGE=line THREADS="${THREADS:-4}" make -C runtime/rtlsim
  cp -r "$SCRIPTS"/kernels/* tests/regression/      # the same kernel binaries for every configuration
  for kernel in "$SCRIPTS"/kernels/*/; do
    kernel="$(basename "$kernel")"; make -C "tests/regression/$kernel" "$kernel"
  done
}
(set -e; compile) > build.log 2>&1 &
wait $! || { echo "$measure $name: build failed, see $build/build.log"; exit 1; }
echo "$flags" > BUILD_OK
echo "$measure $name built in $(( $(date +%s) - start )) s"
