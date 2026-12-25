#!/bin/bash
# setup.sh : install the tools and the patched Vortex source below $SIM_ROOT. Needs conda, git and curl.
set -e
conda="$(command -v conda || true)"
source "$(dirname "$0")/settings.sh"
mkdir -p "$SIM_ROOT"; cd "$SIM_ROOT"

if [ ! -x env/bin/verilator ]; then
  [ -n "$conda" ] || { echo "conda was not found"; exit 1; }
  env -u LD_LIBRARY_PATH "$conda" create -y -p "$SIM_ROOT/env" --override-channels -c conda-forge --file "$SCRIPTS/packages.txt"
fi

if [ ! -d vortex/.git ]; then
  env -u LD_LIBRARY_PATH git clone https://github.com/vortexgpgpu/vortex.git vortex
fi
cd vortex
if [ "$(git rev-parse HEAD)" != "$VORTEX_COMMIT" ]; then git checkout "$VORTEX_COMMIT"; fi
env -u LD_LIBRARY_PATH git submodule update --init --recursive
if git diff --quiet; then git apply "$SCRIPTS/vortex_coverage.patch"; fi
make -C third_party
echo "Vortex is ready in $SIM_ROOT/vortex"
