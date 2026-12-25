# Common settings. All files are written below $SIM_ROOT.
export SCRIPTS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export SIM_ROOT="${SIM_ROOT:-$HOME/vortex-coverage}"
export OS_VERSION="${OS_VERSION:-centos/7}"         # build of the prebuilt Vortex tools
unset LD_LIBRARY_PATH PYTHONPATH PYTHONHOME VERILATOR_ROOT
export PATH="$SIM_ROOT/env/bin:/usr/bin:/bin"
export CC=gcc CXX=g++ AR=ar CCACHE_DIR="$SIM_ROOT/ccache" CMAKE_POLICY_VERSION_MINIMUM=3.5
export TOOLDIR="$SIM_ROOT/tools"
export LD_LIBRARY_PATH="$SIM_ROOT/env/lib" LIBRARY_PATH="$SIM_ROOT/env/lib"
VORTEX_COMMIT=f67c70396d5e2ca2144a4d7d1b403daeb230c63e
TOOLCHAIN_COMMIT=ece45982af9ac663300bbf5e3bf462c5b512b430
