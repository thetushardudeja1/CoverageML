#!/bin/bash
# setup_opencl.sh : download PoCL and the compilers for the OpenCL workloads (several GB).
set -e
source "$(dirname "$0")/settings.sh"
url="https://raw.githubusercontent.com/vortexgpgpu/vortex-toolchain-prebuilt/$TOOLCHAIN_COMMIT"
mkdir -p "$TOOLDIR" "$SIM_ROOT/downloads"; cd "$SIM_ROOT/downloads"

fetch() {   # fetch PATH : download once; an interrupted download is not kept
  local file; file="$(basename "$1")"
  [ -s "$file" ] && return
  env -u LD_LIBRARY_PATH /usr/bin/curl -fsSL --retry 3 -o "$file.part" "$url/$1"
  mv "$file.part" "$file"
}
unpack() {  # unpack NAME FILE... : join the parts and extract them into the tool folder
  local name="$1"; shift
  [ -d "$TOOLDIR/$name" ] || cat "$@" | tar xj -C "$TOOLDIR"
}

fetch "pocl/$OS_VERSION/pocl2.tar.bz2";  unpack pocl pocl2.tar.bz2
fetch libc32/libc32.tar.bz2;             unpack libc32 libc32.tar.bz2
fetch libcrt32/libcrt32.tar.bz2;         unpack libcrt32 libcrt32.tar.bz2
for part in a b; do fetch "llvm-vortex/$OS_VERSION/llvm-vortex2.tar.bz2.parta$part"; done
unpack llvm-vortex llvm-vortex2.tar.bz2.parta*
for part in a b c d e f g h i j k l; do fetch "riscv32-gnu-toolchain/$OS_VERSION/riscv32-gnu-toolchain.tar.bz2.parta$part"; done
unpack riscv32-gnu-toolchain riscv32-gnu-toolchain.tar.bz2.parta*

# the prebuilt compiler asks for version 5 of libtinfo; version 6 provides the same functions
lib="$SIM_ROOT/env/lib"; [ -e "$lib/libtinfo.so.5" ] || ln -s libtinfo.so.6 "$lib/libtinfo.so.5"
gcc -shared -fPIC -O2 -o "$SIM_ROOT/close_device.so" "$SCRIPTS/close_device.c" -ldl
echo "The OpenCL tools are ready in $TOOLDIR"
