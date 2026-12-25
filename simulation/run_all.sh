#!/bin/bash
# run_all.sh : all builds and simulations of the paper. Can be restarted; finished work is skipped.
#   JOBS=n    parallel simulations (default: number of cores)
#   BUILDS=n  parallel builds with 4 threads each (default: a quarter of JOBS)
cd "$(dirname "$0")"
JOBS="${JOBS:-$(nproc)}"; BUILDS="${BUILDS:-$(( JOBS / 4 > 0 ? JOBS / 4 : 1 ))}"
configurations=$(tail -n +2 ../data/configurations.csv | cut -d, -f1)
workloads=$(tail -n +2 workloads.csv | cut -d, -f1)

for measure in total post_reset; do for c in $configurations; do echo "$measure $c"; done; done \
  | xargs -P "$BUILDS" -n 2 ./build.sh

# The inputs of one OpenCL workload share a build folder, so they run one after another.
for w in $workloads; do for measure in total post_reset; do for c in $configurations; do echo "$measure $c $w"; done; done; done \
  | xargs -P "$JOBS" -n 3 bash -c 'for divisor in 8 4 1; do ./run.sh "$0" "$1" "$2" "$divisor"; done'
