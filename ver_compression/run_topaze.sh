#!/bin/bash
# Weak scaling: 1000 steps on Topaze from init/reprise.dump, N copies of the 1.6M-fragment sample.
#   ./run_topaze.sh a100              # N GPUs,        1 MPI x 32 OpenMP per GPU   -> logs/a100/x<N>.txt
#   ./run_topaze.sh milan             # N Milan nodes, 16 MPI x 8 OpenMP per node  -> logs/milan/x<N>.txt
#   ./run_topaze.sh a100 1 2 4        # only these N (default: 1 2 4 8 16 32 64)
#   DRY_RUN=1 ./run_topaze.sh milan   # prints the commands only
cd "$(dirname "$0")" || exit 1
ROOT=$PWD
EXADEM=${EXADEM:-/ccc/scratch/cont002/den/pratraph/build/exaDEM}   # must contain replicate_domain_interaction
machine=$1
case "$machine" in
  a100)  prefix=gpus;  mpi=1;  omp=32 ;;
  milan) prefix=milan; mpi=16; omp=8 ;;
  *) echo "usage: $0 a100|milan [N ...]"; exit 1 ;;
esac
shift
[ $# -gt 0 ] || set -- 1 2 4 8 16 32 64
mkdir -p "logs/$machine"
[ -n "$DRY_RUN" ] || [ -f init/reprise.dump ] || { echo "ERROR: init/reprise.dump is missing"; exit 1; }
for n in "$@"; do
  log=logs/$machine/x$n.txt
  python3 generate.py --prefix $prefix --gpus $n >/dev/null || exit 1
  cmd="ccc_mprun -n $((n * mpi)) -c $omp -m scratch,work -p $machine $EXADEM ws.msp --omp_num_threads $omp --profiling-summary"
  echo "${prefix}_$n: $cmd > $log &"
  [ -n "$DRY_RUN" ] || (cd "${prefix}_$n" && $cmd > "$ROOT/$log" 2>&1 &)
done
