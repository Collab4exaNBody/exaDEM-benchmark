#!/bin/bash
# Weak scaling on Adastra: 1000 steps from init/reprise.dump, N copies of the 1.6M-fragment sample, one sbatch per N.
#   ./run_adastra.sh mi300a            # N APUs,          1 MPI x 24 OpenMP per APU              -> logs/mi300a/x<N>.txt
#   ./run_adastra.sh mi250x            # N MI250X cards,  2 MPI (1 per GCD) x 8 OpenMP per card  -> logs/mi250x/x<N>.txt
#   ./run_adastra.sh genoa             # N Genoa nodes,   24 MPI x 8 OpenMP per node             -> logs/genoa/x<N>.txt
#   ./run_adastra.sh mi300a 1 2 4      # only these N (default: 1 2 4 8 16 32 64)
#   DRY_RUN=1 ./run_adastra.sh genoa   # writes batch/<machine>/x<N>.sbatch without submitting
# Environment and MPI settings: same as bench-f3p/scaling-40x1/make_scaling_runs.py.
# exaDEM: install_<arch>/exadem by default (EXADEM=/path/to/exaDEM to use another one); it must contain replicate_domain_interaction.
cd "$(dirname "$0")" || exit 1
PREFIX=${PREFIX:-/lus/scratch/RES1/genden15/rprat}
ROOT=${ROOT:-$PWD}
ACCOUNT=${ACCOUNT:-genden15}
machine=$1
gpu_env="export MPICH_GPU_SUPPORT_ENABLED=1
export MPICH_GPU_MANAGED_MEMORY_SUPPORT_ENABLED=1
export HSA_XNACK=1
export HSA_ENABLE_SDMA=0"
case "$machine" in   # unit = card, APU or node; upn = units per node
  mi300a) arch=mi300a; part=MI300; upn=4; mpi=1;  omp=24; gpu=1; minutes=30; env="$gpu_env
export ONIKA_UNIFIED_MEMORY=0" ;;
  mi250x) arch=mi250x; part=MI250; upn=4; mpi=2;  omp=8;  gpu=1; minutes=60; env="$gpu_env" ;;
  genoa)  arch=mi300a; part=GENOA; upn=1; mpi=24; omp=8;  gpu=0; minutes=30; env="export MPICH_GPU_SUPPORT_ENABLED=0" ;;
  *) echo "usage: $0 mi300a|mi250x|genoa [N ...]"; exit 1 ;;
esac
shift
[ $# -gt 0 ] || set -- 1 2 4 8 16 32 64
INSTALL=$PREFIX/install_$arch
EXADEM=${EXADEM:-$INSTALL/exadem/bin/exaDEM}
mkdir -p "logs/$machine" "batch/$machine"
if [ -z "$DRY_RUN" ]; then   # do not queue jobs that cannot start
  dump=init/reprise.dump
  [ "$(stat -c %s "$dump" 2>/dev/null)" = 6011114848 ] || { echo "ERROR: $dump is missing or incomplete"; exit 1; }
  grep -q replicate_domain_interaction "$(dirname "$EXADEM")"/../plugins/libexadem_interaction-plugin.so \
    || { echo "ERROR: $EXADEM does not contain replicate_domain_interaction"; exit 1; }
fi
for n in "$@"; do
  python3 generate.py --prefix $machine --gpus $n >/dev/null || exit 1
  nodes=$(( (n + upn - 1) / upn ))
  ranks=$(( n * mpi ))
  tpn=$(( (ranks + nodes - 1) / nodes ))
  opt="--omp_num_threads $omp --profiling-summary"
  sbatch_gpu=""; srun_gpu=""
  if [ $gpu = 1 ]; then
    sbatch_gpu="#SBATCH --gpus-per-task=1"
    srun_gpu="--gpus-per-task=1 --gpu-bind=closest"
  else
    opt="--nogpu $opt"
  fi
  job=batch/$machine/x$n.sbatch
  cat > "$job" <<END
#!/bin/bash
#SBATCH --job-name=ws-$machine-x$n
#SBATCH --account=$ACCOUNT
#SBATCH --constraint=$part
#SBATCH --nodes=$nodes
#SBATCH --ntasks-per-node=$tpn
#SBATCH --cpus-per-task=$omp
#SBATCH --threads-per-core=1
$sbatch_gpu
#SBATCH --time=$minutes
#SBATCH --exclusive
#SBATCH --output=$ROOT/logs/$machine/x$n.txt

unset LD_PRELOAD
source $INSTALL/onika/bin/setup-env.sh
$env
export OMP_NUM_THREADS=$omp
export OMP_PROC_BIND=CLOSE
export OMP_PLACES=THREADS
if ldd $INSTALL/onika/bin/onika-exec | grep "not found"; then echo "srun: error: missing library"; exit 1; fi
export LD_LIBRARY_PATH=\${ROCM_PATH}/llvm/lib:\${LD_LIBRARY_PATH}

cd $ROOT/${machine}_$n || exit 1
srun --nodes=$nodes --ntasks=$ranks --ntasks-per-node=$tpn --cpus-per-task=$omp --threads-per-core=1 $srun_gpu \\
     -- $EXADEM ws.msp $opt
END
  echo "${machine}_$n: $nodes node(s), $ranks MPI x $omp OpenMP -> logs/$machine/x$n.txt"
  [ -n "$DRY_RUN" ] || sbatch "$job"
done
