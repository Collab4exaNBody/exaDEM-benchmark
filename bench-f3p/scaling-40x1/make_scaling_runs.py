#!/usr/bin/env python3
"""Generate the F3P (40x1, 400 000 fragments) benchmark campaigns (Topaze, Adastra, ...).

Two campaigns are written, each in its own folder, next to this script:

weak_20k/   weak scaling, 20 000 steps, N = 1..64 GPUs, one 40x1 copy (400 000
            fragments) per GPU: replicate_domain repeat = [1, N, 1].
              f3p<N>gpu-rcb.msp       GPU, load_balance_rcb  (exaDEM default)
              f3p<N>gpu-slab.msp      GPU, load_balance_slab (axis y, cost model)
              f3p<N>gpu-rcb-cpu.msp   CPU, same case, 1 GPU = <cpu_cores_per_gpu> cores
            Without --no-cpu-slab, f3p<N>gpu-slab-cpu.msp is written too.

node1_100k/ one node, 100 000 steps, a single 40x1 copy (400 000 fragments):
              full OpenMP, full MPI, hybrid (x8 threads), 1 GPU, a full GPU node...

The .msp files do not depend on the machine: only the launch commands do.
They all come from the same template and only differ in
- the exaDEM config (GPU: proto_config_fragmentation_gpu.msp,
  CPU: config_fragmentation.msp; see --cpu-config),
- replicate_domain, load_balance, simulation_end_iteration,
- the output dir_name, so that every run can be launched from the same folder.
The physics (materials, tubes, dt, sticking, domain) is that of
case_40x1x16/f3p1gpu.msp (kept as init_40x1/reference_f3p1gpu.msp).

The launch commands are printed and written to <campaign>/commands_<machine>_*.sh.
Logs go to <campaign>/logs/<machine>/.

Usage:
  python3 make_scaling_runs.py --machine topaze -A <project> --exadem /path/to/build/exaDEM
  python3 make_scaling_runs.py --machine adastra -A <account> --only weak
  python3 make_scaling_runs.py --machine mi300a -A genden15      # sbatch jobs (also: mi250x)

On mi250x / mi300a, every run is an sbatch job <campaign>/batch/<machine>/<run>.sbatch
(environment, GTL and install as cas_test_plan_incline/weak_scaling.sh); the commands_*.sh
scripts only submit them, and the job writes its stdout to logs/<machine>/<run>.txt.
"""

import argparse
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
INIT = "init_40x1"
INIT_FILES = ["beam.conf", "block.shp", "punch.shp", "support_left.shp", "support_right.shp"]

GPU_CONFIG = "proto_config_fragmentation_gpu.msp"
# GPU only: capacity reserved (per PP interaction type and per rank) for the contacts of broken interfaces.
# Written here because the installed GPU configs differ (mi300a: 20000000, mi250x and sources: 20000).
# Not for CPU runs: with tens of ranks per node, this reserve per rank would not fit in memory.
GPU_PP_TAIL = "  pp_tail_reserve_size: 20000000\n"
CPU_CONFIG = "config_fragmentation.msp"

# Machine profiles. "gpu" = one GPU card: one MPI rank per GPU, except on MI250X (ranks_per_gpu=2: one rank per GCD).
#   gpus_per_node       GPUs (cards) of a GPU node
#   ranks_per_gpu       MPI ranks of one GPU (default 1; 2 on MI250X, one per GCD)
#   threads_per_gpu     OpenMP threads of a GPU rank (host cores of a GPU node / ranks of the node)
#   cpu_node_cores      cores of a CPU node
#   cpu_cores_per_gpu   CPU-equivalent of one GPU in the weak scaling
#   node_gpus           GPU counts of the one-node comparison
#   weak_gpu_time       optional: default time limit (s) of the weak GPU runs (else 1800)
#   node_gpu_time       optional: default time limit (s) of the one-node GPU runs (else 7200)
MACHINES = {
    # a100 nodes: 4 A100 + 128 cores ; milan nodes: 128 cores
    "topaze": dict(launcher="ccc_mprun", gpu_part="a100", cpu_part="milan",
                   launcher_opts=["-m", "scratch,work"],
                   gpus_per_node=4, threads_per_gpu=32, cpu_node_cores=128,
                   cpu_cores_per_gpu=32, node_gpus=[1, 4]),
    # MI250 nodes: 4 MI250X = 8 GCDs + 64 cores ; GENOA nodes: 192 cores.
    # 1 GCD = 24 GENOA cores (192 / 8): same "one GPU node = one CPU node" rule as on Topaze.
    "adastra": dict(launcher="srun", gpu_part="MI250", cpu_part="GENOA", launcher_opts=[],
                    gpus_per_node=8, threads_per_gpu=8, cpu_node_cores=192,
                    cpu_cores_per_gpu=24, node_gpus=[1, 4, 8]),
    # Adastra with sbatch jobs, as cas_test_plan_incline/weak_scaling.sh: one job per run, with the
    # environment of the onika/exaNBody/exaDEM install (install = path on Adastra) and GPU-aware MPI (GTL).
    # staging_buffer is not set in the .msp: exaDEM's default (false) passes the hipMalloc ghost
    # buffers directly to MPI, which needs the GTL.
    # MI250 nodes: 4 MI250X cards = 8 GCDs + 64 cores. 1 GPU = 1 card = 2 GCDs = 2 ranks (8 threads each);
    # 1 card = 48 GENOA cores (192 / 4). The GTL crashes on hipMallocManaged buffers intra-node:
    # install_mi250x has exaDEM/exaNBody patched (m_receives received in host memory).
    "mi250x": dict(launcher="sbatch", gpu_part="MI250", cpu_part="GENOA", launcher_opts=[],
                   install="/lus/scratch/RES1/genden15/rprat/install_mi250x",
                   gpu_env=["export MPICH_GPU_SUPPORT_ENABLED=1",
                            "export MPICH_GPU_MANAGED_MEMORY_SUPPORT_ENABLED=1"],
                   gpus_per_node=4, ranks_per_gpu=2, threads_per_gpu=8, cpu_node_cores=192,
                   cpu_cores_per_gpu=48, node_gpus=[1, 4],   # 1 card (2 GCDs), full node (4 cards = 8 GCDs)
                   weak_gpu_time=14400, node_gpu_time=43200),  # 30 min only reached step 1000-4000 of 20000
    # MI300 nodes: 4 MI300A APUs (1 rank per APU) + 96 cores. 1 APU = 48 GENOA cores (192 / 4).
    # Managed memory, as on MI250X: install_mi300a has exaDEM/exaNBody patched (m_receives received in host
    # memory), so the GTL never sees a hipMallocManaged pointer. ONIKA_UNIFIED_MEMORY=1 (malloc) is not
    # used: F3P with several ranks hits a GPU memory access fault in inner bond with it (2026-12-22).
    "mi300a": dict(launcher="sbatch", gpu_part="MI300", cpu_part="GENOA", launcher_opts=[],
                   install="/lus/scratch/RES1/genden15/rprat/install_mi300a",
                   gpu_env=["export MPICH_GPU_SUPPORT_ENABLED=1",
                            "export MPICH_GPU_MANAGED_MEMORY_SUPPORT_ENABLED=1",
                            "export ONIKA_UNIFIED_MEMORY=0"],
                   gpus_per_node=4, threads_per_gpu=24, cpu_node_cores=192,
                   cpu_cores_per_gpu=48, node_gpus=[1, 4]),
}

BATCH = """\
#!/bin/bash
#SBATCH --job-name={job}
{account}#SBATCH --constraint={part}
#SBATCH --nodes={nodes}
#SBATCH --ntasks-per-node={tpn}
#SBATCH --cpus-per-task={threads}
#SBATCH --threads-per-core=1
{gpu_sbatch}#SBATCH --time={minutes}
#SBATCH --exclusive
#SBATCH --output={log}
# Generated by make_scaling_runs.py ({machine}): {ranks} MPI rank(s) x {threads} OpenMP threads on {nodes} node(s).
# Submit from the campaign folder (msp and logs are relative to it).

INSTALL={install}
EXADEM=${{INSTALL}}/exadem/bin/exaDEM

# ---------- environment: ROCm / Cray MPICH modules of the build ----------
unset LD_PRELOAD
source ${{INSTALL}}/onika/bin/setup-env.sh
module list 2>&1

# ---------- MPI ----------
{env}

# ---------- OpenMP ----------
export OMP_NUM_THREADS=${{SLURM_CPUS_PER_TASK}}
export OMP_PROC_BIND=CLOSE
export OMP_PLACES=THREADS

# ---------- checks ----------
ldd ${{INSTALL}}/onika/bin/onika-exec | grep -E "gtl|amdhip|hsa|mpi|not found" || true
if ldd ${{INSTALL}}/onika/bin/onika-exec | grep -q "not found"; then
  echo "ERROR: missing library (see above)"; exit 1
fi
export LD_LIBRARY_PATH=${{ROCM_PATH}}/llvm/lib:${{LD_LIBRARY_PATH}}

# ---------- run ----------
srun --nodes={nodes} --ntasks={ranks} --ntasks-per-node={tpn} --cpus-per-task={threads} --threads-per-core=1 \\
     {gpu_srun}-- ${{EXADEM}} {args}
"""

# GPU runs: onika's grid is in managed memory (HSA_XNACK=1 required)
GPU_COMMON_ENV = [
    "export HSA_XNACK=1",
    "export HSA_ENABLE_SDMA=0     # avoids an intermittent hang across nodes (profiles/mi250x_adastra.sh)",
]
# CPU runs (GENOA nodes, --nogpu): MPI without the GTL
CPU_ENV = ["export MPICH_GPU_SUPPORT_ENABLED=0"]

WEAK_GPUS = [1, 2, 4, 8, 16, 32, 64]

# The tubes of init_40x1/*.shp are 2 x 128.3 long in y: enough for 64 copies
# (beam width 2 x 64 = 128, y in [-1, 127]).
MAX_COPIES_Y = 64

LB_RCB = """\
# load balancing : RCB = exaDEM default (cost_model + load_balance_rcb), not overridden
"""

LB_SLAB = """\
# load balancing : slabs along y (the copies are stacked along y)
load_balance:
  - dem_cost_model
  - load_balance_slab:
     slab_axis: y
     slab_use_costs: true
     verbose: true
"""

TEMPLATE = """\
# {title}
# Generated by scaling-40x1/make_scaling_runs.py -- do not edit by hand, re-run the script.
#
# F3P granite beam, 40 x 1 copies of the 10 000-fragment block (400 000 fragments),
# replicated {ny} time(s) along y -> {npart:,} fragments.
# Units: mm, g, ms (read "m" = mm and "s" = ms, see bench-f3p/README.md).

includes:
  - {config}

trigger_dump_broken_interface: nop

evaluate_interface_breakage:
  rebind: {{ result: broken_interface }}
  body:
    - apply_interface_fracture_criterion:
       display: false # true

io_tree:
  - io_config:
     dir_name: "{dir_name}"

input_data:
  - read_conf_rockable:
     filename: beam.conf
     bounds_mode: DOMAIN
  - density_from_shape:
     density: 2.65e-3                 # g/mm3  (= 2650 kg/m3)
  - inertia_from_shape
  - set_velocity:
     value: [0, 0, 0]
{pre_replicate}  - replicate_domain:
     repeat: [ 1 , {ny} , 1 ]
  # contacts fragment-fragment (apres rupture) : ~2x la raideur des liens
  - multimat_contact_params:
     default_config: {{ dncut: 0, kn: 1.3e4, kt: 1.1e4, kr: 0.0, fc: 0.0, mu: 0.6, damp_rate: 0.5 }}
  # contacts fragment-outil (acier) : frottement plus faible
  - drivers_contact_params:
     default_config: {{ dncut: 0, kn: 1.3e4, kt: 1.1e4, kr: 0.0, fc: 0.0, mu: 0.3, damp_rate: 0.5 }}
  # liens cohesifs : kn ~ E.d = 50e3 MPa x 0.126 mm ; g en N/mm (1.3e-4 N/mm = 0.13 J/m2)
  - inner_bond_params:
     default_config: {{ kn: 6.3e3, kt: 5.4e3, damp_rate: 0.5, g: 1.3e-4 }}

compute_force:
  - contact_multimat_polyhedron
  - inner_bond_polyhedron

{load_balance}
setup_drivers:
  # appuis : centre z = -(R + 1e-4), R = 1 mm -> sommet a 1e-4 mm sous la poutre
  - register_rshape:
     id: 0
     state: {{center: [18.000000, 0, -1.000100]}}
     params:
        motion_type: STATIONARY
     filename: support_right.shp
     minkowski: 1.0 m
  - register_rshape:
     id: 1
     state: {{center: [-18.000000, 0, -1.000100]}}
     params:
        motion_type: STATIONARY
     filename: support_left.shp
     minkowski: 1.0 m
  # poincon : x = 0, descend a 0.25 m/s
  - register_rshape:
     id: 2
     state: {{center: [0., 0, 11.000000]}}
     params: {{ motion_type: LINEAR_MOTION, motion_vector: [0,0,-1], const_vel: 0.25 }}
     filename: punch.shp
     minkowski: 1.0 m

domain:
  cell_size: 0.33333333333333331 m
  periodic: [false, true, false]
  # z elargi de 2 mm en bas et en haut pour contenir les appuis et le poincon de rayon 1 mm
  grid_dims: [124, 6, 45]
  bounds: [[-20.533333333333331 m, -1 m, -2.43343333233333337 m], [20.799999999999997 m, 1 m, 12.566566667666667 m]]
  expandable: true

global:
  dt: 1.0e-6 s
  simulation_end_iteration: {steps}
  simulation_dump_frequency: -1
  analysis_interaction_dump_frequency: -1
  simulation_log_frequency: 500
  simulation_paraview_frequency: -1
  analysis_dump_stress_tensor_frequency: -1
  apply_particle_sticking: true
  sticking_threshold: 1e-3
  # les jonctions entre copies correspondent un peu moins bien que les faces internes
  sticking_area_tolerance: 0.05
  rcut_inc: 0.01
{pp_tail}"""


class Launcher:
    """Builds the launch command lines of a machine (ccc_mprun, srun, or sbatch jobs)."""

    def __init__(self, args, m, mname):
        self.a, self.m, self.mname = args, m, mname

    def _batch(self, d, gpu, nodes, ranks, threads, time_s, msp, log):
        """sbatch machines: writes <d>/batch/<machine>/<log stem>.sbatch, returns its sbatch command."""
        a, m = self.a, self.m
        stem = os.path.splitext(os.path.basename(log))[0]
        rel = os.path.join("batch", self.mname, stem + ".sbatch")
        os.makedirs(os.path.join(d, "batch", self.mname), exist_ok=True)
        if gpu:
            env = (m["gpu_env_1rank"] if ranks == 1 and "gpu_env_1rank" in m else m["gpu_env"]) + GPU_COMMON_ENV
        else:
            env = CPU_ENV
        # one plugin database per machine: onika writes plugins.db in the working directory, and jobs of two
        # installs (mi300a, mi250x) running in the same folder would otherwise mix their plugin paths
        args = [msp] + ([] if gpu else ["--nogpu"]) + ["--omp_num_threads", str(threads), "--profiling-summary",
                                                      "--plugin_db", f"plugins-{self.mname}.db"]
        text = BATCH.format(
            job=f"f3p-{self.mname}-{stem}", account=f"#SBATCH --account={a.account}\n" if a.account else "",
            part=m["gpu_part"] if gpu else m["cpu_part"], nodes=nodes, ranks=ranks,
            tpn=math.ceil(ranks / nodes), threads=threads, minutes=math.ceil(time_s / 60), log=log,
            machine=self.mname, install=m["install"], env="\n".join(env),
            gpu_sbatch="#SBATCH --gpus-per-task=1\n" if gpu else "",
            gpu_srun="--gpus-per-task=1 --gpu-bind=closest " if gpu else "",
            args=" ".join(args + (a.launcher_extra.split() if a.launcher_extra else [])))
        with open(os.path.join(d, rel), "w") as f:
            f.write(text)
        return f"sbatch {rel}"

    def _cmd(self, gpu, nodes, ranks, threads, time_s, msp):
        a, m = self.a, self.m
        part = m["gpu_part"] if gpu else m["cpu_part"]
        if m["launcher"] == "ccc_mprun":
            cmd = ["ccc_mprun", "-p", part, "-x", "-T", str(time_s)] + m["launcher_opts"]
            if a.account:
                cmd += ["-A", a.account]
            cmd += ["-N", str(nodes), "-n", str(ranks), "-c", str(threads)]
        else:  # srun (Adastra)
            cmd = ["srun", "-C", part, "--exclusive", "-t", str(math.ceil(time_s / 60))] + m["launcher_opts"]
            if a.account:
                cmd += ["-A", a.account]
            cmd += ["-N", str(nodes), "-n", str(ranks), "-c", str(threads), "--threads-per-core=1"]
            if gpu:
                cmd += ["--gpus-per-task=1", "--gpu-bind=closest"]
        if a.launcher_extra:
            cmd += a.launcher_extra.split()
        cmd += [a.exe, msp]
        if not gpu:
            cmd += ["--nogpu"]
        cmd += ["--omp_num_threads", str(threads), "--profiling-summary"]
        return " ".join(cmd)

    def gpu(self, d, msp, ngpu, log, time_s):
        nodes = math.ceil(ngpu / self.m["gpus_per_node"])
        ranks = ngpu * self.m.get("ranks_per_gpu", 1)
        if self.m["launcher"] == "sbatch":
            return self._batch(d, True, nodes, ranks, self.m["threads_per_gpu"], time_s, msp, log)
        return self._cmd(True, nodes, ranks, self.m["threads_per_gpu"], time_s, msp) + f" > {log} 2>&1 &"

    def cpu(self, d, msp, ranks, threads, log, time_s):
        nodes = math.ceil(ranks * threads / self.m["cpu_node_cores"])
        if self.m["launcher"] == "sbatch":
            return self._batch(d, False, nodes, ranks, threads, time_s, msp, log)
        return self._cmd(False, nodes, ranks, threads, time_s, msp) + f" > {log} 2>&1 &"


def prepare_dir(name, machine):
    """Creates <name>/ and <name>/logs/<machine>/, with symlinks to the initial solution."""
    d = os.path.join(HERE, name)
    os.makedirs(os.path.join(d, "logs", machine), exist_ok=True)
    for f in INIT_FILES:
        src = os.path.join(HERE, INIT, f)
        if not os.path.isfile(src):
            sys.exit(f"missing {src}")
        dst = os.path.join(d, f)
        if os.path.lexists(dst):
            os.remove(dst)
        os.symlink(os.path.join("..", INIT, f), dst)
    return d


# Every run, even with a single copy: the fragments read by rank 0 are first spread over the ranks (RCB,
# whatever the load balancing of the run), so that each rank replicates only its own part. Otherwise rank 0
# alone holds the ny copies until init_particles (MI250X GCD, 64 GB: out of memory from 32 GPUs on), and
# with a single copy its arrays keep the layout of the read: on 1 MI250X card (2 ranks) its inner bond
# kernel was 50% slower than the one of rank 1 (9.7 vs 6.5 ms), 7.3 / 7.8 ms with this step. ghost_dist 0: no
# ghost layer yet, init_particles migrates again with the real one. migrate_cell_particles (exaNBody) moves
# the particles only: the _interaction_opt variant would also create the per-cell interaction storage
# for the grid before replication, smaller than the replicated grid (segfault in init_particles).
PRE_REPLICATE = """\
  - cost_model
  - load_balance_rcb
  - migrate_cell_particles:
     ghost_dist: 0.0
"""


def write_msp(d, fname, *, title, config, dir_name, ny, steps, lb):
    text = TEMPLATE.format(title=title, config=config, dir_name=dir_name,
                           pre_replicate=PRE_REPLICATE,
                           ny=ny, npart=400000 * ny, steps=steps,
                           pp_tail=GPU_PP_TAIL if config == GPU_CONFIG else "",
                           load_balance=LB_RCB if lb == "rcb" else LB_SLAB)
    with open(os.path.join(d, fname), "w") as f:
        f.write(text)


def write_commands(d, fname, header, cmds):
    path = os.path.join(d, fname)
    with open(path, "w") as f:
        f.write("#!/bin/bash\n")
        f.write(f"# {header}\n")
        f.write("# Generated by make_scaling_runs.py. Run from this folder (srun / ccc_mprun: after\n")
        f.write("# loading the exaDEM environment of the machine; sbatch: the jobs load it).\n")
        f.write('cd "$(dirname "$0")"\n\n')
        for c in cmds:
            f.write(c + "\n")
        f.write('\ncd "$OLDPWD"\n')
    os.chmod(path, 0o750)
    return path


def print_block(d, path, cmds):
    print(f"# ({os.path.relpath(path, HERE)})")
    print(f"cd {os.path.relpath(d, HERE)}")
    for c in cmds:
        print(c)
    print(f"cd {os.path.relpath(HERE, d)}")


def weak(args, mname, m, launcher):
    d = prepare_dir("weak_20k", mname)
    steps = args.weak_steps
    cpg = args.cpu_cores_per_gpu or m["cpu_cores_per_gpu"]
    threads = args.cpu_threads
    if cpg % threads:
        sys.exit(f"--cpu-threads ({threads}) must divide the cores per GPU ({cpg})")
    cpu_lbs = ["rcb"] if args.no_cpu_slab else ["rcb", "slab"]
    cmds = {f"{lb}_{arch}": [] for lb in ("rcb", "slab") for arch in ("gpu", "cpu")}

    for n in args.gpus:
        if n > MAX_COPIES_Y:
            sys.exit(f"{n} GPUs: the tubes only cover {MAX_COPIES_Y} copies along y")
        for lb in ("rcb", "slab"):
            msp = f"f3p{n}gpu-{lb}.msp"
            write_msp(d, msp, title=f"Weak scaling {steps} steps - {n} GPU(s), one MPI rank per GPU, {lb.upper()}",
                      config=GPU_CONFIG, dir_name=f"W20K_{lb.upper()}_GPU_{n:02d}",
                      ny=n, steps=steps, lb=lb)
            cmds[f"{lb}_gpu"].append(launcher.gpu(d, msp, n, f"logs/{mname}/{lb}-gpu-{n:02d}.txt",
                                                  args.weak_gpu_time or m.get("weak_gpu_time", 1800)))
            if lb not in cpu_lbs:
                continue
            msp = f"f3p{n}gpu-{lb}-cpu.msp"
            write_msp(d, msp, title=f"Weak scaling {steps} steps - CPU equivalent of {n} GPU(s), {lb.upper()}",
                      config=args.cpu_config, dir_name=f"W20K_{lb.upper()}_CPU_{n:02d}",
                      ny=n, steps=steps, lb=lb)
            ranks = n * cpg // threads
            cmds[f"{lb}_cpu"].append(launcher.cpu(d, msp, ranks, threads,
                                                  f"logs/{mname}/{lb}-cpu-{n:02d}.txt",
                                                  args.weak_cpu_time))

    print(f"\n######## [{mname}] Weak scaling, {steps} steps, 400 000 fragments per GPU -> {os.path.relpath(d, HERE)}/")
    for key, lst in cmds.items():
        if not lst:
            continue
        lb, arch = key.split("_")
        what = "GPU" if arch == "gpu" else f"CPU (1 GPU = {cpg} cores, {threads} threads/rank)"
        path = write_commands(d, f"commands_{mname}_{key}.sh",
                              f"[{mname}] weak scaling {steps} steps, {lb.upper()}, {what}", lst)
        print(f"\n# {lb.upper()} - {what}")
        print_block(d, path, lst)


def node1(args, mname, m, launcher):
    d = prepare_dir("node1_100k", mname)
    steps = args.node_steps
    c = m["cpu_node_cores"]
    hyb = 8
    # (msp label, ranks, threads, description)
    cpu_runs = [
        ("cpu-omp", 1, c, f"full OpenMP 1x{c}"),
        ("cpu-mpi", c, 1, f"full MPI {c}x1"),
        ("cpu-hyb", c // hyb, hyb, f"hybrid {c // hyb}x{hyb}"),
    ]
    cmds = []
    for label, ranks, threads, desc in cpu_runs:
        msp = f"f3p-node-{label}.msp"
        write_msp(d, msp, title=f"One node, {steps} steps - CPU ({label[4:]})",
                  config=args.cpu_config, dir_name=f"N100K_{label.upper().replace('-', '_')}",
                  ny=1, steps=steps, lb="rcb")
        cmds.append(f"# {desc}")
        cmds.append(launcher.cpu(d, msp, ranks, threads, f"logs/{mname}/{label}-{ranks}x{threads}.txt",
                                 args.node_cpu_time))
    for g in m["node_gpus"]:
        msp = f"f3p-node-{g}gpu.msp"
        write_msp(d, msp, title=f"One node, {steps} steps - {g} GPU(s), one MPI rank per GPU",
                  config=GPU_CONFIG, dir_name=f"N100K_{g}GPU", ny=1, steps=steps, lb="rcb")
        cmds.append(f"# {g} GPU(s): {g * m.get('ranks_per_gpu', 1)} MPI x {m['threads_per_gpu']} OpenMP")
        cmds.append(launcher.gpu(d, msp, g, f"logs/{mname}/{g}gpu.txt", args.node_gpu_time or m.get("node_gpu_time", 7200)))

    path = write_commands(d, f"commands_{mname}_node1.sh",
                          f"[{mname}] one node, {steps} steps, 400 000 fragments, RCB", cmds)
    print(f"\n######## [{mname}] One node, {steps} steps, 400 000 fragments, RCB -> {os.path.relpath(d, HERE)}/")
    print_block(d, path, cmds)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--machine", choices=sorted(MACHINES), required=True)
    p.add_argument("--only", choices=["weak", "node1"], help="generate a single campaign")
    p.add_argument("--gpus", type=int, nargs="+", default=WEAK_GPUS, help="GPU counts of the weak scaling")
    p.add_argument("--weak-steps", type=int, default=20000)
    p.add_argument("--node-steps", type=int, default=100000)
    p.add_argument("--cpu-cores-per-gpu", type=int, default=0,
                   help="CPU equivalent of one GPU in the weak scaling (default: machine profile, "
                        "32 on topaze, 24 on adastra)")
    p.add_argument("--cpu-threads", type=int, default=8,
                   help="OpenMP threads per MPI rank of the weak-scaling CPU runs (default 8: "
                        "hybrid x8, the fastest CPU layout measured on case_40x1)")
    p.add_argument("--cpu-config", default=CPU_CONFIG,
                   help=f"exaDEM config of the CPU runs (default {CPU_CONFIG}; "
                        f"{GPU_CONFIG} runs the exact GPU operator list on CPU)")
    p.add_argument("--no-cpu-slab", action="store_true",
                   help="do not generate the CPU slab runs (only 6 cells along y per copy)")
    p.add_argument("--exe", "--exadem", dest="exe", default=os.environ.get("EXADEM", "exaDEM"),
                   help="exaDEM executable: path on the target machine, e.g. ~/build-exaDEM/exaDEM "
                        "(default: $EXADEM, else 'exaDEM' from the PATH)")
    p.add_argument("-A", "--account", default="", help="project / account (-A)")
    p.add_argument("--launcher-extra", default="", help="extra options of ccc_mprun / srun")
    p.add_argument("--weak-gpu-time", type=int, default=0,
                   help="time limit (s), weak GPU runs (default: weak_gpu_time of the machine, else 1800)")
    p.add_argument("--weak-cpu-time", type=int, default=7200, help="time limit (s), weak CPU runs")
    p.add_argument("--node-gpu-time", type=int, default=0,
                   help="time limit (s), one-node GPU runs (default: node_gpu_time of the machine, else 7200)")
    p.add_argument("--node-cpu-time", type=int, default=14400, help="time limit (s), one-node CPU runs")
    args = p.parse_args()

    m = MACHINES[args.machine]
    launcher = Launcher(args, m, args.machine)
    if args.only in (None, "weak"):
        weak(args, args.machine, m, launcher)
    if args.only in (None, "node1"):
        node1(args, args.machine, m, launcher)


if __name__ == "__main__":
    main()
