# 2D Active Nematic IBM Solver

2D active nematic fluid solver coupled with immersed elastic membranes using the Immersed Boundary Method (IBM) on a periodic staggered MAC grid.

## Overview

- **Fluid & Active Stress:** Solves the unsteady Stokes equation with optional substrate friction (when `FLUID_FRICTION != 0`) and active nematic stress (`-ACTIVITY * div(M * Q)`) on a periodic staggered grid, projecting velocity via a discrete Fourier Helmholtz-Leray projector (incompressible when `BLK_VISCOSITY == 0`, compressible otherwise).
- **Nematic Order Dynamics:** Evolves the symmetric traceless `Q`-tensor (`Q_xx`, `Q_xy`) under advection, corotation, flow alignment, Frank elasticity, Landau-de Gennes bulk free energy (`ISO = true` isotropic vs. `ISO = false` nematic), and boundary anchoring at membrane interfaces.
- **Immersed Elastic Membranes:** Supports 1- or 2-membrane geometries (`circle` → disc/torus, `line` → line/channel; `rigid`, `soft`, or `free` pinning; optional excess-length `slack`) with stretching, bending, and pinning forces exchanged via a 4-point Peskin discrete delta. A Poisson level-set solve builds the active-region indicator mask `M` (and `grad M`) inside, outside, or on both sides (`ACTIVE_IN`).
- **Time Integration & I/O:** Advances Eulerian (`V`, `Q`, `M`) and Lagrangian (`X`) fields using a 2nd-order Heun (RK2 predictor-corrector) scheme and streams batched, `lzf`-compressed `float32` HDF5 snapshots (`batch_NN__*.h5`).

---

## File Layout

```text
.
├── solver.py                  # ActiveIBMSolver PDE/IBM physics, RK2 loop & CLI
├── solver_fields.py           # membraneField geometry, connectivity & stiffness
├── solver_io_manager.py       # Batched HDF5 snapshot streaming & checkpoint loading
├── solver_parameters.json     # Default simulation parameters
├── hpc_sweep.sh               # SLURM parameter sweep submission script
└── utils/
    ├── _solver_tools.py       # Finite-difference, interpolation & Numba kernels
    └── _analysis_tools.py     # Canonical run directory & slug builder
```

---

## Dependencies

- **Required:** `numpy`, `h5py`
- **Optional:** `numba` (falls back to vectorized NumPy if missing), `progressbar2` (falls back to plain `range` if missing)

---

## Usage

### Local Simulation

Edit `solver_parameters.json` (set `"hpc": false`, `"folder"` to your output root, and physics/`MEMBRANE` settings; set `MEMBRANE.count = 0` for a membrane-free periodic box), then run from this directory:

```bash
python3 solver.py
# or specify a custom config file:
python3 solver.py -c path/to/parameters.json
```

### HPC Sweep (SLURM)

Set `"hpc": true` in `solver_parameters.json`, configure sweep arrays in `hpc_sweep.sh`, and submit:

```bash
./hpc_sweep.sh
```

In HPC mode, `solver.py` reads positional arguments (`ensemble [W R | ACTIVITY]`), sets `X_SIZE = Y_SIZE = 4.5 * R` when `MEMBRANE.count != 0`, and writes outputs under `/work/saaransh/data/...`.

---

## Output Directory & Naming

Simulations are written to:

```text
<root>/<YYMM>_<CODE>/<PARAM_SLUG>/<ENSEMBLE:03d>/
├── parameters.json
├── batch_01__velocity.h5
├── batch_01__nematic.h5
├── batch_01__membrane.h5      # omitted when MEMBRANE.count == 0
└── batch_01__mask.h5          # omitted when MEMBRANE.count == 0
```

- **`<CODE>`:** `<I|N>PB` for periodic box (`count == 0`), or `<I|N><R|S|F><T|D|C|L>` for isotropic/nematic fluid (`I`/`N`), rigid/soft/free membrane (`R`/`S`/`F`), and torus/disc/channel/line (`T`/`D`/`C`/`L`).
- **`<PARAM_SLUG>`:** `NU{:02d}AL{:02d}` followed by optional tokens `KY{int}KB{int}`, `R{int}`, `W{int}`, `SLK{ratio}`, `ACT_{I|O|B}`, and `SFT_{I|O}`.
- **Batches:** 2-digit zero-padded (`batch_01__<field>.h5`, `batch_02__<field>.h5`, ...).
