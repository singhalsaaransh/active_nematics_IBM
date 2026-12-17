#!/usr/bin/env python3
"""HDF5 DATA I/O AND CHECKPOINT MANAGER FOR 2D ACTIVE NEMATIC SIMULATIONS"""

import json
from pathlib import Path

import h5py
import numpy as np

# ==================================================
# IO MANAGER CLASS
# ==================================================


class IOManager:
    """MANAGE HDF5 SNAPSHOTS, PARAMETERS, AND CHECKPOINT LOADING"""

    def __init__(self, solver):
        """INITIALIZE IO MANAGER FROM SOLVER CONFIGURATION

        ARGUMENTS
        ---------
        solver : ActiveIBMSolver
            active solver instance holding simulation fields and IO settings"""

        # bind solver reference and IO configuration
        self.solver = solver
        self.save = bool(getattr(solver, "save", True))
        self.has_membrane = getattr(solver, "has_membrane", True)
        self.batch = int(getattr(solver, "batch", 50000))
        self.miss = int(getattr(solver, "miss", 200))
        self.relabel = int(getattr(solver, "relabel", 0))
        self.tag = getattr(solver, "tag", "./temp")

        # active open HDF5 file handles keyed by dataset name
        self._handles: dict[str, h5py.File] = {}

    def _field_registry(self) -> dict:
        """BUILD MAPPING OF DATASET NAME TO FIELD ARRAY AND MAXSHAPE

        RETURNS
        -------
        fields : dict
            mapping from dataset name to (field_array, maxshape_tuple)"""

        case = self.solver
        fields = {
            "velocity": (case.V, (None, 2, case.n_x, case.n_y)),
            "nematic": (case.Q, (None, 2, case.n_x, case.n_y)),
        }
        if self.has_membrane:
            fields["membrane"] = (case.X, (None, 2, case.n_b))
            fields["mask"] = (case.M, (None, case.n_x, case.n_y))
        return fields

    # ==================================================
    # PARAMETER AND CHECKPOINT HELPERS
    # ==================================================

    @staticmethod
    def save_parameters(
        parameters: dict,
        out_dir: str,
    ):
        """WRITE SIMULATION PARAMETERS TO JSON FILE

        ARGUMENTS
        ---------
        parameters : dict
            simulation parameter dictionary
        run_dir : str | Path
            output run directory where 'parameters.json' is written"""

        # ensure run directory exists before writing
        out_path = Path(out_dir) / "parameters.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as json_file:
            json.dump(parameters, json_file, indent=4)

    @staticmethod
    def load_checkpoint(solver):
        """LOAD SIMULATION FIELDS FROM CHECKPOINT HDF5 FILES

        ARGUMENTS
        ---------
        solver : ActiveIBMSolver
            solver instance with target pre-allocated field arrays"""

        where = Path(solver.where)
        t = solver.when
        prefix = where / f"batch_{solver.which:02d}"
        # if (where / f"batch_{solver.which:03d}__velocity.h5").is_file():
        #     prefix = str(new_prefix)
        # else:
        #     prefix = f"{solver.where}_{solver.which:02d}"

        with h5py.File(f"{prefix}__velocity.h5", "r") as f:
            solver.V[0,] = np.asarray(f["dataset"][t,])

        with h5py.File(f"{prefix}__nematic.h5", "r") as f:
            solver.Q[0,] = np.asarray(f["dataset"][t,])

        if solver.has_membrane:
            with h5py.File(f"{prefix}__membrane.h5", "r") as f:
                solver.X[0,] = np.asarray(f["dataset"][t,])

            with h5py.File(f"{prefix}__mask.h5", "r") as f:
                solver.M[0,] = np.asarray(f["dataset"][t,])

    # ==================================================
    # BATCHED HDF5 STREAMING
    # ==================================================

    def open_files(self, time_step: int):
        """OPEN A NEW BATCH OF HDF5 FILES AND WRITE THE INITIAL FRAME

        ARGUMENTS
        ---------
        time_step : int
            current simulation step index used to compute batch number"""

        # close any previously open handles and create output directory
        self.close_files()
        out_dir = Path(self.tag)
        out_dir.mkdir(parents=True, exist_ok=True)

        file_number = time_step // self.batch + self.relabel + 1
        for name, (field, shape) in self._field_registry().items():
            file_path = out_dir / f"batch_{file_number:02d}__{name}.h5"
            h5 = h5py.File(file_path, "w")
            h5.create_dataset(
                "dataset",
                data=field.astype(np.float32),
                dtype=np.float32,
                compression="lzf",
                chunks=True,
                maxshape=shape,
            )
            self._handles[name] = h5

    def append_snapshot(self):
        """APPEND CURRENT SOLVER STATE TO OPEN HDF5 DATASETS"""

        for name, (field, _) in self._field_registry().items():
            h5 = self._handles.get(name)
            if h5 is None:
                continue
            dset = h5["dataset"]
            idx = field.shape[0]
            dset.resize((dset.shape[0] + idx), axis=0)
            dset[-idx:] = field

    def save_step(self, time_step: int):
        """HANDLE PER-STEP BATCH CREATION, SNAPSHOT APPENDING, AND CLOSING

        ARGUMENTS
        ---------
        time_step : int
            current simulation step index"""

        if not self.save:
            return

        if time_step % self.batch == 0:
            self.open_files(time_step)
        elif time_step % self.miss == 0:
            self.append_snapshot()

        if (time_step + 1) % self.batch == 0:
            self.close_files()

    def close_files(self):
        """FLUSH AND SAFELY CLOSE ALL OPEN HDF5 FILE HANDLES"""

        for h5 in self._handles.values():
            try:
                if h5 and h5.id.valid:
                    h5.flush()
                    h5.close()
            except (OSError, ValueError, RuntimeError):
                pass
        self._handles.clear()
