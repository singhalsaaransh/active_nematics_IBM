import datetime as dt
import json
import re
from pathlib import Path

import h5py

# ==================================================
# DIRECTORY & NAMING HELPERS
# ==================================================

_SHAPE_CODES = {
    (2, "circle"): "T",  # Torus
    (1, "circle"): "D",  # Disc
    (2, "line"): "C",  # Channel
    (1, "line"): "L",  # Line
}


def _build_base_directory(params: dict) -> str:
    """BASE DIRECTORY FROM FLUID, SOFTNESS, AND MEMBRANE GEOMETRY
    EXAMPLES: 'IST', 'NRD', 'NSC', 'IPB', 'NPB'"""

    fluid = "I" if params.get("ISO", False) else "N"
    memb = params.get("MEMBRANE", {})
    count = int(memb.get("count", 0))

    if count == 0:
        return f"{fluid}PB"

    stiff = memb.get("stiff", "none")
    pin_k = float(params.get("PINNING_STIFFNESS", 0.0))
    if stiff == "none" or pin_k == 0.0:
        mtype = "F"
    elif stiff == "all":
        mtype = "R"
    elif stiff in ("one", "two"):
        mtype = "S"
    else:
        raise ValueError(f"Unknown MEMBRANE.stiff value: {stiff!r}")

    shape = memb.get("shape", "circle")
    if (count, shape) not in _SHAPE_CODES:
        raise ValueError(
            f"Unsupported membrane geometry: count={count}, shape={shape!r}"
        )
    mshape = _SHAPE_CODES[(count, shape)]

    return f"{fluid}{mtype}{mshape}"


def _build_parameter_slug(params: dict) -> str:
    """BUILD CANONICAL PARAMETER SLUG FROM SIMULATION PARAMETERS"""

    parts = [
        f"NU{int(params['DYN_VISCOSITY']):02d}AL{int(params['ACTIVITY']):02d}"
    ]
    memb = params.get("MEMBRANE", {})
    count = int(memb.get("count", 0))

    if count == 0:
        return parts[0]

    ky = int(params.get("STRETCH_STIFFNESS", 0))
    kb = int(params.get("BENDING_STIFFNESS", 0))
    parts.append(f"KY{ky}KB{kb}")

    shape = memb.get("shape", "circle")
    if shape == "circle":
        parts.append(f"R{int(memb['radius'])}")

    if count == 2:
        parts.append(f"W{int(memb['width'])}")

    slack = memb.get("slack", "none")
    if slack != "none":
        ratio_str = f"{memb['ratio']}".replace(".", "P")
        parts.append(f"SLK{ratio_str}")

    act_in = float(params.get("ACTIVE_IN", 1.0))
    if act_in == 1.0:
        parts.append("ACT_I")
    elif act_in == 0.0:
        parts.append("ACT_O")
    else:
        parts.append("ACT_B")

    stiff = memb.get("stiff", "none")
    pin_k = float(params.get("PINNING_STIFFNESS", 0.0))
    if pin_k > 0.0 and stiff in ("one", "two"):
        # stiff='one' pins outer [:n_o] -> inner is soft (SFT_I)
        # stiff='two' pins inner [n_o:] -> outer is soft (SFT_O)
        parts.append("SFT_I" if stiff == "one" else "SFT_O")

    return "_".join(parts)


def build_run_path(
    params: dict,
    ensemble: int = 0,
    root: str = "/work/saaransh",
    yymm: None = None,
    create: bool = False,
) -> Path:
    """GENERATE CANONICAL RUN DIRECTORY: <root>/<YYMM>_<CODE>/<PARAM_SLUG>/<ENSEMBLE:03d>"""

    yymm = yymm or dt.datetime.now().strftime("%y%m")
    base = f"{yymm}_{_build_base_directory(params)}"
    slug = _build_parameter_slug(params)
    run_path = Path(root) / base / slug / f"{int(ensemble):03d}"
    if create:
        run_path.mkdir(parents=True, exist_ok=True)
    return run_path


def mirror_analysis_path(
    data_path: str,
    create: bool = True,
) -> Path:
    """MAP A .../data/... PATH TO ITS MIRRORED .../analysis/... DIRECTORY"""

    P = Path(data_path)
    parts = list(P.parts)
    for idx in range(len(parts) - 1, -1, -1):
        if parts[idx] == "data":
            parts[idx] = "analysis"
            break
    else:
        raise ValueError(
            f"Expected a 'data' directory component in path: {data_path}"
        )

    analysis_dir = Path(*parts)
    if create:
        analysis_dir.mkdir(parents=True, exist_ok=True)
    return analysis_dir


# ==================================================
# RUN & HDF5 FILE DISCOVERY
# ==================================================


def resolve_filenames(
    data_path: str,
    param_tag: None,
    file_number: int,
    scene: str,
) -> Path:
    """RESOLVE HDF5 BATCH FILE PATH FOR NEW OR LEGACY NAMING"""

    base = Path(data_path)
    if param_tag:
        return base / f"{param_tag}_{file_number:02d}__{scene}.h5"
    return base / f"batch_{file_number:02d}__{scene}.h5"


def _discover_batches(
    ensemble_dir: Path,
    param_tag: None,
    scene: str,
) -> list[int]:
    """FIND AND NUMERICALLY SORT AVAILABLE BATCH INDICES IN AN ENSEMBLE DIR"""

    if param_tag:
        pattern = re.compile(
            rf"^{re.escape(param_tag)}_(\d+)__{re.escape(scene)}\.h5$"
        )
    else:
        pattern = re.compile(rf"^batch_(\d+)__{re.escape(scene)}\.h5$")

    batches = []
    for entry in ensemble_dir.iterdir():
        if entry.is_file():
            m = pattern.match(entry.name)
            if m:
                batches.append(int(m.group(1)))
    return sorted(batches)


def resolve_run(
    run_dir: Path,
    scene: str = "velocity",
) -> dict:
    """AUTO-DISCOVER PARAMETERS, BATCHES, AND ENSEMBLES FROM A RUN OR ENSEMBLE DIR"""

    path = Path(run_dir)
    if not path.is_dir():
        raise FileNotFoundError(f"Directory not found: {path}")

    # determine whether run_dir is an ensemble folder or parent parameter folder
    ens_dirs = sorted(
        p
        for p in path.iterdir()
        if p.is_dir() and re.fullmatch(r"\d{3}", p.name)
    )
    if ens_dirs:
        ensembles = [p.name for p in ens_dirs]
        sample_dir = ens_dirs[0]
    else:
        ensembles = [path.name] if re.fullmatch(r"\d{3}", path.name) else []
        sample_dir = path

    # locate parameters.json (new) or *__parameters.json (legacy)
    new_param = sample_dir / "parameters.json"
    if new_param.is_file():
        param_file = new_param
        param_tag = None
    else:
        legacy = sorted(sample_dir.glob("*__parameters.json"))
        if not legacy:
            raise FileNotFoundError(
                f"No parameters.json or *__parameters.json found in {sample_dir}"
            )
        param_file = legacy[0]
        param_tag = param_file.name.removesuffix("__parameters.json")

    with open(param_file, "r") as json_file:
        params = json.load(json_file)

    file_list = _discover_batches(sample_dir, param_tag, scene)

    return {
        "run_dir": path,
        "sample_dir": sample_dir,
        "param_file": param_file,
        "params": params,
        "param_tag": param_tag,
        "file_list": file_list,
        "ensembles": ensembles,
    }


def build_frame_lookup(
    data_path: str,
    param_tag: None,
    file_list: list,
    scene: str = "velocity",
) -> list:
    """SCAN DATASET LENGTHS ACROSS BATCHED HDF5 FILES WITHOUT LOADING DATA

    ARGUMENTS
    ---------
    data_path : str
        directory containing HDF5 output files
    param_tag : str | None
        parameter prefix for legacy runs, or None for canonical batch_NNN__*.h5
    file_list : list
        list of batch file numbers to index
    scene : str
        dataset suffix used to count frames

    RETURNS
    -------
    frame_lookup : list
        list of (file_number, time_step) tuples"""

    frame_lookup = []

    for file_number in file_list:
        file_path = resolve_filenames(data_path, param_tag, file_number, scene)
        if not file_path.is_file():
            raise FileNotFoundError(f"Missing file: {file_path}")
        with h5py.File(file_path, "r") as h5:
            n_frames = h5["dataset"].shape[0]
        for time_step in range(n_frames):
            frame_lookup.append((file_number, time_step))

    return frame_lookup
