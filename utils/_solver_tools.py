import numpy as np

# fmt: off
try:
    from numba import njit, prange
    HAS_NUMBA = True
except ImportError:
    def njit(*args, **kwargs):
        def decorator(func):
            return func
        return decorator
    HAS_NUMBA = False
    prange = range
# fmt: on

# ==================================================
# NUMBA JIT KERNELS (PBC)
# ==================================================


@njit(fastmath=True)
def _numba_laplacian_2d(field, inv_step_sq, out):
    n_x, n_y = field.shape
    for i in prange(n_x):
        ip1 = (i + 1) if (i + 1 < n_x) else 0
        im1 = (i - 1) if (i - 1 >= 0) else (n_x - 1)
        for j in range(n_y):
            jp1 = (j + 1) if (j + 1 < n_y) else 0
            jm1 = (j - 1) if (j - 1 >= 0) else (n_y - 1)
            out[i, j] = (
                field[ip1, j]
                + field[im1, j]
                + field[i, jp1]
                + field[i, jm1]
                - 4.0 * field[i, j]
            ) * inv_step_sq


@njit(fastmath=True)
def _numba_laplacian_3d(field, inv_step_sq, out):
    n_t, n_x, n_y = field.shape
    for t in prange(n_t):
        for i in range(n_x):
            ip1 = (i + 1) if (i + 1 < n_x) else 0
            im1 = (i - 1) if (i - 1 >= 0) else (n_x - 1)
            for j in range(n_y):
                jp1 = (j + 1) if (j + 1 < n_y) else 0
                jm1 = (j - 1) if (j - 1 >= 0) else (n_y - 1)
                out[t, i, j] = (
                    field[t, ip1, j]
                    + field[t, im1, j]
                    + field[t, i, jp1]
                    + field[t, i, jm1]
                    - 4.0 * field[t, i, j]
                ) * inv_step_sq


@njit(fastmath=True)
def _numba_ddx_central_2d(field, inv_step, out):
    n_x, n_y = field.shape
    for i in prange(n_x):
        ip1 = (i + 1) if (i + 1 < n_x) else 0
        im1 = (i - 1) if (i - 1 >= 0) else (n_x - 1)
        for j in range(n_y):
            out[i, j] = (field[ip1, j] - field[im1, j]) * inv_step


@njit(fastmath=True)
def _numba_ddx_forward_2d(field, inv_step, out):
    n_x, n_y = field.shape
    for i in range(n_x):
        ip1 = (i + 1) if (i + 1 < n_x) else 0
        for j in range(n_y):
            out[i, j] = (field[ip1, j] - field[i, j]) * inv_step


@njit(fastmath=True)
def _numba_ddx_backward_2d(field, inv_step, out):
    n_x, n_y = field.shape
    for i in range(n_x):
        im1 = (i - 1) if (i - 1 >= 0) else (n_x - 1)
        for j in range(n_y):
            out[i, j] = (field[i, j] - field[im1, j]) * inv_step


@njit(fastmath=True)
def _numba_ddy_central_2d(field, inv_step, out):
    n_x, n_y = field.shape
    for i in prange(n_x):
        for j in range(n_y):
            jp1 = (j + 1) if (j + 1 < n_y) else 0
            jm1 = (j - 1) if (j - 1 >= 0) else (n_y - 1)
            out[i, j] = (field[i, jp1] - field[i, jm1]) * inv_step


@njit(fastmath=True)
def _numba_ddy_forward_2d(field, inv_step, out):
    n_x, n_y = field.shape
    for i in range(n_x):
        for j in range(n_y):
            jp1 = (j + 1) if (j + 1 < n_y) else 0
            out[i, j] = (field[i, jp1] - field[i, j]) * inv_step


@njit(fastmath=True)
def _numba_ddy_backward_2d(field, inv_step, out):
    n_x, n_y = field.shape
    for i in range(n_x):
        for j in range(n_y):
            jm1 = (j - 1) if (j - 1 >= 0) else (n_y - 1)
            out[i, j] = (field[i, j] - field[i, jm1]) * inv_step


@njit(fastmath=True)
def _numba_ddx_central_3d(field, inv_step, out):
    n_t, n_x, n_y = field.shape
    for t in prange(n_t):
        for i in range(n_x):
            ip1 = (i + 1) if (i + 1 < n_x) else 0
            im1 = (i - 1) if (i - 1 >= 0) else (n_x - 1)
            for j in range(n_y):
                out[t, i, j] = (field[t, ip1, j] - field[t, im1, j]) * inv_step


@njit(fastmath=True)
def _numba_ddy_central_3d(field, inv_step, out):
    n_t, n_x, n_y = field.shape
    for t in prange(n_t):
        for i in range(n_x):
            for j in range(n_y):
                jp1 = (j + 1) if (j + 1 < n_y) else 0
                jm1 = (j - 1) if (j - 1 >= 0) else (n_y - 1)
                out[t, i, j] = (field[t, i, jp1] - field[t, i, jm1]) * inv_step


@njit(fastmath=True)
def _numba_discrete_delta(pos_x, pos_y, out):
    n_b = pos_x.shape[0]
    for k in range(n_b):
        px = pos_x[k]
        py = pos_y[k]
        qx = np.sqrt(1.0 + 4.0 * px * (1.0 - px))
        qy = np.sqrt(1.0 + 4.0 * py * (1.0 - py))

        dx0 = (3.0 - 2.0 * px - qx) * 0.125
        dx1 = (3.0 - 2.0 * px + qx) * 0.125
        dx2 = (1.0 + 2.0 * px + qx) * 0.125
        dx3 = (1.0 + 2.0 * px - qx) * 0.125

        dy0 = (3.0 - 2.0 * py - qy) * 0.125
        dy1 = (3.0 - 2.0 * py + qy) * 0.125
        dy2 = (1.0 + 2.0 * py + qy) * 0.125
        dy3 = (1.0 + 2.0 * py - qy) * 0.125

        out[k, 0, 0] = dx0 * dy0
        out[k, 0, 1] = dx0 * dy1
        out[k, 0, 2] = dx0 * dy2
        out[k, 0, 3] = dx0 * dy3

        out[k, 1, 0] = dx1 * dy0
        out[k, 1, 1] = dx1 * dy1
        out[k, 1, 2] = dx1 * dy2
        out[k, 1, 3] = dx1 * dy3

        out[k, 2, 0] = dx2 * dy0
        out[k, 2, 1] = dx2 * dy1
        out[k, 2, 2] = dx2 * dy2
        out[k, 2, 3] = dx2 * dy3

        out[k, 3, 0] = dx3 * dy0
        out[k, 3, 1] = dx3 * dy1
        out[k, 3, 2] = dx3 * dy2
        out[k, 3, 3] = dx3 * dy3


@njit(fastmath=True)
def _numba_interp_x_forward_2d(field, out):
    n_x, n_y = field.shape
    for i in range(n_x):
        ip1 = (i + 1) if (i + 1 < n_x) else 0
        for j in range(n_y):
            out[i, j] = 0.5 * (field[ip1, j] + field[i, j])


@njit(fastmath=True)
def _numba_interp_x_backward_2d(field, out):
    n_x, n_y = field.shape
    for i in range(n_x):
        im1 = (i - 1) if (i - 1 >= 0) else (n_x - 1)
        for j in range(n_y):
            out[i, j] = 0.5 * (field[i, j] + field[im1, j])


@njit(fastmath=True)
def _numba_interp_y_forward_2d(field, out):
    n_x, n_y = field.shape
    for i in range(n_x):
        for j in range(n_y):
            jp1 = (j + 1) if (j + 1 < n_y) else 0
            out[i, j] = 0.5 * (field[i, jp1] + field[i, j])


@njit(fastmath=True)
def _numba_interp_y_backward_2d(field, out):
    n_x, n_y = field.shape
    for i in range(n_x):
        for j in range(n_y):
            jm1 = (j - 1) if (j - 1 >= 0) else (n_y - 1)
            out[i, j] = 0.5 * (field[i, j] + field[i, jm1])


@njit(fastmath=True)
def _numba_spread_staggered(
    force,
    norm,
    normal,
    delta_sx,
    index_sx,
    delta_sy,
    index_sy,
    scale_f,
    force_x,
    force_y,
    normal_x,
    normal_y,
):
    n_x, n_y = force_x.shape
    n_b = force.shape[1]
    for k in range(n_b):
        # force and normal at point k on membrane
        F_x = scale_f * force[0, k]
        F_y = scale_f * force[1, k]
        N_x = norm[k] * normal[0, k]
        N_y = norm[k] * normal[1, k]

        for i in range(4):
            # x indices staggered on x/y
            ix_sx = (index_sx[0, k] + i - 1) % n_x
            ix_sy = (index_sy[0, k] + i - 1) % n_x
            for j in range(4):
                # y indices staggered on x/y
                iy_sx = (index_sx[1, k] + j - 1) % n_y
                iy_sy = (index_sy[1, k] + j - 1) % n_y
                # discrete delta staggered on x/y
                δ_sx = delta_sx[k, i, j]
                δ_sy = delta_sy[k, i, j]
                # force and normal component x/y
                force_x[ix_sx, iy_sx] += F_x * δ_sx
                normal_x[ix_sx, iy_sx] += N_x * δ_sx
                force_y[ix_sy, iy_sy] += F_y * δ_sy
                normal_y[ix_sy, iy_sy] += N_y * δ_sy


@njit(fastmath=True)
def _numba_interp_staggered(
    velocity,
    delta_sx,
    index_sx,
    delta_sy,
    index_sy,
    U,
):
    n_x, n_y = velocity.shape[-2], velocity.shape[-1]
    n_b = U.shape[1]
    for k in range(n_b):
        ux_sum = 0.0
        uy_sum = 0.0
        for i in range(4):
            ix_sx = (index_sx[0, k] + i - 1) % n_x
            ix_sy = (index_sy[0, k] + i - 1) % n_x
            for j in range(4):
                iy_sx = (index_sx[1, k] + j - 1) % n_y
                iy_sy = (index_sy[1, k] + j - 1) % n_y
                ux_sum += delta_sx[k, i, j] * velocity[0, ix_sx, iy_sx]
                uy_sum += delta_sy[k, i, j] * velocity[1, ix_sy, iy_sy]
        U[0, k] = ux_sum
        U[1, k] = uy_sum


# ==================================================
# BASIC TOOLS METHODS
# ==================================================


def _pick(
    dimension: int,
    axis: int,
    value,
) -> tuple:
    """GENERATE N-DIMENSIONAL SLICE TUPLE TARGETING A SINGLE AXIS"""
    indices = [slice(None)] * dimension
    indices[axis] = value
    return tuple(indices)


def first_order_derivative(
    field: np.ndarray,
    step: float = 0.5,
    axis: int = 0,
    boundary: str = "periodic",
    bulk: str = "central",
    out=None,
) -> np.ndarray:
    """CALCULATE FIRST ORDER DERIVATIVE

    ARGUMENTS
    ---------
    field : numpy.ndarray
        input field data
    step : float
        discrete step size for the derivative
    axis : int
        axis along which derivative is taken
    boundary : str ('periodic', 'dirichlet', 'neumann')
        choice of boundary condition
    bulk : str ('central', 'forward', 'backward')
        choice of derivative scheme
    out : numpy.ndarray | None
        pre-allocated output array

    RETURNS
    -------
    out : numpy.ndarray
        first order derivative matching field shape"""

    # validate input dimensions and normalize negative axis
    D = field.ndim
    A = axis if axis >= 0 else axis + D
    if A >= D:
        raise ValueError("axis is out of bounds for the data")

    if out is None:
        out = np.empty_like(field)

    inv_step = 1.0 / step

    # Numba JIT accelerated for 2D/3D periodic central derivatives
    if HAS_NUMBA and boundary == "periodic" and bulk == "central":
        scale = 0.5 * inv_step
        if D == 2:
            if A == 0:
                _numba_ddx_central_2d(field, scale, out)
                return out
            elif A == 1:
                _numba_ddy_central_2d(field, scale, out)
                return out
        elif D == 3:
            if A == 1:
                _numba_ddx_central_3d(field, scale, out)
                return out
            elif A == 2:
                _numba_ddy_central_3d(field, scale, out)
                return out

    # Numba JIT accelerated for 2D periodic forward/backward derivatives
    if HAS_NUMBA and boundary == "periodic" and D == 2:
        if bulk == "forward":
            if A == 0:
                _numba_ddx_forward_2d(field, inv_step, out)
                return out
            elif A == 1:
                _numba_ddy_forward_2d(field, inv_step, out)
                return out
        if bulk == "backward":
            if A == 0:
                _numba_ddx_backward_2d(field, inv_step, out)
                return out
            elif A == 1:
                _numba_ddy_backward_2d(field, inv_step, out)
                return out

    # fast path for last two axes (A={-2: x, -1: y})
    # fmt: off
    if A == D - 2:
        if bulk == "central":
            np.subtract(
                field[..., 2:, :], field[..., :-2, :], out=out[..., 1:-1, :]
            )
            np.subtract(
                field[..., 1, :], field[..., -1, :], out=out[..., 0, :]
            )
            np.subtract(
                field[..., 0, :], field[..., -2, :], out=out[..., -1, :]
            )
            scale = 0.5 * inv_step
        elif bulk == "forward":
            np.subtract(
                field[..., 1:, :], field[..., :-1, :], out=out[..., :-1, :]
            )
            np.subtract(
                field[..., 0, :], field[..., -1, :], out=out[..., -1, :]
            )
            scale = inv_step
        elif bulk == "backward":
            np.subtract(
                field[..., 1:, :], field[..., :-1, :], out=out[..., 1:, :]
            )
            np.subtract(
                field[..., 0, :], field[..., -1, :], out=out[..., 0, :]
            )
            scale = inv_step
        else:
            raise ValueError(f"Unknown bulk scheme '{bulk}'")

        out *= scale

        if boundary == "dirichlet":
            np.subtract(
                field[..., 1, :], field[..., 0, :], out=out[..., 0, :]
            )
            out[..., 0, :] *= inv_step
            np.subtract(
                field[..., -1, :], field[..., -2, :], out=out[..., -1, :]
            )
            out[..., -1, :] *= inv_step
        elif boundary == "neumann":
            out[..., 0, :] = 0.0
            out[..., -1, :] = 0.0

        return out

    if A == D - 1:
        if bulk == "central":
            np.subtract(
                field[..., :, 2:], field[..., :, :-2], out=out[..., :, 1:-1]
            )
            np.subtract(
                field[..., :, 1], field[..., :, -1], out=out[..., :, 0]
            )
            np.subtract(
                field[..., :, 0], field[..., :, -2], out=out[..., :, -1]
            )
            scale = 0.5 * inv_step
        elif bulk == "forward":
            np.subtract(
                field[..., :, 1:], field[..., :, :-1], out=out[..., :, :-1]
            )
            np.subtract(
                field[..., :, 0], field[..., :, -1], out=out[..., :, -1]
            )
            scale = inv_step
        elif bulk == "backward":
            np.subtract(
                field[..., :, 1:], field[..., :, :-1], out=out[..., :, 1:]
            )
            np.subtract(
                field[..., :, 0], field[..., :, -1], out=out[..., :, 0]
            )
            scale = inv_step
        else:
            raise ValueError(f"Unknown bulk scheme '{bulk}'")

        out *= scale

        if boundary == "dirichlet":
            np.subtract(
                field[..., :, 1], field[..., :, 0], out=out[..., :, 0]
            )
            out[..., :, 0] *= inv_step
            np.subtract(
                field[..., :, -1], field[..., :, -2], out=out[..., :, -1]
            )
            out[..., :, -1] *= inv_step
        elif boundary == "neumann":
            out[..., :, 0] = 0.0
            out[..., :, -1] = 0.0

        return out
    # fmt: on

    # general N-dimensional axis fallback
    iz0 = _pick(D, A, 0)
    ip1 = _pick(D, A, 1)
    im1 = _pick(D, A, -1)
    im2 = _pick(D, A, -2)

    if bulk == "central":
        np.subtract(
            field[_pick(D, A, slice(2, None))],
            field[_pick(D, A, slice(None, -2))],
            out=out[_pick(D, A, slice(1, -1))],
        )
        np.subtract(field[ip1], field[im1], out=out[iz0])
        np.subtract(field[iz0], field[im2], out=out[im1])
        out *= 0.5 * inv_step
    elif bulk == "forward":
        np.subtract(
            field[_pick(D, A, slice(1, None))],
            field[_pick(D, A, slice(None, -1))],
            out=out[_pick(D, A, slice(None, -1))],
        )
        np.subtract(field[iz0], field[im1], out=out[im1])
        out *= inv_step
    elif bulk == "backward":
        np.subtract(
            field[_pick(D, A, slice(1, None))],
            field[_pick(D, A, slice(None, -1))],
            out=out[_pick(D, A, slice(1, None))],
        )
        np.subtract(field[iz0], field[im1], out=out[iz0])
        out *= inv_step
    else:
        raise ValueError(f"Unknown bulk scheme '{bulk}'")

    # apply non-periodic boundary overrides if requested
    if boundary == "dirichlet":
        np.subtract(field[ip1], field[iz0], out=out[iz0])
        out[iz0] *= inv_step
        np.subtract(field[im1], field[im2], out=out[im1])
        out[im1] *= inv_step
    elif boundary == "neumann":
        out[iz0] = 0.0
        out[im1] = 0.0

    return out


def second_order_derivative(
    field: np.ndarray,
    step: float = 1.0,
    axis: int = 0,
    boundary: str = "periodic",
    out=None,
) -> np.ndarray:
    """CALCULATE SECOND ORDER DERIVATIVE USING CENTRAL DIFFERENCE

    ARGUMENTS
    ---------
    field : numpy.ndarray
        input field data
    step : float
        discrete step size for the derivative
    axis : int
        axis along which derivative is taken
    boundary : str ('periodic', 'dirichlet', 'neumann')
        choice of boundary condition
    out : numpy.ndarray | None
        pre-allocated output array

    RETURNS
    -------
    out : numpy.ndarray
        second order derivative matching field shape"""

    # validate input dimensions and normalize negative axis
    D = field.ndim
    A = axis if axis >= 0 else axis + D
    if A >= D:
        raise ValueError("axis is out of bounds for the data")

    if out is None:
        out = np.empty_like(field)

    inv_step_sq = 1.0 / (step * step)

    # fast in-place path for axis -2 (avoids temporary 2MB array allocations)
    if A == D - 2:
        out_mid = out[..., 1:-1, :]
        np.subtract(field[..., 2:, :], field[..., 1:-1, :], out=out_mid)
        out_mid -= field[..., 1:-1, :]
        out_mid += field[..., :-2, :]

        if boundary == "periodic":
            out[..., 0, :] = (
                field[..., 1, :] + field[..., -1, :] - 2.0 * field[..., 0, :]
            )
            out[..., -1, :] = (
                field[..., 0, :] + field[..., -2, :] - 2.0 * field[..., -1, :]
            )
        elif boundary == "dirichlet":
            out[..., 0, :] = (
                field[..., 2, :] - 2.0 * field[..., 1, :] + field[..., 0, :]
            )
            out[..., -1, :] = (
                field[..., -3, :] - 2.0 * field[..., -2, :] + field[..., -1, :]
            )
        elif boundary == "neumann":
            out[..., 0, :] = 2.0 * (field[..., 1, :] - field[..., 0, :])
            out[..., -1, :] = 2.0 * (field[..., -2, :] - field[..., -1, :])

        out *= inv_step_sq
        return out

    # fast in-place path for axis -1 (avoids temporary 2MB array allocations)
    if A == D - 1:
        out_mid = out[..., :, 1:-1]
        np.subtract(field[..., :, 2:], field[..., :, 1:-1], out=out_mid)
        out_mid -= field[..., :, 1:-1]
        out_mid += field[..., :, :-2]

        if boundary == "periodic":
            out[..., :, 0] = (
                field[..., :, 1] + field[..., :, -1] - 2.0 * field[..., :, 0]
            )
            out[..., :, -1] = (
                field[..., :, 0] + field[..., :, -2] - 2.0 * field[..., :, -1]
            )
        elif boundary == "dirichlet":
            out[..., :, 0] = (
                field[..., :, 2] - 2.0 * field[..., :, 1] + field[..., :, 0]
            )
            out[..., :, -1] = (
                field[..., :, -3] - 2.0 * field[..., :, -2] + field[..., :, -1]
            )
        elif boundary == "neumann":
            out[..., :, 0] = 2.0 * (field[..., :, 1] - field[..., :, 0])
            out[..., :, -1] = 2.0 * (field[..., :, -2] - field[..., :, -1])

        out *= inv_step_sq
        return out

    # general N-dimensional axis fallback
    i_mid = _pick(D, A, slice(1, -1))
    out_mid = out[i_mid]
    np.subtract(field[_pick(D, A, slice(2, None))], field[i_mid], out=out_mid)
    out_mid -= field[i_mid]
    out_mid += field[_pick(D, A, slice(None, -2))]

    iz0 = _pick(D, A, 0)
    ip1 = _pick(D, A, 1)
    im1 = _pick(D, A, -1)
    im2 = _pick(D, A, -2)

    if boundary == "periodic":
        out[iz0] = field[ip1] + field[im1] - 2.0 * field[iz0]
        out[im1] = field[iz0] + field[im2] - 2.0 * field[im1]
    elif boundary == "dirichlet":
        out[iz0] = field[_pick(D, A, 2)] - 2.0 * field[ip1] + field[iz0]
        out[im1] = field[_pick(D, A, -3)] - 2.0 * field[im2] + field[im1]
    elif boundary == "neumann":
        out[iz0] = 2.0 * (field[ip1] - field[iz0])
        out[im1] = 2.0 * (field[im2] - field[im1])

    out *= inv_step_sq
    return out


def laplacian(
    field: np.ndarray,
    step: float = 1.0,
    boundary: str = "periodic",
    out=None,
) -> np.ndarray:
    """CALCULATE LAPLACIAN USING CENTRAL DIFFERENCE

    ARGUMENTS
    ---------
    field : numpy.ndarray [..., N_X, N_Y]
        input field data
    step : float
        discrete grid spacing
    boundary : str ('periodic', 'dirichlet', 'neumann')
        choice of boundary condition
    out : numpy.ndarray | None
        pre-allocated output array

    RETURNS
    -------
    out : numpy.ndarray
        Laplacian matching field shape"""

    if out is None:
        out = np.empty_like(field)

    inv_step_sq = 1.0 / (step * step)

    # Numba JIT accelerated
    if HAS_NUMBA and boundary == "periodic":
        if field.ndim == 2:
            _numba_laplacian_2d(field, inv_step_sq, out)
            return out
        elif field.ndim == 3:
            _numba_laplacian_3d(field, inv_step_sq, out)
            return out

    # fast fused 5-point stencil for periodic boundary conditions (zero temp arrays)
    if boundary == "periodic":
        # accumulate x-neighbors into out
        np.add(field[..., 2:, :], field[..., :-2, :], out=out[..., 1:-1, :])
        np.add(field[..., 1, :], field[..., -1, :], out=out[..., 0, :])
        np.add(field[..., 0, :], field[..., -2, :], out=out[..., -1, :])

        # accumulate y-neighbors in-place
        out[..., :, 1:-1] += field[..., :, 2:]
        out[..., :, 1:-1] += field[..., :, :-2]
        out[..., :, 0] += field[..., :, 1]
        out[..., :, 0] += field[..., :, -1]
        out[..., :, -1] += field[..., :, 0]
        out[..., :, -1] += field[..., :, -2]

        # subtract 4 * field and scale by 1 / step^2 in-place
        out -= 4.0 * field
        out *= inv_step_sq
        return out

    # non-periodic boundary conditions: sum second derivatives along -2 and -1
    second_order_derivative(
        field, step=step, axis=-2, boundary=boundary, out=out
    )
    out += second_order_derivative(field, step=step, axis=-1, boundary=boundary)
    return out


def interpolate_grid(
    field: np.ndarray,
    grid_on: str,
    grid_to: str,
    out=None,
) -> np.ndarray:
    """INTERPOLATE DATA FROM ONE 2D GRID TO ANOTHER (assumes PBC)

    ARGUMENTS
    ---------
    field : numpy.ndarray [..., N_X, N_Y]
        input array
    grid_on : str ('center', 'stagger_x', 'stagger_y')
        input grid type
    grid_to : str ('center', 'stagger_x', 'stagger_y')
        target grid type
    out : numpy.ndarray | None [..., N_X, N_Y]
        pre-allocated output array

    RETURNS
    -------
    out : numpy.ndarray [..., N_X, N_Y]
        interpolated array"""

    D = field.ndim
    if out is None:
        out = np.empty_like(field)

    if HAS_NUMBA and D == 2:
        if grid_on == "center":
            if grid_to == "stagger_x":
                _numba_interp_x_forward_2d(field, out)
                return out
            elif grid_to == "stagger_y":
                _numba_interp_y_forward_2d(field, out)
                return out
        elif grid_on == "stagger_x" and grid_to == "center":
            _numba_interp_x_backward_2d(field, out)
            return out
        elif grid_on == "stagger_y" and grid_to == "center":
            _numba_interp_y_backward_2d(field, out)
            return out

    # centered to staggered grids (half-step forward along axis, in-place)
    # fmt: off
    if grid_on == "center":
        if grid_to == "stagger_x":
            np.add(
                field[..., 1:, :], field[..., :-1, :], out=out[..., :-1, :]
            )
            np.add(
                field[..., 0, :], field[..., -1, :], out=out[..., -1, :]
            )
            out *= 0.5
            return out

        if grid_to == "stagger_y":
            np.add(
                field[..., :, 1:], field[..., :, :-1], out=out[..., :, :-1]
            )
            np.add(
                field[..., :, 0], field[..., :, -1], out=out[..., :, -1]
            )
            out *= 0.5
            return out

    # staggered grids to centered (half-step backward along axis, in-place)
    elif grid_on == "stagger_x":
        if grid_to == "center":
            np.add(field[..., :-1, :], field[..., 1:, :], out=out[..., 1:, :])
            np.add(field[..., -1, :], field[..., 0, :], out=out[..., 0, :])
            out *= 0.5
            return out

        if grid_to == "stagger_y":
            # 4-point corner averaging between x-face and y-face
            f_rx = np.roll(field, 1, axis=-2)
            out[...] = 0.25 * (
                f_rx
                + np.roll(field, -1, axis=-1)
                + np.roll(f_rx, -1, axis=-1)
                + field
            )
            return out

    elif grid_on == "stagger_y":
        if grid_to == "center":
            np.add(field[..., :, :-1], field[..., :, 1:], out=out[..., :, 1:])
            np.add(field[..., :, -1], field[..., :, 0], out=out[..., :, 0])
            out *= 0.5
            return out

        if grid_to == "stagger_x":
            # 4-point corner averaging between y-face and x-face
            f_rx = np.roll(field, -1, axis=-2)
            out[...] = 0.25 * (
                f_rx
                + np.roll(field, 1, axis=-1)
                + np.roll(f_rx, 1, axis=-1)
                + field
            )
            return out

    raise ValueError(f"Unsupported grid interpolation: {grid_on} -> {grid_to}")


def discrete_delta(
    position_x: np.ndarray,
    position_y: np.ndarray,
    out=None,
) -> np.ndarray:
    """GENERATES A REGULARIZED PESKIN 4 POINT DELTA FUNCTION IN 2D

    ARGUMENTS
    ---------
    position_x : numpy.ndarray [N_B,]
        normalized x position of membrane points
    position_y : numpy.ndarray [N_B,]
        normalized y position of membrane points
    out : numpy.ndarray | None [N_B, 4, 4]
        pre-allocated output array

    RETURNS
    -------
    out : numpy.ndarray [N_B, 4, 4]
        4 point discrete delta function"""

    N_B = position_x.shape[0]
    if out is None:
        out = np.empty((N_B, 4, 4), dtype=position_x.dtype)

    # Numba JIT accelerated
    if HAS_NUMBA:
        _numba_discrete_delta(position_x, position_y, out)
        return out

    # NumPy fallback
    delta_sx = np.empty((N_B, 4), dtype=position_x.dtype)
    delta_sy = np.empty((N_B, 4), dtype=position_y.dtype)

    qx = np.sqrt(1.0 + 4.0 * position_x * (1.0 - position_x))
    qy = np.sqrt(1.0 + 4.0 * position_y * (1.0 - position_y))

    delta_sx[:, 0] = (3.0 - 2.0 * position_x - qx) * 0.125
    delta_sx[:, 1] = (3.0 - 2.0 * position_x + qx) * 0.125
    delta_sx[:, 2] = (1.0 + 2.0 * position_x + qx) * 0.125
    delta_sx[:, 3] = (1.0 + 2.0 * position_x - qx) * 0.125

    delta_sy[:, 0] = (3.0 - 2.0 * position_y - qy) * 0.125
    delta_sy[:, 1] = (3.0 - 2.0 * position_y + qy) * 0.125
    delta_sy[:, 2] = (1.0 + 2.0 * position_y + qy) * 0.125
    delta_sy[:, 3] = (1.0 + 2.0 * position_y - qy) * 0.125

    np.multiply(delta_sx[:, :, None], delta_sy[:, None, :], out=out)
    return out


def normal_and_tangent(
    membrane_position: np.ndarray,
    next_index: np.ndarray,
    sim_box: np.ndarray,
    target: tuple = ("norm", "normal", "tangent"),
):
    """CALCULATES THE NORMAL AND TANGENT OF A 1D MEMBRANE

    ARGUMENTS
    ---------
    membrane_position : numpy.ndarray [..., 2, N_B]
        membrane position in D=1 or D=2 spacetime dimensions
    next_index : numpy.ndarray [N_B,]
        index of next neighbor point
    sim_box : numpy.ndarray [2,]
        length of the 2D simulation box
    target : tuple[str, ...] ('norm', 'normal', 'tangent')
        quantities to compute and return:
            - 'norm' : length of forward vector [..., N_B]
            - 'normal' : unit normal vector [..., 2, N_B]
            - 'tangent' : unit tangent vector [..., 2, N_B]

    RETURNS
    -------
    out : tuple of numpy.ndarray or numpy.ndarray
        requested geometric quantities matching `target`"""

    X = membrane_position
    box = sim_box[:, None]

    # calculate periodic forward difference vector and Euclidean norm
    vect = X[..., next_index] - X
    vect -= box * ((vect + 0.5 * box) // box)
    vx = vect[..., 0, :]
    vy = vect[..., 1, :]
    norm = np.sqrt(vx * vx + vy * vy)

    # calculate Euclidean norm
    inv_norm = (
        1.0 / norm if ("normal" in target or "tangent" in target) else None
    )

    # calculate unit normal vector if requested
    normal = None
    if "normal" in target:
        normal = np.empty_like(vect)
        normal[..., 0, :] = -vy * inv_norm
        normal[..., 1, :] = vx * inv_norm

    # calculate unit tangent vector if requested
    tangent = vect * inv_norm[..., None, :] if "tangent" in target else None

    results = {"norm": norm, "normal": normal, "tangent": tangent}
    out = tuple(results[k] for k in target)
    return out[0] if len(out) == 1 else out


def stretch_force(
    membrane_position: np.ndarray,
    self_index: np.ndarray,
    next_index: np.ndarray,
    back_index: np.ndarray,
    delta: float,
    sim_box: np.ndarray,
    out=None,
) -> np.ndarray:
    """CALCULATES THE ELASTIC FORCE DUE TO STRETCHING

    ARGUMENTS
    ---------
    membrane_position : numpy.ndarray [..., 2, N_B]
        membrane position in D=1 or D=2 spacetime dimensions
    self_index : numpy.ndarray [N_B,]
        index of self membrane point
    next_index : numpy.ndarray [N_B,]
        index of next neighbor point
    back_index : numpy.ndarray [N_B,]
        index of previous neighbor point
    delta : float
        discretization of the membrane points
    sim_box : numpy.ndarray [2,]
        length of the 2D simulation box
    out : numpy.ndarray | None [..., 2, N_B]
        pre-allocated output array

    RETURNS
    -------
    out : numpy.ndarray [..., 2, N_B]
        elastic stretching force"""

    X = membrane_position
    box = sim_box[:, None]

    # calculate forward vector and segment norm
    vect = X[..., next_index] - X
    vect -= box * ((vect + 0.5 * box) // box)
    vx = vect[..., 0, :]
    vy = vect[..., 1, :]
    norm = np.sqrt(vx * vx + vy * vy)

    # regularize 0/0 artifacts in-place (only touch elements if degenerate)
    mask = norm < 1e-10
    if mask.any():
        vx[mask] = 0.0
        vy[mask] = 0.0
        norm[mask] = 1.0

    # calculate forward and backward forces
    inv_delta = 1.0 / delta
    f_force = (inv_delta - 1.0 / norm)[..., None, :] * vect
    b_force = f_force[..., back_index]

    # zero out backward force at open boundary endpoints if present
    if self_index[0] == back_index[0] or self_index[-1] == back_index[-1]:
        b_force *= self_index != back_index

    if out is None:
        f_force -= b_force
        f_force *= inv_delta
        return f_force
    else:
        np.subtract(f_force, b_force, out=out)
        out *= inv_delta
        return out


def bending_force(
    membrane_position: np.ndarray,
    spont_curvature,
    self_index: np.ndarray,
    next_index: np.ndarray,
    back_index: np.ndarray,
    delta: float,
    sim_box: np.ndarray,
    out=None,
) -> np.ndarray:
    """CALCULATES THE ELASTIC FORCE DUE TO BENDING

    ARGUMENTS
    ---------
    membrane_position : numpy.ndarray [..., 2, N_B]
        membrane position in D=1 or D=2 spacetime dimensions
    spont_curvature : float | numpy.ndarray [N_B,]
        local spontaneous curvature
    self_index : numpy.ndarray [N_B,]
        index of self membrane point
    next_index : numpy.ndarray [N_B,]
        index of next neighbor point
    back_index : numpy.ndarray [N_B,]
        index of previous neighbor point
    delta : float
        discretization of the membrane points
    sim_box : numpy.ndarray [2,]
        length of the 2D simulation box
    out : numpy.ndarray | None [..., 2, N_B]
        pre-allocated output array

    RETURNS
    -------
    out : numpy.ndarray [..., 2, N_B]
        elastic bending force"""

    X = membrane_position
    box = sim_box[:, None]
    half_box = 0.5 * box

    # calculate forward and backward vectors
    f_vect = X[..., next_index] - X
    f_vect -= box * ((f_vect + half_box) // box)

    b_vect = X - X[..., back_index]
    b_vect -= box * ((b_vect + half_box) // box)

    # calculate curvature vector and magnitude in-place
    f_vect -= b_vect
    vect = f_vect
    vx = vect[..., 0, :]
    vy = vect[..., 1, :]
    norm = np.sqrt(vx * vx + vy * vy)

    # regularize 0/0 artifacts in-place (only touch elements if degenerate)
    mask = norm < 1e-10
    if mask.any():
        vx[mask] = 0.0
        vy[mask] = 0.0
        norm[mask] = 1.0

    # compute bending moment force
    inv_delta_2 = 1.0 / (delta * delta)
    force = (inv_delta_2 - spont_curvature / norm)[..., None, :] * vect

    # zero out open boundary endpoints if present
    if self_index[0] == back_index[0] or self_index[-1] == next_index[-1]:
        force *= (next_index != self_index) & (self_index != back_index)

    # compute second difference of force
    if out is None:
        out = force[..., next_index]
        out -= 2.0 * force
        out += force[..., back_index]
        out *= -inv_delta_2
        return out
    else:
        np.subtract(force[..., next_index], 2.0 * force, out=out)
        out += force[..., back_index]
        out *= -inv_delta_2
        return out
