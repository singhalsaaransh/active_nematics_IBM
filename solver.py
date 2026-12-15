#!/usr/bin/env python3

import argparse
import json
import os
import sys
import warnings
from pathlib import Path

# ensure utils/ is importable regardless of whether .env is loaded
_ROOT = Path(__file__).resolve().parent
if str(_ROOT / "utils") not in sys.path:
    sys.path.insert(0, str(_ROOT / "utils"))
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# lock thread pools to 1 thread before importing numpy for HPC ensemble jobs
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import _solver_tools as st
import numpy as np

try:
    import progressbar as pb
except ImportError:
    pb = None
from _analysis_tools import build_run_path
from _solver_tools import first_order_derivative as ddh

from solver_fields import membraneField
from solver_io_manager import IOManager

# ==================================================
# 2D ACTIVE NEMATIC IMMERSED BOUNDARY SOLVER
# ==================================================


class ActiveIBMSolver:
    """2D ACTIVE NEMATIC FLUID SOLVER WITH IMMERSED ELASTIC MEMBRANES"""

    def __init__(
        self,
        parameters: dict,
        memb_field=None,
    ):
        """INITIALIZE SOLVER PARAMETERS, BUFFERS, FOURIER OPERATORS, AND FIELDS

        ARGUMENTS
        ---------
        parameters : dict
            simulation parameter dictionary
        memb_field : membraneField | None
            initialized membrane field object, or None for bulk fluid"""

        for key, val in parameters.items():
            setattr(self, key, val)

        self.has_membrane = memb_field is not None

        # fluid and nematic parameters
        self.μ = self.DYN_VISCOSITY
        self.β = self.BLK_VISCOSITY
        self.Γ = self.FLUID_FRICTION
        self.α = -self.ACTIVITY

        self.λ = self.FLOW_ALIGNMENT
        self.S0 = self.S_INITIAL
        self.C = self.NEM_ENERGY / self.ROT_VISCOSITY
        self.κ = self.FRANK_CONST / self.ROT_VISCOSITY

        # membrane and anchoring parameters
        self.Y = getattr(self, "STRETCH_STIFFNESS", 0.0)
        self.B = getattr(self, "BENDING_STIFFNESS", 0.0)
        self.W = getattr(self, "ANCHORING", 0.0) / self.ROT_VISCOSITY
        self.δ = getattr(self, "ALIGNMENT", 1.0)
        self.Λ = 2.0 * getattr(self, "ACTIVE_IN", 0.0) - 1.0

        # grid discretization and timesteps
        self.dt = self.TIME_STEP
        self.dh = self.SPACE_STEP
        self.ds = self.dh / 2.0

        self.n_t = int(self.MAX_TIME / self.dt)
        self.n_x = int(self.X_SIZE / self.dh)
        self.n_y = int(self.Y_SIZE / self.dh)
        self.box = np.array([self.X_SIZE, self.Y_SIZE])

        # membrane connectivity and pinning configuration
        if self.has_membrane:
            self.node = memb_field.node
            self.fore = memb_field.fore
            self.back = memb_field.back
            self.n_b = memb_field.n_b
            self.curvature = memb_field.κ
            self.pin_stiffness = memb_field.G.copy()
            self.com_stiffness = memb_field.C.copy()
            self.base_shape = memb_field.X.copy()
            self.is_pinned = bool(np.any(self.pin_stiffness))
            self.com_pinned = bool(np.any(self.com_stiffness))
            self.memb_com = np.mean(self.base_shape, axis=1)[:, None]
        else:
            self.n_b = 0
            self.is_pinned = False
            self.com_pinned = False

        # allocate reusable buffers, spectral operators, and initial state
        self._init_scratch_buffers()
        self._init_fourier_operators()
        self._init_fields()

    def _init_scratch_buffers(self):
        """PRE-ALLOCATE REUSABLE SCRATCH ARRAYS TO AVOID PER-STEP ALLOCATIONS"""
        shape_scalar = (self.n_x, self.n_y)
        shape_vector = (2, self.n_x, self.n_y)

        # temporary scratch buffers
        self._tmp1 = np.empty(shape_scalar)
        self._tmp2 = np.empty(shape_scalar)
        self._buf_dx = np.empty(shape_scalar)
        self._buf_dy = np.empty(shape_scalar)

        # level-set buffers
        self._mask = np.empty(shape_scalar)
        self._grad_mask = np.empty(shape_vector)

        # fluid scratch buffers
        self._E_xx = np.empty(shape_scalar)
        self._E_xy = np.empty(shape_scalar)
        self._Tr_E = np.empty(shape_scalar)
        self._W_xy = np.empty(shape_scalar)
        self._u_cx = np.empty(shape_scalar)
        self._u_cy = np.empty(shape_scalar)

        # nematic scratch buffers
        self._S_sq = np.empty(shape_scalar)
        self._A = np.empty(shape_scalar)

        # RK2 time integrator buffers
        self._u_pred = np.empty(shape_vector)
        self._q_pred = np.empty(shape_vector)
        self._q_dot_pred = np.empty(shape_vector)
        self._q_dot_corr = np.empty(shape_vector)
        self._v_dot = np.empty(shape_vector)

        # immersed boundary and membrane buffers
        if self.has_membrane:
            self._X_scaled = np.empty((2, self.n_b))
            self._X_tmp = np.empty((2, self.n_b))
            self._delta_sx = np.empty((self.n_b, 4, 4))
            self._delta_sy = np.empty((self.n_b, 4, 4))
            self._index_sx = np.empty((2, self.n_b), dtype=np.int64)
            self._index_sy = np.empty((2, self.n_b), dtype=np.int64)
            self._force = np.empty((2, self.n_b))
            self._force_tmp = np.empty((2, self.n_b))
            self._U_pred = np.empty((2, self.n_b))
            self._U_corr = np.empty((2, self.n_b))
            self._x_pred = np.empty((2, self.n_b))
            self._force_x = np.empty(shape_scalar)
            self._force_y = np.empty(shape_scalar)
            self._normal_x = np.empty(shape_scalar)
            self._normal_y = np.empty(shape_scalar)

    def _init_fourier_operators(self):
        """PRECOMPUTE DISCRETE FOURIER LAPLACIAN AND HELMHOLTZ-LERAY PROJECTOR"""
        qy, qx = np.meshgrid(
            np.fft.rfftfreq(self.n_y, 1 / self.n_y),
            np.fft.fftfreq(self.n_x, 1 / self.n_x),
        )

        x_p = np.exp(2.0 * np.pi * qx * 1j / self.n_x)
        y_p = np.exp(2.0 * np.pi * qy * 1j / self.n_y)
        x_n = np.exp(-2.0 * np.pi * qx * 1j / self.n_x)
        y_n = np.exp(-2.0 * np.pi * qy * 1j / self.n_y)

        self.denom = ((x_n + y_n + x_p + y_p - 4.0) / (self.dh**2)).real
        self.denom[0, 0] = 1.0

        # initiate the projector
        self.P_xx = 1.0
        self.P_xy = 0.0
        self.P_yx = 0.0
        self.P_yy = 1.0
        # enable Trace(strain-rate tensor) when bulk viscosity is nonzero
        self.bulk_on = True

        # update projector for incompressible flows
        if self.β == 0:
            self.P_xx += np.divide(
                ((1.0 - x_n) * (1.0 - x_p) / self.dh**2).real, self.denom
            )
            self.P_xy += np.divide(
                ((1.0 - x_p) * (1.0 - y_n) / self.dh**2), self.denom
            )
            self.P_yx += np.divide(
                ((1.0 - y_p) * (1.0 - x_n) / self.dh**2), self.denom
            )
            self.P_yy += np.divide(
                ((1.0 - y_n) * (1.0 - y_p) / self.dh**2).real, self.denom
            )
            self.bulk_on = False

    def _init_fields(self):
        """INITIALIZE EULERIAN VELOCITY, NEMATIC, MASK, AND LAGRANGIAN MEMBRANE FIELDS"""
        self.V = np.empty([1, 2, self.n_x, self.n_y])
        self.Q = np.empty([1, 2, self.n_x, self.n_y])
        self.M = np.ones([1, self.n_x, self.n_y])
        if self.has_membrane:
            self.X = np.empty([1, 2, self.n_b])
        else:
            self.X = None

        if getattr(self, "preload", False):
            IOManager.load_checkpoint(self)
            return

        # initialize membrane geometry and level-set active mask
        if self.has_membrane:
            self.X[0,] = self.base_shape
            _, _, normal_x, normal_y = self.grid_exchange_operator(
                X=self.X[0,], use="spread"
            )
            self.M[0,], _ = self.level_set_function(normal_x, normal_y)

        # initialize velocity field to rest
        self.V[0].fill(0.0)

        # initialize nematic Q-tensor with small random perturbations
        # rng = np.random.default_rng()
        # seed = rng.random(size=(self.n_x, self.n_y))
        rng = np.random.RandomState()
        seed = rng.random_sample(size=(self.n_x, self.n_y))
        if self.S0 < 0.5:
            θ = 2.0 * np.pi * seed  # isotropic state
        else:
            θ = 0.2 * (2.0 * seed - 1.0)  # aligned state

        # fmt: off
        S = self.S0 + 0.02 * seed
        nem_x, nem_y = np.cos(θ), np.sin(θ)
        mask_init = self.M[0,] if self.has_membrane else 1.0
        self.Q[0,0,] = S * mask_init * (nem_x**2 - 0.5)
        self.Q[0,1,] = S * mask_init * (nem_x * nem_y)
        # fmt: on

    # ==================================================
    # IMMERSED BOUNDARY & ELASTIC MEMBRANE OPERATORS
    # ==================================================

    def elastic_force(self, X: np.ndarray) -> np.ndarray:
        """CALCULATE TOTAL LAGRANGIAN ELASTIC FORCE ON THE MEMBRANE

        ARGUMENTS
        ---------
        X : numpy.ndarray [2, N_B]
            membrane node positions

        RETURNS
        -------
        force : numpy.ndarray [2, N_B]
            total Lagrangian elastic, bending, and pinning force"""

        self._force.fill(0.0)

        # stretching force
        if self.Y != 0.0:
            st.stretch_force(
                X,
                self.node,
                self.fore,
                self.back,
                self.ds,
                self.box,
                out=self._force_tmp,
            )
            self._force += self.Y * self._force_tmp

        # bending force
        if self.B != 0.0:
            st.bending_force(
                X,
                self.curvature,
                self.node,
                self.fore,
                self.back,
                self.ds,
                self.box,
                out=self._force_tmp,
            )
            self._force += self.B * self._force_tmp

        # harmonic node pinning force
        if self.is_pinned:
            np.subtract(X, self.base_shape, out=self._force_tmp)
            self._force_tmp *= self.pin_stiffness
            self._force -= self._force_tmp

        # center-of-mass pinning force
        if self.com_pinned:
            self._force -= self.com_stiffness * (
                np.mean(X, axis=1)[:, None] - self.memb_com
            )

        return self._force

    def membrane_delta_and_index(
        self,
        X: np.ndarray,
        axis: int,
        out_delta=None,
        out_index=None,
    ) -> tuple:
        """COMPUTE 4-POINT PESKIN DELTA WEIGHTS AND BASE INDICES ON STAGGERED GRID

        ARGUMENTS
        ---------
        X : numpy.ndarray [2, N_B]
            membrane node positions
        axis : int
            staggered velocity grid axis (0 for u_x, 1 for u_y)
        out_delta : numpy.ndarray | None [N_B, 4, 4]
            pre-allocated output array for discrete delta weights
        out_index : numpy.ndarray | None [2, N_B]
            pre-allocated output array for floor grid indices

        RETURNS
        -------
        out_delta : numpy.ndarray [N_B, 4, 4]
            discrete delta weights
        out_index : numpy.ndarray [2, N_B]
            base grid indices"""

        if out_delta is None:
            out_delta = self._delta_sx if axis == 0 else self._delta_sy
        if out_index is None:
            out_index = self._index_sx if axis == 0 else self._index_sy

        # shift membrane on staggered grid
        inv_delta = 1.0 / self.dh
        np.multiply(X, inv_delta, out=self._X_scaled)
        self._X_scaled[axis, :] -= 0.5

        # save integer base index values
        np.floor(self._X_scaled, out=out_index, casting="unsafe")

        # calculate regularized discrete delta
        np.subtract(self._X_scaled, out_index, out=self._X_tmp)
        st.discrete_delta(self._X_tmp[0, :], self._X_tmp[1, :], out=out_delta)
        return out_delta, out_index

    def _spread_to_eulerian(
        self,
        X: np.ndarray,
        delta_sx: np.ndarray,
        index_sx: np.ndarray,
        delta_sy: np.ndarray,
        index_sy: np.ndarray,
    ) -> tuple:
        """SPREAD LAGRANGIAN MEMBRANE FORCES AND NORMALS ONTO EULERIAN GRIDS

        ARGUMENTS
        ---------
        X : numpy.ndarray [2, N_B]
            membrane node positions
        delta_sx : numpy.ndarray [N_B, 4, 4]
            discrete delta weights on x-staggered grid
        index_sx : numpy.ndarray [2, N_B]
            base indices on x-staggered grid
        delta_sy : numpy.ndarray [N_B, 4, 4]
            discrete delta weights on y-staggered grid
        index_sy : numpy.ndarray [2, N_B]
            base indices on y-staggered grid

        RETURNS
        -------
        force_x : numpy.ndarray [N_X, N_Y]
            spread x-force density on x-staggered grid
        force_y : numpy.ndarray [N_X, N_Y]
            spread y-force density on y-staggered grid
        normal_x : numpy.ndarray [N_X, N_Y]
            spread x-normal density on x-staggered grid
        normal_y : numpy.ndarray [N_X, N_Y]
            spread y-normal density on y-staggered grid"""

        force = self.elastic_force(X)
        norm, normal = st.normal_and_tangent(
            X, self.fore, self.box, target=("norm", "normal")
        )

        self._force_x.fill(0.0)
        self._force_y.fill(0.0)
        self._normal_x.fill(0.0)
        self._normal_y.fill(0.0)

        scale_f = self.ds / (self.dh**2)
        st._numba_spread_staggered(
            force,
            norm,
            normal,
            delta_sx,
            index_sx,
            delta_sy,
            index_sy,
            scale_f,
            self._force_x,
            self._force_y,
            self._normal_x,
            self._normal_y,
        )
        return self._force_x, self._force_y, self._normal_x, self._normal_y

    def _interpolate_to_lagrangian(
        self,
        u: np.ndarray,
        delta_sx: np.ndarray,
        index_sx: np.ndarray,
        delta_sy: np.ndarray,
        index_sy: np.ndarray,
        out=None,
    ) -> np.ndarray:
        """INTERPOLATE EULERIAN VELOCITY ONTO LAGRANGIAN MEMBRANE NODES

        ARGUMENTS
        ---------
        u : numpy.ndarray [2, N_X, N_Y]
            Eulerian velocity field on staggered grids
        delta_sx : numpy.ndarray [N_B, 4, 4]
            discrete delta weights on x-staggered grid
        index_sx : numpy.ndarray [2, N_B]
            base indices on x-staggered grid
        delta_sy : numpy.ndarray [N_B, 4, 4]
            discrete delta weights on y-staggered grid
        index_sy : numpy.ndarray [2, N_B]
            base indices on y-staggered grid
        out : numpy.ndarray | None [2, N_B]
            pre-allocated output array

        RETURNS
        -------
        U : numpy.ndarray [2, N_B]
            interpolated membrane node velocities"""

        U = self._U_pred if out is None else out

        st._numba_interp_staggered(
            u,
            delta_sx,
            index_sx,
            delta_sy,
            index_sy,
            U,
        )
        return U

    def grid_exchange_operator(
        self,
        u=None,
        X=None,
        use: str = "both",
        out_u=None,
    ):
        """EXCHANGE FORCES AND VELOCITIES BETWEEN EULERIAN AND LAGRANGIAN GRIDS

        ARGUMENTS
        ---------
        u : numpy.ndarray | None [2, N_X, N_Y]
            Eulerian velocity field (required for 'interpolate' and 'both')
        X : numpy.ndarray [2, N_B]
            Lagrangian membrane node positions
        use : str ('spread', 'interpolate', 'both')
            grid exchange operation mode
        out_u : numpy.ndarray | None [2, N_B]
            pre-allocated output array for interpolated velocity

        RETURNS
        -------
        result : tuple | numpy.ndarray
            spread fields, interpolated velocity, or combined tuple"""

        delta_sx, index_sx = self.membrane_delta_and_index(
            X, 0, self._delta_sx, self._index_sx
        )
        delta_sy, index_sy = self.membrane_delta_and_index(
            X, 1, self._delta_sy, self._index_sy
        )

        if use == "spread":
            return self._spread_to_eulerian(
                X, delta_sx, index_sx, delta_sy, index_sy
            )

        if use == "interpolate":
            return self._interpolate_to_lagrangian(
                u, delta_sx, index_sx, delta_sy, index_sy, out=out_u
            )

        if use == "both":
            fx, fy, nx, ny = self._spread_to_eulerian(
                X, delta_sx, index_sx, delta_sy, index_sy
            )
            U = self._interpolate_to_lagrangian(
                u, delta_sx, index_sx, delta_sy, index_sy, out=out_u
            )
            return fx, fy, U, nx, ny

        raise ValueError(
            f"Invalid `use` mode '{use}'. Expected 'spread', 'interpolate', or 'both'."
        )

    def level_set_function(
        self,
        normal_x: np.ndarray,
        normal_y: np.ndarray,
        out_mask=None,
    ) -> tuple:
        """CONSTRUCT ACTIVE REGION INDICATOR MASK M AND ITS GRADIENT

        ARGUMENTS
        ---------
        normal_x : numpy.ndarray [N_X, N_Y]
            spread x-normal density field
        normal_y : numpy.ndarray [N_X, N_Y]
            spread y-normal density field
        out_mask : numpy.ndarray | None [N_X, N_Y]
            pre-allocated output array for indicator mask

        RETURNS
        -------
        mask : numpy.ndarray [N_X, N_Y]
            normalized indicator mask (1 inside active region, 0 outside)
        grad_mask : numpy.ndarray [2, N_X, N_Y]
            spatial gradient of indicator mask"""

        mask = self._mask if out_mask is None else out_mask
        grad_mask = self._grad_mask

        # calculate divergence of normal vector Eulerian field
        ddh(normal_x, self.dh, 0, bulk="backward", out=self._buf_dx)
        ddh(normal_y, self.dh, 1, bulk="backward", out=self._buf_dy)
        self._buf_dx += self._buf_dy

        # flip sign when active region is outside membrane
        scale = 1.0 if self.Λ == 0.0 else self.Λ
        if scale != 1.0:
            self._buf_dx *= scale

        # solve Poisson equation for indicator mask in Fourier space
        div_normal = np.fft.rfft2(self._buf_dx)
        div_normal[0, 0] = 0.0
        np.divide(div_normal, self.denom, out=div_normal)

        mask[:] = np.fft.irfft2(div_normal, s=(self.n_x, self.n_y))
        mask -= mask.min()
        mask /= mask.max()

        # compute gradient of mask for boundary anchoring
        ddh(mask, self.dh, 0, out=grad_mask[0])
        ddh(mask, self.dh, 1, out=grad_mask[1])

        if self.Λ == 0.0:
            mask.fill(1.0)

        return mask, grad_mask

    # ==================================================
    # CONTINUUM PDE OPERATORS (NEMATIC & STOKES EQUATIONS)
    # ==================================================

    def nematic_equation(
        self,
        U: np.ndarray,
        Q: np.ndarray,
        M=1.0,
        gradM=None,
        iso_order: bool = True,
        out=None,
    ) -> np.ndarray:
        """EVALUATE TIME DERIVATIVE OF NEMATIC Q-TENSOR FIELD

        ARGUMENTS
        ---------
        U : numpy.ndarray [2, N_X, N_Y]
            Eulerian velocity field on staggered grids
        Q : numpy.ndarray [2, N_X, N_Y]
            nematic tensor components (Q_xx, Q_xy)
        M : numpy.ndarray | float [N_X, N_Y]
            active region indicator mask
        gradM : numpy.ndarray | None [2, N_X, N_Y]
            spatial gradient of indicator mask for boundary anchoring
        iso_order : bool
            use constant isotropic Landau coefficient when True
        out : numpy.ndarray | None [2, N_X, N_Y]
            pre-allocated output array

        RETURNS
        -------
        q_dot : numpy.ndarray [2, N_X, N_Y]
            time rate of change of nematic Q-tensor"""

        q_dot = self._q_dot_pred if out is None else out

        # strain-rate xx component and Trace(E)
        E_xx = ddh(U[0,], self.dh, 0, bulk="backward", out=self._E_xx)
        if self.bulk_on:
            ddh(U[1,], self.dh, 1, bulk="backward", out=self._Tr_E)
            self._Tr_E += E_xx
            Tr_E = self._Tr_E
        else:
            Tr_E = 0.0

        # interpolate velocity to centered grids
        st.interpolate_grid(U[0,], "stagger_x", "center", out=self._u_cx)
        st.interpolate_grid(U[1,], "stagger_y", "center", out=self._u_cy)

        # strain-rate tensor xy component
        du_dy = ddh(self._u_cx, self.dh, 1, out=self._tmp1)
        dv_dx = ddh(self._u_cy, self.dh, 0, out=self._tmp2)
        np.add(du_dy, dv_dx, out=self._E_xy)
        self._E_xy *= 0.5
        E_xy = self._E_xy

        # vorticity tensor xy component
        np.subtract(du_dy, dv_dx, out=self._W_xy)
        self._W_xy *= 0.5
        Ω_xy = self._W_xy

        # Landau-de Gennes bulk free energy coefficient
        if iso_order:
            A = self.C
        else:
            # calculate S^2 = 4 * (Q[0]^2 + Q[1]^2)
            np.square(Q[0,], out=self._tmp1)
            np.square(Q[1,], out=self._tmp2)
            np.add(self._tmp1, self._tmp2, out=self._S_sq)
            self._S_sq *= 4.0

            np.multiply(self._S_sq, M, out=self._A)
            self._A -= 2.0 * M - 1.0
            self._A *= self.C

            A = self._A

        # Q_xx evolution
        dQxx_dx = ddh(Q[0,], self.dh, 0, out=self._tmp1)
        dQxx_dy = ddh(Q[0,], self.dh, 1, out=self._tmp2)
        lap_Qxx = st.laplacian(Q[0,], self.dh, out=self._buf_dx)

        q_dot[0,] = (
            (self.λ * M * (E_xx - 0.5 * Tr_E))
            + (2.0 * Ω_xy * Q[1,])
            - (self._u_cx * dQxx_dx)
            - (self._u_cy * dQxx_dy)
            - (Tr_E + A) * Q[0,]
            + (self.κ * M * lap_Qxx)
        )

        # Q_xy evolution
        dQxy_dx = ddh(Q[1,], self.dh, 0, out=self._tmp1)
        dQxy_dy = ddh(Q[1,], self.dh, 1, out=self._tmp2)
        lap_Qxy = st.laplacian(Q[1,], self.dh, out=self._buf_dx)

        q_dot[1,] = (
            (self.λ * M * E_xy)
            - (2.0 * Ω_xy * Q[0,])
            - (self._u_cx * dQxy_dx)
            - (self._u_cy * dQxy_dy)
            - (Tr_E + A) * Q[1,]
            + (self.κ * M * lap_Qxy)
        )

        # boundary anchoring term when an interface gradient is present
        if self.has_membrane and gradM is not None and self.W != 0.0:
            # calculate |grad M|
            np.square(gradM[0,], out=self._tmp1)
            np.square(gradM[1,], out=self._tmp2)
            np.add(self._tmp1, self._tmp2, out=self._buf_dx)  # mag_gradM
            np.sqrt(self._buf_dx, out=self._buf_dy)  # norm_gradM
            self._buf_dy *= self.W

            # ref_Q0 = gradM[0]^2 - 0.5 * mag_gradM
            self._tmp1 -= 0.5 * self._buf_dx
            # ref_Q1 = gradM[0] * gradM[1]
            np.multiply(gradM[0,], gradM[1,], out=self._tmp2)

            q_dot[0,] -= self._buf_dy * (Q[0,] + self.δ * self._tmp1)
            q_dot[1,] -= self._buf_dy * (Q[1,] + self.δ * self._tmp2)

        return q_dot

    def stokes_equation(
        self,
        U: np.ndarray,
        Q: np.ndarray,
        Fx=0.0,
        Fy=0.0,
        M=1.0,
        out=None,
    ) -> np.ndarray:
        """EVALUATE STOKES MOMENTUM EQUATION RIGHT-HAND SIDE

        ARGUMENTS
        ---------
        U : numpy.ndarray [2, N_X, N_Y]
            Eulerian velocity field on staggered grids
        Q : numpy.ndarray [2, N_X, N_Y]
            nematic tensor components (Q_xx, Q_xy)
        Fx : numpy.ndarray | float [N_X, N_Y]
            Eulerian x-force density on x-staggered grid
        Fy : numpy.ndarray | float [N_X, N_Y]
            Eulerian y-force density on y-staggered grid
        M : numpy.ndarray | float [N_X, N_Y]
            active region indicator mask
        out : numpy.ndarray | None [2, N_X, N_Y]
            pre-allocated output array

        RETURNS
        -------
        v_dot : numpy.ndarray [2, N_X, N_Y]
            unprojected velocity time derivative"""

        v_dot = self._v_dot if out is None else out

        # mask active nematic stress by indicator field M
        np.multiply(M, Q[0,], out=self._tmp1)  # Q0
        np.multiply(M, Q[1,], out=self._tmp2)  # Q1

        # x-momentum equation
        st.laplacian(U[0,], self.dh, out=self._buf_dx)
        st.interpolate_grid(self._tmp2, "center", "stagger_x", out=self._buf_dy)
        ddh(self._buf_dy, self.dh, 1, out=self._E_xx)
        ddh(self._tmp1, self.dh, 0, bulk="forward", out=self._buf_dy)
        self._E_xx += self._buf_dy

        # fmt: off
        v_dot[0,] = (
            self.μ * self._buf_dx
            - self.Γ * U[0,]
            + self.α * self._E_xx
            + Fx
        )

        # y-momentum equation
        st.laplacian(U[1,], self.dh, out=self._buf_dx)
        st.interpolate_grid(self._tmp2, "center", "stagger_y", out=self._buf_dy)
        ddh(self._buf_dy, self.dh, 0, out=self._E_xx)
        ddh(self._tmp1, self.dh, 1, bulk="forward", out=self._buf_dy)
        self._E_xx -= self._buf_dy

        v_dot[1,] = (
            self.μ * self._buf_dx
            - self.Γ * U[1,]
            + self.α * self._E_xx
            + Fy
        )
        # fmt: on

        # bulk viscosity term for compressible flow
        if self.β != 0:
            ddh(U[0,], self.dh, 0, bulk="backward", out=self._Tr_E)
            ddh(U[1,], self.dh, 1, bulk="backward", out=self._buf_dx)
            self._Tr_E += self._buf_dx
            ddh(self._Tr_E, self.dh, 0, bulk="forward", out=self._buf_dx)
            ddh(self._Tr_E, self.dh, 1, bulk="forward", out=self._buf_dy)
            v_dot[0,] += self.β * self._buf_dx
            v_dot[1,] += self.β * self._buf_dy

        return v_dot

    # ==================================================
    # HEUN (RK2 PREDICTOR-CORRECTOR) TIME INTEGRATOR
    # ==================================================

    def dynamics_solver(self):
        """ADVANCE VELOCITY, NEMATIC, AND MEMBRANE FIELDS BY ONE RK2 STEP"""

        # predictor half step
        # A. calculate cross-grid variables
        if self.has_membrane:
            fx, fy, U, norm_x, norm_y = self.grid_exchange_operator(
                self.V[0,], self.X[0,], "both", out_u=self._U_pred
            )
            M, gradM = self.level_set_function(
                norm_x, norm_y, out_mask=self._mask
            )
        else:
            fx, fy = 0.0, 0.0
            M, gradM = 1.0, None

        # B. velocity predictor
        # fmt: off
        u = self._u_pred
        v_dot = np.fft.rfft2(
            self.stokes_equation(
                self.V[0,], self.Q[0,], fx, fy, M, out=self._v_dot
            )
        )
        u[0,] = self.V[0,0,] + self.dt * np.fft.irfft2(
            v_dot[0] * self.P_xx + v_dot[1] * self.P_xy,
            s=(self.n_x, self.n_y),
        )
        u[1,] = self.V[0,1,] + self.dt * np.fft.irfft2(
            v_dot[0] * self.P_yx + v_dot[1] * self.P_yy,
            s=(self.n_x, self.n_y),
        )
        # fmt: on

        # C. nematic predictor
        q_dot = self.nematic_equation(
            self.V[0,],
            self.Q[0,],
            M,
            gradM,
            iso_order=self.ISO,
            out=self._q_dot_pred,
        )
        q = self._q_pred
        np.multiply(self.dt, q_dot, out=q)
        q += self.Q[0,]

        # D. membrane predictor
        if self.has_membrane:
            x_pred = self._x_pred
            np.multiply(self.dt, U, out=x_pred)
            x_pred += self.X[0,]
        else:
            x_pred = None

        # corrector full step
        # A. calculate cross-grid variables
        if self.has_membrane:
            fx, fy, norm_x, norm_y = self.grid_exchange_operator(
                X=x_pred, use="spread"
            )
            self.M[0,], gradM = self.level_set_function(
                norm_x, norm_y, out_mask=self.M[0,]
            )
            M_corr = self.M[0,]
        else:
            fx, fy = 0.0, 0.0
            M_corr, gradM = 1.0, None

        # B. velocity corrector
        # fmt: off
        v_dot += np.fft.rfft2(
            self.stokes_equation(u, q, fx, fy, M_corr, out=self._v_dot)
        )
        self.V[0,0,] += (0.5 * self.dt * np.fft.irfft2(
            v_dot[0] * self.P_xx + v_dot[1] * self.P_xy, s=(self.n_x, self.n_y),
            )
        )
        self.V[0,1,] += (0.5 * self.dt * np.fft.irfft2(
            v_dot[0] * self.P_yx + v_dot[1] * self.P_yy, s=(self.n_x, self.n_y),
            )
        )
        # fmt: on

        # C. nematic corrector
        q_dot += self.nematic_equation(
            u, q, M_corr, gradM, iso_order=self.ISO, out=self._q_dot_corr
        )
        self.Q[0,] += 0.5 * self.dt * q_dot

        # D. membrane corrector
        if self.has_membrane:
            U += self.grid_exchange_operator(
                self.V[0,], x_pred, "interpolate", out_u=self._U_corr
            )
            self.X[0,] += 0.5 * self.dt * U

    # ==================================================
    # SIMULATION LOOP
    # ==================================================

    def solve(self, show_progress: bool = True):
        """RUN TIME INTEGRATION LOOP WITH PERIODIC HDF5 SNAPSHOT SAVING

        ARGUMENTS
        ---------
        show_progress : bool
            display terminal progress bar when True"""

        io = IOManager(self)
        iterator = (
            pb.progressbar(range(self.n_t))
            if show_progress and pb is not None
            else range(self.n_t)
        )

        try:
            for step in iterator:
                # 1. save HDF5 snapshots, manage batches, close files
                io.save_step(step)

                # 2. advance Eulerian and Lagrangian fields
                self.dynamics_solver()

        finally:
            io.close_files()


# ==================================================
# CLI ENTRY POINT
# ==================================================


def main():
    """PARSE CLI ARGUMENTS, LOAD PARAMETERS, AND LAUNCH SIMULATION"""

    warnings.filterwarnings("ignore", category=RuntimeWarning)

    parser = argparse.ArgumentParser(description="IBM with a 2D active fluid")
    parser.add_argument(
        "-c",
        "--config",
        default="solver_parameters.json",
        help="Path to JSON parameter file (default: solver_parameters.json).",
    )
    parser.add_argument(
        "legacy_args",
        nargs="*",
        help="HPC positional arguments",
    )
    args = parser.parse_args()

    # load parameters from JSON
    if not os.path.isfile(args.config):
        raise FileNotFoundError(f"Cannot find parameter file: {args.config}")
    with open(args.config) as json_file:
        par = json.load(json_file)

    # configure HPC vs local output paths and checkpoint preload
    if par.get("hpc", False):
        if len(args.legacy_args) >= 3:
            par["ensemble"] = int(args.legacy_args[0])
            if par["MEMBRANE"]["count"] != 0:
                W = int(args.legacy_args[1])
                R = int(args.legacy_args[2])
                par["MEMBRANE"]["width"] = W
                par["MEMBRANE"]["radius"] = R
                par["X_SIZE"] = 4.5 * R
                par["Y_SIZE"] = 4.5 * R
            else:
                par["ACTIVITY"] = int(args.legacy_args[1])

        run_dir = build_run_path(
            par,
            ensemble=par.get("ensemble", 0),
            root="/work/saaransh/data",
            create=par.get("save", False),
        )
        par["folder"] = str(run_dir.parent.parent)
        par["tag"] = str(run_dir)

        if par.get("save", False):
            IOManager.save_parameters(par, par["tag"])

        if par.get("preload", False):
            par["where"] = par["tag"]
            par["relabel"] = par["which"]
            par["MAX_TIME"] -= par["which"] * par["batch"] * par["TIME_STEP"]
    else:
        run_dir = build_run_path(
            par,
            ensemble=par.get("ensemble", 0),
            root=par.get("folder", "./data"),
            create=par.get("save", False),
        )
        par["tag"] = str(run_dir)
        if par.get("save", False):
            IOManager.save_parameters(par, par["tag"])

    # construct membrane and launch solver
    membrane = membraneField(par) if par["MEMBRANE"]["count"] != 0 else None
    case = ActiveIBMSolver(par, membrane)

    case.solve(show_progress=not par.get("hpc", False))


if __name__ == "__main__":
    main()
