import numpy as np

# ==================================================
# IMMERSED MEMBRANE FIELD INITIALIZATION
# ==================================================


class membraneField:
    """GENERATE INITIAL LAGRANGIAN MEMBRANE GEOMETRY, CONNECTIVITY, AND STIFFNESS"""

    def __init__(self, parameters: dict):
        """INITIALIZE MEMBRANE NODES, CONNECTIVITY, AND ELASTIC PARAMETERS

        ARGUMENTS
        ---------
        parameters : dict
            simulation parameter dictionary containing MEMBRANE configuration"""

        # bind parameter dictionary entries as attributes
        for key, val in parameters.items():
            setattr(self, key, val)

        lx = self.X_SIZE
        ly = self.Y_SIZE
        ds = self.SPACE_STEP / 2
        G = self.PINNING_STIFFNESS

        # extract membrane geometry and mechanical parameters
        self.count = self.MEMBRANE["count"]
        self.shape = self.MEMBRANE["shape"]
        self.radius = self.MEMBRANE["radius"]
        self.width = self.MEMBRANE["width"]
        stiff = self.MEMBRANE["stiff"]
        slack = self.MEMBRANE["slack"]
        pinit = self.MEMBRANE["pinit"]
        ν = self.MEMBRANE["ratio"]
        q = self.MEMBRANE["mode"]
        off_c = self.MEMBRANE["off_center"] / 100

        a_q = 0  # mode strength for slack membrane
        k_q = (2 * np.pi * q) / lx  # wavenumber for slack membrane
        κ = 1 / self.radius  # intrinsic curvature

        if self.count == 2 and self.shape == "line" and slack == "one":
            raise ValueError("slack 'one' not defined for a channel geometry.")

        if slack != "one" and slack != "two":
            ν = 0

        # ==================================================
        # NUMBER OF MEMBRANE POINTS
        # ==================================================

        if self.count == 1:
            if self.shape == "line":
                l = lx * (1 + ν)
            if self.shape == "circle":
                l = (2 * np.pi * self.radius) * (1 + ν)

        if self.count == 2:
            if self.shape == "line":
                l = lx + lx * (1 + ν)
            if self.shape == "circle":
                l = 2 * np.pi * (self.radius + (self.radius + self.width))
                if slack == "one":
                    l += 2 * np.pi * ν * (self.radius + self.width)
                else:
                    l += 2 * np.pi * ν * (self.radius)

        self.n_b = int(l / ds)

        # ==================================================
        # CONNECTIVITY INDEX ARRAYS
        # ==================================================

        self.node = np.linspace(
            0, self.n_b, self.n_b, endpoint=False, dtype=int
        )

        if self.count == 1:
            n_o = self.n_b
            self.fore = np.roll(self.node, -1, 0)
            self.back = np.roll(self.node, +1, 0)

        if self.count == 2:
            if self.shape == "line":
                n_i = int((lx * (1 + ν)) / ds)
                n_o = int(self.n_b - n_i)

            if self.shape == "circle":
                if slack == "one":
                    n_i = int((2 * np.pi * self.radius) / ds)
                else:
                    n_i = int((2 * np.pi * self.radius * (1 + ν)) / ds)
                n_o = int(self.n_b - n_i)

            # build periodic neighbor connectivity per membrane separately
            one = np.linspace(0, n_o, n_o, endpoint=False, dtype=int)
            two = np.linspace(0, n_i, n_i, endpoint=False, dtype=int)
            self.fore = np.concatenate(
                (np.roll(one, -1, 0), np.roll(two, -1, 0) + n_o), axis=0
            )
            self.back = np.concatenate(
                (np.roll(one, +1, 0), np.roll(two, +1, 0) + n_o), axis=0
            )

            self.n_in = n_i
            self.n_out = n_o

        # ==================================================
        # ELASTIC PINNING STIFFNESS AND INTRINSIC CURVATURE
        # ==================================================

        self.G = np.zeros(self.n_b)
        self.C = np.zeros(self.n_b)

        if stiff == "one":
            self.G[:n_o] = G
        if stiff == "two":
            self.G[n_o:] = G
        if stiff == "all":
            self.G[:] = G

        if pinit == "one":
            self.C[:n_o] = G
        if pinit == "two":
            self.C[n_o:] = G
        if pinit == "all":
            self.C[:] = G

        # initialize local spontaneous curvature
        self.κ = np.zeros(self.n_b)

        if self.shape == "circle":
            self.κ[:] = κ
            if self.count == 2:
                self.κ[:n_o] = 1 / (self.radius + self.width)

        # ==================================================
        # MEMBRANE COORDINATE INITIALIZATION
        # ==================================================

        self.X = np.empty((2, self.n_b))

        # compute slack perturbation amplitude from excess length ratio
        if slack == "one" or slack == "two":
            if self.shape == "line":
                a_q = np.sqrt(ν / k_q**2)
            if self.shape == "circle":
                a_q = np.sqrt(ν / (q**2 - 1))

        if self.count == 1:
            if self.shape == "line":
                s = (self.node + 0.5) * ds

                self.X[0,] = s
                self.X[1,] = ly / 2 + 2 * a_q * np.cos(k_q * s)

            if self.shape == "circle":
                φ = np.linspace(0, 2 * np.pi, self.n_b, endpoint=False)
                R = self.radius * (1 - a_q**2 + 2 * a_q * np.cos(q * φ))

                self.X[0,] = lx / 2 + R * np.cos(φ)
                self.X[1,] = ly / 2 + R * np.sin(φ)

        if self.count == 2:
            if self.shape == "line":
                s_one = (one + 0.5) * ds
                s_two = (two + 0.5) * (ds / (1 + ν))

                self.X[0, :n_o] = s_one
                self.X[1, :n_o] = (ly - self.width) / 2

                self.X[0, n_o:] = lx - s_two
                self.X[1, n_o:] = (ly + self.width) / 2 + 2 * a_q * np.cos(
                    k_q * (lx - s_two)
                )

            if self.shape == "circle":
                φ_i = -np.linspace(0, 2 * np.pi, n_i, endpoint=False)
                φ_o = +np.linspace(0, 2 * np.pi, n_o, endpoint=False)

                R_i = self.radius
                R_o = self.radius
                if slack == "one":
                    R_o = self.radius * (1 - a_q**2 + 2 * a_q * np.cos(q * φ_o))
                if slack == "two":
                    R_i = self.radius * (1 - a_q**2 + 2 * a_q * np.cos(q * φ_i))

                self.X[0, :n_o] = lx / 2 + (R_o + self.width) * np.cos(φ_o)
                self.X[1, :n_o] = ly / 2 + (R_o + self.width) * np.sin(φ_o)

                self.X[0, n_o:] = (
                    lx / 2 + off_c * self.width + R_i * np.cos(φ_i)
                )
                self.X[1, n_o:] = ly / 2 + R_i * np.sin(φ_i)
