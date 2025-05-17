from typing import Tuple
from math import prod

import torch
# from torchdyn.core import NeuralODE
from imp_cfm.overrides.neuralde import NeuralODEOverriden
from imp_cfm.models.cfm import AugmentedVectorField, Sequential

from torchdyn.numerics.solvers.ode import Euler, Midpoint, DormandPrince45, RungeKutta4

"""
Adapted from https://github.com/atong01/conditional-flow-matching/blob/main/runner/src/models/components/solver.py
"""

class FlowSolver(torch.nn.Module):
    def __init__(
        self,
        vector_field,
        dim,
        augmentations=None,
        score_field=None,
        sigma=None,
        ode_solver="euler",
        sde_solver="euler",
        sde_noise_type="diagonal",
        sde_type="ito",
        dt=0.01,
        dt_min=1e-3,
        atol=1e-5,
        rtol=1e-5,
        **kwargs,
    ):
        """Initializes the solver.

        Merges Torchdyn with torchsde.
        Args:
            vector_field (torch.nn.Module): The vector field of the ODE.
            augmentations (torch.nn.Module): The augmentations of the ODE. Not used for SDE
            score_field (torch.nn.Module): The score field of the SDE. Score field is -g(t)^2 / 2 \nabla log p(x(t)).
            sigma (noise_schedule): The noise schedule of the SDE.
            reverse (bool): Whether to reverse the SDE no effect on ODE.
            ode_solver (str): The ODE solver to use.
            sde_solver (str): The SDE solver to use.
            sde_noise_type (str): The noise type of the SDE.
            dt (float): The fixed time step of the ODE solver.
            atol (float): The absolute tolerance of the ODE solver.
            rtol (float): The relative tolerance of the ODE solver.
        """
        super().__init__()
        self.net = vector_field
        self.dim = dim
        self.augmentations = augmentations
        self.score_net = score_field
        self.separate_score = score_field is not None
        self.sigma = sigma
        self.ode_solver = ode_solver
        self.sde_solver = sde_solver
        self.sde_noise_type = sde_noise_type
        self.sde_type = sde_type
        self.dt = dt
        self.dt_min = dt_min
        self.atol = atol
        self.rtol = rtol
        self.nfe = 0
        self.kwargs = kwargs
        self.is_image = not isinstance(self.dim, int)
        if self.is_image:
            self.flat_dim = prod(dim)

    def forward_flow_and_score(self, t, x, only_flow=False, args={}):
        if self.is_image:
            x = x.reshape(-1, *self.dim)
        if self.separate_score:
            vt, st = self.net(t, x, args=args), self.score_net(t, x)
        else:
            vtst = self.net(t, x, args=args)
            if vtst.shape[1] == x.shape[1]:
                return vtst
            split_idx = vtst.shape[1] // 2
            vt, st = vtst[:, :split_idx], vtst[:, split_idx:]
            assert vt.shape == x.shape
        if only_flow:
            return vt
        if self.is_image:
            vt = vt.reshape(-1, self.flat_dim)
            st = st.reshape(-1, self.flat_dim)
        return vt, st

    # def forward_sde_drift(self, t, x):
    #     """Computes the forwards drift of the SDE."""
    #     self.nfe += 1
    #     vt, st = self.forward_flow_and_score(t, x)
    #     return vt + st

    # def backward_sde_drift(self, t, x):
    #     """Computes the backwards drift of the SDE."""
    #     self.nfe += 1
    #     vt, st = self.forward_flow_and_score(t, x)
    #     return -vt + st

    def forward_ode_drift(self, t, x, *, args={}):
        """Computes the forwards drift of the ODE."""
        self.nfe += 1
        return self.forward_flow_and_score(t, x, only_flow=True, args=args)

    def backward_ode_drift(self, t, x, *, args={}):
        """Computes the backwards drift of the ODE."""
        self.nfe += 1
        return -self.forward_flow_and_score(t, x, only_flow=True, args=args)

    def ode_drift(self, reverse=False):
        return self.forward_ode_drift if not reverse else self.backward_ode_drift

    def sde_drift(self, reverse=False):
        return self.forward_sde_drift if not reverse else self.backward_sde_drift

    def flat_wrapper(self, func):
        if not isinstance(self.dim, int):

            def wrap(t, x):
                x = x.reshape(-1, self.dim)
                y = func(t, x)
                y = y.reshape(-1, self.flat_dim)

    # def sdeint(self, x0, t_span, logqp=False, adaptive=False, reverse=False):
    #     self.nfe = 0
    #     sde = TorchSDE(
    #         self.sigma,
    #         self.forward_sde_drift,
    #         self.backward_sde_drift,
    #         self.sde_noise_type,
    #         self.sde_type,
    #         reverse,
    #     )
    #     if self.is_image:
    #         x0 = x0.reshape(-1, self.flat_dim)
    #     traj = torchsde.sdeint(
    #         sde,
    #         x0,
    #         t_span,
    #         method=self.sde_solver,
    #         dt=self.dt,
    #         rtol=self.rtol,
    #         atol=self.atol,
    #         logqp=logqp,
    #         adaptive=adaptive,
    #     )
    #     if self.is_image:
    #         traj = traj.reshape(traj.shape[0], traj.shape[1], *self.dim)
    #     return traj

    def odeint(self, x0, t_span, *, args):
        """Computes the ODE trajectory.

        Relies on the torchdyn library to compute the ODE trajectory and to handle reverse t_spans.
        """
        self.nfe = 0

        if self.augmentations is None:
            node = NeuralODEOverriden(
                self.forward_ode_drift,
                solver=self.ode_solver,
                atol=self.atol,
                rtol=self.rtol,
                return_t_eval=False,
            )
            return node(x0, t_span, args=args)

        aug_dims = self.augmentations.aug_dims
        aug_net = AugmentedVectorField(self.forward_ode_drift, self.augmentations.regs, self.dim)
        node_partial = NeuralODEOverriden(
            aug_net,
            solver=self.ode_solver,
            atol=self.atol,
            rtol=self.rtol,
            return_t_eval=False,
        )
        node = Sequential(
            self.augmentations.augmenter,
            node_partial,
        )
        aug_traj = node(x0, t_span, args=args)
        aug, traj = aug_traj[:, :, :aug_dims], aug_traj[:, :, aug_dims:]
        return traj, aug

    def get_nfe(self):
        return self.nfe

    def reset_nfe(self):
        self.nfe = 0


class EulerWithArgs(Euler):
    def step(self, f, x, t, dt, k1=None, args=None):
        # NOTE: fixed argument passing to f
        if k1 == None: k1 = f(t, x, args=args)
        x_sol = x + dt * k1
        return None, x_sol, None

class MidpointWithArgs(Midpoint):
    def step(self, f, x, t, dt, k1=None, args=None):
        if k1 == None: k1 = f(t, x, args=args)
        x_mid = x + 0.5 * dt * k1
        x_sol = x + dt * f(t + 0.5 * dt, x_mid, args=args)
        return None, x_sol, None

class DormandPrince45WithArgs(DormandPrince45):
    def step(self, f, x, t, dt, k1=None, args=None) -> Tuple:
        c, a, bsol, berr = self.tableau
        if k1 == None: k1 = f(t, x, args=args)
        k2 = f(t + c[0] * dt, x + dt * a[0] * k1, args=args)
        k3 = f(t + c[1] * dt, x + dt * (a[1][0] * k1 + a[1][1] * k2), args=args)
        k4 = f(t + c[2] * dt, x + dt * a[2][0] * k1 + dt * a[2][1] * k2 + dt * a[2][2] * k3, args=args)
        k5 = f(t + c[3] * dt, x + dt * a[3][0] * k1 + dt * a[3][1] * k2 + dt * a[3][2] * k3 + dt * a[3][3] * k4, args=args)
        k6 = f(t + c[4] * dt, x + dt * a[4][0] * k1 + dt * a[4][1] * k2 + dt * a[4][2] * k3 + dt * a[4][3] * k4 + dt * a[4][4] * k5, args=args)
        k7 = f(t + c[5] * dt, x + dt * a[5][0] * k1 + dt * a[5][1] * k2 + dt * a[5][2] * k3 + dt * a[5][3] * k4 + dt * a[5][4] * k5 + dt * a[5][5] * k6, args=args)
        x_sol = x + dt * (bsol[0] * k1 + bsol[1] * k2 + bsol[2] * k3 + bsol[3] * k4 + bsol[4] * k5 + bsol[5] * k6)
        err = dt * (berr[0] * k1 + berr[1] * k2 + berr[2] * k3 + berr[3] * k4 + berr[4] * k5 + berr[5] * k6 + berr[6] * k7)
        return k7, x_sol, err, (k1, k2, k3, k4, k5, k6, k7)

class RungeKutta4WithArgs(RungeKutta4):
    def step(self, f, x, t, dt, k1=None, args=None):
        c, a, bsol, _ = self.tableau
        if k1 == None: k1 = f(t, x, args=args)
        k2 = f(t + c[0] * dt, x + dt * (a[0] * k1), args=args)
        k3 = f(t + c[1] * dt, x + dt * (a[1][0] * k1 + a[1][1] * k2), args=args)
        k4 = f(t + c[2] * dt, x + dt * (a[2][0] * k1 + a[2][1] * k2 + a[2][2] * k3), args=args)
        x_sol = x + dt * (bsol[0] * k1 + bsol[1] * k2 + bsol[2] * k3 + bsol[3] * k4)
        return None, x_sol, None
