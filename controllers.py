"""Controllers: LQR around hover, and nonlinear MPC with orthogonal collocation."""

import time

import casadi as ca
import numpy as np
import scipy.linalg as la
from casadi.tools import entry, struct_symSX

from model import DT, NU, NX, U_MAX, U_MIN


class LQR:
    """Infinite-horizon discrete LQR around the hover equilibrium (xs, us)."""

    def __init__(self, A_d, B_d, Q, R, xs, us):
        P = la.solve_discrete_are(A_d, B_d, Q, R)
        self.K = np.linalg.solve(R + B_d.T @ P @ B_d, B_d.T @ P @ A_d)
        self.xs, self.us = xs, us

    def __call__(self, x):
        u = self.us - self.K @ (x - self.xs)
        return np.clip(u, U_MIN, U_MAX)


# ----------------------------------------------------------------------------
# Orthogonal collocation helpers
# ----------------------------------------------------------------------------
#
# Index convention used below:
#   k       time step / interval on the prediction horizon, k = 0 .. N-1
#   i       node within an interval, i = 0 .. N_coll
#           (i = 0 is the start of the interval, tau = 0; i = 1 .. N_coll are
#           the collocation points, where the dynamics are enforced)
#   j       index of a Lagrange basis polynomial L_j, j = 0 .. N_coll
#   N_coll  number of collocation points per interval (N_coll + 1 nodes)
def lagrange_basis(tau_nodes, tau, j):
    """Lagrange polynomial L_j(tau): 1 at node j, 0 at all other nodes."""
    prod = 1
    for m in range(len(tau_nodes)):
        if m != j:
            prod *= (tau - tau_nodes[m]) / (tau_nodes[j] - tau_nodes[m])
    return prod


def collocation_coefficients(N_coll):
    """Radau collocation nodes and coefficients on tau in [0, 1].

    Returns
        A[j, i]  dL_j/dtau evaluated at node tau_i (derivative of the interpolant)
        D[j]     L_j(1) (state at the end of the interval, for continuity)
    """
    tau = ca.SX.sym('tau')
    tau_nodes = [0] + ca.collocation_points(N_coll, 'radau')
    A = np.zeros((N_coll + 1, N_coll + 1))
    D = np.zeros(N_coll + 1)
    for j in range(N_coll + 1):
        L_j = lagrange_basis(tau_nodes, tau, j)
        dL_j = ca.Function('dL', [tau], [ca.gradient(L_j, tau)])
        for i in range(N_coll + 1):
            A[j, i] = float(dL_j(tau_nodes[i]))
        D[j] = float(ca.Function('L', [tau], [L_j])(1.0))
    return A, D


class CollocationMPC:
    """Nonlinear MPC: the dynamics are discretised with Radau collocation and
    the resulting NLP is solved with IPOPT at every sampling instant.

    Decision variables: states at the N_coll + 1 nodes of each of the N
    intervals (interval start + N_coll collocation points), and one piecewise
    constant input per interval.
    Parameters: the current state, and the reference (xs, us).
    """

    def __init__(self, dynamics, Q, R, N=30, N_coll=3, dt=DT):
        # ======================================
        #           INITIALIZE OCP
        # ======================================
        # Variables
        self.N, self.N_coll = N, N_coll
        opt_x = struct_symSX([
            entry('x', shape=NX, repeat=[N + 1, N_coll + 1]),
            entry('u', shape=NU, repeat=[N]),
        ])
        x_init = ca.SX.sym('x_init', NX)
        xs = ca.SX.sym('xs', NX)
        us = ca.SX.sym('us', NU)

        def stage_cost(x, u):
            return (x - xs).T @ Q @ (x - xs) + (u - us).T @ R @ (u - us)

        # Cost and constraints
        A, D = collocation_coefficients(N_coll)
        J = 0
        g = [opt_x['x', 0, 0] - x_init]  # start from the measured state
        for k in range(N):
            J += stage_cost(opt_x['x', k, 0], opt_x['u', k])

            # Collocation: at each collocation point i, the slope of the
            # interpolating polynomial must match the dynamics. Node i = 0 is
            # skipped: it is fixed by continuity, not by the dynamics.
            for i in range(1, N_coll + 1):
                g_ki = -dt * dynamics(opt_x['x', k, i], opt_x['u', k])
                for j in range(N_coll + 1):
                    g_ki += A[j, i] * opt_x['x', k, j]
                g.append(g_ki)
                
            # Continuity: the end of interval k is the start of interval k+1.
            x_end = ca.horzcat(*opt_x['x', k]) @ D
            g.append(x_end - opt_x['x', k + 1, 0])
        x_N = opt_x['x', N, 0]
        J += (x_N - xs).T @ Q @ (x_N - xs)  # terminal cost

        nlp = {'x': opt_x.cat, 'f': J, 'g': ca.vertcat(*g),
               'p': ca.vertcat(x_init, xs, us)}
        opts = {'ipopt.print_level': 0, 'ipopt.sb': 'yes', 'print_time': False}
        self.solver = ca.nlpsol('mpc', 'ipopt', nlp, opts)

        self.opt_x = opt_x
        self.lbx, self.ubx = opt_x(-ca.inf), opt_x(ca.inf)
        self.lbx['u'] = np.full((NU, 1), U_MIN)
        self.ubx['u'] = np.full((NU, 1), U_MAX)
        self.guess = opt_x(0)
        self.xs, self.us = None, None
        self.solve_times = []

    def set_target(self, xs, us):
        self.xs, self.us = xs, us
        self.guess = self.opt_x(0)
        self.guess['x'] = xs  # initial guess: hover at the target
        self.guess['u'] = us

    def solve(self, x0):
        """Solve the NLP from state x0. Returns (U, X): predicted inputs
        (NU x N) and states at the interval boundaries (NX x N+1)."""
        t0 = time.perf_counter()
        res = self.solver(x0=self.guess, p=ca.vertcat(x0, self.xs, self.us),
                          lbx=self.lbx, ubx=self.ubx, lbg=0, ubg=0)
        self.solve_times.append(time.perf_counter() - t0)
        sol = self.opt_x(res['x'])
        self.guess = sol  # warm start the next solve
        U = ca.horzcat(*sol['u', :]).full()
        X = ca.horzcat(*sol['x', :, 0]).full()
        return U, X

    def __call__(self, x):
        U, _ = self.solve(x)
        return U[:, [0]]
