"""Fly a quadcopter from the origin to a target point with LQR and with
nonlinear MPC (orthogonal collocation), with and without state noise.

    python main.py           # run and show the plots
    python main.py --save    # also save the figures to images/
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np

import model
from controllers import LQR, CollocationMPC
from plotting import plot_states_inputs, plot_trajectory_3d

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
TARGET = [1.0, 2.0, 1.0]  # where to fly [m]
N_SIM = 200  # simulation steps (x DT = 10 s)
NOISE_STD = 3e-3  # std of additive noise on every state, per step
Q = 10 * np.eye(model.NX)  # state weight
R = 10 * np.eye(model.NU)  # input weight
HORIZON = 30  # MPC prediction horizon (steps)
COLLOCATION_POINTS = 3  # Radau points per interval
SEED = 0


def simulate(controller, plant, x0, n_steps, noise_std=0.0, seed=SEED):
    """Closed-loop simulation. Returns states (NX x n+1) and inputs (NU x n)."""
    rng = np.random.default_rng(seed)
    x = np.array(x0, dtype=float).reshape(-1, 1)
    X, U = [x], []
    for k in range(n_steps):
        u = controller(x)
        x = plant(x, u) + noise_std * rng.standard_normal(x.shape)
        X.append(x)
        U.append(u)
        if (k + 1) % 50 == 0:
            print(f'    step {k + 1}/{n_steps}')
    return np.hstack(X), np.hstack(U)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--save', action='store_true', help='save figures to images/')
    args = parser.parse_args()

    plant = model.make_plant()
    xs, us = model.steady_state(TARGET)
    A_d, B_d = model.linearize(xs, us)
    x0 = np.zeros((model.NX, 1))
    t = model.DT * np.arange(N_SIM + 1)

    lqr = LQR(A_d, B_d, Q, R, xs, us)
    print('Building the collocation MPC ...')
    mpc = CollocationMPC(model.dynamics, Q, R, N=HORIZON, N_coll=COLLOCATION_POINTS)

    figures = {}
    for label, noise in [('nominal', 0.0), ('noisy', NOISE_STD)]:
        results = {}
        for name, ctrl in [('LQR', lqr), ('MPC', mpc)]:
            print(f'Simulating {name} ({label}) ...')
            if ctrl is mpc:
                mpc.set_target(xs, us)
                mpc.solve_times.clear()
            X, U = simulate(ctrl, plant, x0, N_SIM, noise_std=noise)
            results[name] = {'t': t, 'X': X, 'U': U}
            err = np.linalg.norm(X[0:3, -1] - TARGET)
            print(f'    final position error: {100 * err:.2f} cm')
            if ctrl is mpc:
                ts = 1e3 * np.array(mpc.solve_times)
                print(f'    MPC solve time: mean {ts.mean():.0f} ms, max {ts.max():.0f} ms'
                      f' (sampling time {1e3 * model.DT:.0f} ms)')
        title = f'LQR vs MPC, {label}' + (f' (noise std {NOISE_STD:g})' if noise else '')
        figures[f'states_{label}'] = plot_states_inputs(results, TARGET, title)
        if label == 'nominal':
            figures['trajectory_3d'] = plot_trajectory_3d(results, TARGET)

    if args.save:
        out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'images')
        os.makedirs(out, exist_ok=True)
        for name, fig in figures.items():
            fig.savefig(os.path.join(out, f'{name}.png'), dpi=120)
        print(f'Saved figures to {out}')
    plt.show()


if __name__ == '__main__':
    main()
