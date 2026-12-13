"""Plots of closed-loop simulations."""

import matplotlib.pyplot as plt
import numpy as np

from model import ROTOR_X, ROTOR_Y, U_MAX, U_MIN, rotation_matrix

AXIS_COLORS = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red']
LINESTYLES = ['-', '--', ':', '-.']


def plot_states_inputs(results, target, title=''):
    """Compare controllers: states overlaid (one linestyle per controller),
    rotor thrusts in one panel per controller.

    results: dict name -> {'t', 'X' (12 x T+1), 'U' (4 x T)}
    """
    names = list(results)
    n_rows = 2 + int(np.ceil(len(names) / 2))
    fig, axes = plt.subplots(n_rows, 2, figsize=(12, 3.2 * n_rows), sharex=True)
    panels = [
        (axes[0, 0], slice(0, 3), 'position [m]', ['x', 'y', 'z'], 1.0),
        (axes[0, 1], slice(3, 6), 'velocity [m/s]', ['vx', 'vy', 'vz'], 1.0),
        (axes[1, 0], slice(6, 9), 'attitude [deg]', ['roll', 'pitch', 'yaw'], 180 / np.pi),
        (axes[1, 1], slice(9, 12), 'body rates [deg/s]', ['p', 'q', 'r'], 180 / np.pi),
    ]

    for ax, idx, ylabel, labels, scale in panels:
        for n, name in enumerate(names):
            t, X = results[name]['t'], results[name]['X']
            for c, row in enumerate(range(idx.start, idx.stop)):
                ax.plot(t, scale * X[row], color=AXIS_COLORS[c], ls=LINESTYLES[n],
                        label=f'{labels[c]} ({name})')
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
    for c in range(3):
        axes[0, 0].axhline(target[c], color=AXIS_COLORS[c], lw=0.8, alpha=0.5)
    axes[0, 0].legend(fontsize=8, ncol=2)

    for n, name in enumerate(names):
        ax = axes[2 + n // 2, n % 2]
        t, U = results[name]['t'], results[name]['U']
        for r in range(U.shape[0]):
            ax.step(t[:-1], U[r], where='post', color=AXIS_COLORS[r], label=f'f{r + 1}')
        ax.axhline(U_MAX, color='k', lw=0.8, ls='--')
        ax.axhline(U_MIN, color='k', lw=0.8, ls='--')
        ax.set_ylabel(f'thrust [N] ({name})')
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, ncol=4)
    for ax in axes[-1]:
        ax.set_xlabel('time [s]')
    for ax in axes.flat[2 * 2 + len(names):]:
        ax.set_visible(False)

    fig.suptitle(title)
    fig.tight_layout()
    return fig


def _draw_drone(ax, p, eta, scale, color):
    """Draw the quadcopter as an X with its body z-axis."""
    R = rotation_matrix(eta)
    rotors = scale * np.vstack([ROTOR_X, ROTOR_Y, np.zeros(4)])
    world = p[:, None] + R @ rotors
    for a, b in [(0, 2), (1, 3)]:  # the two diagonal arms
        ax.plot(*world[:, [a, b]], color=color, lw=2)
    ax.scatter(*world, color=color, s=10)
    up = p + R @ np.array([0, 0, scale * 0.05])
    ax.plot(*np.column_stack([p, up]), color='k', lw=1)


def plot_trajectory_3d(results, target, n_drones=8, drone_scale=4.0):
    """3D flight paths, with the drone drawn at a few points along each."""
    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(projection='3d')
    for n, (name, res) in enumerate(results.items()):
        X = res['X']
        color = f'C{n}'
        ax.plot(*X[0:3], color=color, ls=LINESTYLES[n], label=name)
        # Space the drawings evenly along the path, not in time.
        dist = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(X[0:3], axis=1), axis=0))])
        for d in np.linspace(0, dist[-1], n_drones):
            k = int(np.searchsorted(dist, d))
            _draw_drone(ax, X[0:3, k], X[6:9, k], drone_scale, color)
    start = next(iter(results.values()))['X'][0:3, 0]
    ax.scatter(*start, color='k', marker='o', s=40, label='start')
    ax.scatter(*target, color='r', marker='*', s=150, label='target')
    ax.set_xlabel('x [m]')
    ax.set_ylabel('y [m]')
    ax.set_zlabel('z [m]')
    ax.set_box_aspect((1, 1, 1))
    lo = min(start.min(), np.min(target)) - 0.3
    hi = max(start.max(), np.max(target)) + 0.3
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_zlim(lo, hi)
    ax.legend()
    ax.set_title('Flight path')
    fig.tight_layout()
    return fig
