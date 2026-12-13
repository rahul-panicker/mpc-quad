"""Quadcopter model: parameters, nonlinear dynamics and linearisation.

State  x = [p (3), v (3), eta (3), w (3)]  (12 states)
    p    position in the world frame [m]
    v    velocity in the world frame [m/s]
    eta  Euler angles [roll, pitch, yaw] (ZYX convention) [rad]
    w    angular velocity in the body frame [rad/s]
Input  u = [f1, f2, f3, f4]  thrust of each rotor [N]
"""

import casadi as ca
import numpy as np
from scipy import signal

# ----------------------------------------------------------------------------
# Parameters (Bitcraze Crazyflie 2.x)
# ----------------------------------------------------------------------------
DT = 0.05  # sampling time [s]
MASS = 0.028  # [kg]
GRAVITY = 9.81  # [m/s^2]
ARM_LENGTH = 0.04  # distance from centre to rotor [m]
TORQUE_COEFF = 0.006  # yaw reaction torque per unit thrust [m]
INERTIA = 1e-6 * np.array([
    [16.572, 0.831, 0.718],
    [0.831, 16.656, 1.800],
    [0.718, 1.800, 29.262],
])  # [kg m^2]
U_MIN, U_MAX = 0.0, 0.15  # thrust limits per rotor [N]

NX, NU = 12, 4

# Rotor positions in the body frame (x forward, y left), X configuration:
#   rotor 1 rear-left, 2 front-left, 3 front-right, 4 rear-right.
_a = ARM_LENGTH / np.sqrt(2)
ROTOR_X = np.array([-_a, _a, _a, -_a])
ROTOR_Y = np.array([_a, _a, -_a, -_a])
ROTOR_SPIN = np.array([-1, 1, -1, 1])  # sign of each rotor's yaw torque


def rotation_matrix(eta):
    """Body-to-world rotation R = Rz(yaw) Ry(pitch) Rx(roll) (numpy)."""
    phi, theta, psi = eta
    cph, sph = np.cos(phi), np.sin(phi)
    cth, sth = np.cos(theta), np.sin(theta)
    cps, sps = np.cos(psi), np.sin(psi)
    return np.array([
        [cps * cth, cps * sth * sph - sps * cph, cps * sth * cph + sps * sph],
        [sps * cth, sps * sth * sph + cps * cph, sps * sth * cph - cps * sph],
        [-sth, cth * sph, cth * cph],
    ])


def _build_dynamics():
    x = ca.SX.sym('x', NX)
    u = ca.SX.sym('u', NU)
    v, eta, w = x[3:6], x[6:9], x[9:12]
    phi, theta, psi = eta[0], eta[1], eta[2]

    # Translational dynamics: total thrust along the body z-axis, minus gravity.
    thrust_dir = ca.vertcat(
        ca.cos(phi) * ca.sin(theta) * ca.cos(psi) + ca.sin(phi) * ca.sin(psi),
        ca.cos(phi) * ca.sin(theta) * ca.sin(psi) - ca.sin(phi) * ca.cos(psi),
        ca.cos(phi) * ca.cos(theta),
    )
    v_dot = ca.sum1(u) / MASS * thrust_dir - ca.vertcat(0, 0, GRAVITY)

    # Euler-angle kinematics: eta_dot = W(eta) w.
    W = ca.vertcat(
        ca.horzcat(1, ca.sin(phi) * ca.tan(theta), ca.cos(phi) * ca.tan(theta)),
        ca.horzcat(0, ca.cos(phi), -ca.sin(phi)),
        ca.horzcat(0, ca.sin(phi) / ca.cos(theta), ca.cos(phi) / ca.cos(theta)),
    )
    eta_dot = W @ w

    # Rotational dynamics: J w_dot = tau - w x (J w).
    tau = ca.vertcat(
        ca.dot(ca.DM(ROTOR_Y), u),
        -ca.dot(ca.DM(ROTOR_X), u),
        TORQUE_COEFF * ca.dot(ca.DM(ROTOR_SPIN), u),
    )
    w_dot = ca.DM(np.linalg.inv(INERTIA)) @ (tau - ca.cross(w, ca.DM(INERTIA) @ w))

    x_dot = ca.vertcat(v, v_dot, eta_dot, w_dot)
    return ca.Function('f', [x, u], [x_dot], ['x', 'u'], ['x_dot'])


dynamics = _build_dynamics()  # continuous-time dynamics x_dot = f(x, u)


def make_plant(dt=DT):
    """Return a function (x, u) -> x after dt, integrated with CVODES."""
    x = ca.SX.sym('x', NX)
    u = ca.SX.sym('u', NU)
    dae = {'x': x, 'p': u, 'ode': dynamics(x, u)}
    integ = ca.integrator('plant', 'cvodes', dae, 0.0, dt)

    def step(x0, u0):
        return integ(x0=x0, p=u0)['xf'].full()

    return step


def steady_state(target):
    """Hover equilibrium at the target position: zero velocity and attitude."""
    xs = np.zeros((NX, 1))
    xs[0:3, 0] = target
    us = np.full((NU, 1), MASS * GRAVITY / 4)
    return xs, us


def linearize(xs, us, dt=DT):
    """Discrete-time linear model (A_d, B_d) around (xs, us), zero-order hold."""
    x = ca.SX.sym('x', NX)
    u = ca.SX.sym('u', NU)
    f = dynamics(x, u)
    A = ca.Function('A', [x, u], [ca.jacobian(f, x)])(xs, us).full()
    B = ca.Function('B', [x, u], [ca.jacobian(f, u)])(xs, us).full()
    A_d, B_d, *_ = signal.cont2discrete((A, B, np.eye(NX), np.zeros((NX, NU))), dt)
    return A_d, B_d
