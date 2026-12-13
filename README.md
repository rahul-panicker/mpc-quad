# Quadcopter MPC with Orthogonal Collocation

Fly a nano-quadcopter (Crazyflie 2.x parameters) from the origin to a target point using two controllers:

- **LQR**, designed on the model linearised around hover.
- **Nonlinear MPC**, which discretises the full nonlinear dynamics with Radau orthogonal collocation and solves the resulting NLP with IPOPT at every sampling instant.

Both are tested in closed loop against a nonlinear plant simulated with CVODES, with and without additive state noise. Everything is written in Python with [CasADi](https://web.casadi.org/).

![Flight path](images/trajectory_3d.png)

## Quick start

```bash
git clone https://github.com/rahul-panicker/mpc-quad.git
cd mpc-quad
pip install -r requirements.txt
python main.py            # runs the simulations and shows the plots
python main.py --save     # also saves the figures to images/
```

To fly somewhere else, change `TARGET` at the top of `main.py`. The tuning settings (`Q`, `R`, `HORIZON`, `NOISE_STD`, …) are in the same place.

## Model

The model follows the first-principles quadcopter model of Elokda et al. [1, eq. (1)], which builds on the multirotor model of Mahony et al. [2]. The Crazyflie parameters are from Förster's system identification [3].

| State | Meaning | Frame |
|---|---|---|
| $p \in \mathbb{R}^3$ | position | world |
| $v \in \mathbb{R}^3$ | velocity | world |
| $\omega \in \mathbb{R}^3$ | angular velocity | body |
| $\eta = [\phi, \theta, \psi]$ | roll, pitch, yaw (ZYX Euler angles) | – |

The inputs are the four rotor thrusts $u = [f_1, f_2, f_3, f_4]$, limited to $0 \le f_i \le 0.15$ N.

$$
\begin{aligned}
\dot p &= v \\
\dot v &= \frac{1}{m}\Big(\sum_i f_i\Big) R(\eta)\, e_3 - g\, e_3 \\
\dot \eta &= W(\eta)\, \omega \\
J \dot \omega &= \tau(u) - \omega \times J\omega
\end{aligned}
$$

where $R = R_z(\psi) R_y(\theta) R_x(\phi)$ and $W(\eta)$ is the Euler-angle rate matrix. The body torque $\tau$ comes from the rotor positions in the X configuration (roll and pitch) and from the rotors' reaction torque $c_\tau f_i$ (yaw). The parameters (mass 28 g, 4 cm arms, full inertia tensor) are those of the Crazyflie 2.x and are listed in [`model.py`](model.py).

Two notes on [1]:
- In the first component of the thrust direction in eq. (1a), $\sin\gamma$ and $\cos\gamma$ (roll) are swapped. The standard ZYX form, $\cos\psi \sin\theta \cos\phi + \sin\psi \sin\phi$, is used here.
- [1] does not state the attitude kinematics. The standard ZYX Euler-angle rate relation $\dot\eta = W(\eta)\,\omega$ is used.

## Controllers

**Hover equilibrium.** For a target $p_s$, the steady state is $x_s = [p_s, 0, 0, 0]$, $u_s = \frac{mg}{4}\mathbf{1}$.

**LQR.** The dynamics are linearised at $(x_s, u_s)$ with CasADi's automatic differentiation and discretised with a zero-order hold ($\Delta t = 50$ ms). The gain comes from the discrete algebraic Riccati equation. The input is clipped to the thrust limits.

**Nonlinear MPC.** At every step the controller solves

$$
\begin{align*}
\min_{x(\cdot),\,u_0..u_{N-1}} &\sum_{k=0}^{N-1} \|x(k) - x_s\|_Q^2 + \|u(k)- u_s\|_R^2 \;+\; \|x(N) - x_s\|_Q^2 \\
\quad \text{s.t. } x(k+1) &= F(x(k),u(k)), \,x(0) = x(t),\\
 0 &\le u(k) \le u_{max}
\end{align*}
$$

with horizon $N = 30$ (1.5 s). The dynamics constraint is imposed by **orthogonal collocation**. In each interval, the state is a Lagrange polynomial through $N_{coll} = 3$ Radau points. Its derivative must match $f(x,u)$ at every collocation point, and continuity constraints join consecutive intervals. The NLP (about 1,600 variables) is warm-started from the previous solution. On a laptop it solves in about 35 ms on average, within the 50 ms sampling time. Individual solves can occasionally take longer than 50 ms.

## Results

![States and inputs, nominal](images/states_nominal.png)

Both controllers bring the quadcopter to the target in about 4 s, with attitudes below 15°. The MPC moves the attitude less aggressively than the LQR, with smaller peak tilt and smaller body rates. With the 0.15 N per-rotor limit, the LQR command saturates at takeoff and is clipped for the first step. The MPC plans within the limit, with a peak thrust of about 0.14 N. For this target the clipping lasts only one step and barely changes the LQR trajectory. Targets farther away would keep the limits active for longer, and that is where MPC and clipped LQR start to differ.

With additive noise on every state (std 0.003 per step), both controllers keep the position within a few centimetres of the target:

![States and inputs, noisy](images/states_noisy.png)

## Files

| File | Contents |
|---|---|
| [`main.py`](main.py) | Configuration, closed-loop simulation, runs everything |
| [`model.py`](model.py) | Parameters, nonlinear dynamics, plant integrator, linearisation |
| [`controllers.py`](controllers.py) | LQR and collocation-based MPC |
| [`plotting.py`](plotting.py) | State/input plots and 3D flight path |

## Possible extensions

- Faster solvers (multiple shooting with RK4, or [acados](https://docs.acados.org/)) for higher control rates
- Trajectory tracking instead of setpoint regulation
- A ROS 2 node, tested against a Gazebo quadcopter model
- A drone swarm simulation with distributed MPC

## References

1. E. Elokda, J. Coulson, P. N. Beuchat, J. Lygeros, F. Dörfler, "Data-Enabled Predictive Control for Quadcopters," ETH Zürich, 2019. doi: [10.3929/ethz-b-000415427](https://doi.org/10.3929/ethz-b-000415427)
2. R. Mahony, V. Kumar, P. Corke, "Multirotor Aerial Vehicles: Modeling, Estimation, and Control of Quadrotor," *IEEE Robotics & Automation Magazine*, vol. 19, no. 3, pp. 20–32, 2012. doi: [10.1109/MRA.2012.2206474](https://doi.org/10.1109/MRA.2012.2206474)
3. J. Förster, "System Identification of the Crazyflie 2.0 Nano Quadrocopter," BSc thesis, ETH Zürich, 2015. [ETH Research Collection](https://research-collection.ethz.ch/handle/20.500.11850/214143)

## License

MIT. See [LICENSE](LICENSE).
