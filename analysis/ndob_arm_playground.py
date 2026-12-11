"""A playground for writing a disturbance observer by hand: the whole arm, joint 3 under the lens.

The arm of ndob_playground.py was one joint. Here it is the simulator of this repository
(src/robot_teaching/backend/sim.py): the URDF's rigid-body chain with all six joints coupled,
gravity, viscous and Coulomb friction, and a torque ripple that repeats with the joint angle.
With the model the observer has, M̂(q) and N̂(q, q̇) = Ĉ(q, q̇) q̇ + ĝ(q), the arm obeys

    M̂(q) q̈ + N̂(q, q̇) = τ + τ_d

where τ is the motor torque and τ_d is everything the model does not know: here the friction
and the ripple (and the model errors, once you set some below).

The arm plays programs/short.json (P1 → P2 → P1, straight lines of 8 cm) as the controller
does: every joint under the MIT law τ = kp (q_cmd - q) + kd (q̇_cmd - q̇) + ĝ(q), with the kp
and kd of the hardware YAML (the ones the real arm holds and plays with). It plays it twice:
once as it is, once with the observer's estimate subtracted from the torque of joint 3. The
script prints the RMS tracking error of joint 3 in both runs and how far the estimate is
from the true disturbance, and plots them.

The observer is `Ndob` below, written by hand: the constant-gain form of Mohammadi et al.
(2012), `Y = (ζ/2 + β σ) I` and `L(q) = Y M̂(q)⁻¹`, with the convergence rate β in `--gain`.
`--ported` runs the LocalGainObserver of src/robot_teaching/observer.py in its place, which
is this observer as the controller uses it (`observer.type: ndob`), and `--reference` the
MomentumObserver, to compare it against; docs/disturbance_observer.md has the derivation.

    uv run python analysis/ndob_arm_playground.py                  # the numbers only
    uv run --with matplotlib python analysis/ndob_arm_playground.py                      # and a window with the plots
    uv run --with matplotlib python analysis/ndob_arm_playground.py --save ndob_arm.png  # the plots to a file instead
    uv run python analysis/ndob_arm_playground.py --speed 0.3 --gain 100
    uv run python analysis/ndob_arm_playground.py --ported         # the same observer from observer.py
    uv run python analysis/ndob_arm_playground.py --reference      # the repository's momentum observer
    uv run python analysis/ndob_arm_playground.py --noise-q 1e-4 --noise-qd 0.02 --noise-tau 0.05   # noisy measurements

The ripple is at `RIPPLE_CYCLES × joint speed` Hz in time and the observer is a low-pass
filter: try speeds and bandwidths on both sides of it. `--gain` is β for `Ndob` and
`--ported`, the slowest convergence rate in rad/s (the joints converge faster than that, by
how much moves with the pose), and the corner of the MomentumObserver with `--reference`
(`gain / 2π` Hz).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from robot_teaching.backend.rebotarm import mit_gains_from_yaml
from robot_teaching.backend.sim import SimBackend
from robot_teaching.config import load_config
from robot_teaching.model import RobotModel
from robot_teaching.observer import LocalGainObserver, MomentumObserver
from robot_teaching.planning import Trajectory, plan_program
from robot_teaching.program import Program

REPO = Path(__file__).resolve().parents[1]
JOINT = 2                   # the joint looked at and compensated: J3 (index from 0)

# The plant (what the observer does not know).
VISCOUS = 0.2               # N·m·s/rad, every joint
COULOMB = 0.3               # N·m, every joint
RIPPLE = [0.0, 0.4, 0.4, 0.0, 0.0, 0.0]   # N·m per joint, amplitude of the angle-locked torque
RIPPLE_CYCLES = 19.8        # cycles per rad, as measured on J3
PLANT_GRAVITY_SCALE = 1.0   # ≠ 1: the plant's gravity is not the model's (a model error)
PLANT_ARMATURE = 0.0        # kg·m² per joint, rotor inertia the model does not have (a model error)

# The control loop.
VELOCITY_FILTER = 0.03      # s. 0: the observer gets the simulator's exact velocity. > 0: the
                            # finite difference of the position through a low-pass of this time
                            # constant, as on the real arm (0.03 s there)
MAX_COMPENSATION = 2.0      # N·m, the most the compensation may add (observer.max_torque)


class Ndob:
    """Estimates τ_d of `M̂(q) q̈ + N̂(q, q̇) = τ + τ_d` from q, q̇ and τ, without measuring q̈.

    What it should do: make the estimate follow the disturbance like a first-order filter,

        d/dt τ̂_d = L (τ_d - τ̂_d),        L = `gain`, in 1/s (or a matrix you derive from it)

    The trouble: τ_d = M̂ q̈ + N̂ - τ needs the acceleration. The trick: integrate an auxiliary
    state z = τ̂_d - p(q, q̇) instead, with p chosen so that q̈ drops out of ż.

    What the model gives you (all for the six arm joints):

        self.model.mass_matrix(q)            M̂(q), 6 × 6
        self.model.coriolis_matrix(q, qd)    Ĉ(q, q̇), 6 × 6, with Ṁ = Ĉ + Ĉᵀ
        self.model.gravity(q)                ĝ(q), 6
        self.model.nonlinear_effects(q, qd)  N̂ = Ĉ q̇ + ĝ, 6

    The estimate is a vector, one entry per joint; the script uses entry `JOINT` only. Whether
    you observe the whole arm or joint 3 alone with the others' influence as part of its
    disturbance is yours to decide.
    """

    def __init__(self, model: RobotModel, gain: float):
        self.model = model
        self.n = model.n
        self.gain = gain
        self.z = np.zeros(self.n)           # the auxiliary state
        self.estimate = np.zeros(self.n)    # τ̂_d, N·m per joint
        self._mass = model.mass_matrix      # joint-space mass matrix
        self._gravity = model.gravity       # joint-space gravity
        self._coriolis = model.coriolis_matrix # joint-space Coriolis matrix

    def update(self, q: np.ndarray, qd: np.ndarray, tau: np.ndarray, dt: float) -> np.ndarray:
        """One control tick. `tau` is the torque the motors applied since the previous call."""
        # TODO: 1. let Y = yI, then find the optimal y value
        #       2. find the max eigenvalue of M(q), i.e. |M|<σ
        #       3. find the max eigenvalue of dot M(q), i.e. |dot M|<ζ
        #       4. solve Y_optimal = 0.5(ζ+2βσ)I, where β is defined by `self.gain` and Y = inv(X)
        #       5. compute L(q) = Y*inv(M(q))
        #       6. find p(dq) = Y*dq
        #       7. find N(q, dq) = C(q, dq)*dq + G(q), where C denotes Coriolis and G is gravity
        #       8. solve dz = -L*z + L{N - tau - p} for z
        #       9. estimate tau_d = z + p

        mass = self._mass(q)
        coriolis = self._coriolis(q, qd)

        # find σ
        sigma = np.max(np.linalg.eigvals(mass))

        # find ζ
        # according to property 2 shown in the NDOB paper
        # dM(q) = C + C^T, where C denotes Coriolis/centrifugal matrix
        dM = coriolis + coriolis.T
        zeta = np.max(np.linalg.eigvals(dM))

        # solve y optimum
        y = 0.5 * (zeta + 2 * self.gain * sigma)
        Y = y * np.eye(self.n)

        # solve z from dz by using time-stepping backward Euler
        L = Y @ np.linalg.inv(mass)
        p = Y @ qd
        N = coriolis @ qd + self._gravity(q)

        is_zero = not np.any(self.z)
        if is_zero:
            # First call, or a gap too long to integrate over: restart from the estimate held.
            self.z = self.estimate - p
        else:
            # solve Az=b
            A = np.eye(self.n) + dt * L
            b = self.z + dt * L @ (N - tau - p)
            self.z = np.linalg.solve(A, b)

        # tau_d
        self.estimate = self.z + p

        return self.estimate.copy()


def plan_strokes(model: RobotModel) -> Trajectory:
    """programs/short.json from its first point, planned as playback plans it."""
    program = Program.load(REPO / "programs" / "short.json")
    first = program.points[0]
    return plan_program(model, program, first.q_array(), load_config(), gripper_start=first.gripper, start_index=1)


def true_disturbance(sim: SimBackend, model: RobotModel, q: np.ndarray, qd: np.ndarray) -> np.ndarray:
    """The true τ_d against the URDF model, N·m per joint (the armature error is not in it)."""
    return (-sim.viscous * qd - sim.coulomb * np.tanh(qd / 0.05) - sim.ripple_torque(q, qd)
            - (sim.gravity_scale - 1.0) * model.gravity(q))


def simulate(observer, compensate: bool, traj: Trajectory, kp: np.ndarray, kd: np.ndarray,
             speed: float, laps: int, dt: float,
             noise: tuple[float, float, float] = (0.0, 0.0, 0.0), seed: int = 0) -> dict[str, np.ndarray]:
    """Play `traj` `laps` times at speed scale `speed`; return the logged signals of `JOINT`.

    `noise` is the standard deviation of the white noise added, every tick and on every joint,
    to what the host measures: q (rad), q̇ (rad/s) and τ (N·m). The observer and the gravity
    feed-forward see the noisy values. The motor's own PD loop does not (it runs in the drive,
    on the simulator's true state), and the logged q and tracking error are the true ones.
    With VELOCITY_FILTER > 0 the velocity is the difference of the noisy positions, and the
    q̇ noise is added to that. The same `seed` gives the same noise in every run.
    """
    noise_q, noise_qd, noise_tau = noise
    rng = np.random.default_rng(seed)
    model = RobotModel()
    sim = SimBackend(rate=1.0 / dt, realtime=False, model=RobotModel(), q0=traj.q[0],
                     viscous_friction=VISCOUS, coulomb_friction=COULOMB, ripple=np.asarray(RIPPLE),
                     ripple_cycles=RIPPLE_CYCLES, gravity_scale=PLANT_GRAVITY_SCALE, armature=PLANT_ARMATURE)
    sim.connect()
    sim.enable()

    log: dict[str, list[float]] = {k: [] for k in ("t", "q_ref", "q", "qd_ref", "tau", "tau_d", "tau_d_hat")}
    q_prev, qd_est = traj.q[0].copy(), np.zeros(model.n)
    for k in range(int(round(laps * traj.duration / (speed * dt)))):
        t = k * dt
        q_true, _ = sim.read_positions()
        q = q_true + noise_q * rng.standard_normal(model.n)                # what the host measures
        if VELOCITY_FILTER > 0.0:
            qd_est += (dt / (VELOCITY_FILTER + dt)) * ((q - q_prev) / dt - qd_est)
            q_prev = q
            qd = qd_est.copy()
        else:
            qd = sim.read_velocities()
        qd = qd + noise_qd * rng.standard_normal(model.n)
        tau_applied = sim.read_torques()                   # what the motors applied last tick
        tau_applied = tau_applied + noise_tau * rng.standard_normal(model.n)

        tau_d_hat = np.asarray(observer.update(q, qd, tau_applied, dt), dtype=float)

        q_cmd, qd_cmd = traj.sample((speed * t) % traj.duration)   # the last point is the first: it loops
        qd_cmd = speed * qd_cmd
        tau_ff = model.gravity(q)                          # the feed-forward next to the MIT law
        if compensate:
            tau_ff[JOINT] -= np.clip(tau_d_hat[JOINT], -MAX_COMPENSATION, MAX_COMPENSATION)
        sim.send_arm_mit(q_cmd, qd_cmd, kp, kd, tau_ff)    # the motor: kp (q_cmd - q) + kd (q̇_cmd - q̇) + tau_ff

        tau_d = true_disturbance(sim, model, q_true, sim.read_velocities())
        for key, value in zip(log, (t, q_cmd[JOINT], q_true[JOINT], qd_cmd[JOINT], tau_applied[JOINT],
                                    tau_d[JOINT], tau_d_hat[JOINT])):
            log[key].append(float(value))
        sim.step(1, dt)                                    # the plant, all six joints
    return {key: np.asarray(values) for key, values in log.items()}


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x))))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--speed", type=float, default=0.5, help="playback speed scale, 0..1 (the pendant starts at 0.5)")
    parser.add_argument("--gain", type=float, default=50.0, help="β of Ndob and --ported, or the corner of --reference × 2π, 1/s")
    parser.add_argument("--laps", type=int, default=3, help="times the program is played")
    parser.add_argument("--ported", action="store_true",
                        help="run the LocalGainObserver of observer.py instead of the Ndob of this file")
    parser.add_argument("--reference", action="store_true",
                        help="run the repository's MomentumObserver instead of the Ndob of this file")
    parser.add_argument("--noise-q", type=float, default=0.0, metavar="RAD",
                        help="std of the white noise on the measured positions, rad (try 1e-4)")
    parser.add_argument("--noise-qd", type=float, default=0.0, metavar="RAD/S",
                        help="std of the white noise on the measured velocities, rad/s (try 0.02)")
    parser.add_argument("--noise-tau", type=float, default=0.0, metavar="NM",
                        help="std of the white noise on the measured torques, N·m (try 0.05)")
    parser.add_argument("--seed", type=int, default=0, help="seed of the noise")
    parser.add_argument("--save", metavar="PNG", help="write the plots to this file instead of showing them")
    args = parser.parse_args()
    if not 0.0 < args.speed <= 1.0:
        parser.error("--speed must be in (0, 1]")

    cfg = load_config()
    dt = 1.0 / float(cfg.control.rate)
    model = RobotModel()
    traj = plan_strokes(model)
    kp, kd = mit_gains_from_yaml(cfg.hardware_yaml, model.joint_names)   # as the real arm reads them

    def make_observer():
        if args.reference:
            return MomentumObserver(RobotModel(), bandwidth_hz=args.gain / (2.0 * np.pi))
        if args.ported:
            return LocalGainObserver(RobotModel(), args.gain)
        return Ndob(RobotModel(), args.gain)

    noise = (args.noise_q, args.noise_qd, args.noise_tau)
    if min(noise) < 0.0:
        parser.error("the noise levels must not be negative")
    runs = {
        "observer off": simulate(make_observer(), False, traj, kp, kd, args.speed, args.laps, dt, noise, args.seed),
        "observer on": simulate(make_observer(), True, traj, kp, kd, args.speed, args.laps, dt, noise, args.seed),
    }

    name = f"J{JOINT + 1}"
    stroke = np.ptp(traj.q[:, JOINT])
    peak = args.speed * float(np.max(np.abs(traj.qd[:, JOINT])))
    print(f"{name}: kp {kp[JOINT]:g} N·m/rad, kd {kd[JOINT]:g} N·m·s/rad; stroke {stroke:.3f} rad, "
          f"{traj.duration / args.speed:.2f} s per lap, peak {peak:.2f} rad/s")
    print(f"ripple up to {RIPPLE_CYCLES * peak:.1f} Hz, "
          + (f"observer corner at {args.gain / (2.0 * np.pi):.1f} Hz (MomentumObserver)" if args.reference
             else f"{'LocalGainObserver' if args.ported else 'Ndob'} with β = {args.gain:g} 1/s"))
    if any(noise):
        print(f"measurement noise (std): q {noise[0]:g} rad, q̇ {noise[1]:g} rad/s, τ {noise[2]:g} N·m")
    settled = runs["observer off"]["t"] >= 0.5             # skip the start-up transient
    for label, r in runs.items():
        error = (r["q_ref"] - r["q"])[settled]
        print(f"{label:13s} {name} tracking error: RMS {1e3 * rms(error):6.3f} mrad, "
              f"peak {1e3 * np.max(np.abs(error)):6.3f} mrad;   "
              f"estimate error: RMS {rms((r['tau_d'] - r['tau_d_hat'])[settled]):.3f} N·m")

    try:
        import matplotlib
        if args.save:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed: no plots (uv run --with matplotlib python ...)")
        return

    fig, (ax_ref, ax_est, ax_res, ax_err) = plt.subplots(4, 1, sharex=True, figsize=(10, 10),
                                                         gridspec_kw={"height_ratios": [1, 2, 1.5, 2]})
    above = dict(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, frameon=False, borderaxespad=0.2)
    on = runs["observer on"]
    ax_ref.plot(on["t"], on["q_ref"], color="0.3")
    ax_ref.set_ylabel(f"{name} setpoint, rad")
    ax_ref.set_title(f"programs/short.json at speed {args.speed:g}, {name}")
    # The estimate first, thin and pale, and the true disturbance on top of it: a noisy
    # estimate then lies behind the curve it should follow instead of hiding it.
    ax_est.plot(on["t"], on["tau_d_hat"], color="tab:orange", linewidth=0.6, alpha=0.6, label="estimate τ̂_d")
    ax_est.plot(on["t"], on["tau_d"], color="tab:blue", linewidth=1.6, label="true τ_d")
    ax_est.set_ylabel("disturbance, N·m")
    ax_est.set_title("observer on: the disturbance and its estimate", fontsize="medium", loc="left")
    ax_est.legend(**above)
    ax_res.axhline(0.0, color="0.6", linewidth=0.8)
    ax_res.plot(on["t"], on["tau_d"] - on["tau_d_hat"], color="tab:red", linewidth=0.6)
    ax_res.set_ylabel("τ_d - τ̂_d, N·m")
    ax_res.set_title("observer on: what the estimate misses", fontsize="medium", loc="left")
    ax_err.axhline(0.0, color="0.6", linewidth=0.8)
    for (label, r), color in zip(runs.items(), ("0.45", "tab:green")):
        ax_err.plot(r["t"], 1e3 * (r["q_ref"] - r["q"]), color=color, linewidth=1.4, label=label)
    ax_err.set_ylabel("tracking error, mrad")
    ax_err.set_xlabel("time, s")
    ax_err.set_title("tracking error", fontsize="medium", loc="left")
    ax_err.legend(**above)
    for ax in (ax_ref, ax_est, ax_res, ax_err):
        ax.grid(True, color="0.9", linewidth=0.6)
        ax.margins(x=0.01)
    fig.tight_layout()
    if args.save:
        fig.savefig(args.save, dpi=150)
        print(f"wrote {args.save}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
