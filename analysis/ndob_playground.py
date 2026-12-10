"""A playground for writing a disturbance observer by hand: one joint, one ripple.

Nothing here uses the rest of the package. The plant is a single joint with a torque ripple
that repeats with its angle, as on J3 of the arm:

    J q̈ = τ + τ_d,        τ_d = -A sin(2π c q) - b q̇

The joint follows a slow ramp under a PD loop, twice: once as it is, once with the observer's
estimate subtracted from the command (τ = τ_pd - τ̂_d). The script prints the RMS tracking
error of both runs and how far the estimate is from the true disturbance, and plots them.

The observer is the part to write: `Ndob.update` below returns zero until you do, so both
runs are the same at first. The finished ones of this repository are in
src/robot_teaching/observer.py, and docs/disturbance_observer.md has the derivation.

    uv run python analysis/ndob_playground.py                  # the numbers only
    uv run --with matplotlib python analysis/ndob_playground.py                  # and a window with the plots
    uv run --with matplotlib python analysis/ndob_playground.py --save ndob.png  # the plots to a file instead
    uv run python analysis/ndob_playground.py --speed 0.5 --gain 100

The ripple is at `c × speed` Hz in time (20 cycles/rad × 0.2 rad/s = 4 Hz), and the observer
is a low-pass filter with a corner at `gain / 2π` Hz: try speeds and gains on both sides of it.
"""

from __future__ import annotations

import argparse

import numpy as np

# The plant (what the observer does not know, except J).
INERTIA = 0.05          # J, kg·m²
RIPPLE_AMPLITUDE = 0.5  # A, N·m
RIPPLE_CYCLES = 20.0    # c, cycles per rad
VISCOUS = 0.1           # b, N·m·s/rad

# The control loop.
DT = 0.002              # s per control tick (500 Hz)
SUBSTEPS = 10           # physics steps per control tick
KP, KD = 40.0, 2.0      # PD gains, N·m/rad and N·m·s/rad


class Ndob:
    """Estimates τ_d of `J q̈ = τ + τ_d` from q̇ and τ, without measuring q̈.

    What it should do: make the estimate follow the disturbance like a first-order filter,

        d/dt τ̂_d = l (τ_d - τ̂_d),        l = `gain`, in 1/s

    The trouble: τ_d = J q̈ - τ needs the acceleration. The trick: integrate an auxiliary
    state z = τ̂_d - p(q̇) instead, with p chosen so that q̈ drops out of ż.
    """

    def __init__(self, inertia: float, gain: float):
        self.inertia = inertia
        self.gain = gain
        self.z = 0.0            # the auxiliary state
        self.estimate = 0.0     # τ̂_d, N·m

    def update(self, q: float, qd: float, tau: float, dt: float) -> float:
        """One control tick. `tau` is the torque applied since the previous call."""
        # TODO: 1. choose p(q̇)
        #       2. derive ż from the filter equation above
        #       3. integrate z over dt, then self.estimate = z + p(q̇)
        return self.estimate


def disturbance(q: float, qd: float) -> float:
    """The true τ_d, N·m."""
    return -RIPPLE_AMPLITUDE * np.sin(2.0 * np.pi * RIPPLE_CYCLES * q) - VISCOUS * qd


def simulate(observer: Ndob, compensate: bool, speed: float, duration: float) -> dict[str, np.ndarray]:
    """Follow a ramp of `speed` rad/s for `duration` s; return the logged signals."""
    q, qd, tau = 0.0, 0.0, 0.0
    log: dict[str, list[float]] = {k: [] for k in ("t", "q_ref", "q", "tau", "tau_d", "tau_d_hat")}
    for k in range(int(round(duration / DT))):
        t = k * DT
        q_ref, qd_ref = speed * t, speed

        tau_d_hat = observer.update(q, qd, tau, DT)        # tau: what was applied last tick
        tau = KP * (q_ref - q) + KD * (qd_ref - qd)
        if compensate:
            tau -= tau_d_hat

        for key, value in zip(log, (t, q_ref, q, tau, disturbance(q, qd), tau_d_hat)):
            log[key].append(value)

        h = DT / SUBSTEPS                                  # the plant, semi-implicit Euler
        for _ in range(SUBSTEPS):
            qd += h * (tau + disturbance(q, qd)) / INERTIA
            q += h * qd
    return {key: np.asarray(values) for key, values in log.items()}


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x))))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--speed", type=float, default=0.2, help="ramp speed, rad/s")
    parser.add_argument("--gain", type=float, default=50.0, help="observer gain l, 1/s")
    parser.add_argument("--duration", type=float, default=5.0, help="s")
    parser.add_argument("--save", metavar="PNG", help="write the plots to this file instead of showing them")
    args = parser.parse_args()

    runs = {
        "observer off": simulate(Ndob(INERTIA, args.gain), False, args.speed, args.duration),
        "observer on": simulate(Ndob(INERTIA, args.gain), True, args.speed, args.duration),
    }
    settled = runs["observer off"]["t"] >= 1.0             # skip the start-up transient
    print(f"ripple at {RIPPLE_CYCLES * args.speed:.1f} Hz, observer corner at {args.gain / (2.0 * np.pi):.1f} Hz")
    for name, r in runs.items():
        error = (r["q_ref"] - r["q"])[settled]
        print(f"{name:13s} tracking error: RMS {1e3 * rms(error):6.2f} mrad, "
              f"ripple part {1e3 * rms(error - error.mean()):6.2f} mrad;   "
              f"estimate error: RMS {rms((r['tau_d'] - r['tau_d_hat'])[settled]):.3f} N·m")

    try:
        import matplotlib
        if args.save:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed: no plots (uv run --with matplotlib python ...)")
        return

    fig, (ax_est, ax_err) = plt.subplots(2, 1, sharex=True, figsize=(9, 6))
    on = runs["observer on"]
    ax_est.plot(on["t"], on["tau_d"], label="true τ_d")
    ax_est.plot(on["t"], on["tau_d_hat"], label="estimate τ̂_d")
    ax_est.set_ylabel("disturbance, N·m")
    ax_est.set_title("observer on: the disturbance and its estimate")
    ax_est.legend(loc="upper right")
    for name, r in runs.items():
        ax_err.plot(r["t"], 1e3 * (r["q_ref"] - r["q"]), label=name)
    ax_err.set_ylabel("tracking error, mrad")
    ax_err.set_xlabel("time, s")
    ax_err.legend(loc="upper right")
    fig.tight_layout()
    if args.save:
        fig.savefig(args.save, dpi=150)
        print(f"wrote {args.save}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
