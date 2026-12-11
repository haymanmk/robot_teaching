"""Teach controller: one MIT control callback with a small state machine.

Modes
-----
``DISCONNECTED`` no bus connection (before :meth:`start` / after :meth:`shutdown`).
``DISABLED``   motors off after an e-stop.
``HOLD``       stiff position hold with gravity feed-forward. Jog commands move
               the hold target toward a goal at a limited speed.
``FREE_DRIVE`` gravity-compensated compliance for drag teaching, with an
               end-effector velocity lock: LOCKED while still (low PD + integral
               on the locked target), FOLLOW while being pushed (target follows
               the measured position).
``PLAYBACK``   streams a planned :class:`Trajectory` as ``(q, q̇)`` setpoints
               with gravity, Coulomb-friction and inverse-dynamics (inertia) feed-forward
               evaluated on the commanded motion; a speed scale slews
               smoothly, and a stop ramps the speed to zero before returning to HOLD.

A disturbance observer (:mod:`robot_teaching.observer`) runs in every mode while the motors
are enabled and estimates the joint torque the model does not explain. With the observer
feed-forward switched on, HOLD and PLAYBACK subtract that estimate from the torque they send;
FREE_DRIVE never does, since there the disturbance is the operator's hand.

A ripple table (:mod:`robot_teaching.ripple`) gives the torque that depends on the joint
angle (cogging, gear mesh). With the ripple feed-forward switched on, HOLD and PLAYBACK add
it, read at the measured angle.

The gripper is held stiffly at its target, except in *hand mode* (HOLD and
FREE_DRIVE only): the setpoint then follows the measured position with light
damping so the operator can open or close it by hand, and the recorded target
is the opening they set. Any gripper target command or playback ends hand
mode, so a grasped object is never released by a mode change.

Gain changes between modes are faded with a smoothstep so stiffness never
jumps; :meth:`TeachController.reload_gains` re-reads the tuning parameters
(gains, ``tau_scale``, friction) from a fresh config and fades them in the same
way, so gains can be tuned without restarting. Every error path falls back to
HOLD at the measured position; motors are disabled only by an explicit e-stop.

Threading: API commands run synchronously under the controller lock, which
the tick also holds, so a command sees consistent state and returns a result
immediately. Timers run on the controller's own clock (the sum of tick ``dt``),
so the controller is deterministic when a simulator steps it by hand.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np

from .backend.base import ArmBackend
from .config import TeachingConfig, resolve_vector
from .model import Pose, RobotModel
from .observer import LocalGainObserver, MomentumObserver
from .planning import Trajectory
from .ripple import RippleMap


class Mode(str, Enum):
    DISCONNECTED = "disconnected"
    DISABLED = "disabled"
    HOLD = "hold"
    FREE_DRIVE = "free_drive"
    PLAYBACK = "playback"


class TraceBuffer:
    """Ring buffer of one row per control tick for the scope: the controller clock, the
    commanded and measured joint positions, the torque the MIT law asks for (evaluated on the
    host from the gains, the errors and the feed-forward), the torque the motors report, the
    five feed-forward terms the commanded torque contains (gravity, friction, inertia, the
    observer's compensation ``tau_o`` and the ripple table's torque ``tau_r``, as applied:
    zero for a term that is switched off), and
    the disturbance observer's estimate ``tau_d``, whether it is fed back or not. A field not
    given to :meth:`append` is NaN.

    ``epoch`` (wall-clock time of creation) identifies the run: a client that sees a new value
    knows the server restarted and the clock ``t`` started again from zero."""

    FIELDS = ("q_cmd", "q", "tau_cmd", "tau_meas", "tau_g", "tau_f", "tau_i", "tau_o", "tau_d", "tau_r")

    def __init__(self, n: int, size: int) -> None:
        self.n = int(n)
        self.size = max(2, int(size))
        self.t = np.zeros(self.size)
        self.data = {f: np.full((self.size, self.n), np.nan) for f in self.FIELDS}
        self.seq = 0                       # rows appended so far; row k lives at k % size
        self.epoch = time.time()

    def append(self, t: float, **fields) -> None:
        i = self.seq % self.size
        self.t[i] = t
        for f in self.FIELDS:
            self.data[f][i] = fields.get(f, np.nan)
        self.seq += 1

    def since(self, seq: int | None, joint: int, max_samples: int = 1000) -> dict:
        """Rows of ``joint`` newer than sequence number ``seq`` (``None``: the newest rows),
        at most ``max_samples``; ``"seq"`` in the result continues the stream."""
        if not (0 <= joint < self.n):
            raise ValueError(f"joint index {joint} out of range")
        end = self.seq
        start = max(0, end - self.size, end - int(max_samples), 0 if seq is None else int(seq))
        idx = np.arange(start, end) % self.size
        out: dict = {"joint": int(joint), "seq": int(end), "epoch": self.epoch, "t": self.t[idx].tolist()}
        for f in self.FIELDS:
            out[f] = [None if np.isnan(v) else float(v) for v in self.data[f][idx, joint]]
        return out


@dataclass(frozen=True)
class Snapshot:
    time: float
    mode: str
    connected: bool
    enabled: bool
    q: np.ndarray
    qd: np.ndarray
    q_target: np.ndarray
    pose: Pose | None
    pose_home: Pose | None
    gripper: float | None
    gripper_target: float | None
    gripper_hand: bool
    tau_g: np.ndarray
    tau_f: np.ndarray
    tau_i: np.ndarray
    ee_speed: tuple[float, float]
    free_drive_status: str
    gains_settled: bool
    jogging: bool
    playback: dict | None
    error: str | None
    tick_dt: float
    feedforward: dict[str, bool] = field(default_factory=dict)   # which terms playback feeds forward
    tau_o: np.ndarray = field(default_factory=lambda: np.zeros(0))   # observer compensation as applied
    tau_d: np.ndarray = field(default_factory=lambda: np.zeros(0))   # the observer's disturbance estimate
    tau_r: np.ndarray = field(default_factory=lambda: np.zeros(0))   # ripple table torque as applied

    def to_dict(self) -> dict[str, Any]:
        return {
            "time": self.time,
            "mode": self.mode,
            "connected": self.connected,
            "enabled": self.enabled,
            "q": self.q.tolist(),
            "qd": self.qd.tolist(),
            "q_target": self.q_target.tolist(),
            "pose": self.pose.to_dict() if self.pose is not None else None,
            "pose_home": self.pose_home.to_dict() if self.pose_home is not None else None,
            "gripper": self.gripper,
            "gripper_target": self.gripper_target,
            "gripper_hand": self.gripper_hand,
            "tau_g": self.tau_g.tolist(),
            "tau_f": self.tau_f.tolist(),
            "tau_i": self.tau_i.tolist(),
            "tau_o": self.tau_o.tolist(),
            "tau_d": self.tau_d.tolist(),
            "tau_r": self.tau_r.tolist(),
            "ee_speed": list(self.ee_speed),
            "free_drive_status": self.free_drive_status,
            "gains_settled": self.gains_settled,
            "jogging": self.jogging,
            "playback": self.playback,
            "error": self.error,
            "tick_dt": self.tick_dt,
            "feedforward": dict(self.feedforward),
        }


@dataclass
class _Playback:
    traj: Trajectory
    s: float = 0.0
    speed: float = 1.0
    speed_target: float = 1.0
    loop: bool = False
    stopping: bool = False
    event_idx: int = 0
    point_index: int = -1
    laps: int = 0
    q_cmd: np.ndarray = field(default_factory=lambda: np.zeros(0))


class TeachController:
    STOP_RAMP = 0.3        # s to ramp the playback speed to zero on stop
    SPEED_SLEW = 2.0       # 1/s, max rate of change of the playback speed scale
    MAX_START_GAP = 0.05   # rad, allowed gap between the arm and a trajectory's first sample
    TRACE_SECONDS = 60.0   # s of scope history kept at the control rate

    def __init__(self, backend: ArmBackend, cfg: TeachingConfig, model: RobotModel | None = None) -> None:
        self.backend = backend
        self.cfg = cfg
        self.model = model or RobotModel(backend.n_arm)
        self.n = backend.n_arm
        n = self.n
        fd = cfg.free_drive
        self.rate = float(cfg.control.rate or backend.rate)

        self._observer: MomentumObserver | LocalGainObserver | None = None
        self._load_tuning(cfg)      # gains, tau_scale, friction, observer, ripple tables (see reload_gains)
        # Which terms playback feeds forward: runtime state, set from the YAML at start-up and
        # switched with set_feedforward (reload_gains leaves it alone). Each term's weight ramps
        # between 0 and 1 over the gain fade time, so a switch never steps the torque.
        ff = cfg.feedforward
        self._ff_on = {"gravity": bool(ff.gravity), "friction": bool(ff.friction), "inertia": bool(ff.inertia),
                       "observer": bool(ff.observer), "ripple": bool(ff.ripple)}
        self._ff_weight = {k: (1.0 if v else 0.0) for k, v in self._ff_on.items()}
        self._margin = float(cfg.limits.joint_position_margin)
        self._jog_vel = float(cfg.jog.joint_velocity)
        self.home_q = resolve_vector(cfg.home.q, n, "home.q")
        self.T_home = self.model.fk(self.home_q)        # reference frame of the displayed pose

        # Control-thread state.
        self._mode = Mode.DISCONNECTED
        self._q = np.zeros(n)
        self._qd = np.zeros(n)
        self._q_prev: np.ndarray | None = None
        self._clock = 0.0
        self._q_target = np.zeros(n)
        self._q_goal = np.zeros(n)
        self._gripper: float | None = None
        self._gripper_target: float | None = None
        self._gripper_hand = False
        self._tau_g = np.zeros(n)
        self._tau_f = np.zeros(n)
        self._tau_i = np.zeros(n)
        self._tau_o = np.zeros(n)                       # observer compensation as applied
        self._tau_d = np.zeros(n)                       # the observer's estimate
        self._tau_sent: np.ndarray | None = None        # MIT torque of the last tick, evaluated on the host
        self._tau_r = np.zeros(n)                       # ripple table torque as applied
        self._hold_rate = np.zeros(n)                   # rad/s, how fast a jog moves the hold target
        self._tau_known_sent = np.zeros(n)              # the friction and ripple feed-forward that torque contained
        self._trace = TraceBuffer(n, int(round(self.rate * self.TRACE_SECONDS)))
        self._integral = np.zeros(n)
        self._kp = self._hold_kp.copy()
        self._kd = self._hold_kd.copy()
        self._gain_from = (self._hold_kp.copy(), self._hold_kd.copy())
        self._gain_to = (self._hold_kp.copy(), self._hold_kd.copy())
        self._gain_t0: float | None = None
        self._gain_T = float(fd.transition_duration)
        self._fd_following = False
        self._fd_quiet_since: float | None = None
        self._fd_status = ""
        self._fd_q_hold: np.ndarray | None = None
        self._ee_speed = (0.0, 0.0)
        self._pb: _Playback | None = None
        self._error: str | None = None
        self._enabled = False
        self._started = False

        self._lock = threading.RLock()
        self._snap_lock = threading.Lock()
        self._snapshot: Snapshot | None = None
        self._ticks = 0
        self._last_dt = 1.0 / self.rate
        self._publish(self._last_dt)      # a snapshot exists before the first connection

    # ══════════════════════════════════════════════════════════════════════
    # lifecycle (API thread)
    # ══════════════════════════════════════════════════════════════════════

    @property
    def is_connected(self) -> bool:
        return self._started

    def start(self) -> None:
        """Connect, put the motors in MIT mode, enable them and start the loop holding the current pose.

        Raises whatever the backend raises (no bus, no motor answer); the
        controller then stays DISCONNECTED.
        """
        with self._lock:
            if self._started:
                return
            try:
                self.backend.connect()
                self.backend.enable()
                q, g = self.backend.read_positions()
            except Exception:
                try:
                    self.backend.disconnect()
                except Exception:
                    pass
                self._mode = Mode.DISCONNECTED
                self._publish(self._last_dt)
                raise
            self._q = np.asarray(q, float)[: self.n].copy()
            self._q_prev = None
            self._qd = np.zeros(self.n)
            self._q_target = self._q.copy()
            self._q_goal = self._q.copy()
            self._gripper = g
            self._gripper_target = g
            self._gripper_hand = False
            self._tau_g = self._gravity(self._q)
            self._set_gains(self._hold_kp, self._hold_kd, 0.0)
            self._error = None
            self._pb = None
            self._fd_status = ""
            self._enabled = True
            self._mode = Mode.HOLD
            self._started = True
            self._publish(0.0)
        self.backend.start_loop(self._tick, self.rate)

    def shutdown(self, disable: bool = False) -> None:
        """Stop the loop and close the bus.

        The upstream actuator disables every motor when it disconnects, so on the
        real arm this is torque-off: move the arm home first.
        """
        if not self._started:
            return
        self.backend.stop_loop()          # joins the loop thread; must not hold the lock
        with self._lock:
            if self._enabled:
                try:
                    if disable:
                        self.backend.disable()
                    else:
                        tau = self._gravity(self._q)
                        self.backend.send_arm_mit(self._q_target, np.zeros(self.n), self._hold_kp, self._hold_kd, tau)
                except Exception:
                    pass
            try:
                self.backend.disconnect()
            except Exception as e:
                self._error = f"disconnect: {type(e).__name__}: {e}"
            self._started = False
            self._enabled = False
            self._mode = Mode.DISCONNECTED
            self._pb = None
            self._fd_status = ""
            self._publish(self._last_dt)

    # ══════════════════════════════════════════════════════════════════════
    # public commands (API thread)
    # ══════════════════════════════════════════════════════════════════════

    def snapshot(self) -> Snapshot | None:
        with self._snap_lock:
            return self._snapshot

    def trace_since(self, joint: int, seq: int | None = None, max_samples: int = 1000) -> dict:
        """Scope samples of one joint recorded since sequence number ``seq`` (see :class:`TraceBuffer`)."""
        with self._lock:
            return self._trace.since(seq, int(joint), int(max_samples))

    def _send(self, kind: str, payload: Any = None) -> tuple[bool, str]:
        with self._lock:
            try:
                return self._handle(kind, payload)
            except Exception as e:  # a bad command must never kill the loop
                return False, f"{type(e).__name__}: {e}"
            finally:
                # A state read right after a command must already reflect it.
                self._publish(self._last_dt)

    def hold(self) -> tuple[bool, str]:
        return self._send("hold")

    def free_drive(self) -> tuple[bool, str]:
        return self._send("free_drive")

    def stop_motion(self) -> tuple[bool, str]:
        return self._send("stop")

    def estop(self) -> tuple[bool, str]:
        return self._send("estop")

    def enable(self) -> tuple[bool, str]:
        return self._send("enable")

    def set_gripper(self, position: float) -> tuple[bool, str]:
        return self._send("gripper", float(position))

    def gripper_hand(self) -> tuple[bool, str]:
        """Let the gripper be moved by hand until the next gripper target command."""
        return self._send("gripper_hand")

    def jog_to(self, q_goal: np.ndarray) -> tuple[bool, str]:
        q_goal = np.asarray(q_goal, float)[: self.n]
        if not self.model.within_limits(q_goal, self._margin):
            return False, "goal outside joint limits"
        return self._send("jog_goal", q_goal.copy())

    def play(self, traj: Trajectory, speed: float, loop: bool = False) -> tuple[bool, str]:
        if not (0.0 < speed <= 1.0):
            return False, "speed must be in (0, 1]"
        return self._send("play", (traj, float(speed), bool(loop)))

    def set_speed(self, speed: float) -> tuple[bool, str]:
        if not (0.0 < speed <= 1.0):
            return False, "speed must be in (0, 1]"
        return self._send("speed", float(speed))

    # ── tuning parameters ─────────────────────────────────────────────────

    def _load_tuning(self, cfg: TeachingConfig) -> None:
        """Read the tuning parameters from ``cfg`` and the backend into the controller's arrays.

        Everything is computed before anything is assigned, so a bad value leaves the
        gains in use untouched.
        """
        n, fd = self.n, cfg.free_drive
        hkp, hkd = self.backend.hold_gains()
        gkp, gkd = self.backend.gripper_gains()
        tau_scale = resolve_vector(fd.tau_scale, n, "free_drive.tau_scale")
        free_kp = np.full(n, float(fd.kp))
        free_kd = np.full(n, float(fd.kd))
        hold_kp = resolve_vector(cfg.hold.kp, n, "hold.kp") if cfg.hold.kp is not None else np.asarray(hkp, float)
        hold_kd = resolve_vector(cfg.hold.kd, n, "hold.kd") if cfg.hold.kd is not None else np.asarray(hkd, float)
        if hold_kp.shape != (n,) or hold_kd.shape != (n,):
            raise ValueError("hold gains must have one value per joint")
        for name, arr in (("hold.kp", hold_kp), ("hold.kd", hold_kd), ("free_drive.kp", free_kp), ("free_drive.kd", free_kd)):
            if np.any(~np.isfinite(arr)) or np.any(arr < 0.0):
                raise ValueError(f"{name} must be finite and not negative")
        coulomb = resolve_vector(cfg.friction.coulomb, n, "friction.coulomb")
        ff = cfg.feedforward
        ff_scale, ff_clip = float(ff.inertia_scale), float(ff.max_torque)
        armature = resolve_vector(ff.armature, n, "feedforward.armature")
        if ff_scale < 0.0 or np.any(armature < 0.0) or ff_clip <= 0.0:
            raise ValueError("feedforward.inertia_scale and armature must not be negative and max_torque must be positive")
        ob = cfg.observer
        obs_bandwidth = resolve_vector(ob.bandwidth, n, "observer.bandwidth")
        obs_clip, obs_torque = float(ob.max_torque), str(ob.torque).strip().lower()
        obs_type, obs_beta = str(ob.type).strip().lower(), float(ob.beta)
        if obs_type not in ("momentum", "ndob"):
            raise ValueError("observer.type must be 'momentum' or 'ndob'")
        if np.any(~np.isfinite(obs_bandwidth)) or np.any(obs_bandwidth <= 0.0) or obs_clip < 0.0:
            raise ValueError("observer.bandwidth must be positive and observer.max_torque not negative")
        if not (np.isfinite(obs_beta) and obs_beta > 0.0):
            raise ValueError("observer.beta must be positive")
        if obs_torque not in ("measured", "commanded"):
            raise ValueError("observer.torque must be 'measured' or 'commanded'")
        rp = cfg.ripple
        ripple_lead, ripple_v0, ripple_clip = float(rp.lead_time), float(rp.velocity_scale), float(rp.max_torque)
        if not (np.isfinite(ripple_lead) and abs(ripple_lead) <= 0.05) or ripple_v0 <= 0.0 or ripple_clip < 0.0:
            raise ValueError("ripple.lead_time must be within ±0.05 s, velocity_scale positive and max_torque not negative")
        ripple = RippleMap.load(cfg.ripple_path(), n)       # raises on a file it cannot read
        gripper_kp = float(cfg.gripper.kp) if cfg.gripper.kp is not None else float(gkp)
        gripper_kd = float(cfg.gripper.kd) if cfg.gripper.kd is not None else float(gkd)
        # Everything is validated: apply. The observer's model is the one the feed-forward uses
        # (the scaled gravity and the armature); it raises on a value it cannot take, before
        # anything else has changed.
        cls = MomentumObserver if obs_type == "momentum" else LocalGainObserver
        if type(self._observer) is not cls:
            # The first load, or observer.type changed: a new observer, which takes over the
            # estimate of the one it replaces and carries on from it.
            held = None if self._observer is None else self._observer.estimate
            self._observer = cls(self.model, obs_bandwidth if cls is MomentumObserver else obs_beta,
                                 armature=armature, gravity_scale=tau_scale)
            if held is not None:
                self._observer.hold(held)
        else:
            self._observer.configure(armature=armature, gravity_scale=tau_scale)
            if cls is MomentumObserver:
                self._observer.set_bandwidth(obs_bandwidth)
            else:
                self._observer.set_beta(obs_beta)
        self._obs_type, self._obs_beta = obs_type, obs_beta
        self._obs_bandwidth, self._obs_clip, self._obs_torque = obs_bandwidth, obs_clip, obs_torque
        self._ripple, self._ripple_lead, self._ripple_v0, self._ripple_clip = ripple, ripple_lead, ripple_v0, ripple_clip
        self._tau_scale, self._free_kp, self._free_kd = tau_scale, free_kp, free_kd
        self._hold_kp, self._hold_kd = hold_kp, hold_kd
        self._coulomb = coulomb
        self._friction_v0 = max(float(cfg.friction.velocity_scale), 1e-6)
        self._ff_scale, self._armature, self._ff_clip = ff_scale, armature, ff_clip
        self._gripper_kp, self._gripper_kd = gripper_kp, gripper_kd
        self._gripper_hand_kd = float(cfg.gripper.hand_kd)

    def reload_gains(self, cfg: TeachingConfig) -> tuple[bool, str]:
        """Re-read the tuning parameters from ``cfg`` and the backend and apply them, no restart needed.

        Covers the hold, free-drive and gripper gains, ``free_drive.tau_scale``, the friction
        feed-forward, the observer's type, bandwidth or beta, clip and torque input, the ripple tables (the
        file is read again) and, since the new config replaces the old one, the free-drive thresholds. In hold or free drive the mode's new gains fade in over
        ``free_drive.transition_duration`` so stiffness never jumps; disconnected or disabled
        they are stored for the next hold. Refused during playback. Limits, jog steps and the
        home position keep their start-up values.
        """
        with self._lock:
            if self._mode == Mode.PLAYBACK:
                return False, "stop playback before reloading the gains"
            try:
                self._load_tuning(cfg)
            except Exception as e:
                return False, f"gains not changed: {type(e).__name__}: {e}"
            self.cfg = cfg
            fade = float(cfg.free_drive.transition_duration)
            if self._mode == Mode.HOLD:
                self._set_gains(self._hold_kp, self._hold_kd, fade)
            elif self._mode == Mode.FREE_DRIVE:
                self._set_gains(self._free_kp, self._free_kd, fade)
            else:
                self._set_gains(self._hold_kp, self._hold_kd, 0.0)
            self._publish(self._last_dt)
            return True, "gains reloaded: " + self._gains_summary()

    def gains(self) -> dict[str, Any]:
        """The tuning parameters in use (what :meth:`reload_gains` replaces) and the gains being sent."""
        with self._lock:
            return {
                "hold": {"kp": self._hold_kp.tolist(), "kd": self._hold_kd.tolist()},
                "free_drive": {"kp": self._free_kp.tolist(), "kd": self._free_kd.tolist(),
                               "tau_scale": self._tau_scale.tolist()},
                "friction": {"coulomb": self._coulomb.tolist(), "velocity_scale": self._friction_v0},
                "feedforward": {**self._ff_on, "inertia_scale": self._ff_scale, "armature": self._armature.tolist(),
                                "max_torque": self._ff_clip},
                "observer": {"type": self._obs_type, "bandwidth": self._obs_bandwidth.tolist(),
                             "beta": self._obs_beta, "max_torque": self._obs_clip, "torque": self._obs_torque},
                "ripple": {"joints": [f"J{j + 1}" for j in sorted(self._ripple.tables)],
                           "lead_time": self._ripple_lead, "velocity_scale": self._ripple_v0,
                           "max_torque": self._ripple_clip},
                "gripper": {"kp": self._gripper_kp, "kd": self._gripper_kd, "hand_kd": self._gripper_hand_kd},
                "current": {"kp": self._kp.tolist(), "kd": self._kd.tolist(), "settled": self._gain_t0 is None},
            }

    def _gains_summary(self) -> str:
        def vec(a) -> str:
            return "[" + " ".join(f"{x:g}" for x in np.asarray(a).reshape(-1)) + "]"
        observer = (f"momentum observer {vec(self._obs_bandwidth)} Hz" if self._obs_type == "momentum"
                    else f"ndob observer beta {self._obs_beta:g} rad/s")
        return (f"hold kp {vec(self._hold_kp)} kd {vec(self._hold_kd)}; "
                f"free drive kp {self._free_kp[0]:g} kd {self._free_kd[0]:g}; "
                f"gravity tau_scale {vec(self._tau_scale)}; "
                f"friction {vec(self._coulomb)} N·m; inertia feed-forward x{self._ff_scale:g} "
                f"armature {vec(self._armature)}; {observer}, "
                f"±{self._obs_clip:g} N·m, {self._obs_torque} torque; "
                f"ripple table: {self._ripple.describe()}; "
                f"gripper kp {self._gripper_kp:g} kd {self._gripper_kd:g}; "
                f"feed-forward {self._feedforward_summary()}")

    def feedforward(self) -> dict[str, bool]:
        """Which feed-forward terms are switched on (gravity, friction, inertia, observer, ripple)."""
        with self._lock:
            return dict(self._ff_on)

    def set_feedforward(self, gravity: bool | None = None, friction: bool | None = None,
                        inertia: bool | None = None, observer: bool | None = None,
                        ripple: bool | None = None) -> tuple[bool, str]:
        """Switch the feed-forward terms on or off; ``None`` leaves a term as it is.

        Works in every mode, playback included: a term's weight ramps between 0 and 1 over
        ``free_drive.transition_duration``, so the torque never steps. Hold and free drive
        always compensate gravity; the gravity, friction and inertia switches only concern
        playback. The observer's compensation and the ripple table act in hold and playback,
        and fade out in free drive whatever their switches say.
        """
        with self._lock:
            for name, value in (("gravity", gravity), ("friction", friction), ("inertia", inertia),
                                ("observer", observer), ("ripple", ripple)):
                if value is not None:
                    self._ff_on[name] = bool(value)
            return True, "feed-forward " + self._feedforward_summary()

    def _feedforward_summary(self) -> str:
        return ", ".join(f"{k} {'on' if v else 'off'}" for k, v in self._ff_on.items())

    def _ramp_feedforward(self, dt: float) -> None:
        # Over the configured fade time, not _gain_T: that is the duration of the gain move in
        # progress, which play() and enter_hold() set to zero for an immediate switch.
        step = dt / max(float(self.cfg.free_drive.transition_duration), 1e-3)
        for name, on in self._ff_on.items():
            if name in ("observer", "ripple"):          # never against the hand in free drive
                on = on and self._mode in (Mode.HOLD, Mode.PLAYBACK)
            target, w = (1.0 if on else 0.0), self._ff_weight[name]
            self._ff_weight[name] = min(target, w + step) if target > w else max(target, w - step)

    # ══════════════════════════════════════════════════════════════════════
    # control thread
    # ══════════════════════════════════════════════════════════════════════

    def _gravity(self, q: np.ndarray) -> np.ndarray:
        return self._tau_scale * self.model.gravity(q)

    def _inertia_ff(self, q_cmd: np.ndarray, qd_cmd: np.ndarray, qdd_cmd: np.ndarray) -> np.ndarray:
        """Inverse-dynamics feed-forward on the commanded motion: the torque the motion needs
        beyond gravity (``M(q) q̈ + C(q, q̇) q̇`` of the URDF plus the reflected rotor inertia),
        scaled and clipped. Zero when the term is off or nothing moves."""
        if self._ff_scale <= 0.0 or not (np.any(qdd_cmd) or np.any(qd_cmd)):
            return np.zeros(self.n)
        tau = self._ff_scale * self.model.inertial_torque(q_cmd, qd_cmd, qdd_cmd, self._armature)
        return np.clip(tau, -self._ff_clip, self._ff_clip)

    def _update_observer(self, dt: float) -> None:
        """Advance the disturbance observer over the tick that just ended and set the
        compensation for the one that starts: ``tau_o = −weight · clip(tau_d)``.

        The observer needs the torque the motors applied since the last tick: their report, or
        the MIT law the host evaluated then (per joint, also where a motor reports nothing).
        Without one (the first tick after enabling, after an error) it starts again from zero.

        The friction and ripple feed-forward that torque contained are taken out first. The
        observer's model has neither friction nor ripple, so it would otherwise report all of
        both, feed-forward or not, and its compensation would cancel them a second time.
        Without those terms in the torque it is told about, the estimate is what they leave
        over: observer and feed-forward add up to the disturbance instead of each covering it.
        """
        if self._tau_sent is None:
            self._observer.reset()
            self._observer.update(self._q, self._qd, np.zeros(self.n), dt)     # initialise at this state
        else:
            tau = self._tau_sent
            if self._obs_torque == "measured":
                meas = self.backend.read_torques()
                if meas is not None:
                    meas = np.asarray(meas, float)[: self.n]
                    tau = np.where(np.isfinite(meas), meas, tau)
            self._observer.update(self._q, self._qd, tau - self._tau_known_sent, dt)
        self._tau_d = self._observer.estimate
        w = self._ff_weight["observer"]
        self._tau_o = -w * np.clip(self._tau_d, -self._obs_clip, self._obs_clip) if w > 0.0 else np.zeros(self.n)

    def _friction_ff(self, qd_cmd: np.ndarray) -> np.ndarray:
        """Coulomb friction feed-forward: the friction each joint is about to meet, with the
        sign of the commanded velocity, ramped in smoothly around zero. It is open loop (it
        never looks at the noisy measured velocity), so it cannot destabilize the position loop."""
        return self._coulomb * np.tanh(np.asarray(qd_cmd, dtype=float) / self._friction_v0)

    def _ripple_ff(self, qd_cmd: np.ndarray) -> np.ndarray:
        """Ripple feed-forward: the table's torque at the measured angle, moved ahead by the
        distance the joint covers in ``ripple.lead_time``, for the direction of the velocity
        ``qd_cmd`` it is told to move at (the mean of the two directions at rest). Clipped;
        zero without a table."""
        w = self._ff_weight["ripple"]
        if w <= 0.0 or not self._ripple:
            return np.zeros(self.n)
        qd_cmd = np.asarray(qd_cmd, dtype=float)
        tau = self._ripple.torque(self._q + self._ripple_lead * qd_cmd, np.tanh(qd_cmd / self._ripple_v0))
        return w * np.clip(tau, -self._ripple_clip, self._ripple_clip)

    def _set_gains(self, kp: np.ndarray, kd: np.ndarray, duration: float) -> None:
        self._gain_from = (self._kp.copy(), self._kd.copy())
        self._gain_to = (np.asarray(kp, float).copy(), np.asarray(kd, float).copy())
        self._gain_T = max(0.0, float(duration))
        self._gain_t0 = self._clock if self._gain_T > 0.0 else None
        if self._gain_T == 0.0:
            self._kp, self._kd = self._gain_to[0].copy(), self._gain_to[1].copy()

    def _gain_blend(self) -> float:
        if self._gain_t0 is None:
            return 1.0
        r = min(1.0, max(0.0, (self._clock - self._gain_t0) / max(self._gain_T, 1e-6)))
        b = r * r * (3.0 - 2.0 * r)
        self._kp = self._gain_from[0] + b * (self._gain_to[0] - self._gain_from[0])
        self._kd = self._gain_from[1] + b * (self._gain_to[1] - self._gain_from[1])
        if r >= 1.0:
            self._gain_t0 = None
        return b

    def _estimate_velocity(self, q: np.ndarray, dt: float) -> np.ndarray:
        fd = self.cfg.free_drive
        if self._q_prev is None:
            self._q_prev = q.copy()
            self._qd = np.zeros(self.n)
            return self._qd
        q_prev, self._q_prev = self._q_prev, q.copy()
        if dt <= 0.0 or dt > fd.max_valid_sample_dt:
            self._qd = np.zeros(self.n)
            return self._qd
        raw = (q - q_prev) / dt
        alpha = 1.0 - math.exp(-dt / max(fd.velocity_filter_time_constant, 1e-6))
        self._qd = self._qd + alpha * (raw - self._qd)
        return self._qd

    # ── mode transitions ──────────────────────────────────────────────────

    def _enter_hold(self, q_target: np.ndarray, fade: float) -> None:
        self._mode = Mode.HOLD
        self._q_target = np.asarray(q_target, float).copy()
        self._q_goal = self._q_target.copy()
        self._pb = None
        self._fd_status = ""
        self._integral[:] = 0.0
        self._set_gains(self._hold_kp, self._hold_kd, fade)

    def _enter_free_drive(self) -> None:
        self._mode = Mode.FREE_DRIVE
        self._pb = None
        self._fd_q_hold = self._q.copy()
        self._q_target = self._q.copy()
        self._integral[:] = 0.0
        self._fd_following = False
        self._fd_quiet_since = None
        self._fd_status = "STARTUP"
        self._set_gains(self._free_kp, self._free_kd, self.cfg.free_drive.transition_duration)

    # ── command handling ──────────────────────────────────────────────────

    def _handle(self, k: str, payload: Any) -> tuple[bool, str]:
        if not self._started:
            return False, "not connected; connect to the arm first"
        if k == "estop":
            self.backend.disable()
            self._enabled = False
            self._mode = Mode.DISABLED
            self._pb = None
            self._fd_status = ""
            return True, "motors disabled"
        if k == "enable":
            if self._enabled:
                return True, "already enabled"
            self.backend.enable()
            self._enabled = True
            self._error = None
            self._enter_hold(self._q, 0.0)
            return True, "enabled, holding"
        if not self._enabled:
            return False, "motors are disabled; enable first"
        if k == "hold":
            if self._mode == Mode.PLAYBACK:
                return self._handle("stop", None)
            if self._mode == Mode.FREE_DRIVE:
                self._enter_hold(self._q, self.cfg.free_drive.transition_duration)
            return True, "hold"
        if k == "free_drive":
            if self._mode == Mode.PLAYBACK:
                return False, "stop playback first"
            if self._mode != Mode.FREE_DRIVE:
                self._enter_free_drive()
            return True, "free drive"
        if k == "stop":
            if self._mode == Mode.PLAYBACK and self._pb is not None:
                self._pb.stopping = True
                self._pb.speed_target = 0.0
                return True, "stopping"
            if self._mode == Mode.HOLD:
                self._q_goal = self._q_target.copy()
                return True, "stopped"
            return True, "free drive: nothing commanded to stop (press Hold to stiffen)"
        if k == "gripper":
            self._gripper_hand = False
            self._gripper_target = float(payload)
            return True, "gripper target set"
        if k == "gripper_hand":
            if self._mode not in (Mode.HOLD, Mode.FREE_DRIVE):
                return False, "hand mode is only available in hold or free drive"
            if not self.backend.has_gripper:
                return False, "this arm has no gripper"
            self._gripper_hand = True
            if self._gripper is not None:
                self._gripper_target = float(self._gripper)
            return True, "gripper free to move by hand"
        if k == "jog_goal":
            if self._mode != Mode.HOLD:
                return False, "jogging is only available in hold mode"
            if self._gain_t0 is not None:
                return False, "wait for the hold gains to settle"
            self._q_goal = np.asarray(payload, float).copy()
            return True, "jogging"
        if k == "play":
            traj, speed, loop = payload
            if self._mode != Mode.HOLD:
                return False, "playback can only start from hold mode"
            if self._gain_t0 is not None:
                return False, "wait for the hold gains to settle"
            if np.max(np.abs(self._q_goal - self._q_target)) > 1e-6:
                return False, "a jog is still in progress"
            if traj.n_joints != self.n:
                return False, "trajectory joint count mismatch"
            gap = float(np.max(np.abs(traj.q[0] - self._q)))
            if gap > self.MAX_START_GAP:
                return False, f"trajectory does not start at the current position (gap {gap:.3f} rad)"
            self._pb = _Playback(traj=traj, speed=0.0, speed_target=speed, loop=loop, q_cmd=traj.q[0].copy())
            self._mode = Mode.PLAYBACK
            self._fd_status = ""
            self._gripper_hand = False
            return True, "playing"
        if k == "speed":
            if self._pb is None:
                return False, "not playing"
            if not self._pb.stopping:
                self._pb.speed_target = float(payload)
            return True, "speed set"
        return False, f"unknown command {k!r}"

    # ── mode updates ──────────────────────────────────────────────────────

    def _update_hold(self, dt: float) -> tuple[np.ndarray, np.ndarray]:
        step = self._jog_vel * dt
        delta = np.clip(self._q_goal - self._q_target, -step, step)
        self._q_target = self._q_target + delta
        self._hold_rate = delta / dt if dt > 0.0 else np.zeros(self.n)
        return self._q_target, np.zeros(self.n)

    def _update_free_drive(self, dt: float, blend: float) -> tuple[np.ndarray, np.ndarray]:
        fd = self.cfg.free_drive
        q = self._q
        now = self._clock
        if blend < 1.0:
            # Fade from the stiff hold into compliance while the target drifts to the measured pose.
            q_hold = self._fd_q_hold if self._fd_q_hold is not None else q
            self._q_target = q_hold + blend * (q - q_hold)
            self._integral[:] = 0.0
            self._fd_following = False
            self._fd_quiet_since = None
            self._fd_status = "STARTUP"
            return self._q_target, np.zeros(self.n)

        self._fd_q_hold = None
        lin, ang = self._ee_speed
        release = lin > fd.linear_release_threshold or ang > fd.angular_release_threshold
        quiet = lin < fd.linear_lock_threshold and ang < fd.angular_lock_threshold
        if not self._fd_following and release:
            self._fd_following = True
            self._fd_quiet_since = None
            self._integral[:] = 0.0
        if self._fd_following:
            self._q_target = q.copy()
            self._integral[:] = 0.0
            if quiet:
                if self._fd_quiet_since is None:
                    self._fd_quiet_since = now
                elif now - self._fd_quiet_since >= fd.lock_settle_duration:
                    self._fd_following = False
                    self._fd_quiet_since = None
                    self._q_target = q.copy()
            else:
                self._fd_quiet_since = None
        else:
            self._integral += fd.ki * (self._q_target - q) * min(max(dt, 0.0), 0.02)
            np.clip(self._integral, -fd.integral_limit, fd.integral_limit, out=self._integral)
        self._fd_status = "FOLLOW" if self._fd_following else "LOCKED"
        return self._q_target, np.zeros(self.n)

    def _update_playback(self, dt: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Advance the playback clock; return the commanded position, velocity and acceleration."""
        pb = self._pb
        assert pb is not None
        # Slew the speed scale so velocity never jumps.
        if pb.stopping:
            pb.speed = max(0.0, pb.speed - dt / self.STOP_RAMP)
        else:
            dv = np.clip(pb.speed_target - pb.speed, -self.SPEED_SLEW * dt, self.SPEED_SLEW * dt)
            pb.speed += float(dv)
        pb.s += dt * pb.speed
        traj = pb.traj
        # Fire events crossed since the last tick.
        while pb.event_idx < len(traj.events) and traj.events[pb.event_idx].time <= pb.s:
            ev = traj.events[pb.event_idx]
            if ev.kind == "gripper":
                self._gripper_target = float(ev.value)
            elif ev.kind == "point":
                pb.point_index = int(ev.value)
            pb.event_idx += 1
        if pb.s >= traj.duration:
            if pb.loop and not pb.stopping:
                pb.laps += 1
                pb.s = traj.loop_start_time + (pb.s - traj.duration)
                pb.event_idx = int(np.searchsorted([e.time for e in traj.events], pb.s, side="left"))
            else:
                q_end = traj.q[-1].copy()
                self._enter_hold(q_end, 0.0)
                return q_end, np.zeros(self.n), np.zeros(self.n)
        q_cmd, qd_cmd, qdd_cmd = traj.sample_full(pb.s)
        pb.q_cmd = q_cmd
        self._q_target = q_cmd
        if pb.stopping and pb.speed <= 0.0:
            self._enter_hold(q_cmd, 0.0)
            return q_cmd, np.zeros(self.n), np.zeros(self.n)
        # Time scaling by the speed: velocity scales with it, acceleration with its square (the
        # small extra acceleration while the speed itself slews is ignored).
        return q_cmd, qd_cmd * pb.speed, qdd_cmd * (pb.speed * pb.speed)

    # ── the tick ──────────────────────────────────────────────────────────

    def _tick(self, dt: float) -> None:
        with self._lock:
            self._clock += dt
            self._last_dt = dt
            try:
                q, g = self.backend.read_positions()
                self._q = np.asarray(q, float)[: self.n]
                self._gripper = g
                self._estimate_velocity(self._q, dt)
                self._tau_g = self._gravity(self._q)
                if self._mode == Mode.FREE_DRIVE:
                    self._ee_speed = self.model.ee_velocity(self._q, self._qd)
                else:
                    self._ee_speed = (0.0, 0.0)
                blend = self._gain_blend()
                self._ramp_feedforward(dt)
                self._tau_f = np.zeros(self.n)
                self._tau_i = np.zeros(self.n)
                self._tau_r = np.zeros(self.n)
                tau_g = self._tau_g                       # the gravity term applied (hold and free drive: always)

                if self._mode == Mode.DISABLED:
                    self._tau_sent = None                 # no torque applied: the observer restarts on enable
                    self._tau_o = np.zeros(self.n)
                    self._tau_d = np.zeros(self.n)
                    self._publish(dt)
                    return
                self._update_observer(dt)
                if self._mode == Mode.HOLD:
                    q_cmd, qd_cmd = self._update_hold(dt)
                    tau = self._tau_g + self._tau_o
                elif self._mode == Mode.FREE_DRIVE:
                    q_cmd, qd_cmd = self._update_free_drive(dt, blend)
                    tau = self._tau_g + self._integral + self._tau_o     # tau_o fades to zero here
                else:
                    q_cmd, qd_cmd, qdd_cmd = self._update_playback(dt)
                    wg, wf, wi = (self._ff_weight[k] for k in ("gravity", "friction", "inertia"))
                    self._tau_f = wf * self._friction_ff(qd_cmd) if wf > 0.0 else np.zeros(self.n)
                    self._tau_i = wi * self._inertia_ff(q_cmd, qd_cmd, qdd_cmd) if wi > 0.0 else np.zeros(self.n)
                    tau_g = wg * self._tau_g
                    tau = tau_g + self._tau_f + self._tau_i + self._tau_o
                # Its direction: the commanded velocity, in hold the rate at which a jog moves the
                # target (the velocity setpoint is zero there). In free drive it only fades out.
                self._tau_r = self._ripple_ff(qd_cmd if self._mode == Mode.PLAYBACK else
                                              self._hold_rate if self._mode == Mode.HOLD else np.zeros(self.n))
                tau = tau + self._tau_r
                self.backend.send_arm_mit(q_cmd, qd_cmd, self._kp, self._kd, tau)
                tau_meas = self.backend.read_torques()
                self._tau_sent = self._kp * (q_cmd - self._q) + self._kd * (qd_cmd - self._qd) + tau
                self._tau_known_sent = self._tau_f + self._tau_r
                self._trace.append(
                    self._clock, q_cmd=q_cmd, q=self._q,
                    tau_cmd=self._tau_sent,
                    tau_meas=np.nan if tau_meas is None else np.asarray(tau_meas, float)[: self.n],
                    tau_g=tau_g, tau_f=self._tau_f, tau_i=self._tau_i, tau_o=self._tau_o, tau_d=self._tau_d,
                    tau_r=self._tau_r,
                )
                if self.backend.has_gripper and self._gripper_target is not None:
                    if self._gripper_hand and self._gripper is not None and self._mode in (Mode.HOLD, Mode.FREE_DRIVE):
                        # Follow the hand: setpoint = measured position, light damping only.
                        self._gripper_target = float(self._gripper)
                        self.backend.send_gripper_mit(self._gripper_target, self._gripper_kp, self._gripper_hand_kd)
                    else:
                        self.backend.send_gripper_mit(self._gripper_target, self._gripper_kp, self._gripper_kd)
            except Exception as e:
                # Fail safe: stiff hold where the arm is, report, keep running.
                self._error = f"{type(e).__name__}: {e}"
                self._tau_sent = None                     # what was applied is unknown: restart the observer
                try:
                    if self._enabled:
                        self._enter_hold(self._q, 0.0)
                        self.backend.send_arm_mit(self._q_target, np.zeros(self.n), self._hold_kp, self._hold_kd, self._tau_g)
                except Exception:
                    pass
            self._ticks += 1
            self._publish(dt)

    def _publish(self, dt: float) -> None:
        pb = self._pb
        playback = None
        if pb is not None:
            playback = {
                "elapsed": float(pb.s),
                "duration": float(pb.traj.duration),
                "progress": float(min(1.0, pb.s / pb.traj.duration)) if pb.traj.duration > 0 else 1.0,
                "speed": float(pb.speed),
                "speed_target": float(pb.speed_target),
                "loop": pb.loop,
                "laps": pb.laps,
                "point_index": pb.point_index,
                "stopping": pb.stopping,
            }
        try:
            T = self.model.fk(self._q)
            pose = Pose.from_se3(T)
            pose_home = Pose.relative(self.T_home, T)
        except Exception:
            pose = pose_home = None
        snap = Snapshot(
            time=time.time(),
            mode=self._mode.value,
            connected=self._started,
            enabled=self._enabled,
            q=self._q.copy(),
            qd=self._qd.copy(),
            q_target=self._q_target.copy(),
            pose=pose,
            pose_home=pose_home,
            gripper=self._gripper,
            gripper_target=self._gripper_target,
            gripper_hand=self._gripper_hand,
            tau_g=self._tau_g.copy(),
            tau_f=self._tau_f.copy(),
            tau_i=self._tau_i.copy(),
            ee_speed=self._ee_speed,
            free_drive_status=self._fd_status,
            gains_settled=self._gain_t0 is None,
            jogging=bool(self._mode == Mode.HOLD and np.max(np.abs(self._q_goal - self._q_target)) > 1e-9),
            playback=playback,
            error=self._error,
            tick_dt=float(dt),
            feedforward=dict(self._ff_on),
            tau_o=self._tau_o.copy(),
            tau_d=self._tau_d.copy(),
            tau_r=self._tau_r.copy(),
        )
        with self._snap_lock:
            self._snapshot = snap
