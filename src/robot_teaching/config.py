"""Application configuration loaded from ``config/teaching.yaml``.

Every section is a dataclass with defaults, so a missing key in the YAML falls
back to a safe value. Per-joint quantities accept a scalar or a list and are
resolved to arrays by :func:`resolve_vector` once the joint count is known.

Machine-specific values (tuned gains, the hardware YAML of one arm) go in a
sibling ``<name>.local.yaml`` (``config/teaching.local.yaml``), which git
ignores and :func:`load_config` merges on top of the base file, section by
section: a key in the local file replaces that key of the section, the other
keys keep the base values.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "teaching.yaml"


def resolve_vector(value: float | Sequence[float] | np.ndarray, n: int, label: str) -> np.ndarray:
    """Expand a scalar or an ``n``-length sequence to a float array of length ``n``."""
    if isinstance(value, (int, float)):
        return np.full(n, float(value))
    arr = np.asarray(value, dtype=np.float64).reshape(-1)
    if arr.size == 1:
        return np.full(n, float(arr[0]))
    if arr.size != n:
        raise ValueError(f"{label} must be a scalar or {n} values, got {arr.size}")
    return arr


@dataclass
class ControlConfig:
    rate: float = 500.0
    state_stream_rate: float = 30.0


@dataclass
class LimitsConfig:
    joint_velocity: Any = 1.0
    joint_acceleration: Any = 2.0
    cartesian_linear_velocity: float = 0.15
    cartesian_linear_acceleration: float = 0.3
    cartesian_angular_velocity: float = 0.8
    cartesian_angular_acceleration: float = 2.0
    joint_position_margin: float = 0.02
    start_tolerance: float = 0.05         # rad past a joint limit from which a move may still start
    planning_dt: float = 0.01
    linear_blend_radius: float = 0.02     # m, corner cut at a pass-through linear point


@dataclass
class FreeDriveConfig:
    kp: float = 8.0
    kd: float = 1.0
    ki: float = 1.0
    integral_limit: float = 0.3
    tau_scale: Any = 1.0
    transition_duration: float = 0.5
    linear_release_threshold: float = 0.04
    angular_release_threshold: float = 0.08
    linear_lock_threshold: float = 0.02
    angular_lock_threshold: float = 0.04
    lock_settle_duration: float = 0.15
    velocity_filter_time_constant: float = 0.03
    max_valid_sample_dt: float = 0.1


@dataclass
class HoldConfig:
    kp: Any = None
    kd: Any = None


@dataclass
class FrictionConfig:
    """Coulomb friction feed-forward for playback.

    The friction torque each joint is about to meet is added to the MIT torque with the
    sign of the *commanded* velocity, so a joint starts moving with its setpoint instead
    of standing still until the position error has grown enough to break it free
    (stick-slip, which bends linear moves). ``coulomb`` is the per-joint friction in N·m
    (0 disables it); the term ramps in as ``coulomb * tanh(qd_cmd / velocity_scale)`` so
    it is zero at rest and never chatters.
    """
    coulomb: Any = 0.0            # N·m, scalar or one value per joint
    velocity_scale: float = 0.02  # rad/s


@dataclass
class FeedforwardConfig:
    """Which torques playback feeds forward on top of the MIT law, and the inverse-dynamics term.

    ``gravity``, ``friction``, ``inertia``, ``observer`` and ``ripple`` are the start-up state
    of the five terms (the pendant and ``POST /api/feedforward`` switch them live, ramped in
    over the gain fade time): the URDF gravity torque, the Coulomb term of the ``friction``
    section, the inverse-dynamics term ``inertia_scale × (M(q) q̈ + C(q, q̇) q̇ + armature · q̈)``
    evaluated on the commanded trajectory and clipped to ``±max_torque`` per joint, the
    disturbance observer's compensation (the ``observer`` section) and the position-indexed
    ripple table (the ``ripple`` section). Gravity alone is normally enough; hold
    and free drive always compensate it. ``armature`` is the rotor inertia reflected through
    the gear (rotor inertia × ratio², kg·m², per joint), which the URDF lacks; identify it on
    the arm. The observer's model uses it too.
    """
    gravity: bool = True
    friction: bool = False
    inertia: bool = False
    observer: bool = False
    ripple: bool = False
    inertia_scale: float = 1.0
    armature: Any = 0.0          # kg·m², scalar or one value per joint
    max_torque: float = 3.0      # N·m, clip of the term per joint


@dataclass
class ObserverConfig:
    """Disturbance observer (:mod:`robot_teaching.observer`): the joint torque the model does
    not explain, estimated every tick from the positions, the velocity estimate and the torque
    the motors applied. The friction feed-forward counts as part of the model, so with it on
    the estimate is what it leaves over. The estimate is always computed and shown in the
    scope; with the ``feedforward.observer`` switch on, its negative is added to the MIT torque
    in hold and playback (never in free drive, where it would fight the hand), clipped to
    ``±max_torque``.

    ``type`` chooses the observer: ``momentum``, the generalized momentum observer, whose
    ``bandwidth`` is the corner frequency of the estimate in Hz (scalar or per joint), or
    ``ndob``, the nonlinear disturbance observer of Mohammadi et al. with its gain taken at
    the current pose (:class:`~robot_teaching.observer.LocalGainObserver`), whose ``beta`` is
    the slowest convergence rate in rad/s. Either way, higher rejects faster and passes more
    velocity noise; each observer reads its own parameter only. ``torque`` chooses what the observer takes
    as the applied torque: ``measured``, the motors' report (the commanded value where a motor
    reports none), or ``commanded``, the MIT law evaluated on the host at the previous tick.
    """
    type: str = "momentum"        # momentum | ndob
    bandwidth: Any = 2.0          # Hz, scalar or one value per joint (momentum)
    beta: float = 25.0            # rad/s, slowest convergence rate (ndob)
    max_torque: float = 2.0       # N·m, clip of the compensation per joint
    torque: str = "measured"      # measured | commanded


@dataclass
class RippleConfig:
    """Position-indexed ripple feed-forward (:mod:`robot_teaching.ripple`): a torque read from
    a table of the joint angle, against cogging and gear-mesh ripple. With the
    ``feedforward.ripple`` switch on it is added in hold and playback (not in free drive),
    clipped to ``±max_torque``. A joint without a table gets nothing.

    ``file`` is the YAML with the tables, relative to the configuration file's directory; it
    is written by ``robot-teaching ripple-fit`` from scope recordings and read at start-up
    and by Reload gains. No file: no tables. A table may carry a sinusoid of the joint angle,
    which is the term at the angles the table does not cover. The table is read at the measured angle plus
    ``lead_time`` × the commanded velocity, which covers the time from the position sample to
    the moment the torque acts. Its forward and reverse curves are blended with
    ``tanh(commanded velocity / velocity_scale)``; at rest the term is their mean.
    """
    file: str = "ripple.local.yaml"
    lead_time: float = 0.002      # s
    velocity_scale: float = 0.02  # rad/s
    max_torque: float = 1.5       # N·m, clip of the term per joint


@dataclass
class JogConfig:
    joint_steps_deg: list[float] = field(default_factory=lambda: [0.5, 1.0, 5.0])
    cartesian_steps_m: list[float] = field(default_factory=lambda: [0.001, 0.005, 0.02])
    cartesian_steps_deg: list[float] = field(default_factory=lambda: [0.5, 2.0, 5.0])
    joint_velocity: float = 0.5
    max_ik_joint_jump: float = 0.5


@dataclass
class GripperConfig:
    closed_position: float = 0.0
    open_position: float = 5.0
    settle_time: float = 0.6
    kp: Any = None
    kd: Any = None
    hand_kd: float = 0.5     # damping while the gripper is moved by hand (hand mode)


@dataclass
class HomeConfig:
    """The home position: origin of the displayed Cartesian pose, target of the Home move,
    and where the arm goes before disconnecting (closing the bus disables the motors)."""
    q: Any = 0.0               # rad, scalar or one value per joint; the URDF zero is the extended rest pose
    speed: float = 0.3         # speed scale of the move home
    on_shutdown: bool = True   # move home before disconnecting (Ctrl+C and the Disconnect action)


@dataclass
class CanConfig:
    """SocketCAN bring-up on Connect (real arm only).

    The interface is the ``channel`` of the vendor's hardware YAML. If it is down, the backend
    runs ``ip link set <channel> up type can bitrate <bitrate>`` (through ``sudo -n`` unless
    the server runs as root) before opening the bus; an interface that is already up is left
    alone. ``bring_up: false`` keeps the manual procedure.
    """
    bring_up: bool = True
    bitrate: int = 1_000_000     # bit/s


@dataclass
class PlaybackConfig:
    default_speed: float = 0.5
    dwell_default: float = 0.0


@dataclass
class TeachingConfig:
    control: ControlConfig = field(default_factory=ControlConfig)
    limits: LimitsConfig = field(default_factory=LimitsConfig)
    free_drive: FreeDriveConfig = field(default_factory=FreeDriveConfig)
    hold: HoldConfig = field(default_factory=HoldConfig)
    friction: FrictionConfig = field(default_factory=FrictionConfig)
    feedforward: FeedforwardConfig = field(default_factory=FeedforwardConfig)
    observer: ObserverConfig = field(default_factory=ObserverConfig)
    ripple: RippleConfig = field(default_factory=RippleConfig)
    jog: JogConfig = field(default_factory=JogConfig)
    gripper: GripperConfig = field(default_factory=GripperConfig)
    can: CanConfig = field(default_factory=CanConfig)
    playback: PlaybackConfig = field(default_factory=PlaybackConfig)
    home: HomeConfig = field(default_factory=HomeConfig)
    programs_dir: str = "programs"
    hardware_yaml: str | None = None     # the real arm's hardware YAML (resolved path), None = the vendor's selection
    source_path: Path | None = None
    local_path: Path | None = None       # the override file merged on top, if one was found

    def programs_path(self) -> Path:
        p = Path(self.programs_dir)
        if not p.is_absolute():
            base = self.source_path.parent.parent if self.source_path else PROJECT_ROOT
            p = base / p
        return p

    def ripple_path(self) -> Path | None:
        """The ripple table file (it need not exist), None when ``ripple.file`` is empty."""
        if not self.ripple.file:
            return None
        p = Path(self.ripple.file).expanduser()
        if not p.is_absolute():
            p = (self.source_path.parent if self.source_path else DEFAULT_CONFIG_PATH.parent) / p
        return p


def _build(cls, data: dict | None):
    """Instantiate dataclass ``cls`` from a mapping, ignoring unknown keys."""
    data = data or {}
    kwargs = {}
    for f in fields(cls):
        if f.name not in data:
            continue
        value = data[f.name]
        if is_dataclass(f.type) if isinstance(f.type, type) else False:
            value = _build(f.type, value)
        kwargs[f.name] = value
    return cls(**kwargs)


_SECTIONS = {
    "control": ControlConfig,
    "limits": LimitsConfig,
    "free_drive": FreeDriveConfig,
    "hold": HoldConfig,
    "friction": FrictionConfig,
    "feedforward": FeedforwardConfig,
    "observer": ObserverConfig,
    "ripple": RippleConfig,
    "jog": JogConfig,
    "gripper": GripperConfig,
    "can": CanConfig,
    "playback": PlaybackConfig,
    "home": HomeConfig,
}


def local_override_path(cfg_path: Path) -> Path:
    """``config/teaching.yaml`` -> ``config/teaching.local.yaml``."""
    return cfg_path.with_name(f"{cfg_path.stem}.local{cfg_path.suffix}")


def _merge_sections(base: dict, override: dict) -> dict:
    """Merge ``override`` into ``base`` one level deep: section keys are replaced one by one."""
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            base[key] = {**base[key], **value}
        else:
            base[key] = value
    return base


def _resolve_file(value: str | None, base_dir: Path) -> str | None:
    """A path relative to ``base_dir`` when that file exists, else the value as given (the
    vendor looks a bare name up in its own config directory)."""
    if not value:
        return None
    p = Path(value).expanduser()
    candidate = p if p.is_absolute() else base_dir / p
    return str(candidate.resolve()) if candidate.exists() else str(value)


def load_config(path: str | Path | None = None, local: str | Path | None = None,
                use_local: bool = True) -> TeachingConfig:
    """Load the YAML configuration; a missing file yields the defaults.

    The sibling override ``<name>.local.yaml`` (or ``local``) is merged on top, section by
    section, when it exists; ``use_local=False`` loads the base file alone.
    """
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    data: dict = {}
    if cfg_path.exists():
        data = yaml.safe_load(cfg_path.read_text()) or {}
    local_path: Path | None = None
    if use_local:
        local_path = Path(local) if local is not None else local_override_path(cfg_path)
        if local_path.exists():
            _merge_sections(data, yaml.safe_load(local_path.read_text()) or {})
        else:
            local_path = None
    if "home" not in data and isinstance(data.get("park"), dict):
        # Older configs called the home position "park".
        park = data["park"]
        data["home"] = {"q": park.get("pose", 0.0), "speed": park.get("speed", 0.3),
                        "on_shutdown": park.get("on_shutdown", True)}
    cfg = TeachingConfig()
    for key, cls in _SECTIONS.items():
        setattr(cfg, key, _build(cls, data.get(key)))
    if "programs_dir" in data:
        cfg.programs_dir = str(data["programs_dir"])
    cfg.hardware_yaml = _resolve_file(data.get("hardware_yaml"), cfg_path.parent)
    cfg.source_path = cfg_path if cfg_path.exists() else None
    cfg.local_path = local_path
    return cfg
