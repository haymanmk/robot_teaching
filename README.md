# robot_teaching

Teach-by-demonstration interface for the **Seeed reBot Arm B601-RS** (RobStride motors,
CAN bus), built on Seeed's [`reBotArm_control_py`](https://github.com/Seeed-Projects/reBotArm_control_py).

* **Teach by dragging.** Free-drive mode is gravity-compensated impedance control: you pull the
  end-effector where you want it, let go, and the arm stays (an end-effector velocity lock
  holds it when still and follows when pushed).
* **Fine adjustment from the UI.** Joint jog and Cartesian jog (base or tool frame) with
  selectable step sizes, plus gripper open/close/slider.
* **Record taught points** with a motion type (joint or straight-line), speed, blend
  (pass-through) and dwell. Programs are versioned JSON files.
* **Play back with trajectory planning**, not joint-angle interpolation: joint moves are
  C² quintic splines through the via-points, time-scaled to per-joint velocity and
  acceleration limits; linear moves are straight lines in position with geodesic
  orientation under the same minimum-jerk time law (blended linear blocks run under a
  velocity-limit curve), tracked by closed-loop IK and re-timed to the limits. Setpoints stream at
  500 Hz in MIT mode with gravity feed-forward, and optionally Coulomb-friction and
  inverse-dynamics feed-forward (the URDF's inertia and Coriolis terms plus a per-joint armature
  for the reflected rotor inertia, evaluated on the commanded motion), the compensation of a
  disturbance observer (the joint torque the model does not explain, estimated every tick)
  and a ripple table (the cogging and gear-mesh torque that repeats with the joint angle,
  learned from a recording), each term switchable live from the pendant. Speed override, loop and smooth stop.
* **Simulator** with the same interface as the hardware, so the UI and planner run and
  are tested without the arm.

## Layout

```
robot_teaching/
├── config/teaching.yaml            limits, free-drive gains, jog steps, gripper positions
├── programs/                       saved programs (JSON); example_pick_place.json included
├── analysis/scope_analysis.py      tracking-error / ripple figures from scope recordings in data/
│                                   (`uv run --with scipy --with matplotlib python analysis/scope_analysis.py`)
├── docs/                           planner validation, the J3 tracking-error / ripple analysis, the joints'
│                                   natural frequencies, and the disturbance-observer design note
├── src/robot_teaching/
│   ├── model.py                    Pinocchio model wrapper: FK, IK, Jacobian, g(q), M(q), C(q, q̇), limits
│   ├── observer.py                 disturbance observers: the joint torque the model does not explain
│                                   (the controller's fourth feed-forward term; docs/disturbance_observer.md)
│   ├── ripple.py                   ripple feed-forward: a torque table per joint angle and direction, a
│                                   sinusoid beyond it, and learning both from scope recordings (the fifth term)
│   ├── program.py                  TaughtPoint / Program / ProgramStore (JSON)
│   ├── planning/                   quintic profiles, joint spline, Cartesian line, program → trajectory
│   ├── controller.py               500 Hz state machine: HOLD / FREE_DRIVE / PLAYBACK / DISABLED
│   ├── backend/                    ArmBackend protocol, SimBackend, RebotArmBackend
│   ├── server/                     FastAPI (REST + WebSocket), the static teach-pendant UI and the offline plotter
│   └── cli.py                      `robot-teaching serve` / `plan` / `ripple-fit`
├── tests/                          pytest suite (runs against the simulator)
└── third_party/reBotArm_control_py git submodule (vendor library: actuator, kinematics, dynamics)
```

The decision to build on `reBotArm_control_py` and the control design are recorded in
`robot_control/docs/adr/0002-teaching-interface-backend.md`.

## Install

Python 3.10 or 3.11 (the vendor library pins `<3.12`) and [uv](https://docs.astral.sh/uv/).

```bash
git clone --recurse-submodules <this repo>
cd robot_teaching
uv sync --extra dev            # simulator + tests
uv sync --extra dev --extra hardware   # adds motorbridge (Linux) to drive the real arm
```

`third_party/reBotArm_control_py` is imported from the submodule path (it has no installable
packaging); `REBOTARM_CONTROL_PY_DIR` can point at another checkout.

## Run

Simulator (no hardware):

```bash
uv run robot-teaching serve --backend sim
# UI  http://127.0.0.1:8000/     API docs  http://127.0.0.1:8000/docs
```

`--sim-ripple 0,0,0.5,0,0,0` gives the simulated joints an angle-locked torque ripple of
that amplitude (N·m, here on J3 only), to try the ripple feed-forward without the arm.

Real arm. Check that `third_party/reBotArm_control_py/config/rebotarm.yaml` selects
`rebotarm_rs.yaml`, and make sure the motor zero has been set once with the vendor's
`example/2_zero_and_read.py` (the URDF zero is the fully extended rest pose). Then:

```bash
uv run robot-teaching serve --backend rebotarm --host 0.0.0.0   # reachable from a tablet on the LAN
```

With the real arm the server starts **disconnected**: open the UI and press **Connect**
when the arm is powered and clear. Connecting brings the CAN interface up if it is down,
opens the bus, switches every motor to MIT mode, enables them and holds the current pose
with the stiff gains from the vendor's hardware YAML.

**CAN interface.** The SocketCAN interface named by the vendor YAML (`can0`) is brought up
on Connect with `ip link set can0 up type can bitrate 1000000` (`can.bring_up` and
`can.bitrate` in `config/teaching.yaml`; `--no-can-up` disables it for one run). `ip link`
needs root rights, so the server runs it through `sudo -n`, which only works without a
password prompt. Allow exactly that command once:

```bash
echo "$USER ALL=(root) NOPASSWD: $(which ip) link set can0 *" | sudo tee /etc/sudoers.d/robot-teaching-can
```

Without the rule, Connect fails with the command and this hint, and you can bring the
interface up by hand the way Seeed's wiki describes for your adapter. An interface that is
already up (by hand, or by a systemd-networkd `.network` file with `[CAN] BitRate=1M`) is
left alone. Closing the bus switches the motors off (upstream behaviour), so
**Disconnect** and **Ctrl+C** first move the arm **home**: a planned joint move to the home
position in `config/teaching.yaml` (`home.q`, default the URDF zero, like the vendor's
`safe_home`), waiting for the move to finish before the motors are released. Playback is
stopped and free drive is left first; an e-stopped arm cannot move (its motors are already
off). If the move cannot be planned, Disconnect refuses and the arm keeps holding; Ctrl+C
prints the reason and disconnects anyway. `home.on_shutdown: false` turns the shutdown move
off, and the **Go home** button runs the same move on its own. `--connect auto` connects
at startup instead; the simulator defaults to `auto` and accepts `--connect manual`.

**Home position and the Cartesian readout.** The XYZ/RPY shown in the UI, and the pose
column of the program, are relative to the home position by default: XYZ is the offset of
the gripper frame from its home location along the base axes, and RPY is the rotation
about the base axes from the home orientation, so both read zero at home. The **Base**
toggle shows the raw pose in the robot base frame instead. Programs store joint angles,
so this choice never affects playback.

Offline check of a saved program:

```bash
uv run robot-teaching plan programs/example_pick_place.json --csv /tmp/traj.csv
```

A fuller offline validation of the planner (smoothness, limits, straightness, plots) is
`tools/validate_plan.py`; its checks and findings are in `docs/planner_validation.md`.

## Teaching workflow

1. Press **Connect** (real arm; the simulator connects by itself). Move the arm to a
   **clearance pose** (elbow up, nothing touching the table) and press **Free drive**. Gains fade from stiff to compliant over 0.5 s; the badge shows
   `LOCKED`. Push the end-effector: the arm follows (`FOLLOW`) and re-locks when you stop.
2. Press **● Record point**. The current joint configuration, end-effector pose and gripper
   target are stored with the chosen motion type / speed / blend / dwell.
3. For small corrections press **Hold**, then use the **joint** or **Cartesian** jog buttons
   and record (or **Update** an existing point). The **gripper** controls work in hold and
   free drive: **Open**, **Close** and the slider command a stiff position; **Hand** lets you
   open or close the gripper by hand (light damping) and the recorded opening follows your
   hand. Hand mode stays on until the next Open/Close/slider command or playback, so a
   grasped object is not released by switching modes.
4. Edit the list inline: rename, change motion type or speed, toggle blend, set dwell or the
   gripper value, reorder with ▲▼, **Go** to check a point, ✕ to delete. **Save** writes
   `programs/<name>.json`.
5. **Plan (preview)** shows the planned duration and arrival times. **▶ Play** runs the
   program from the current pose (hold mode only). The speed slider works live; **■ Stop**
   ramps the speed to zero and holds. **Space** (outside text fields) or **Esc** (anywhere)
   triggers the same graceful stop while the page has keyboard focus.

**Scope.** The card at the bottom of the pendant shows one joint at the full control rate:
commanded and measured position, their difference (or, with the strip's selector, the torque
error: reported by the motor − commanded), and the torque the MIT law asks for next to the
torque the motor reports and the feed-forward it contains. Pick the joint in its drop-down.
Each legend entry has a checkbox: untick a trace to hide it for the moment, and the scale fits
the traces left; a reload shows all of them again. The bar under a strip can be dragged to set
its height, which is kept across reloads; a double-click on the bar restores it. It is the tool for telling
stick-slip (a sawtooth in the error at low speed) from bus trouble (gaps on every joint) from
low damping (a 3–4 Hz ring on one joint). `docs/natural_frequency.md` derives that ring
frequency from the MIT gains and the URDF inertia and shows how to identify the motors' rotor
inertia from it. **−** / **+** (or Ctrl+wheel over a trace) zoom the
window between 0.5 s and 60 s, the length of the history the server keeps. **Pause** freezes
the traces: the time axis then shows the controller clock and dragging a trace looks back in
time; **Resume** returns to live. The readout stays live. **Record** writes every sample of
the selected joint to a CSV file that downloads on **Stop**, with the columns `t_s`, `joint`,
`q_cmd_rad`, `q_rad`, `err_rad`, `tau_cmd_Nm`, `tau_meas_Nm`, the feed-forward terms as
applied `tau_g_Nm`, `tau_f_Nm`, `tau_i_Nm`, `tau_o_Nm` (the observer's compensation), the
observer's disturbance estimate `tau_d_Nm`, the ripple table's torque `tau_r_Nm`, and `run`
(`run` increments when
the server restarts, where `t_s` starts again from zero); **Plot…** opens the offline plotter for
such a file (below). **Spectrum** adds a fourth strip
with the amplitude spectrum (dB) of the tracking error, a position or a torque over the samples
on screen: Welch's estimate from Hann-windowed, detrended segments of about 2 s (Δf ≈ 0.5 Hz at
500 Hz; a segment with a hole is left out), the highest peak above 1 Hz marked and read out,
and − / + or Ctrl+wheel over it setting the frequency range from 5 Hz up to half the sample
rate. A wobble is a peak in the error; the same peak in the commanded torque means the loop
drives it. The estimate lives in `static/dsp.js`; `tests/test_dsp.py` checks it under Node.
The readout keeps the largest
tracking-error magnitude seen since the joint was picked, over every sample received rather
than only the ones on screen; **Reset max** clears it. A hole in a trace means samples were
missing. The scope survives a reconnect and a server restart without a page reload.
Programmatically, send `{"trace_joint": i}` on the `/ws/state` websocket and read the `trace`
chunk of each message; its `epoch` identifies the server run, so a new value means the clock
`t` started again from zero.

**Offline plotter.** http://127.0.0.1:8000/plot (the **Plot…** button of the Scope card) shows a
recorded CSV file with the same three strips and spectrum as the live scope, drawn by the same
code. The page needs no server: open `tools/plotter.html` from disk (a doorstep that opens the
page, which lives with the pendant's files as `src/robot_teaching/server/static/plot.html`),
and the file is read by the browser, never uploaded. **Open CSV…** (or a
drop anywhere on the page) loads one or more recordings; a recording that spans a server restart
holds more than one *run* (the `run` column changes and `t_s` starts again from zero) and each
run is listed on its own. The strip at the top shows the whole run's tracking error with the
window outlined: click or drag it to jump, drag a trace to move through time, **−** / **+**,
Ctrl+wheel or the − and + keys zoom between 100 ms and the whole run (**Fit**), ← → move by half
a window, and hovering a trace reads the sample under the pointer. As in the live scope, a
legend checkbox hides a trace for the moment, B's traces included. Each strip fits its value
axis to the samples on screen until you zoom it: **−** / **+** / **Auto** at the right of its
title, or Shift+wheel over the trace, after which a drag also moves it up and down, and the
strip grows taller with the magnification, up to three times its height; the bar under a strip
can be dragged to set its height by hand instead, until **Auto** restores it. The
tracking-error strip shows the position error (° measured − commanded) or the torque error
(N·m reported by the motor − commanded by the MIT law), which the spectrum offers too. The
torque strip also draws the feed-forward the command contains and the disturbance observer's
estimate, and the spectrum offers the gravity, friction, inertia, observer and ripple terms
one by one; a recording made before these columns existed still loads, without them.
**Compare** overlays a second
recording, B, on the same axes, dashed and a little lighter, with its start on the start of the
first run; **offset** (or Shift+drag on a trace) slides B in time and **Align starts** puts it
back, so a move recorded before and after a gain change can be laid over itself. The summary
line gives each recording's length, sample rate, holes (steps of more than 0.25 s), rows without
a measurement and largest tracking error; the readout under the strips gives the same for the
samples on screen, the hover values and the spectrum show A and B together.
Positions are shown in degrees, as in the live scope. The CSV reader is `static/record.js`,
checked by `tests/test_record.py` under Node.

Point semantics: a point's motion type describes how it is *reached* from the previous
point (the first point from wherever the arm is). A **blend** point is passed through
without stopping: consecutive joint points blend in joint space (a C² spline), consecutive
**linear** points form one Cartesian path whose corners are cut within
`limits.linear_blend_radius` (an industrial blend zone), with continuous velocity and a
speed capped by the centripetal acceleration the blend needs. The arm stops at a point
that has a dwell, changes the gripper target, or precedes a point of the other motion
type. The **gripper** value is applied on arrival, followed by a settle time
(`gripper.settle_time`) and the dwell. A linear block must end on the same IK branch as
the taught configuration (otherwise the planner refuses and suggests a joint move).

## Configuration (`config/teaching.yaml`)

| section | what |
|---|---|
| `control` | setpoint rate (500 Hz, matching the vendor config) and UI stream rate |
| `limits` | per-joint velocity / acceleration at speed 1.0, Cartesian speed limits, joint-limit margin, how far past a joint limit a move may start (`start_tolerance`: resting at home, joints 2 and 3 sit on their limit and read slightly past it; the plan then opens with a short joint move back onto the limit), planner sample spacing |
| `free_drive` | compliant gains, integral term, `tau_scale` per joint, release / re-lock thresholds, velocity filter |
| `hold` | stiff gains (null = the vendor's per-joint MIT gains) |
| `friction` | Coulomb friction per joint (N·m) fed forward during playback with the sign of the commanded velocity, so slow joints do not stick and slip; applied while `feedforward.friction` is on, 0 disables a joint |
| `feedforward` | the start-up state of the five feed-forward terms, `gravity` / `friction` / `inertia` / `observer` / `ripple` (default: gravity only), and the inverse-dynamics term: `inertia_scale`, per-joint `armature` (rotor inertia × gear ratio², kg·m², which the URDF lacks), `max_torque` clip |
| `observer` | the disturbance observer: its `type` (`momentum` or `ndob`), the `bandwidth` of the momentum observer's estimate (Hz, scalar or per joint), the `beta` of the ndob (rad/s, its slowest convergence rate), `max_torque` clip of its compensation, and `torque`, what it takes as the applied torque (`measured` or `commanded`) |
| `ripple` | the ripple feed-forward: `file` with the tables (written by `robot-teaching ripple-fit`, beside this file, default `ripple.local.yaml`), `lead_time` by which the table is read ahead of the measured angle, `velocity_scale` of the blend between its two directions, `max_torque` clip |
| `jog` | step sizes offered in the UI, jog speed, max joint jump accepted from a Cartesian IK step |
| `gripper` | closed / open motor positions (rad), settle time, gains |
| `can` | bring the SocketCAN interface up on Connect (`bring_up`) and at which `bitrate` |
| `playback` | default speed scale |
| `home` | home position (motor rad): Cartesian reference, target of **Go home**, and the pre-disconnect move; its speed and whether to move home on shutdown |

Motor ids, CAN channel, MIT gains and the gravity profiles stay in the vendor's
`config/rebotarm_rs.yaml`.

**Local overrides.** Values that belong to one machine, such as tuned gains, friction, the
armature or the hardware YAML, go in `config/teaching.local.yaml`, which git ignores. It is
merged on top of `config/teaching.yaml` section by section: a key in the local file replaces
that key, everything else keeps the shipped value. The server prints which files it loaded,
and the gains reload reads both again. For the motor gains of your arm, copy the vendor's
`config/rebotarm_rs.yaml` to `config/rebotarm_rs.local.yaml` and point at it:

```yaml
# config/teaching.local.yaml
hardware_yaml: rebotarm_rs.local.yaml     # relative to this file; --hw-yaml overrides
hold:
  kp: [60, 160, 160, 60, 60, 60]
feedforward:
  armature: [0.02, 0.05, 0.05, 0.01, 0.01, 0.01]
```

Both files are read when the server starts. The gains can be re-read without a restart:
edit the YAML and press **Reload gains** (top bar, next to Connect) or `POST /api/gains/reload`. That
re-applies the hold, free-drive and gripper kp/kd, `free_drive.tau_scale`, the free-drive
thresholds, the friction feed-forward, the inverse-dynamics feed-forward, the observer's settings and the ripple tables (the file is read again), fading the gains in over
`free_drive.transition_duration`; it works in hold, free drive and while disconnected, not
during playback. Limits, jog steps and the home position still need a restart.
`GET /api/gains` shows the values in use.

**Feed-forward terms.** Playback adds up to three torques to the MIT law's kp·error +
kd·velocity-error term: the URDF gravity torque, the Coulomb friction term and the
inverse-dynamics term. A PD with gravity compensation is the textbook centralized
multi-joint controller and normally enough, so the shipped default is gravity only; the
**Feed-forward** checkboxes on the Playback card (or `POST /api/feedforward` with any of
`gravity`, `friction`, `inertia`) switch each term on or off, in any mode, playback included:
a change ramps in over `free_drive.transition_duration`, so the torque never steps. Hold
and free drive always compensate gravity. The start-up state is `feedforward.gravity` /
`friction` / `inertia` in the YAML; **Reload gains** re-reads the magnitudes
(`friction.coulomb`, `inertia_scale`, `armature`) but leaves the switches where they are. The
scope's torque strip draws the feed-forward the command contains, and a recording keeps the
terms apart, so a wobble driven by a feed-forward term can be told from one driven by
the feedback.

**Disturbance observer.** A fourth switch, **observer** (`feedforward.observer`, or
`{"observer": true}` to `POST /api/feedforward`), feeds back what the first three leave over.
While the motors are enabled, `src/robot_teaching/observer.py` estimates every tick the joint
torque the model does not explain: friction, the error of the gravity and inertia model, and
anything pushing on the arm. It needs no acceleration measurement, only the positions, the
velocity estimate and the torque the motors applied (`observer.torque`: their own report, or
the MIT law the host evaluated at the previous tick), and its model is the feed-forward's:
the URDF with `free_drive.tau_scale` and `feedforward.armature`, and the friction term when
that is switched on. The observer therefore estimates what the other terms leave over, and
the switches combine: with **friction** on, the feed-forward cancels the configured friction
at once, reversals included, and the observer corrects what that value gets wrong; with it
off, the observer carries the whole friction, about `1 / (2π · observer.bandwidth)` seconds
late at each reversal. The estimate is the
**disturbance estimate** trace of the scope's torque strip and the `tau_d_Nm` column of a
recording, whether the switch is on or not. With the switch on, its negative is added to the
MIT torque, clipped to `observer.max_torque`:

* in **hold** and **playback** it acts like a slow integral term on the torque: a stiction
  or gravity-model offset is taken out within about `1 / (2π · observer.bandwidth)` seconds,
  and the arm becomes stiffer against a steady push, up to the clip;
* in **free drive** it fades out over the gain fade time and stays off, because there the
  disturbance is your hand; the estimate keeps running, which is the signal a later
  admittance mode will use.

In the simulator (0.3 N·m of Coulomb friction per joint) it cuts the largest playback
tracking error of the test program from 9.9 to 4.3 mrad at the shipped 2 Hz, and removes the
4 mrad hold sag of an arm 10 % heavier than its model. On the real arm, watch the estimate
with the switch off first: it should be smooth and of the size of the friction. If it is
noisy, lower `observer.bandwidth`. `docs/disturbance_observer.md` has the derivation, the
tests and the first recordings on the arm.

`observer.type` chooses between two observers, and **Reload gains** switches between them
with the arm enabled: the new one carries on from the estimate of the old.

* `momentum` (the default): every joint follows its disturbance with the corner frequency
  `observer.bandwidth`, in every pose.
* `ndob`: the nonlinear disturbance observer of Mohammadi et al. with its scalar gain worked
  out at the pose the arm is in. `observer.beta` (rad/s) is its slowest convergence rate,
  that of the direction with the most inertia; the wrist joints, with little inertia behind
  them, converge a hundred to a thousand times faster, and their estimate is close to unfiltered. With
  the switch on, the simulator shows what follows from that: at rest the compensation of J5
  and J6 moves about inside their friction band (0.26 N·m RMS on J6 at `beta: 30`). Look at
  the estimate of every joint in the scope before switching it on, and raise
  `feedforward.armature` if the wrist is noisy: it is part of this observer's inertia.
  `analysis/ndob_arm_playground.py` runs it on the simulated arm, with measurement noise.

**Ripple feed-forward.** A fifth switch, **ripple** (`feedforward.ripple`, or
`{"ripple": true}` to `POST /api/feedforward`), adds a torque read from a table of the joint
angle. It is aimed at the ripple the tracking error shows while a joint moves: cogging and
gear mesh add a torque that repeats with the angle (on J3 about 20 cycles per radian, a few
tenths of a N·m). The position loop only pushes back once the error exists, and the observer
answers 20 to 40 ms late, which at the ripple's frequency cancels almost nothing
(`docs/disturbance_observer.md`, "Why the observer does not remove the ripple"). A table has
no delay. It holds one curve per direction of travel, because the two differ on this arm;
the curves are blended with the commanded velocity, and at rest the term is their mean. The
table is read at the measured angle. The term acts in hold and playback and fades out in free
drive; a joint without a table gets nothing, so the switch is safe to leave on.

A table is only measured at the angles the joint crossed while it was recorded, and a joint
cannot always be swept over its whole range without the arm meeting itself or the base. The
ripple is close to one sinusoid of the joint angle, though, so the fit also finds that
sinusoid, and the table continues as it at every angle that was not recorded: outside its
range and in its gaps. On J2 and J3 the sinusoid has 126 cycles per revolution (20.05 per
rad) and 0.4 to 0.6 N·m of amplitude, and it is the larger part of the ripple, not all of it:
the table remains the better answer wherever it was measured.

The table is learned from the arm, one joint at a time:

1. Teach a program that moves only that joint back and forth over the angles you want
   covered, or over as much of them as the arm can reach without a collision (half a radian
   is enough for the sinusoid), and loop it. Leave **ripple** and **observer** unticked for
   the first table.
2. Select the joint in the scope, press **Record**, play the program at 25 % speed or slower
   for three or four strokes each way, and **Stop**. Slow matters: the faster the joint
   moves, the more the feedback torque lags the ripple it is answering.
3. Run `uv run robot-teaching ripple-fit <recording.csv>` (several recordings of the same
   joint may be given). It prints the angles covered, the size of the table and how much of
   the motor torque's fast variation it reproduces, and writes the joint's table into
   `config/ripple.local.yaml`, keeping the other joints' tables. `--dry-run` only prints.
   It also prints the sinusoid: its cycles per rad and per revolution, its amplitude per
   direction and the share of the measured ripple it reproduces. `--sine-per-rev 126` gives
   the frequency instead of searching for it, `--no-sine` leaves the sinusoid out.
4. Press **Reload gains**, tick **ripple** and play again. The ripple in the error strip
   should be smaller.
5. Record again at the same slow speed, now with **ripple** ticked, and run `ripple-fit` on
   the new recording. The motor torque then contains the table's own contribution plus what
   the feedback still had to add, so the fit gives the next, better table. One or two rounds
   are enough.

How it is built: the motor torque of the moving samples is averaged in 2 mrad bins of
measured angle per direction, and a smooth trend along the angle (gravity, friction) is
removed, so only what changes faster than about a cycle per 0.2 rad goes into the table; the
slow part stays with the other terms. The sinusoid is fitted to those bin averages: one
frequency for both directions, searched between 5 and 62 cycles per rad, and an amplitude and
a phase per direction. It is kept if it reproduces at least half of the measured ripple over
three cycles or more; the table then passes into it over 10 mrad at its ends and next to its
gaps, and the file stores it beside the table (`sine`). Otherwise, and with `--no-sine`, the
table is zero outside the recorded angles and comes down to zero smoothly at its ends. How
far the sinusoid can be trusted away from the recording rests on its frequency: an error of
0.05 cycles per rad is 18° of phase after one radian, which leaves about 30 % of the
sinusoid uncancelled. The searched frequency came out between 125.9 and 126.4 per
revolution on every recording tried, which points to a whole 126; giving it with
`--sine-per-rev` removes that error. The observer is told about the term, as it is about
the friction term, so the two do not cancel the ripple twice. A table belongs to one arm
(`*.local.yaml` is not under version control); learn it again after the motor's zero or its
anti-cogging calibration has changed.

In the simulator, with a 0.5 N·m ripple on J3 (`--sim-ripple`), the position ripple at the
learning speed goes from 1.67 mrad to 0.69, 0.25 and 0.10 mrad over three rounds, and the
last table leaves 0.07 of 0.72 mrad at twice that speed; the observer alone leaves 0.77. On
the real arm it has not been tried yet. Fitted to the J3 recordings already taken, the table
is about 0.5 N·m RMS per direction, and two recordings made minutes apart give tables that
agree to within 9 %.

The sinusoid was checked on the J2 and J3 recordings in `data/ripple_table_calib/` by
fitting on the lowest 30 % or 50 % of each stroke only and comparing what the table then
gives over the rest (up to 1.2 rad beyond what it saw) with the table fitted on the whole
stroke: it reproduces 64 to 96 % of that table's variance, and no less at the far end than
near the cut. That is a comparison of torques between fits; the tracking error at angles
covered by the sinusoid alone has not been recorded on the arm.

**Calibrate on your arm before trusting the defaults:** the gripper `open_position`
(the vendor examples use 5.0 rad), the free-drive gains (start with one joint enabled,
from the "L" pose joint2 ≈ 0.7 rad, joint3 ≈ 1.1 rad), the playback limits (the
defaults are deliberately slow), and the friction feed-forward `friction.coulomb` before
switching it on (the values are 75 % of what the vendor measured on one arm; the vendor's
`tools/gravity_calibration` PD sweeps measure them on yours).

## Safety

* The software **Stop motion** is a stiff position hold, not a safety function. Keep a
  hardware e-stop that cuts motor power within reach.
* **E-STOP** in the UI disables the motors: a loaded arm will fall.
* Free-drive relies on the URDF gravity model (≈5–11 % error measured by the vendor) plus
  joint friction. Start it from a clearance pose; contact with the table or between links
  corrupts the compensation.
* Playback starts only from hold mode and only when the planned trajectory starts where
  the arm actually is. Every error in the control loop falls back to a stiff hold and is
  shown in the UI banner.
* The RS firmware's velocity readout is not in rad/s (vendor finding); velocity is
  estimated by finite differences of position.

## Tests

```bash
uv run pytest
```

The suite covers the program model, the planners (limits, continuity, straightness),
the controller state machine on the simulator (hold, jog, free-drive lock/follow,
playback tracking and gripper events, stop ramp, e-stop, error fallback), the disturbance
observers against known pushes, friction and a hidden armature in the simulator, the observer
feed-forward term in hold, playback and free drive, the ripple table (its fit on synthetic
strokes, its sinusoid at the angles they do not cover, the term in the controller, and the record, fit and replay loop on a simulated arm
with a ripple), and the HTTP / WebSocket API. The tests
load `config/teaching.yaml` alone: values in a `teaching.local.yaml` tuned for the real arm
do not apply to the simulator. `tests/test_dsp.py` runs the scope's spectrum maths under Node
(`node tests/dsp_check.js`) and `tests/test_record.py` the scope recording reader and the
drawing module's axis helpers (`node tests/record_check.js`); both are skipped when `node` is
not installed.

## Known limitations / next steps

* A blended linear corner is a quadratic Bézier cut; the blend radius is global, not per point.
* No collision checking: taught points are validated against joint limits only.
* Gripper positions are motor angles; a calibration helper and a force-limited close are
  not implemented.
* The vendor's position request every cycle plus the command frame is near the CAN
  bandwidth at 500 Hz with 7 motors; lower `control.rate` if the bus saturates.
* The disturbance observer has been run on the arm on one joint only (J3), and not yet
  since it was made to work together with the friction feed-forward. Its estimate contains
  the friction the feed-forward does not cover as well as any push: there is no
  external-force estimate yet, and no admittance control. `docs/disturbance_observer.md`
  lists the order of work.
* The ripple feed-forward has only been run in the simulator. On the arm, a table is measured
  at the angles that were recorded only; beyond them it is the fitted sinusoid, which has
  been compared with recordings but not run on the arm there, and how well a table learned at one speed and
  load holds at another is not measured yet.
