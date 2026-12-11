import dataclasses
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from robot_teaching.backend.sim import SimBackend
from robot_teaching.config import load_config, resolve_vector
from robot_teaching.controller import TeachController
from robot_teaching.program import ProgramStore
from robot_teaching.server import create_app

from conftest import L_POSE


def _client(cfg, model, tmp_path, connect_on_start=True, backend_cls=SimBackend):
    sim = backend_cls(realtime=False, q0=L_POSE, model=model)
    ctl = TeachController(sim, cfg)
    # The stepped simulator cannot execute the move home during shutdown; the realtime test covers it.
    app = create_app(ctl, cfg, ProgramStore(tmp_path), backend_name="sim", model=model,
                     connect_on_start=connect_on_start, home_on_shutdown=False)
    c = TestClient(app)
    c.sim = sim
    c.ctl = ctl
    return c


@pytest.fixture
def client(cfg, model, tmp_path):
    with _client(cfg, model, tmp_path) as c:
        c.sim.step(200)
        yield c


@pytest.fixture
def manual_client(cfg, model, tmp_path):
    with _client(cfg, model, tmp_path, connect_on_start=False) as c:
        yield c


def test_config_and_state(client):
    cfg = client.get("/api/config").json()
    assert cfg["n_joints"] == 6 and cfg["joint_names"][0] == "joint1" and cfg["backend"] == "sim"
    st = client.get("/api/state").json()
    assert st["state"]["mode"] == "hold" and len(st["state"]["q"]) == 6
    assert client.get("/").status_code == 200


def test_feedforward_switches(client, cfg):
    assert client.get("/api/feedforward").json() == {"gravity": True, "friction": False, "inertia": False, "observer": False, "ripple": False}
    r = client.post("/api/feedforward", json={"inertia": True})
    assert r.status_code == 200, r.text
    assert r.json()["feedforward"] == {"gravity": True, "friction": False, "inertia": True, "observer": False, "ripple": False}
    assert r.json()["message"] == "feed-forward gravity on, friction off, inertia on, observer off, ripple off"
    g = client.get("/api/gains").json()["feedforward"]
    assert g["inertia"] is True and g["friction"] is False and g["inertia_scale"] == 1.0
    client.sim.step(5)
    assert client.get("/api/state").json()["state"]["feedforward"] == {"gravity": True, "friction": False, "inertia": True, "observer": False, "ripple": False}
    assert client.post("/api/feedforward", json={"friction": "maybe"}).status_code == 422
    assert client.post("/api/feedforward", json={}).json()["feedforward"]["inertia"] is True, "nothing given: nothing changes"
    r = client.post("/api/feedforward", json={"observer": True})
    assert r.json()["feedforward"]["observer"] is True and "observer on" in r.json()["message"]
    r = client.post("/api/feedforward", json={"ripple": True})
    assert r.json()["feedforward"]["ripple"] is True and r.json()["message"].endswith("ripple on")
    assert client.get("/api/gains").json()["ripple"] == {
        "joints": [], "lead_time": cfg.ripple.lead_time, "velocity_scale": cfg.ripple.velocity_scale,
        "max_torque": cfg.ripple.max_torque}
    assert client.get("/api/gains").json()["observer"] == {
        "type": "momentum", "beta": cfg.observer.beta,
        "bandwidth": resolve_vector(cfg.observer.bandwidth, 6, "bandwidth").tolist(),
        "max_torque": float(cfg.observer.max_torque), "torque": cfg.observer.torque}


def test_plotter_page_is_served(client):
    r = client.get("/plot")                       # redirects to the static page, which the client follows
    assert r.status_code == 200 and 'src="plot.js"' in r.text and 'src="scope.js"' in r.text
    for name in ("plot.html", "plot.js", "record.js", "scope.js", "dsp.js", "style.css"):
        r = client.get(f"/static/{name}")
        assert r.status_code == 200 and r.headers["cache-control"] == "no-cache", name


def test_record_edit_and_play_flow(client):
    # Record a point in hold, jog, record another, then play.
    r = client.post("/api/program/points", json={"motion": "joint", "speed": 0.8}).json()
    assert r["point"]["name"] == "P1" and r["point"]["pose"]["xyz"]
    assert client.post("/api/jog/joint", json={"joint": 0, "delta": 0.3}).status_code == 200
    client.sim.step(700)
    r2 = client.post("/api/program/points", json={"motion": "linear", "speed": 0.5, "dwell": 0.2}).json()
    assert abs(r2["point"]["q"][0] - 0.3) < 1e-6
    pid = r2["point"]["id"]
    p = client.patch(f"/api/program/points/{pid}", json={"name": "place", "gripper": 2.0}).json()["point"]
    assert p["name"] == "place" and p["gripper"] == 2.0
    prog = client.get("/api/program").json()
    assert len(prog["points"]) == 2 and prog["dirty"] and prog["problems"] == []
    client.post("/api/program/reorder", json={"ids": [pid, prog["points"][0]["id"]]})
    assert client.get("/api/program").json()["points"][0]["id"] == pid
    plan = client.post("/api/playback/plan", json={"loop": False}).json()
    assert plan["duration"] > 0 and len(plan["point_times"]) == 2
    r = client.post("/api/playback/start", json={"speed": 1.0, "loop": False})
    assert r.status_code == 200, r.text
    ticks, gripper_seen = 0, set()
    while True:
        st = client.get("/api/state").json()["state"]
        gripper_seen.add(st["gripper_target"])
        if st["mode"] != "playback":
            break
        client.sim.step(50)
        ticks += 50
        assert ticks < 30000
    # Order after reorder: [place (gripper 2.0), P1 (gripper 0.0)] → 2.0 was applied, then 0.0 at the end.
    assert 2.0 in gripper_seen and st["gripper_target"] == 0.0
    assert np.max(np.abs(np.array(st["q_target"]) - np.array(prog["points"][0]["q"]))) < 1e-6
    # Save / list / load.
    assert client.post("/api/programs/demo/save").status_code == 200
    assert client.get("/api/programs").json()["programs"][0]["name"] == "demo"
    assert client.post("/api/program/new", json={"name": "scratch"}).json()["points"] == []
    assert len(client.post("/api/programs/demo/load").json()["points"]) == 2
    assert client.post("/api/programs/bad name!/save").status_code == 400


def test_mode_rules_and_errors(client):
    assert client.post("/api/mode", json={"mode": "free_drive"}).status_code == 200
    client.sim.step(10)
    assert client.post("/api/jog/joint", json={"joint": 0, "delta": 0.1}).status_code == 409
    assert client.post("/api/playback/start", json={}).status_code == 409
    client.post("/api/mode", json={"mode": "hold"})
    client.sim.step(400)
    assert client.post("/api/playback/start", json={}).status_code == 400          # empty program
    assert client.post("/api/jog/joint", json={"joint": 9, "delta": 0.1}).status_code == 400
    assert client.post("/api/gripper", json={"action": "open"}).status_code == 200
    assert client.post("/api/gripper", json={}).status_code == 400
    assert client.post("/api/estop").status_code == 200
    client.sim.step(5)
    assert client.get("/api/state").json()["state"]["mode"] == "disabled"
    assert client.post("/api/enable").status_code == 200


def test_cartesian_jog(client):
    before = client.get("/api/state").json()["state"]["pose"]["xyz"]
    assert client.post("/api/jog/cartesian", json={"axis": "z", "delta": 0.02, "frame": "base"}).status_code == 200
    client.sim.step(800)
    after = client.get("/api/state").json()["state"]["pose"]["xyz"]
    assert after[2] - before[2] == pytest.approx(0.02, abs=2e-3)
    assert abs(after[0] - before[0]) < 2e-3 and abs(after[1] - before[1]) < 2e-3
    assert client.post("/api/jog/cartesian", json={"axis": "x", "delta": 5.0}).status_code == 409


def test_websocket_stream(client):
    with client.websocket_connect("/ws/state") as ws:
        msg = ws.receive_json()
    assert "state" in msg and "program_rev" in msg and msg["state"]["mode"] == "hold"


def test_websocket_trace_selection(client):
    with client.websocket_connect("/ws/state") as ws:
        assert "trace" not in ws.receive_json()
        ws.send_json({"trace_joint": 2})
        client.sim.step(50)
        for _ in range(10):
            msg = ws.receive_json()
            if "trace" in msg:
                break
        else:
            pytest.fail("no trace chunk after selecting a joint")
        tr = msg["trace"]
        assert len(tr["tau_g"]) == len(tr["t"]) == len(tr["tau_f"]) == len(tr["tau_i"]) == len(tr["tau_o"]), "the feed-forward terms ride along"
        assert len(tr["tau_d"]) == len(tr["t"]) == len(tr["tau_r"]), "and the observer's estimate and the ripple term"
        assert tr["joint"] == 2 and len(tr["t"]) > 0 and len(tr["q"]) == len(tr["t"]) == len(tr["tau_cmd"])
        assert isinstance(tr["epoch"], float) and tr["epoch"] > 0
        assert tr["q"][-1] == pytest.approx(msg["state"]["q"][2], abs=1e-3)
        seq = tr["seq"]
        client.sim.step(7)
        nxt = ws.receive_json()
        assert nxt["trace"]["seq"] >= seq and len(nxt["trace"]["t"]) <= 7 + 50
        assert nxt["trace"]["epoch"] == tr["epoch"], "the same run between two chunks"
        ws.send_json({"trace_joint": None})
        for _ in range(10):
            if "trace" not in ws.receive_json():
                break
        else:
            pytest.fail("trace did not stop after deselecting")
        ws.send_json({"trace_joint": 99})          # out of range: ignored
        assert "trace" not in ws.receive_json()


def test_manual_connect_home_disconnect(manual_client, cfg):
    c = manual_client
    st = c.get("/api/state").json()["state"]
    assert st["mode"] == "disconnected" and not st["connected"]
    assert c.get("/api/config").json()["connected"] is False
    for path, body in (("/api/mode", {"mode": "hold"}), ("/api/jog/joint", {"joint": 0, "delta": 0.1}),
                       ("/api/program/points", {}), ("/api/playback/start", {}), ("/api/home", {})):
        r = c.post(path, json=body)
        assert r.status_code == 409 and "not connected" in r.json()["detail"], path
    assert c.post("/api/disconnect").json()["message"] == "already disconnected"
    assert c.post("/api/connect").status_code == 200
    assert c.post("/api/connect").json()["message"] == "already connected"
    c.sim.step(200)
    st = c.get("/api/state").json()["state"]
    assert st["mode"] == "hold" and st["connected"] and c.sim.enabled
    # Go home: planned joint move to the home position, which sits on the joint-2/3 lower limit.
    r = c.post("/api/home", json={})
    assert r.status_code == 200, r.text
    ticks = 0
    while c.get("/api/state").json()["state"]["mode"] == "playback":
        c.sim.step(50)
        ticks += 50
        assert ticks < 30000
    st = c.get("/api/state").json()["state"]
    assert np.max(np.abs(np.array(st["q_target"]) - np.array(cfg.home.q))) < 1e-6
    assert np.max(np.abs(np.array(st["pose_home"]["xyz"]))) < 2e-3      # at home the relative pose reads zero
    c.sim.step(300)                      # let the simulated arm settle on the home position
    r = c.post("/api/disconnect")        # default home=True: already there, so no move is needed
    assert r.status_code == 200 and r.json()["message"].startswith("moved home and"), r.text
    st = c.get("/api/state").json()["state"]
    assert st["mode"] == "disconnected" and not st["connected"] and not c.sim.enabled


def test_connect_failure_reports_error(cfg, model, tmp_path):
    class DeadBus(SimBackend):
        def connect(self):
            raise RuntimeError("can0: no such device")

    with _client(cfg, model, tmp_path, connect_on_start=False, backend_cls=DeadBus) as c:
        r = c.post("/api/connect")
        assert r.status_code == 502 and "can0" in r.json()["detail"]
        assert c.get("/api/state").json()["state"]["mode"] == "disconnected"


def test_disconnect_refused_during_playback(client):
    client.post("/api/program/points", json={})
    client.post("/api/jog/joint", json={"joint": 0, "delta": 0.3})
    client.sim.step(700)
    client.post("/api/program/points", json={})
    assert client.post("/api/playback/start", json={"speed": 0.5}).status_code == 200
    client.sim.step(100)
    assert client.post("/api/disconnect", json={"home": False}).status_code == 409


def _near_home_cfg(cfg):
    q = (L_POSE + np.array([0.15, 0.0, 0.0, 0.0, 0.0, 0.0])).tolist()
    return dataclasses.replace(cfg, home=dataclasses.replace(cfg.home, q=q, speed=1.0, on_shutdown=True))


def test_disconnect_and_shutdown_move_home_first(cfg, model, tmp_path):
    """Realtime simulator: Disconnect moves home (from free drive) and so does the lifespan shutdown (Ctrl+C)."""
    near = _near_home_cfg(cfg)
    sim = SimBackend(realtime=True, q0=L_POSE, model=model)
    ctl = TeachController(sim, near)
    app = create_app(ctl, near, ProgramStore(tmp_path), backend_name="sim", model=model)
    with TestClient(app) as c:
        time.sleep(0.3)
        assert c.post("/api/mode", json={"mode": "free_drive"}).status_code == 200
        time.sleep(0.8)
        t0 = time.monotonic()
        r = c.post("/api/disconnect")
        assert r.status_code == 200 and r.json()["message"] == "moved home and disconnected (motors off)", r.text
        assert time.monotonic() - t0 > 0.3            # it waited for the hold fade and the move
        q, _ = sim.read_positions()
        assert np.max(np.abs(q - near.home.q)) < 0.03 and not sim.enabled
        # Reconnect, jog away, and let the context exit (lifespan shutdown) move home again.
        assert c.post("/api/connect").status_code == 200
        time.sleep(0.3)
        assert c.post("/api/jog/joint", json={"joint": 0, "delta": -0.15}).status_code == 200
        time.sleep(0.8)
    q, _ = sim.read_positions()
    assert np.max(np.abs(q - near.home.q)) < 0.03 and not sim.enabled and not ctl.is_connected


def test_disconnect_refuses_when_home_cannot_be_planned(cfg, model, tmp_path):
    bad = dataclasses.replace(cfg, home=dataclasses.replace(cfg.home, q=[0.0, -1.0, 0.0, 0.0, 0.0, 0.0]))
    sim = SimBackend(realtime=True, q0=L_POSE, model=model)
    ctl = TeachController(sim, bad)
    app = create_app(ctl, bad, ProgramStore(tmp_path), backend_name="sim", model=model, home_on_shutdown=False)
    with TestClient(app) as c:
        time.sleep(0.3)
        r = c.post("/api/disconnect")
        assert r.status_code == 409 and "cannot plan the move home" in r.json()["detail"]
        assert ctl.is_connected and sim.enabled
        assert c.post("/api/disconnect", json={"home": False}).status_code == 200
    assert not ctl.is_connected


def test_home_frame_pose(client, cfg, model):
    c = client.get("/api/config").json()
    assert c["home"]["q"] == [0.0] * 6 and "xyz" in c["home"]["pose"]
    st = client.get("/api/state").json()["state"]
    T_home, T = model.fk(np.zeros(6)), model.fk(np.array(st["q"]))
    assert np.allclose(st["pose_home"]["xyz"], T.translation - T_home.translation, atol=1e-6)
    assert np.allclose(st["pose"]["xyz"], T.translation, atol=1e-6)
    client.post("/api/program/points", json={})
    p = client.get("/api/program").json()["points"][0]
    assert np.allclose(p["pose_home"]["xyz"], st["pose_home"]["xyz"], atol=2e-3)
    assert np.allclose(p["pose"]["xyz"], st["pose"]["xyz"], atol=2e-3)


def test_gripper_controls_in_free_drive(client):
    assert client.post("/api/mode", json={"mode": "free_drive"}).status_code == 200
    client.sim.step(300)
    r = client.post("/api/gripper", json={"action": "hand"})
    assert r.status_code == 200, r.text
    client.sim.set_state(client.ctl.snapshot().q, gripper=2.5)
    client.sim.step(10)
    st = client.get("/api/state").json()["state"]
    assert st["gripper_hand"] and st["gripper_target"] == pytest.approx(2.5)
    assert client.post("/api/gripper", json={"action": "open"}).status_code == 200
    client.sim.step(5)
    st = client.get("/api/state").json()["state"]
    assert not st["gripper_hand"] and st["gripper_target"] == 5.0
    # Recording in free drive stores the current gripper target.
    r = client.post("/api/program/points", json={})
    assert r.status_code == 200 and r.json()["point"]["gripper"] == 5.0


def test_gains_reload_rereads_the_config_file(model, tmp_path):
    cfg_file = tmp_path / "teaching.yaml"
    cfg_file.write_text("hold:\n  kp: 120.0\n  kd: 6.0\n")
    cfg = load_config(cfg_file)
    with _client(cfg, model, tmp_path) as c:
        c.sim.step(200)
        g = c.get("/api/gains").json()
        assert g["hold"]["kp"] == [120.0] * 6 and g["current"]["settled"]
        cfg_file.write_text("hold:\n  kp: 90.0\n  kd: 6.0\nfriction:\n  coulomb: 0.2\n")
        r = c.post("/api/gains/reload")
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["ok"] and body["source"] == str(cfg_file)
        assert body["gains"]["hold"]["kp"] == [90.0] * 6 and body["gains"]["friction"]["coulomb"] == [0.2] * 6
        assert not body["gains"]["current"]["settled"]
        c.sim.step(400)
        assert np.allclose(c.sim._cmd[2], 90.0)
        # Refused during playback (the move home is a playback), allowed again once stopped.
        assert c.post("/api/home", json={}).status_code == 200
        c.sim.step(20)
        assert c.post("/api/gains/reload").status_code == 409
        c.post("/api/playback/stop")
        c.sim.step(400)
        assert c.post("/api/gains/reload").status_code == 200



def test_gains_reload_picks_up_a_local_override(model, tmp_path):
    cfg_file = tmp_path / "teaching.yaml"
    cfg_file.write_text("hold:\n  kp: 120.0\n  kd: 6.0\n")
    with _client(load_config(cfg_file), model, tmp_path) as c:
        c.sim.step(100)
        (tmp_path / "teaching.local.yaml").write_text("hold:\n  kp: 80.0\n")
        body = c.post("/api/gains/reload").json()
        assert body["gains"]["hold"]["kp"] == [80.0] * 6 and body["gains"]["hold"]["kd"] == [6.0] * 6
        assert body["local"] == str(tmp_path / "teaching.local.yaml")
