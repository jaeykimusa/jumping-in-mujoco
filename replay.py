"""Independent 1 kHz MuJoCo FF+PD rollout, including contact and limit diagnostics."""

import argparse
import time
from contextlib import nullcontext
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
from go2_names import JOINTS, LEGS
from scipy.spatial.transform import Rotation


def scene_model(path):
    scene = ET.parse(path).getroot()
    inc = scene.find("include")
    robot = ET.parse(path.parent / inc.get("file")).getroot()
    # Visual meshes only. Retain original collision geoms, inertias and all scene options.
    for parent in robot.iter():
        for child in list(parent):
            if child.tag == "mesh" or (
                child.tag == "geom" and child.get("class") == "visual"
            ):
                parent.remove(child)
    return mj.MjModel.from_xml_string(
        ET.tostring(scene, encoding="unicode"), {inc.get("file"): ET.tostring(robot)}
    )


def audit_reference(result, scene):
    """Check interpolated references independently at the scene physics rate."""
    m = scene_model(scene)
    d = mj.MjData(m)
    tk = result["t"]
    ts = np.arange(round(tk[-1] / m.opt.timestep) + 1) * m.opt.timestep
    q = np.column_stack([np.interp(ts, tk, row) for row in result["q"]])
    feet = {m.geom(name).id for name in LEGS}
    floor = m.geom("floor").id
    angles = m.jnt_range[1:]
    controls = m.actuator_ctrlrange
    violations = [
        np.max(angles[:, 0] - q[:, 6:]),
        np.max(q[:, 6:] - angles[:, 1]),
        np.max(controls[:, 0, None] - result["tau"][6:, :]),
        np.max(result["tau"][6:, :] - controls[:, 1, None]),
        np.max(abs(result["v"][6:, :]) - result["velocity_limit"][:, None]),
    ]
    if max(violations) > 1e-5:
        raise ValueError(
            f"Reference exceeds XML or selected speed limits: {violations}"
        )
    worst_foot = 0.0
    worst_other = 0.0
    worst_pair = None
    quats = np.roll(Rotation.from_euler("xyz", q[:, 3:6]).as_quat(), 1, axis=1)
    for time, row, quat in zip(ts, q, quats):
        d.qpos[:3] = row[:3]
        d.qpos[3:7] = quat
        d.qpos[7:] = row[6:]
        mj.mj_fwdPosition(m, d)
        for c in d.contact:
            if floor in (c.geom1, c.geom2) and (c.geom1 in feet or c.geom2 in feet):
                worst_foot = max(worst_foot, -c.dist)
            elif -c.dist > worst_other:
                worst_other = -c.dist
                names = [m.geom(g).name or m.body(m.geom_bodyid[g]).name
                         for g in (c.geom1, c.geom2)]
                worst_pair = (float(time), *names)
    # Small intersample penetration can occur under linear angle interpolation.
    # Expose it numerically and reject appreciable ground or self penetration.
    print(
        f"Reference scan: max foot penetration {1000 * worst_foot:.3f} mm, "
        f"other collision penetration {1000 * worst_other:.3f} mm"
    )
    if worst_other > 0.001 or worst_foot > 0.002:
        raise ValueError(f"Interpolated reference failed the collision scan. "
                         f"Maximum foot penetration {worst_foot:.6f} m. "
                         f"Maximum other penetration {worst_other:.6f} m "
                         f"(time, geoms) {worst_pair}.")
    return {
        "reference_foot_penetration_m": worst_foot,
        "reference_other_penetration_m": worst_other,
    }


def replay(path, scene, kp=40.0, kd=2.0, hold=0.4, viewer=False, speed=1.0, *, pulse_n=0.0, noisy=False, seed=0):
    if not np.isfinite(speed) or speed <= 0:
        raise ValueError("Playback speed must be positive and finite.")
    # The desktop viewer loads the full mesh assets in the user's repository.
    m = mj.MjModel.from_xml_path(str(scene.resolve())) if viewer else scene_model(scene)
    d = mj.MjData(m)
    with np.load(path) as s:
        t = s["t"]
        q = s["q"].T
        v = s["v"].T
        u = s["tau"][6:].T
        takeoff = float(s["takeoff_t"])
        np.testing.assert_array_equal(s["joint_names"], JOINTS)
    dt = m.opt.timestep
    steps = round((t[-1] + hold) / dt)
    ts = np.arange(steps + 1) * dt

    def interp(x):
        return np.column_stack([np.interp(ts, t, col) for col in x.T])

    qr, vr, ff = map(interp, [q, v, u])
    ids = np.array([m.joint(j).id for j in JOINTS])
    qa, va = m.jnt_qposadr[ids], m.jnt_dofadr[ids]
    motors = np.array([m.actuator(j.removesuffix("_joint")).id for j in JOINTS])
    d.qpos[:3] = q[0, :3]
    d.qpos[3:7] = np.roll(Rotation.from_euler("xyz", q[0, 3:6]).as_quat(), 1)
    d.qpos[qa] = q[0, 6:]
    assert np.max(abs(v[0])) < 1e-5
    mj.mj_forward(m, d)
    feet = np.array([m.geom(leg).id for leg in LEGS])
    floor = m.geom("floor").id
    gaps = d.geom_xpos[feet, 2] - m.geom_size[feet, 0] - d.geom_xpos[floor, 2]
    if max(abs(gaps)) > 1e-5:
        raise ValueError(f"Initial foot gaps {gaps}")
    sim = np.empty((steps + 1, 19))
    vel = np.empty((steps + 1, 18))
    cmd = np.empty((steps, 12))
    act = np.empty_like(cmd)
    grf = np.zeros((steps, 4, 3))
    other = np.zeros(steps, dtype=bool)
    self_contact = np.zeros(steps, dtype=bool)
    wrench = np.empty(6)
    display = nullcontext()
    if viewer:
        from mujoco.viewer import launch_passive

        display = launch_passive(m, d)
    rng = np.random.default_rng(seed)
    base = m.body("base_link").id
    with display as window:
        stride = max(1, round(speed / (60 * dt)))
        if window is not None:
            with window.lock():
                window.cam.lookat[:] = [(q[0, 0] + q[-1, 0]) / 2, 0, 0.25]
                window.cam.distance = 1.9
                window.cam.azimuth = 90
                window.cam.elevation = -12
            window.sync()
            time.sleep(0.7)
        start = time.perf_counter()
        for i in range(steps):
            sim[i], vel[i] = d.qpos, d.qvel
            q_meas = d.qpos[qa]
            v_meas = d.qvel[va]
            if noisy:
                q_meas = q_meas + rng.normal(0, 0.003, len(qa))
                v_meas = v_meas + rng.normal(0, 0.06, len(va))
            d.xfrc_applied[base, 0] = pulse_n if 0.620 <= ts[i] < 0.670 else 0
            cmd[i] = ff[i] + kp * (qr[i, 6:] - q_meas) + kd * (vr[i, 6:] - v_meas)
            d.ctrl[motors] = cmd[i]
            mj.mj_step(m, d)
            act[i] = d.qfrc_actuator[va]
            for k, c in enumerate(d.contact):
                if c.efc_address < 0:
                    continue
                if floor not in (c.geom1, c.geom2):
                    self_contact[i] = True
                    continue
                g = c.geom2 if c.geom1 == floor else c.geom1
                if g not in feet:
                    other[i] = True
                    continue
                mj.mj_contactForce(m, d, k, wrench)
                sign = 1 if c.geom1 == floor else -1
                grf[i, np.where(feet == g)[0][0]] += (
                    sign * c.frame.reshape(3, 3).T @ wrench[:3]
                )
            if window is not None and window.is_running() and (i % stride == 0 or i == steps - 1):
                window.sync()
                time.sleep(max(0.0, start + d.time / speed - time.perf_counter()))
    sim[-1], vel[-1] = d.qpos, d.qvel
    if abs(d.time - ts[-1]) > 1e-8 or not np.isfinite(sim).all():
        raise RuntimeError("Physics integration failed")
    stop = round(t[-1] / dt)
    lift = round(takeoff / dt)
    print(
        f"Reference final x {q[-1, 0]:.3f}; simulated {sim[stop, 0]:.3f}; after {hold:g} s hold {sim[-1, 0]:.3f} m"
    )
    print(
        f"Peak base z: ref {q[:, 2].max():.3f}, sim {sim[: stop + 1, 2].max():.3f}; final hold z {sim[-1, 2]:.3f} m"
    )
    print(
        "Takeoff reference and simulated [vx, vz]:", vr[lift, [0, 2]], vel[lift, [0, 2]]
    )
    print(
        "Non-foot ground contact steps:",
        other.sum(),
        "joint RMS (rad):",
        np.sqrt(np.mean((sim[: stop + 1, qa] - qr[: stop + 1, 6:]) ** 2)),
    )
    return {
        "t": ts,
        "t_u": ts[:-1],
        "qpos_mj": sim,
        "qvel_mj": vel,
        "q_ref": qr,
        "dq_ref": vr,
        "u_ff": ff[:-1],
        "u_cmd": cmd,
        "u_sim": act,
        "grf_world": grf,
        "other_ground": other,
        "self_contact": self_contact,
        "initial_foot_gaps": gaps,
        "kp": kp,
        "kd": kd,
        "foot_names": LEGS,
        "joint_names": JOINTS,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument(
        "--scene",
        type=Path,
        default=Path(__file__).resolve().parents[2]
        / "models/robot-description/src/go2_description/go2/scene.xml",
    )
    p.add_argument("--kp", type=float, default=40)
    p.add_argument("--kd", type=float, default=2)
    p.add_argument("--output", type=Path)
    p.add_argument("--viewer", action="store_true", help="Show the physics simulation in a MuJoCo window.")
    p.add_argument("--speed", type=float, default=1.0, help="Viewer speed, e.g. 0.25 for quarter speed.")
    a = p.parse_args()
    np.savez_compressed(
        a.output or a.reference.with_name("pd_rollout.npz"),
        **replay(a.reference, a.scene, a.kp, a.kd, viewer=a.viewer, speed=a.speed),
    )
