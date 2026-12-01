"""Go2 forward-jump simulation with feedforward torque and joint-space PD."""

import argparse
import time
from contextlib import nullcontext
from pathlib import Path

import mujoco
import numpy as np
from matplotlib.figure import Figure
from scipy.spatial.transform import Rotation

from simulation import (
    AXES, BASE, LEGS, REFERENCE, SCENE,
    body_rate_matrix, interpolate, load_reference, plot_comparisons,
)


def align_feet_to_floor(model, data, feet, floor):
    """Translate the floating base vertically until the lowest foot touches."""
    mujoco.mj_forward(model, data)

    if model.geom_type[floor] != mujoco.mjtGeom.mjGEOM_PLANE:
        raise ValueError("Expected 'floor' to be a plane.")
    if not np.all(model.geom_type[feet] == mujoco.mjtGeom.mjGEOM_SPHERE):
        raise ValueError("Expected the named Go2 foot collision geoms to be spheres.")

    normal = data.geom_xmat[floor].reshape(3, 3)[:, 2]
    if not np.allclose(normal, [0, 0, 1], atol=1e-7):
        raise ValueError("This initialization expects the horizontal floor in scene.xml.")

    floor_z = data.geom_xpos[floor, 2]
    radii = model.geom_size[feet, 0]
    gaps_before = data.geom_xpos[feet, 2] - radii - floor_z
    shift = -float(gaps_before.min())

    data.qpos[2] += shift
    mujoco.mj_forward(model, data)
    gaps_after = data.geom_xpos[feet, 2] - radii - floor_z

    print(f"Initial base height correction: {shift:+.5f} m")
    print("Foot gaps after alignment (mm):", np.round(1000 * gaps_after, 3))
    if gaps_after.max() > 0.001:
        print("The initial pose has uneven feet; some remain above the floor.")
    return shift, gaps_before, gaps_after


def foot_contacts(model, data, floor, foot_index):
    """Return world-frame force on each foot and its active floor-contact flag."""
    forces = np.zeros((4, 3))
    active = np.zeros(4, dtype=bool)
    wrench = np.empty(6)

    for k in range(data.ncon):
        contact = data.contact[k]
        g1, g2 = contact.geom1, contact.geom2
        if g1 == floor and g2 in foot_index:
            leg, sign = foot_index[g2], 1.0
        elif g2 == floor and g1 in foot_index:
            leg, sign = foot_index[g1], -1.0
        else:
            continue

        if contact.efc_address < 0:
            continue
        mujoco.mj_contactForce(model, data, k, wrench)
        frame = contact.frame.reshape(3, 3)
        forces[leg] += sign * (frame.T @ wrench[:3])
        active[leg] = True

    return forces, active


def report_reference_limits(model, joints, motors, names, q, u):
    """Audit the saved optimizer trajectory against the compiled Go2 model."""
    for j, name in enumerate(names):
        low, high = model.jnt_range[joints[j]]
        q_min, q_max = q[:, 6 + j].min(), q[:, 6 + j].max()
        if model.jnt_limited[joints[j]] and (q_min < low - 1e-5 or q_max > high + 1e-5):
            print(f"{name}: reference angle [{q_min:.3f}, {q_max:.3f}] "
                  f"exceeds XML range [{low:.3f}, {high:.3f}] rad")

        low, high = model.actuator_ctrlrange[motors[j]]
        u_min, u_max = u[:, j].min(), u[:, j].max()
        if model.actuator_ctrllimited[motors[j]] and (u_min < low - 1e-4 or u_max > high + 1e-4):
            print(f"{name}: feedforward [{u_min:.1f}, {u_max:.1f}] "
                  f"exceeds XML motor range [{low:.1f}, {high:.1f}] N·m")


def run(args):
    model = mujoco.MjModel.from_xml_path(str(args.scene.resolve()))
    data = mujoco.MjData(model)
    dt = float(model.opt.timestep)

    if (model.nq, model.nv, model.nu) != (19, 18, 12):
        raise ValueError("Expected the Go2 scene with one free base and 12 motors.")

    legs = args.leg_order
    names = [f"{leg}_{axis}" for leg in legs for axis in AXES]
    joints = np.array([model.joint(name + "_joint").id for name in names])
    motors = np.array([model.actuator(name).id for name in names])
    qi = model.jnt_qposadr[joints]
    vi = model.jnt_dofadr[joints]
    feet = np.array([model.geom(leg).id for leg in legs])
    foot_index = {int(geom): i for i, geom in enumerate(feet)}
    floor = model.geom("floor").id

    if (not np.array_equal(model.actuator_trnid[motors, 0], joints)
            or not np.allclose(model.actuator_gear[motors, 0], 1)):
        raise ValueError("Expected one direct, unit-gear motor per joint.")

    q_knots, dq_knots, tau_knots = load_reference(args.reference)
    with np.load(args.reference, allow_pickle=False) as archive:
        f = archive["f"].T
    if f.shape != (len(q_knots), 12) or not np.isfinite(f).all():
        raise ValueError("Expected f to contain four finite XYZ force triplets per sample.")
    # Summing all four feet avoids assuming an undocumented reference foot order.
    force_knots = f.reshape(-1, 4, 3).sum(axis=1)
    report_reference_limits(model, joints, motors, names, q_knots, tau_knots)

    tk = np.arange(len(q_knots)) * args.ref_dt
    steps = round(tk[-1] / dt)
    if steps < 1 or not np.isclose(steps * dt, tk[-1], rtol=0, atol=1e-9):
        raise ValueError("Reference duration must span a whole number of physics steps.")
    t = np.arange(steps + 1) * dt
    tu = t[:-1]
    q_knots[:, 3:6] = np.unwrap(q_knots[:, 3:6], axis=0)
    q_original = interpolate(t, tk, q_knots)
    dq_ref = interpolate(t, tk, dq_knots)
    u_ff = interpolate(tu, tk, tau_knots)
    force_ref = interpolate(tu, tk, force_knots)

    # Set the planned configuration and velocity once, before starting physics.
    q0, dq0 = q_original[0], dq_ref[0]
    data.qpos[:3] = q0[:3]
    quat_xyzw = Rotation.from_euler("xyz", q0[3:6]).as_quat()
    data.qpos[3:7] = quat_xyzw[[3, 0, 1, 2]]
    data.qpos[qi] = q0[6:]
    data.qvel[:3] = dq0[:3]
    data.qvel[3:6] = body_rate_matrix(q0[3:6]) @ dq0[3:6]
    data.qvel[vi] = dq0[6:]

    shift, gap_before, gap_after = align_feet_to_floor(model, data, feet, floor)
    q_ref = q_original.copy()
    q_ref[:, 2] += shift  # compare base heights in the same vertical frame

    qraw = np.empty((steps + 1, model.nq))
    vraw = np.empty((steps + 1, model.nv))
    u_pd = np.empty_like(u_ff)
    u_cmd = np.empty_like(u_ff)
    u_sim = np.empty_like(u_ff)
    grf = np.empty((steps, 4, 3))
    contacts = np.empty((steps, 4), dtype=bool)

    view = nullcontext()
    if not args.headless:
        from mujoco.viewer import launch_passive
        view = launch_passive(model, data)

    with view as viewer:
        if viewer is not None:
            viewer.cam.lookat[:] = [0.65, 0, 0.45]
            viewer.cam.distance = 2.8
            viewer.sync()

        start = time.perf_counter()
        stride = max(1, round(1 / (60 * dt)))
        for i in range(steps):
            qraw[i] = data.qpos
            vraw[i] = data.qvel

            # Only the 12 actuated joints receive torque commands.
            e_q = q_ref[i, 6:] - data.qpos[qi]
            e_dq = dq_ref[i, 6:] - data.qvel[vi]
            u_pd[i] = args.kp * e_q + args.kd * e_dq
            u_cmd[i] = u_ff[i] + u_pd[i]
            data.ctrl[motors] = u_cmd[i]  # XML actuator limits apply in MuJoCo

            # Evaluate forces at the current state and control, at time tu[i].
            mujoco.mj_forward(model, data)
            u_sim[i] = data.qfrc_actuator[vi]
            grf[i], contacts[i] = foot_contacts(model, data, floor, foot_index)

            mujoco.mj_step(model, data)
            if abs(data.time - t[i + 1]) > 1e-8 or not np.isfinite(data.qpos).all():
                raise RuntimeError(f"Integration failed at t={tu[i]:.4f} s.")

            if viewer is not None and i % stride == 0 and viewer.is_running():
                viewer.sync()
                time.sleep(max(0.0, start + data.time - time.perf_counter()))

        qraw[-1] = data.qpos
        vraw[-1] = data.qvel
        if viewer is not None and viewer.is_running():
            viewer.sync()

    rpy = Rotation.from_quat(qraw[:, [4, 5, 6, 3]]).as_euler("xyz")
    q_sim = np.column_stack((qraw[:, :3], np.unwrap(rpy, axis=0), qraw[:, qi]))
    rpy_rates = np.full_like(rpy, np.nan)
    for i, angles in enumerate(rpy):
        if abs(np.cos(angles[1])) > 1e-7:
            rpy_rates[i] = np.linalg.solve(body_rate_matrix(angles), vraw[i, 3:6])
    dq_sim = np.column_stack((vraw[:, :3], rpy_rates, vraw[:, vi]))

    log = dict(
        t=t, t_u=tu, t_knots=tk, dt_sim=dt, dt_ref=args.ref_dt,
        q_ref=q_ref, q_ref_original=q_original, dq_ref=dq_ref,
        q_sim=q_sim, dq_sim=dq_sim, qpos_mj=qraw, qvel_mj=vraw,
        u_ref=u_ff, u_pd=u_pd, u_cmd=u_cmd, u_sim=u_sim,
        torque_limited=np.abs(u_cmd - u_sim) > 1e-4,
        grf_sim=grf, grf_ref_total=force_ref, foot_contact=contacts,
        foot_names=np.array(legs), joint_names=np.array(names),
        q_names=np.array([*BASE, *names]), kp=args.kp, kd=args.kd,
        base_z_shift=shift, foot_gap_before=gap_before, foot_gap_after=gap_after,
    )

    # First sustained unloaded period following support in the reference.
    # Three consecutive reference knots exclude a single unloaded end sample.
    unloaded = np.abs(force_knots[:, 2]) < 1.0
    for k in range(1, len(tk) - 2):
        if not unloaded[k - 1] and unloaded[k:k + 3].all():
            i = int(np.argmin(np.abs(t - tk[k])))
            log["planned_takeoff_t"] = tk[k]
            print(f"At planned takeoff ({tk[k]:.3f} s), base [vx, vz] in m/s:")
            print("  reference:", np.round(dq_ref[i, [0, 2]], 3))
            print("  simulated:", np.round(dq_sim[i, [0, 2]], 3))
            break

    return log


def plot_diagnostics(log, output):
    fig = Figure(figsize=(10, 8), layout="constrained")
    axes = fig.subplots(4, 1, sharex=True)
    t = log["t_u"]
    total = log["grf_sim"].sum(axis=1)

    for ax, component, label in zip(axes[:2], (0, 2), ("Forward", "Vertical")):
        ax.plot(t, log["grf_ref_total"][:, component], "k--", label="Reference")
        ax.plot(t, total[:, component], label="Simulated")
        ax.set_ylabel(f"{label} force (N)")
        ax.grid(alpha=.2)
    axes[0].legend()

    for j, name in enumerate(log["foot_names"]):
        axes[2].step(t, j + 0.7 * log["foot_contact"][:, j], where="post", lw=1)
    axes[2].set_yticks(np.arange(4), log["foot_names"])
    axes[2].set_ylabel("Foot contact\n(raised = active)")

    axes[3].plot(t, log["torque_limited"].sum(axis=1))
    axes[3].set_ylabel("Limited motors")
    axes[3].set_xlabel("Time (s)")
    if "planned_takeoff_t" in log:
        for ax in axes:
            ax.axvline(log["planned_takeoff_t"], color="gray", ls=":", lw=1)
    fig.savefig(output / "contact_and_saturation.png", dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, default=SCENE)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--ref-dt", type=float, default=0.02)
    parser.add_argument("--kp", type=float, default=40.0, help="N·m/rad")
    parser.add_argument("--kd", type=float, default=2.0, help="N·m·s/rad")
    parser.add_argument("--leg-order", nargs=4, choices=LEGS, default=LEGS)
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()
    if (set(args.leg_order) != set(LEGS)
            or not np.isfinite([args.kp, args.kd, args.ref_dt]).all()
            or min(args.kp, args.kd) < 0 or args.ref_dt <= 0):
        parser.error("Use four distinct legs, nonnegative gains, and positive ref-dt.")

    log = run(args)
    output = args.output or args.reference.parent / "simulation_pd"
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "simulation_results.npz", **log)
    plot_comparisons(log, output)
    plot_diagnostics(log, output)

    err = log["q_ref"][:, 6:] - log["q_sim"][:, 6:]
    print(f"Joint tracking RMS: {np.sqrt(np.mean(err**2)):.3f} rad")
    print(f"Final base x: {log['q_sim'][-1, 0]:.3f} m")
    print(f"Saved results to {output.resolve()}")


if __name__ == "__main__":
    main()