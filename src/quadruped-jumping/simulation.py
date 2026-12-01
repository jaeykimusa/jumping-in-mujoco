"""Open-loop Go2 torque simulation. Run from any directory with Python 3.10+.

Reference conventions: world xyz, roll/pitch/yaw (Rz Ry Rx), then hip/thigh/calf
in each leg. v contains the derivatives of those 18 coordinates. Use
--leg-order if the optimizer exported the four leg blocks in a different order.
Output arrays are time-major. State samples include the final time. Motor torque
at t_u[i] drives the interval [t[i], t[i+1]).
"""
import argparse
from contextlib import nullcontext
from pathlib import Path
import time

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
SCENE = ROOT / "models/robot-description/src/go2_description/go2/scene.xml"
REFERENCE = ROOT / "data/trajectories/forward-jump/solution.npz"
LEGS = ("FL", "FR", "RL", "RR")
AXES = ("hip", "thigh", "calf")
BASE = ("x", "y", "z", "roll", "pitch", "yaw")


def load_reference(path):
    with np.load(path, allow_pickle=False) as archive:
        q, dq, tau = (archive[key].T.copy() for key in ("q", "v", "tau"))
    if q.ndim != 2 or q.shape[1] != 18 or len(q) < 2:
        raise ValueError("Expected q with 18 rows and at least two time columns.")
    if dq.shape != q.shape or tau.shape != q.shape:
        raise ValueError("Expected v and tau to have the same shape as q.")
    if not all(np.isfinite(a).all() for a in (q, dq, tau)):
        raise ValueError("Nonfinite reference value.")
    return q, dq, tau[:, 6:]


def interpolate(t, t_knots, values):
    return np.column_stack([np.interp(t, t_knots, col) for col in values.T])


def body_rate_matrix(rpy):
    # Maps RPY coordinate rates to angular velocity in the floating-body frame.
    r, p, _ = rpy
    sr, cr, sp, cp = np.sin(r), np.cos(r), np.sin(p), np.cos(p)
    return np.array([[1, 0, -sp], [0, cr, sr*cp], [0, -sr, cr*cp]])


def simulate(args):
    model = mujoco.MjModel.from_xml_path(str(args.scene.resolve()))
    data = mujoco.MjData(model)
    dt = model.opt.timestep
    if (model.nq, model.nv, model.nu) != (19, 18, 12) or model.jnt_type[0] != mujoco.mjtJoint.mjJNT_FREE:
        raise ValueError("Expected the Go2 scene with a floating base and 12 motors.")
    names = [f"{leg}_{axis}" for leg in args.leg_order for axis in AXES]
    joints = np.array([model.joint(name + "_joint").id for name in names])
    motors = np.array([model.actuator(name).id for name in names])
    qi, vi = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
    if not np.array_equal(model.actuator_trnid[motors, 0], joints) or not np.allclose(model.actuator_gear[motors, 0], 1):
        raise ValueError("Expected one direct unit-gear motor per named joint.")

    q_knots, dq_knots, u_knots = load_reference(args.reference)
    t_knots = np.arange(len(q_knots)) * args.ref_dt
    steps = round(t_knots[-1] / dt)
    if steps < 1 or not np.isclose(steps * dt, t_knots[-1], rtol=0, atol=1e-9):
        raise ValueError("The trajectory duration must span an integer number of physics steps.")
    t = np.arange(steps + 1) * dt
    q_knots[:, 3:6] = np.unwrap(q_knots[:, 3:6], axis=0)
    q_ref = interpolate(t, t_knots, q_knots)
    dq_ref = interpolate(t, t_knots, dq_knots)
    u_ref = interpolate(t[:-1], t_knots, u_knots)
    q_raw = np.empty((len(t), model.nq))
    v_raw = np.empty((len(t), model.nv))
    u_sim = np.empty_like(u_ref)

    data.qpos[:3] = q_ref[0, :3]
    rot = Rotation.from_euler("xyz", q_ref[0, 3:6])
    data.qpos[3:7] = rot.as_quat()[[3, 0, 1, 2]]  # MuJoCo wxyz
    data.qpos[qi] = q_ref[0, 6:]
    data.qvel[:3] = dq_ref[0, :3]
    data.qvel[3:6] = body_rate_matrix(q_ref[0, 3:6]) @ dq_ref[0, 3:6]
    data.qvel[vi] = dq_ref[0, 6:]
    mujoco.mj_forward(model, data)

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
            q_raw[i], v_raw[i] = data.qpos, data.qvel
            # The controller belongs here. Baseline: feedforward joint torques.
            # The scene's motors enforce ctrlrange; the floor generates contact.
            data.ctrl[motors] = u_ref[i]
            mujoco.mj_step(model, data)
            u_sim[i] = data.qfrc_actuator[vi]
            if abs(data.time - t[i+1]) > 1e-8 or not np.isfinite(data.qpos).all():
                raise RuntimeError(f"Physics integration failed at t={t[i]:.4f} s.")
            if viewer is not None and i % stride == 0 and viewer.is_running():
                viewer.sync()
                time.sleep(max(0., start + data.time - time.perf_counter()))
        q_raw[-1], v_raw[-1] = data.qpos, data.qvel
        if viewer is not None and viewer.is_running():
            viewer.sync()

    # Preserve raw quaternions/body rates as well as optimizer-style coordinates.
    rpy = Rotation.from_quat(q_raw[:, [4, 5, 6, 3]]).as_euler("xyz")
    q_sim = np.column_stack((q_raw[:, :3], np.unwrap(rpy, axis=0), q_raw[:, qi]))
    rates = np.full_like(rpy, np.nan)
    for i, angles in enumerate(rpy):
        if abs(np.cos(angles[1])) > 1e-7:  # Euler rates undefined at gimbal lock
            rates[i] = np.linalg.solve(body_rate_matrix(angles), v_raw[i, 3:6])
    dq_sim = np.column_stack((v_raw[:, :3], rates, v_raw[:, vi]))
    return dict(t=t, t_u=t[:-1], q_sim=q_sim, dq_sim=dq_sim, u_sim=u_sim,
                q_ref=q_ref, dq_ref=dq_ref, u_ref=u_ref, qpos_mj=q_raw, qvel_mj=v_raw,
                t_knots=t_knots, u_knots=u_knots, joint_names=np.array(names),
                q_names=np.array([*BASE, *names]), dt_sim=dt, dt_ref=args.ref_dt)


def plot_comparisons(log, output):
    from matplotlib.figure import Figure

    def plot_grid(filename, t, ref, sim, labels, units, shape):
        fig = Figure(figsize=(11, 2.1 * shape[0]), layout="constrained")
        axes = fig.subplots(*shape, sharex=True)
        for j, ax in enumerate(axes.flat):
            ax.plot(t, ref[:, j], "--", color="black", lw=1.4, label="Reference")
            ax.plot(t, sim[:, j], color="tab:blue", lw=1, alpha=.85, label="Simulated")
            ax.set_title(f"{labels[j]} ({units[j]})")
            ax.grid(alpha=.2)
        axes.flat[0].legend(fontsize=8)
        fig.supxlabel("Time (s)")
        fig.savefig(output / filename, dpi=150)

    names = log["joint_names"]
    plot_grid("base_pose.png", log["t"], log["q_ref"][:, :6], log["q_sim"][:, :6],
              BASE, ["m"]*3 + ["rad"]*3, (2, 3))
    plot_grid("joint_angles.png", log["t"], log["q_ref"][:, 6:], log["q_sim"][:, 6:],
              names, ["rad"]*12, (4, 3))
    plot_grid("motor_torques.png", log["t_u"], log["u_ref"], log["u_sim"],
              names, ["N·m"]*12, (4, 3))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, default=SCENE)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--ref-dt", type=float, default=.02, help="Reference knot spacing in seconds")
    parser.add_argument("--leg-order", nargs=4, choices=LEGS, default=LEGS,
                        help="Leg block order in solution.npz (default: FL FR RL RR)")
    parser.add_argument("--output", type=Path, help="Default: simulation/ next to the reference")
    parser.add_argument("--headless", action="store_true", help="Skip viewer and run at full speed")
    args = parser.parse_args()
    if set(args.leg_order) != set(LEGS) or not np.isfinite(args.ref_dt) or args.ref_dt <= 0:
        parser.error("Supply four distinct legs and positive, finite --ref-dt.")
    output = args.output or args.reference.parent / "simulation"
    log = simulate(args)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "simulation_results.npz", **log)
    plot_comparisons(log, output)
    print(f"Simulated {len(log['t_u'])} steps at {log['dt_sim']:g} s.")
    print(f"Final base x: {log['q_sim'][-1,0]:.3f} m (reference {log['q_ref'][-1,0]:.3f} m)")
    print(f"Saved log and plots to {output.resolve()}")


if __name__ == "__main__":
    main()



