"""Fixed-step forward-jump trajectory optimization. See README.md for invocation."""

import argparse
import os
import tempfile
from pathlib import Path

import casadi as ca
import numpy as np
from model import JOINTS, LEGS, functions, load
from planar import warm_start

DT = 0.02


def stand(dyn, fk, m):
    q = np.r_[np.zeros(6), np.tile([0, 0.806, -1.802], 4)]
    rad = np.array([m.geom(s).size[0] for s in LEGS])
    gaps = fk(q)[0].full()[2] - rad
    if np.ptp(gaps) > 1e-7:
        raise ValueError("Asymmetric initial stance.")
    q[2] -= gaps.mean()
    zero = np.zeros(18)

    def required(f):
        return dyn(q, zero, zero, f).full().ravel()

    g = required(np.zeros(12))
    jz = np.column_stack([g - required(f) for f in np.eye(12)[2::3]])
    fz = np.linalg.lstsq(jz[:6], g[:6], rcond=None)[0]
    f = np.zeros(12)
    f[2::3] = fz
    if min(fz) <= 0 or np.max(abs(required(f)[:6])) > 1e-7:
        raise ValueError("Invalid static equilibrium.")
    return q, required(f)[6:], f, rad


def seed(q0, distance, dt, n):
    stance, rear, flight, landing = n
    k0, k1 = stance + rear, stance + rear + flight
    N = sum(n)
    q = np.tile(q0[:, None], (1, N + 1))
    launch_x, land_x = 0.10, distance - 0.12
    for k in range(N + 1):
        if k <= k0:
            s = k / k0
            q[0, k] = launch_x * s**5 - 0.07 * np.sin(np.pi * s) ** 2
            q[2, k] += 0.035 * s**5 - 0.09 * np.sin(np.pi * s) ** 2
        elif k <= k1:
            s = (k - k0) / flight
            q[0, k] = launch_x + (land_x - launch_x) * s
            q[2, k] += 0.035 + 0.5 * 9.81 * (dt * flight) ** 2 * s * (1 - s)
        else:
            s = (k - k1) / landing
            q[0, k] = land_x + (distance - land_x) * (1 - (1 - s) ** 3)
            q[2, k] += 0.035 * (1 - s) ** 3 - 0.075 * np.sin(np.pi * s) ** 2
    v = np.gradient(q, dt, axis=1)
    v[:, [0, -1]] = 0
    return q, v


def solve(m, model, speed, args):
    dyn, fk, sole_v = functions(m, model)
    q0, u0, f0, radii = stand(dyn, fk, m)
    counts = tuple(args.intervals)
    stance, rear, flight, _landing = counts
    N = sum(counts)
    dt = DT
    t = np.arange(N + 1) * dt
    takeoff = stance + rear
    touchdown = takeoff + flight
    qf = q0.copy()
    qf[0] = args.distance
    opt = ca.Opti()
    Q = opt.variable(18, N + 1)
    V = opt.variable(18, N + 1)
    U = opt.variable(
        12, N + 1
    )  # motor command knots; piecewise linear in the simulator
    F = opt.variable(12, N)  # interval mean world-frame GRF per foot
    opt.subject_to(Q[:, 0] == q0)
    opt.subject_to(Q[:, -1] == qf)
    opt.subject_to(V[:, 0] == 0)
    opt.subject_to(V[:, -1] == 0)
    opt.subject_to(U[:, 0] == u0)
    opt.subject_to(U[:, -1] == u0)

    def bounds(x, lo, hi):
        opt.subject_to(
            opt.bounded(ca.repmat(lo, 1, x.shape[1]), x, ca.repmat(hi, 1, x.shape[1]))
        )

    bounds(Q[6:, :], m.jnt_range[1:, 0], m.jnt_range[1:, 1])
    bounds(V[6:, :], -speed, speed)
    bounds(
        U,
        args.reserve * m.actuator_ctrlrange[:, 0],
        args.reserve * m.actuator_ctrlrange[:, 1],
    )
    bounds(Q[3:6, :], [-0.45, -0.95, -0.45], [0.45, 0.95, 0.45])
    opt.subject_to(Q[2, :] >= 0.12)
    qm = (Q[:, :-1] + Q[:, 1:]) / 2
    vm = (V[:, :-1] + V[:, 1:]) / 2
    acc = (V[:, 1:] - V[:, :-1]) / dt
    opt.subject_to(Q[:, 1:] - Q[:, :-1] == dt * vm)
    tau = dyn.map(N)(qm, vm, acc, F)
    opt.subject_to(tau[:6, :] / 100 == 0)
    opt.subject_to((tau[6:, :] - (U[:, :-1] + U[:, 1:]) / 2) / 30 == 0)
    pos, knees, clearance = fk.map(N + 1)(Q)
    sole = sole_v.map(N)(qm, vm)
    opt.subject_to(ca.vec(clearance) >= 0)
    opt.subject_to(ca.vec(knees) >= 0.08)
    # Each interval uses one contact mode. The boundary state is shared.
    weight = sum(m.body_mass) * (-m.opt.gravity[2])
    for i, leg in enumerate(LEGS):
        lift = stance if leg.startswith("F") else takeoff
        z = pos[2, i::4] - radii[i]
        # Endpoints already have z=0 through q0,qf. Avoid duplicate rows.
        opt.subject_to(z[1 : lift + 1] == 0)
        opt.subject_to(z[touchdown:N] == 0)
        swing = np.arange(1, touchdown - lift) / (touchdown - lift)
        opt.subject_to(
            z[lift + 1 : touchdown] >= ca.DM(0.012 * np.sin(np.pi * swing) ** 2).T
        )
        opt.subject_to(F[3 * i : 3 * i + 3, lift:touchdown] == 0)
        for phase in (slice(0, lift), slice(touchdown, N)):
            # Pure rolling of a sphere on a plane, applied to its material point.
            opt.subject_to(sole[3 * i : 3 * i + 2, phase] == 0)
            fx, fy, fz = [F[3 * i + j, phase] for j in range(3)]
            opt.subject_to(opt.bounded(0, fz, 3 * weight))
            # Inscribed octagon inside the circular friction cone.
            mu = float(m.geom(leg).friction[0])
            for theta in np.arange(8) * np.pi / 4:
                opt.subject_to(
                    np.cos(theta) * fx + np.sin(theta) * fy
                    <= mu * np.cos(np.pi / 8) * fz
                )
    cost = (
        ca.sumsqr(Q[6:, :] - ca.repmat(q0[6:], 1, N + 1))
        + ca.sumsqr(V)
        + 0.01 * ca.sumsqr(U)
        + 0.001 * ca.sumsqr(F)
        + 0.02 * ca.sumsqr(U[:, 1:] - U[:, :-1])
    )
    # Penalize incoming foot speed to reduce the landing impulse.
    cost += 10 * ca.sumsqr(sole_v(Q[:, touchdown], V[:, touchdown]))
    if args.cold_start:
        qg, vg = seed(q0, args.distance, dt, counts)
        ug = np.tile(u0[:, None], (1, N + 1))
        fg = np.tile(f0[:, None], (1, N))
        fg[:6, stance:takeoff] = 0
        fg[:, takeoff:touchdown] = 0
    else:
        qg, vg, ug, fg = warm_start(
            dyn, fk, sole_v, q0, u0, f0, m, speed, radii, args, dt, seed
        )
    # Select a smooth 3-D forward jump in a neighborhood of the sagittal solution.
    if not args.cold_start:
        cost += (
            20 * ca.sumsqr(Q - qg)
            + 5 * ca.sumsqr(V - vg)
            + 0.08 * ca.sumsqr(U - ug)
            + 0.01 * ca.sumsqr(F - fg)
        )
    opt.minimize(dt * cost)
    for var, guess in zip((Q, V, U, F), (qg, vg, ug, fg)):
        opt.set_initial(var, guess)
    opt.solver(
        "ipopt",
        {"print_time": False},
        {
            "max_iter": args.max_iter,
            "print_level": args.verbose,
            "tol": 3e-6,
            "acceptable_tol": 1e-5,
            "bound_relax_factor": 1e-9,
            "mu_strategy": "adaptive",
            "acceptable_constr_viol_tol": 3e-7,
            "acceptable_iter": 4,
            "fixed_variable_treatment": "make_parameter",
        },
    )
    sol = opt.solve()
    q, v, u, force = [sol.value(x) for x in (Q, V, U, F)]
    g = sol.value(opt.g)
    violation = max(0, np.max(sol.value(opt.lbg) - g), np.max(g - sol.value(opt.ubg)))
    if violation > 5e-5 or not all(np.isfinite(x).all() for x in (q, v, u, force)):
        raise RuntimeError(f"Invalid solution: maximum NLP violation {violation:g}")
    # Older scripts expect one column per state. f[:,k] is the interval
    # force, held until t[k+1]. Last sample is the terminal static support.
    result = {
        "q": q,
        "v": v,
        "tau": np.vstack([np.zeros((6, N + 1)), u]),
        "f": np.c_[force, f0],
        "f_interval": force,
        "t": t,
        "dt": dt,
        "joint_names": JOINTS,
        "foot_names": LEGS,
        "distance": args.distance,
        "takeoff_t": t[takeoff],
        "touchdown_t": t[touchdown],
        "contact_intervals": counts,
        "torque_fraction": args.reserve,
        "velocity_limit": speed,
        "angle_range": m.jnt_range[1:].copy(),
        "motor_range": m.actuator_ctrlrange.copy(),
        "solver_status": sol.stats()["return_status"],
        "iterations": sol.stats()["iter_count"],
        "max_constraint_violation": violation,
        "base_coordinates": "world xyz, roll pitch yaw; v = dq/dt",
    }
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    repo = Path(__file__).resolve().parents[2]
    p.add_argument(
        "--model-dir",
        type=Path,
        default=repo / "models/robot-description/src/go2_description/go2",
    )
    p.add_argument(
        "--initial-reference",
        type=Path,
        help="Previously solved fixed-step NPZ used to initialize a new target.",
    )
    p.add_argument("--xml", default="go2.xml")
    p.add_argument("--distance", type=float, default=0.45)
    p.add_argument(
        "--intervals",
        type=int,
        nargs=4,
        default=[22, 5, 12, 22],
        metavar=("STANCE", "REAR", "FLIGHT", "LAND"),
    )
    p.add_argument(
        "--reserve",
        type=float,
        default=0.95,
        help="Fraction of MJCF motor range available to feedforward",
    )
    p.add_argument(
        "--output",
        type=Path,
        help="Default: data/trajectories/forward-jump-fixed-<distance>m/solution.npz",
    )
    p.add_argument(
        "--cold-start",
        action="store_true",
        help="Solve the full 3-D NLP directly without a sagittal initialization.",
    )
    p.add_argument("--verbose", type=int, default=3)
    p.add_argument("--max-iter", type=int, default=1000)
    args = p.parse_args()
    if (
        not np.isfinite(args.distance)
        or args.distance <= 0
        or not 0 < args.reserve <= 1
        or min(args.intervals) < 2
    ):
        p.error("Invalid distance, interval count or torque fraction")
    if args.output is None:
        args.output = (
            repo
            / f"data/trajectories/forward-jump-fixed-{args.distance:g}m/solution.npz"
        )
    m, model, speed = load(args.model_dir, args.xml)
    result = solve(m, model, speed, args)
    from replay import audit_reference

    result.update(audit_reference(result, args.model_dir / "scene.xml"))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(
        dir=args.output.parent, suffix=".npz", delete=False
    ) as tmp:
        np.savez_compressed(tmp, **result)
    os.replace(tmp.name, args.output)
    print(
        "Saved",
        args.output,
        "max constraint violation",
        result["max_constraint_violation"],
    )


if __name__ == "__main__":
    main()
