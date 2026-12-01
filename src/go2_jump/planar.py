"""Sagittal projection used only to initialize the full 18-DOF solve."""

import casadi as ca
import numpy as np
from model import JOINTS


def warm_start(dyn, fk, sole, q0, u0, f0, m, speed, radii, args, dt, seed):
    counts = args.intervals
    stance_end, rear_steps, flight_steps, _landing_steps = counts
    N = sum(counts)
    takeoff = stance_end + rear_steps
    touchdown = takeoff + flight_steps
    state = [0, 2, 4, 7, 8, 13, 14]
    state_map = np.zeros((18, 7))
    for i, j in enumerate(state):
        state_map[j, i] = 1
    state_map[10:12, 3:5] = np.eye(2)
    state_map[16:18, 5:] = np.eye(2)
    force_map = np.zeros((12, 4))
    for i in range(4):
        j = (i // 2) * 2
        force_map[3 * i, j] = 1
        force_map[3 * i + 2, j + 1] = 1
    inputs = [
        ca.SX.sym(name, n) for name, n in [("q", 7), ("v", 7), ("a", 7), ("f", 4)]
    ]
    q, v, a, f = inputs
    balance = ca.Function(
        "pdyn",
        inputs,
        [state_map.T @ dyn(state_map @ q, state_map @ v, state_map @ a, force_map @ f)],
    )
    pos, knee, clearance = fk(state_map @ q)
    geo = ca.Function("pgeo", [q], [pos[2, [0, 2]].T, knee[[0, 2]], clearance])
    roll = ca.Function("proll", [q, v], [sole(state_map @ q, state_map @ v)[[0, 6]]])
    opt = ca.Opti()
    Q = opt.variable(7, N + 1)
    V = opt.variable(7, N + 1)
    U = opt.variable(4, N + 1)
    F = opt.variable(4, N)
    dist = opt.parameter()
    final = ca.DM(q0[state]) + ca.vertcat(dist, ca.DM.zeros(6))
    opt.subject_to(Q[:, 0] == q0[state])
    opt.subject_to(Q[:, -1] == final)
    opt.subject_to(V[:, 0] == 0)
    opt.subject_to(V[:, -1] == 0)
    actuated = [1, 2, 7, 8]
    opt.subject_to(U[:, 0] == u0[actuated])
    opt.subject_to(U[:, -1] == u0[actuated])
    for j, idx in enumerate(actuated):
        opt.subject_to(
            opt.bounded(m.jnt_range[idx + 1, 0], Q[3 + j, :], m.jnt_range[idx + 1, 1])
        )
        opt.subject_to(opt.bounded(-speed[idx], V[3 + j, :], speed[idx]))
        lim = m.actuator_ctrlrange[idx] * args.reserve
        opt.subject_to(opt.bounded(lim[0], U[j, :], lim[1]))
    opt.subject_to(opt.bounded(-0.95, Q[2, :], 0.95))
    opt.subject_to(Q[1, :] >= 0.12)
    vm = (V[:, 1:] + V[:, :-1]) / 2
    qm = (Q[:, 1:] + Q[:, :-1]) / 2
    opt.subject_to(Q[:, 1:] - Q[:, :-1] == dt * vm)
    req = balance.map(N)(qm, vm, (V[:, 1:] - V[:, :-1]) / dt, F)
    opt.subject_to(req[:3, :] / 100 == 0)
    opt.subject_to((req[3:, :] - U[:, 1:] - U[:, :-1]) / 30 == 0)
    pos, knee, clearance = geo.map(N + 1)(Q)
    sv = roll.map(N)(qm, vm)
    opt.subject_to(ca.vec(clearance) >= 0)
    opt.subject_to(ca.vec(knee) >= 0.08)
    for j, lift in enumerate((stance_end, takeoff)):
        z = pos[j, :] - radii[2 * j]
        opt.subject_to(z[1 : lift + 1] == 0)
        opt.subject_to(z[touchdown:N] == 0)
        swing = np.arange(1, touchdown - lift) / (touchdown - lift)
        opt.subject_to(
            z[lift + 1 : touchdown] >= ca.DM(0.012 * np.sin(np.pi * swing) ** 2).T
        )
        opt.subject_to(F[2 * j : 2 * j + 2, lift:touchdown] == 0)
        for phase in (slice(0, lift), slice(touchdown, N)):
            opt.subject_to(sv[j, phase] == 0)
            tang, norm = F[2 * j, phase], F[2 * j + 1, phase]
            opt.subject_to(
                opt.bounded(0, norm, 3 * sum(m.body_mass) * (-m.opt.gravity[2]))
            )
            mu = m.geom(("FL", "RL")[j]).friction[0] * np.cos(np.pi / 8)
            opt.subject_to((tang - mu * norm) / 100 <= 0)
            opt.subject_to((-tang - mu * norm) / 100 <= 0)
    cost = (
        ca.sumsqr(V)
        + 0.01 * ca.sumsqr(U)
        + 0.001 * ca.sumsqr(F)
        + 0.02 * ca.sumsqr(U[:, 1:] - U[:, :-1])
        + ca.sumsqr(Q[3:, :] - ca.repmat(q0[state[3:]], 1, N + 1))
    )
    opt.minimize(cost * dt)
    qg, vg = seed(q0, args.distance, dt, counts)
    opt.set_initial(Q, qg[state])
    opt.set_initial(V, vg[state])
    opt.set_initial(U, np.tile(u0[actuated, None], (1, N + 1)))
    fg = np.tile(f0[[0, 2, 6, 8], None], (1, N))
    fg[:, takeoff:touchdown] = 0
    fg[:2, stance_end:takeoff] = 0
    opt.set_initial(F, fg)
    if getattr(args, "initial_reference", None):
        # Preserve the timing of each contact-mode transition as the mesh changes.
        with np.load(args.initial_reference, allow_pickle=False) as old:
            if not np.array_equal(old["joint_names"], JOINTS):
                raise ValueError("Unexpected seed joint order.")
            target_edges = np.r_[0, np.cumsum(counts)]
            source_edges = np.r_[0, np.cumsum(old["contact_intervals"])]
            index = np.interp(np.arange(N + 1), target_edges, source_edges)
            mid = np.interp(np.arange(N) + 0.5, target_edges, source_edges) - 0.5

            def sample(values, x):
                return np.vstack(
                    [np.interp(x, np.arange(len(row)), row) for row in values]
                )

            qg = sample(old["q"][state], index)
            qg[0] *= args.distance / float(old["distance"])
            opt.set_initial(Q, qg)
            opt.set_initial(V, sample(old["v"][state], index))
            opt.set_initial(U, sample(old["tau"][np.array(actuated) + 6], index))
            opt.set_initial(F, sample(old["f_interval"][[0, 2, 6, 8]], mid))
    opt.set_value(dist, args.distance)
    opt.solver(
        "ipopt",
        {"print_time": False},
        {"max_iter": 500, "print_level": 0, "tol": 1e-5, "mu_strategy": "adaptive"},
    )
    sol = opt.solve()
    print("Sagittal initialization converged", sol.stats()["iter_count"], flush=True)
    joint_torques = np.tile(u0[:, None], (1, N + 1))
    planar_torques = sol.value(U)
    for i in range(4):
        joint_torques[i * 3 + 1 : i * 3 + 3] = planar_torques[
            (i // 2) * 2 : (i // 2) * 2 + 2
        ]
    return (
        state_map @ sol.value(Q),
        state_map @ sol.value(V),
        joint_torques,
        force_map @ sol.value(F),
    )
