"""Read the local MJCF and URDF, construct the optimizer's inertial model and audit it."""

import warnings
import xml.etree.ElementTree as ET
from pathlib import Path

import casadi as ca
import mujoco as mj
import numpy as np
import pinocchio as pin
from scipy.spatial.transform import Rotation

from go2_names import JOINTS, LEGS, LINKS


def quat_matrix(wxyz):
    return Rotation.from_quat(np.roll(wxyz, -1)).as_matrix()


def mj_model(xml):
    # All moving links in this specific robot have explicit inertias. Keep all
    # collision geometry; visual OBJ meshes are unnecessary for numerical work.
    root = ET.parse(xml).getroot()
    for parent in root.iter():
        for node in list(parent):
            if node.tag == "mesh" or (
                node.tag == "geom" and node.get("class") == "visual"
            ):
                parent.remove(node)
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def pin_model(root):
    floating = pin.JointModelComposite(2)
    floating.addJoint(pin.JointModelTranslation())
    floating.addJoint(pin.JointModelSphericalZYX())
    return pin.buildModelFromXML(ET.tostring(root, encoding="unicode"), floating)


def numbers(x):
    return " ".join(format(float(v), ".16g") for v in x)


def load(directory, xml_name="go2.xml", export_urdf=None):
    directory = Path(directory)
    m = mj_model(directory / xml_name)
    if (m.nq, m.nv, m.nu) != (19, 18, 12) or m.jnt_type[0] != mj.mjtJoint.mjJNT_FREE:
        raise ValueError("Expected a free base and 12 Go2 motors.")
    joint_ids = np.array([m.joint(name).id for name in JOINTS])
    motor_ids = np.array([m.actuator(name).id for name in LINKS[1:]])
    # The state archive follows the documented FL, FR, RL, RR order.
    np.testing.assert_array_equal(m.jnt_qposadr[joint_ids], np.arange(7, 19))
    np.testing.assert_array_equal(m.jnt_dofadr[joint_ids], np.arange(6, 18))
    np.testing.assert_array_equal(motor_ids, np.arange(12))
    np.testing.assert_array_equal(m.actuator_trnid[motor_ids, 0], joint_ids)
    np.testing.assert_allclose(m.actuator_gear[motor_ids, 0], 1)
    for leg in LEGS:
        assert m.geom(leg).type.item() == mj.mjtGeom.mjGEOM_SPHERE
    # Use URDF joint tree. Replace link inertias with MJCF values expressed
    # in link axes; both original URDFs are left untouched on disk.
    root = ET.parse(directory / "go2.urdf").getroot()
    extra = ET.parse(directory / "go2_EEs.urdf").getroot()
    for tree in (root, extra):
        total = sum(float(n.get("value")) for n in tree.findall("link/inertial/mass"))
        print(f"{tree.get('name')}: source URDF mass {total:.6f} kg")
    print(f"MJCF mass {sum(m.body_mass):.6f} kg")
    for name in LINKS:
        body = m.body(name)
        link = root.find(f"link[@name='{name}']")
        inertia = link.find("inertial")
        R = quat_matrix(body.iquat)
        tensor = R @ np.diag(body.inertia) @ R.T
        inertia.find("origin").attrib.update(xyz=numbers(body.ipos), rpy="0 0 0")
        inertia.find("mass").set("value", str(body.mass.item()))
        inertia.find("inertia").attrib.update(
            {
                key: str(tensor[i, j])
                for key, i, j in (
                    ("ixx", 0, 0),
                    ("ixy", 0, 1),
                    ("ixz", 0, 2),
                    ("iyy", 1, 1),
                    ("iyz", 1, 2),
                    ("izz", 2, 2),
                )
            }
        )
    # Rebuild all physics collision primitives directly in link coordinates.
    # The raw URDF also has cylinder and box discrepancies outside the feet.
    for name in LINKS:
        link = root.find(f"link[@name='{name}']")
        for elem in list(link):
            if elem.tag in ("collision", "visual"):
                link.remove(elem)
        for g in np.flatnonzero(m.geom_bodyid == m.body(name).id):
            if not (m.geom_contype[g] or m.geom_conaffinity[g]):
                continue
            col = ET.SubElement(link, "collision")
            # At +/-90 deg pitch the equivalent RPY triples are nonunique.
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore", message="Gimbal lock detected.*", category=UserWarning
                )
                rpy = Rotation.from_matrix(quat_matrix(m.geom_quat[g])).as_euler("xyz")
            ET.SubElement(col, "origin", xyz=numbers(m.geom_pos[g]), rpy=numbers(rpy))
            geom = ET.SubElement(col, "geometry")
            size = m.geom_size[g]
            kind = m.geom_type[g]
            if kind == mj.mjtGeom.mjGEOM_SPHERE:
                ET.SubElement(geom, "sphere", radius=str(size[0]))
            elif kind == mj.mjtGeom.mjGEOM_BOX:
                ET.SubElement(geom, "box", size=numbers(2 * size))
            elif kind == mj.mjtGeom.mjGEOM_CYLINDER:
                ET.SubElement(
                    geom, "cylinder", radius=str(size[0]), length=str(2 * size[1])
                )
            else:
                raise ValueError(f"Unsupported collision primitive on {name}: {kind}")
    for leg in LEGS:
        geom = m.geom(leg)
        foot_frame = leg + "_foot"
        ET.SubElement(root, "link", name=foot_frame)
        fixed = ET.SubElement(root, "joint", name=foot_frame + "_fixed", type="fixed")
        ET.SubElement(fixed, "parent", link=leg + "_calf")
        ET.SubElement(fixed, "child", link=foot_frame)
        ET.SubElement(fixed, "origin", xyz=numbers(m.body(foot_frame).pos), rpy="0 0 0")
        ee_sphere = extra.find(f"link[@name='{leg}_FOOT']/collision/geometry/sphere")
        np.testing.assert_allclose(float(ee_sphere.get("radius")), geom.size[0])
        ee = extra.find(f"joint[@name='{leg}_FOOT_joint']/origin")
        off = extra.find(f"link[@name='{leg}_FOOT']/collision/origin")
        np.testing.assert_allclose(
            np.fromstring(ee.get("xyz"), sep=" ")
            + np.fromstring(off.get("xyz"), sep=" "),
            geom.pos,
        )
    speed = []
    for name, link in zip(JOINTS, LINKS[1:]):
        j = root.find(f"joint[@name='{name}']")
        k = next(
            j for j in extra.findall("joint") if j.find("child").get("link") == link
        )
        jm = m.joint(name)
        for source in (j, k):
            lim = source.find("limit")
            np.testing.assert_allclose(
                [float(lim.get("lower")), float(lim.get("upper"))], jm.range, atol=1e-6
            )
            np.testing.assert_allclose(
                float(lim.get("effort")), m.actuator(link).ctrlrange[1], atol=1e-6
            )
            np.testing.assert_allclose(
                np.fromstring(source.find("axis").get("xyz"), sep=" "), jm.axis
            )
            np.testing.assert_allclose(
                np.fromstring(source.find("origin").get("xyz"), sep=" "),
                m.body(link).pos,
            )
        speed.append(min(float(s.find("limit").get("velocity")) for s in (j, k)))
    if export_urdf:
        ET.indent(root)
        ET.ElementTree(root).write(export_urdf, encoding="utf-8", xml_declaration=True)
    model = pin_model(root)
    assert list(model.names)[2:] == JOINTS
    return m, model, np.asarray(speed)


def rot(axis, angle):
    a = ca.DM(axis)
    K = ca.skew(a)
    return ca.DM.eye(3) + ca.sin(angle) * K + (1 - ca.cos(angle)) * (K @ K)


def functions(m, model):
    """CasADi world-coordinate inverse dynamics, verified against Pinocchio.
    Uses cpin.rnea if the optional Python bindings are available. RPY is the
    external convention. Pinocchio's spherical ZYX joint uses reversed rows.
    """
    q, v, a = [ca.SX.sym(name, 18) for name in ("q", "v", "a")]
    f = ca.SX.sym("f", 12)
    R = rot([0, 0, 1], q[5]) @ rot([0, 1, 0], q[4]) @ rot([1, 0, 0], q[3])
    Y = rot([0, 0, 1], q[5])
    W = ca.horzcat(Y @ rot([0, 1, 0], q[4])[:, 0], Y[:, 1], ca.DM([0, 0, 1]))
    w = W @ v[3:6]
    tree = {"base_link": (q[:3], R, w)}
    centers, knees, rolling = [], [], []
    required = ca.SX.zeros(18)
    for i, name in enumerate(LINKS):
        b = m.body(name)
        if i:
            origin, parent_R, parent_w = tree[m.body(int(b.parentid.item())).name]
            axis = m.joint(name + "_joint").axis
            point = origin + parent_R @ b.pos
            orient = parent_R @ rot(axis, q[5 + i])
            omega = parent_w + parent_R @ axis * v[5 + i]
            tree[name] = point, orient, omega
        point, orient, omega = tree[name]
        com = point + orient @ b.ipos
        J = ca.jacobian(com, q)
        Jw = ca.jacobian(omega, v)
        acc = J @ a + ca.jtimes(J @ v, q, v)
        alpha = Jw @ a + ca.jtimes(omega, q, v)
        I = (
            orient
            @ quat_matrix(b.iquat)
            @ ca.diag(b.inertia)
            @ quat_matrix(b.iquat).T
            @ orient.T
        )
        required += J.T @ (b.mass.item() * (acc - m.opt.gravity)) + Jw.T @ (
            I @ alpha + ca.cross(omega, I @ omega)
        )
        if name.endswith("calf"):
            g = m.geom(name[:2])
            center = point + orient @ g.pos
            # Velocity Jacobian of the material point instantaneously at the sole.
            Jsole = ca.jacobian(center, q) + ca.skew(ca.DM([0, 0, g.size[0]])) @ Jw
            centers.append(center)
            knees.append(point[2])
            rolling.append(Jsole)
    perm = list(range(3)) + [5, 4, 3] + list(range(6, 18))
    try:
        import pinocchio.casadi as cpin
    except ImportError:
        print(
            "Pinocchio-CasADi bindings unavailable: using audited symbolic Newton-Euler."
        )
    else:
        cm = cpin.Model(model)
        required = cpin.rnea(cm, cm.createData(), q[perm], v[perm], a[perm])[perm]
    rigid = ca.Function("rigid", [q, v, a], [required])
    Jall = ca.vertcat(*rolling)
    required -= Jall.T @ f
    # MuJoCo armature and damping are exact here. Coulomb friction is smoothed at rest.
    required[6:] += (
        m.dof_armature[6:] * a[6:]
        + m.dof_damping[6:] * v[6:]
        + m.dof_frictionloss[6:] * ca.tanh(v[6:] / 0.1)
    )
    # For each primitive, compute the lowest point after rotating it to world.
    # Keep front feet away from rear hip cylinders during the tucked flight.
    clearance = []
    feet_ids = [m.geom(leg).id for leg in LEGS]
    for g in range(m.ngeom):
        if g in feet_ids or not (m.geom_contype[g] or m.geom_conaffinity[g]):
            continue
        name = m.body(m.geom_bodyid[g]).name
        origin, orient, _ = tree[name]
        center = origin + orient @ m.geom_pos[g]
        basis = orient @ quat_matrix(m.geom_quat[g])
        size = m.geom_size[g]
        if m.geom_type[g] == mj.mjtGeom.mjGEOM_SPHERE:
            extent = size[0]
        elif m.geom_type[g] == mj.mjtGeom.mjGEOM_BOX:
            extent = ca.sqrt(basis[2, :] ** 2 + 1e-12) @ size
        elif m.geom_type[g] == mj.mjtGeom.mjGEOM_CYLINDER:
            extent = size[0] * ca.sqrt(
                basis[2, 0] ** 2 + basis[2, 1] ** 2 + 1e-12
            ) + size[1] * ca.sqrt(basis[2, 2] ** 2 + 1e-12)
        else:
            raise ValueError(f"Unsupported ground clearance for {name}")
        clearance.append(center[2] - extent - 0.002)
        if name in ("RL_hip", "RR_hip"):
            front = 0 if name == "RL_hip" else 1
            radius = (
                np.hypot(size[0], size[1]) + m.geom_size[feet_ids[front], 0] + 0.004
            )
            clearance.append(
                (ca.sumsqr(centers[front] - center) - radius**2) / (2 * radius)
            )
    fk = ca.Function(
        "feet", [q], [ca.horzcat(*centers), ca.vertcat(*knees), ca.vertcat(*clearance)]
    )
    sole_v = ca.Function("sole_v", [q, v], [Jall @ v])
    dyn = ca.Function("balance", [q, v, a, f], [required])
    rng = np.random.default_rng(635)
    data = model.createData()
    md = mj.MjData(m)
    worst = [0.0, 0.0, 0.0, 0.0]
    for _ in range(8):
        qq, vv, aa = rng.uniform(-0.35, 0.35, (3, 18))
        pp = qq[perm]
        pin.framesForwardKinematics(model, data, pp)
        tau = pin.rnea(model, data, pp, vv[perm], aa[perm])[perm]
        worst[0] = max(worst[0], max(abs(tau - rigid(qq, vv, aa).full().ravel())))
        md.qpos[:3] = qq[:3]
        md.qpos[3:7] = np.roll(Rotation.from_euler("xyz", qq[3:6]).as_quat(), 1)
        md.qpos[7:] = qq[6:]
        mj.mj_forward(m, md)
        feet = fk(qq)[0].full()
        for i, leg in enumerate(LEGS):
            tr = data.oMf[model.getFrameId(leg + "_calf")]
            pc = tr.translation + tr.rotation @ m.geom(leg).pos
            worst[1] = max(
                worst[1],
                max(abs(pc - feet[:, i])),
                max(abs(pc - md.geom_xpos[m.geom(leg).id])),
            )
        # Cross-engine generalized inertia in the same velocity coordinates.
        mass = np.zeros((18, 18))
        try:
            mj.mj_fullM(m, md, mass)
        except TypeError:
            mj.mj_fullM(m, mass, md.qM)
        roll, pitch = qq[3:5]
        transform = np.eye(18)
        transform[3:6, 3:6] = [
            [1, 0, -np.sin(pitch)],
            [0, np.cos(roll), np.sin(roll) * np.cos(pitch)],
            [0, -np.sin(roll), np.cos(roll) * np.cos(pitch)],
        ]
        pm = pin.crba(model, data, pp)[np.ix_(perm, perm)]
        worst[2] = max(
            worst[2],
            np.max(abs(transform.T @ mass @ transform - pm - np.diag(m.dof_armature))),
        )
        # MuJoCo RNEA bypasses contact and passive friction. Transform the
        # coordinate acceleration, including the Euler-rate map time derivative.
        sr, cr, sp, cp = np.sin(roll), np.cos(roll), np.sin(pitch), np.cos(pitch)
        rd, pd = vv[3:5]
        dW = np.array(
            [
                [0, 0, -cp * pd],
                [0, -sr * rd, cr * rd * cp - sr * sp * pd],
                [0, -cr * rd, -sr * rd * cp - cr * sp * pd],
            ]
        )
        md.qvel[:] = transform @ vv
        mj.mj_forward(m, md)
        md.qacc[:] = transform @ aa
        md.qacc[3:6] += dW @ vv[3:6]
        engine_tau = np.empty(18)
        mj.mj_rne(m, md, 1, engine_tau)
        worst[3] = max(worst[3], max(abs(transform.T @ engine_tau - tau)))
    print("Max symbolic ID, foot FK, mass matrix, and MuJoCo ID discrepancies:", worst)
    if max(worst) > 1e-7:
        raise ValueError("Cross-engine model audit failed.")
    return dyn, fk, sole_v


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2]
        / "models/robot-description/src/go2_description/go2",
    )
    parser.add_argument("--xml", default="go2.xml")
    parser.add_argument("--export-urdf", type=Path)
    options = parser.parse_args()
    mjcf, matched, _ = load(options.model_dir, options.xml, options.export_urdf)
    functions(mjcf, matched)
