
from pathlib import Path
import mujoco
import mujoco.viewer
import numpy as np


# Directory containing this Python script
BASE_DIR = Path(__file__).resolve().parent

# Directory containing the Go2 robot model
GO2_DIR = (
    BASE_DIR
    / "robot-description"
    / "src"
    / "go2_description"
    / "go2"
)

# path to mujoco xml
xml_path = GO2_DIR / "go2.xml"

if not xml_path.is_file():
    raise FileNotFoundError(f"XML file not found: {xml_path}")

model = mujoco.MjModel.from_xml_path(str(xml_path))
data = mujoco.MjData(model)

print("Go2 MuJoCo model loaded successfully!")

# import sys; sys.exit()

# Use the home configuration, if available
home_id = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_KEY, "home"
)
if home_id >= 0:
    mujoco.mj_resetDataKeyframe(model, data, home_id)

mujoco.mj_forward(model, data)

print("\n=== MODEL INFORMATION ===")
print(f"Bodies (including world): {model.nbody}")
print(f"Joints: {model.njnt}")
print(f"Position coordinates (nq): {model.nq}")
print(f"Velocity DoF (nv): {model.nv}")
print(f"Actuators: {model.nu}")
print(f"Sites: {model.nsite}")

print("\n=== BODY FRAMES ===")
for i in range(model.nbody):
    name = mujoco.mj_id2name(
        model, mujoco.mjtObj.mjOBJ_BODY, i
    )
    parent_id = model.body_parentid[i]

    print(f"\nBody {i}: {name}")
    print(f"  Parent ID: {parent_id}")
    print(f"  Local position: {model.body_pos[i]}")
    print(f"  World position: {data.xpos[i]}")
    print(f"  World rotation:\n{data.xmat[i].reshape(3, 3)}")

print("\n=== JOINTS ===")
for i in range(model.njnt):
    name = mujoco.mj_id2name(
        model, mujoco.mjtObj.mjOBJ_JOINT, i
    )
    body_id = model.jnt_bodyid[i]

    print(f"\nJoint {i}: {name}")
    print(f"  Body: {model.body(body_id).name}")
    print(f"  Joint type: {model.jnt_type[i]}")
    print(f"  Local position: {model.jnt_pos[i]}")
    print(f"  Local axis: {model.jnt_axis[i]}")
    print(f"  qpos address: {model.jnt_qposadr[i]}")
    print(f"  qvel address: {model.jnt_dofadr[i]}")

print("\n=== JOINT-TO-JOINT DISTANCES ===")

pairs = [
    ("FL_hip", "FR_hip"),
    ("FL_hip", "RL_hip"),
    ("FL_hip", "FL_thigh"),
    ("FL_thigh", "FL_calf"),
    ("FL_calf", "FL_foot"),
]

for a, b in pairs:
    p_a = data.xpos[model.body(a).id]
    p_b = data.xpos[model.body(b).id]

    distance = np.linalg.norm(p_b - p_a)

    print(f"{a} -> {b}: {distance:.4f} m")


# mujoco.viewer.launch(model, data)