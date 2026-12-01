# MAE 435 · Go2 jump control experiments
This folder contains the Python analysis, references and results for *PD-Based closed-Loop Trajectory Tracking Control for Quadruped Jumping*. It can be extracted under the project repository as a self-contained folder.

## Reproduce the simulations and plots
From the extracted folder, with Python 3.12 in a virtual environment, run:

```shell
python -m pip install -r requirements.txt
python experiments.py
python figures.py
```

The experiments start from the supplied fixed-step optimizer solutions and integrate the robot in MuJoCo. Rerunning replaces the generated logs and tables in `data/`. The figures script uses the resulting logs and writes figure PNGs to `figs/`.

To view a live physics simulation from this folder, use:

```shell
python replay.py data/reference_045.npz --scene model/scene.xml --viewer --speed 0.25 --kp 40 --kd 2 --output data/viewer_run.npz
```

To render the report video or the synchronized comparison GIF, install FFmpeg on your PATH and run:

```shell
python render_jump.py
python render_comparison.py
```

The media scripts need working OpenGL and the supplied Go2 visual meshes. On a headless Linux computer they request EGL. The experiments can use the original collision and inertial model without loading the visual meshes.

## Simulation Results & Comparison

### Forward Jump Simulation

Unitree Go2 forward jump simulation in MuJoCo with
closed-loop PD tracking and feedforward torque.

**Playback speed:** 0.25× (slow motion)


https://github.com/user-attachments/assets/ff609dea-5d63-4038-8459-96cc414e0678


### Controller Performance Comparison

<p align="center">
  <img src="./simulation-results/go2-forward-jump-comparison-0.25x.gif" width="800">
</p>


## Files and units
- `data/reference_045.npz` and `data/reference_065.npz` contain optimized knot values, limits and phase information. Record spacing is 0.02 s.
- `data/pd.npz`, `data/open.npz`, `data/lowD.npz` and `data/highD.npz` hold the 0.45 m simulations. The last two use derivative gain 1 or 4 with proportional gain 40.
- `data/long.npz` and `data/long_highD.npz` contain the 0.65 m simulations at derivative gains 2 and 4.
- `data/pulse.npz`, `data/noise.npz` and `data/both.npz` store the 0.45 m disturbance trials. For noisy conditions, the full saved history uses seed 0. The CSV includes every seed.
- `data/results.csv` records all 27 nonlinear trials. Scored joint RMS errors end at the reference endpoint. Contact and saturation times include the extra 0.4 s hold. `data/linear.json` contains the clamped front-left thigh inertia, poles and step metrics.
- In each rollout: `t`, `qpos_mj` and `qvel_mj` are state times, configuration and velocity. Configuration is world XYZ, quaternion (w,x,y,z), then 12 joint angles. Velocity contains six base components followed by 12 joint rates. `q_ref` uses world XYZ and roll/pitch/yaw before the 12 joint angles. Compare joints by their stored names. Torques `u_ff`, `u_cmd` and `u_sim` use the interval time vector `t_u`. They are planned, requested and realized motor torques in N·m. Each state log includes the endpoint, which gives it one extra row.
- `grf_world` stores the XYZ ground reaction force in N for each foot. Foot order is FL, FR, RL, RR. Each leg's joint order is hip, thigh, calf. Positions are in m or rad, rates in m/s or rad/s and time in s.
- `figs/` contains the final figures. `previous.png` is the author's previous trajectory montage.

## Optional trajectory optimization
The report experiments reuse the two solved references, so the optimizer is optional. Its source and the two original URDF files are included for inspection. To solve again, install `casadi` and `pin` (Pinocchio). Run these from this folder:

```shell
python optimizer/optimize.py --model-dir model --output data/new_045.npz
python optimizer/optimize.py --model-dir model --distance 0.65 --intervals 24 4 14 24 --initial-reference data/seed_065.npz --output data/new_065.npz
```

The Go2 meshes are distributed with the Unitree BSD-3-Clause notice in `model/LICENSE` and originate from the [MuJoCo Menagerie Go2 model](https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_go2). The scene and robot descriptions used for dynamics are the project files.

Project repository: https://github.com/jaeykimusa/jumping-in-mujoco
