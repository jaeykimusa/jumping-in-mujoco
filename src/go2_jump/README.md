# Fixed-step Go2 forward jump

Extract the archive at the root of jumping-in-mujoco. The optimizer reads the existing local go2.xml, go2.urdf, go2_EEs.urdf and scene.xml in models/robot-description/src/go2_description/go2/. Use --model-dir for another folder. The model audit and replay use the original inertias and collision geometry and remove visual mesh references in memory. They can run headless without the OBJ files.

## Run in PowerShell

In your activated go2_py environment:

```powershell
python -c "import numpy, scipy, mujoco, casadi, pinocchio"
python .\src\go2_jump\optimize.py
python .\src\go2_jump\replay.py .\data\trajectories\forward-jump-fixed-0.45m\solution.npz
```

For a fresh Python 3.12 environment, the pip distribution for Pinocchio is named **pin**:

```powershell
python -m pip install numpy scipy casadi mujoco pin
```

The tested Linux environment had Pinocchio 4.1.0, CasADi 3.8.2, MuJoCo 3.17.0 and SciPy 1.17.0. The optimizer uses pinocchio.casadi for inverse dynamics when that optional binding is present. The supplied runs used the CasADi Newton–Euler implementation and numerical Pinocchio audit. The optional binding and Windows install were not exercised here.

The default run requests 0.45 m with 22, 5, 12 and 22 intervals of 20 ms. The output goes to data/trajectories/forward-jump-fixed-0.45m/solution.npz. A new successful solve for the same distance replaces that output. The original data/trajectories/forward-jump/solution.npz is a separate file. Use --output for each experiment you want to retain.

To watch either jump in the MuJoCo desktop viewer, run from the repository root. The full scene requires the local go2/assets mesh folder. The viewer runs fresh physics with feedforward torque and joint PD. It displays the 0.4 s final hold, closes, and saves the usual NPZ log.

```powershell
python .\src\go2_jump\replay.py .\data\trajectories\forward-jump-fixed-0.45m\solution.npz --viewer --speed 0.25 --kp 40 --kd 2 --output .\run_045m.npz
python .\src\go2_jump\replay.py .\data\trajectories\forward-jump-fixed-0.65m\solution.npz --viewer --speed 0.25 --kp 40 --kd 4 --output .\run_065m.npz
```

Use --speed 1 for real time. Simulation and replay require mujoco, numpy and scipy. The optimizer also requires casadi and pinocchio.

To request the target and phase lengths in the uploaded optimizer:

```powershell
python .\src\go2_jump\optimize.py --distance 2 --intervals 22 9 40 22
```

The 2 m setting did not produce a verified solution here. The implementation saves a new reference only after IPOPT reports success and the independent checks pass. --initial-reference accepts a solution from this optimizer and resamples it by contact phase to initialize a different target. --cold-start runs only the full 3-D problem. A local solver failure does not establish a physical range ceiling.

## Model comparison

| Property | go2.xml | go2.urdf | go2_EEs.urdf |
|---|---:|---:|---:|
| Sum of link masses (kg) | 15.206408 | 15.206408 | 16.087000 |
| Foot sphere radius (m) | 0.022 | 0.022 | 0.022 |
| Sphere center in calf frame (m) | (-0.002, 0, -0.213) | (-0.002, 0, -0.426) | (-0.002, 0, -0.213) via fixed foot link |
| Hip / thigh / calf motor limits (N·m) | ±23.7 / ±23.7 / ±45.43 | Same | Same |
| Hip / thigh / calf velocity limits (rad/s) | No joint speed bound specified | 10 / 10 / 10 | 30.1 / 30.1 / 15.7 |
| Base inertia diagonal in link axes (kg·m², rounded) | 0.02448 / 0.09808 / 0.10700 | 0.10703 / 0.09808 / 0.02445 | 0.02448 / 0.09808 / 0.10700 |

Joint ranges agree across the files. In radians the hip spans [−1.0472, 1.0472], front thigh [−1.5708, 3.4907], rear thigh [−0.5236, 4.5379], and calf [−2.7227, −0.83776]. Front and rear limits are checked by joint name. The plain URDF also contains differences in non-foot collision primitives and inertial-axis orientation. The EEs file uses different joint names and additional fixed links including rotors. Neither raw URDF is used as a drop-in dynamical equivalent of the MJCF.

Run `python .\src\go2_jump\model.py` for the standalone audit. Add `--export-urdf models\go2_matched.urdf` to regenerate the matched snapshot. model.py keeps the plain URDF joint tree, rebuilds every rigid-link inertia and collision primitive from the compiled MJCF, and adds named foot frames. models/go2_matched.urdf is a physics-only snapshot. Its foot frames are kinematic endpoints; the contact spheres are offset from them. XML-only properties such as armature, friction parameters and contact response are read separately. Across eight poses and velocities, the maximum foot-center difference was 2.3e−16 m, the generalized mass-matrix difference was 3.6e−15, and the rigid inverse-dynamics discrepancy was 5.7e−14 in generalized-force units.

## Optimization

1. The floating-base problem uses 18 positions and velocities, 12 motor controls, and 12 world-frame contact-force components. The six base generalized forces are zero. A sagittal solve initializes the full 3-D CasADi Opti/IPOPT problem.
2. States use world XYZ, roll/pitch/yaw, and the 12 joints. Base orientation uses Rz(yaw) Ry(pitch) Rx(roll). The Pinocchio spherical ZYX coordinate order is converted explicitly. v is the derivative of the exported coordinates. Joint and foot order is FL, FR, RL, RR, with hip, thigh, calf within each leg.
3. The original pose has thigh 0.806 rad and calf −1.802 rad. Both endpoint base heights come from the physical sphere bottoms on a flat floor. For these files the base starts at 0.286958 m. Both endpoint velocities are zero and endpoint feedforward torques support the standing posture.
4. Each phase uses the same 0.02 s step. Midpoint inverse-dynamics balance replaces the original explicit-Euler ABA update. The solver retains quadratic posture, velocity, effort and contact-force costs, adds torque smoothing and landing-speed penalties, and regularizes the full solve around its sagittal start.
5. All feet support the initial stance. The front feet lift during rear-leg push-off. All four feet clear the floor during flight. Landing returns to four-foot support. Stance constrains sphere height at the knots and horizontal material-point speed at the midpoint. The force acts at the sphere–plane contact point. Swing forces vanish. A friction octagon lies inside the XML foot friction cone (coefficient 0.7).
6. The solver enforces the XML joint ranges. The default 95% feedforward torque limits leave 5% of motor range for feedback. It uses the stricter URDF speed values, 10 rad/s. All non-foot primitive bottoms must stay at least 2 mm above the ground at the knots. A conservative bounding sphere around each rear hip cylinder keeps the same-side front foot 4 mm clear during tucking. The swing-clearance profile peaks at a minimum of 12 mm. Knee clearance is 80 mm. A 3-body-weight per-foot force ceiling, base-height floor of 0.12 m, and attitude bounds are modeling assumptions. The smooth friction approximation uses tanh(v/0.1), joint friction loss 0.2 N·m, damping 0.1 N·m·s/rad, and armature 0.01 kg·m² from the XML.
7. Before writing, the code checks solver residuals, actuator limits, speed bounds, and collisions on linearly interpolated poses at the scene timestep. It permits up to 2 mm foot penetration and 1 mm other penetration in that scan. The model uses rigid rolling point forces and a finite landing phase. MuJoCo resolves compliant contact including torsional/rolling friction separately. Numerical agreement of rigid dynamics and a successful rollout validate this simulator experiment. Hardware torque–speed curves, thermal limits, actuator bandwidth and measured floor friction would require additional data.

## Data

| Key | Layout | Meaning |
|---|---|---|
| q, v, tau | 18 × (N+1) | Pose, its time derivative, and generalized feedforward torque at state knots; first six torque rows zero |
| f_interval | 12 × N | World-frame XYZ force per foot over each physics-planning interval |
| f | 12 × (N+1) | Same forces, with terminal static-support column for compatibility |
| t, dt | seconds | Actual state times and fixed spacing |
| torque_fraction, motor_range, angle_range, velocity_limit | model metadata | Applied planning limits |
| solver_status, iterations, max_constraint_violation | solver metadata | Full 3-D solve status and maximum scaled constraint violation |

The included replay interpolates q, v and tau linearly onto the 1 ms scene grid. It applies feedforward plus joint PD (Kp=40, Kd=2) and leaves ground forces to MuJoCo. The replay continues holding the final standing command for 0.4 s. pd_rollout.npz saves time-major raw MuJoCo qpos/qvel, requested and realized torques, per-foot world forces, other-ground contacts, reference states, gains and foot gaps. comparison.png overlays the measured base motion and total vertical force with the plan.

## Physics replay of the 0.45 m reference

| Measurement | Reference | Feedforward only | Feedforward + PD |
|---|---:|---:|---:|
| Base x at 1.22 s (m) | 0.450 | 0.337 | 0.410 |
| Base x after holding for 0.4 s (m) | 0.450 | 0.219 | 0.410 |
| Peak base height during maneuver (m) | 0.372 | 0.632 | 0.375 |
| Joint RMS tracking error during maneuver (rad) | — | 0.6373 | 0.0105 |
| 1 ms intervals with non-foot floor contact, including hold | — | 52 | 0 |

All four foot gaps at initialization were below 1e−12 m. The final reference passed the 1 ms collision scan with 0.553 mm maximum foot penetration under interpolation and zero other penetration. In the PD rollout the motors stayed within range throughout. Kp and Kd were 40 N·m/rad and 2 N·m·s/rad on all 12 joints. Replay logs store each applied motor torque separately from the requested command.

## Physics replay of the 0.65 m reference

The optimizer converged for 24 initial-stance intervals, 4 rear-support intervals, 14 flight intervals, and 24 landing intervals at 20 ms throughout. The final 1 ms reference scan measured 0.696 mm peak interpolated foot penetration and zero other penetration. The two physics runs below use exactly the same optimized q, v, tau and ground-force reference.

| Measurement | Reference | Kp 40, Kd 2 | Kp 40, Kd 4 |
|---|---:|---:|---:|
| Base x at 1.32 s (m) | 0.650 | 0.565 | 0.634 |
| Base x after 0.4 s hold (m) | 0.650 | 0.555 | 0.634 |
| Peak base height (m) | 0.366 | 0.375 | 0.376 |
| Joint RMS error (rad) | — | 0.0241 | 0.0253 |
| Intervals with motor saturation (1 ms each, including hold) | — | 24 | 71 |
| Non-foot floor contacts / self contacts during replay | — | 0 / 0 | 0 / 0 |

Both rollouts had a second period of unloading after the first touchdown. The higher derivative gain was selected in a simulation gain sweep and improved final distance for this particular reference. The 0.45 m case had a single flight interval and continuous support after touchdown. See the summed vertical force in comparison.png for the default gains or grf_world in pd_rollout_kd4.npz for the higher damping run.

To reproduce the longer solution, the exact initialization NPZ is included:

```powershell
python .\src\go2_jump\optimize.py --distance 0.65 --intervals 24 4 14 24 --initial-reference .\data\trajectories\forward-jump-fixed-0.65m\initial_reference.npz
python .\src\go2_jump\replay.py .\data\trajectories\forward-jump-fixed-0.65m\solution.npz --kp 40 --kd 4 --output .\data\trajectories\forward-jump-fixed-0.65m\pd_rollout_kd4.npz
```

The archived solver targeted 2 m, while the earlier uploaded trajectory ended at 1.5 m. Its active dt_c and dt_f values are both 0.02 s, despite separate phase variables. The old script used an external model loader, so its exact run-time model cannot be identified from these files alone.
