# Deep Lagrangian Networks for Computed-Torque Control

**Learning the dynamics of a 4-DoF OpenMANIPULATOR-X arm with physics built into the network, and using it to track end-effector paths in MuJoCo.**

![Python](https://img.shields.io/badge/Python-3.10–3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.15-EE4C2C?logo=pytorch&logoColor=white)
![MuJoCo](https://img.shields.io/badge/MuJoCo-4.0-1f6feb)
![CPU only](https://img.shields.io/badge/GPU-not%20needed-555)

<p align="center">
  <img src="media/delan_figure8.gif" width="88%" alt="The OpenMANIPULATOR-X tracking a figure-8 with the DeLaN computed-torque controller">
</p>

A **Deep Lagrangian Network (DeLaN)** learns the arm's mass matrix `M(q)`, potential energy `V(q)` and joint friction from 40,000 simulated samples. The Euler–Lagrange equations are applied by automatic differentiation, so the learned model obeys the structure of rigid-body physics. The model drives a **computed-torque controller**. It is compared against black-box MLPs (including one with the same number of parameters) and against the analytical model with true parameters.

**Headline results**

- **3.8× lower torque error** than a parameter-matched MLP with only 800 training samples: 0.043 vs 0.162 N·m.
- **1.8× lower tracking error** at nominal speed and **3.3×** at twice the speed: 0.70 vs 1.29 mm and 1.12 vs 3.71 mm.
- **Physically meaningful parameters.** The learned `M(q)` is within 1.2 % of MuJoCo's, and Coulomb friction is identified as 0.097–0.099 N·m (true value 0.1).
- **A stick-slip friction law** extends DeLaN with 8 extra parameters. It cuts tracking error by another 24–33 % and beats the analytical model with a smooth friction law on one-step torque error.

## Team

Divanshu Jain · Parth Choyal · Keshav Singh · Varun Agarwal

---

## How it works

```mermaid
flowchart LR
    R["Reference path<br/>figure-8 · circle · square"] --> IK["Inverse kinematics<br/>q_d, q̇_d, q̈_d"]
    IK --> PD["v = q̈_d + K_D ė + K_P e"]
    PD --> M["Learned model<br/>τ = M(q) v + c(q, q̇) + g(q) + f(q̇)"]
    M --> S["MuJoCo arm<br/>torque-actuated, 100 Hz"]
    S -- "q, q̇" --> PD
```

At every control step (100 Hz), the controller computes the desired acceleration `v` from the tracking error, then asks a dynamics model for the torque that produces it. The only part that changes between experiments is the model.

**DeLaN.** Two small networks (2 × 64 softplus) output a Cholesky factor `L(q)` and a potential `V(q)`:

```
M(q) = L(q) L(q)ᵀ + εI                       (always symmetric positive definite)
τ    = M q̈ + Ṁ q̇ − ∂/∂q [ ½ q̇ᵀ M q̇ − V ] + D q̇ + F_c tanh(q̇ / 0.02)
```

Coriolis and gravity terms come from autograd, not from extra networks. The same 10,195-parameter model gives both inverse dynamics (torque from acceleration) and forward dynamics (acceleration from torque, via `M⁻¹`). The analytical model uses the **same code**, with `M` and `V` built from the link masses and inertias instead of networks.

## Models compared

| Model | What it knows | Parameters |
|---|---|---:|
| Analytical (URDF) | Link masses, centres of mass and inertias only | — |
| Analytical (full) | The above plus rotor armature and friction: the best a smooth model can do | — |
| Black-box MLP | `(cos q, sin q, q̇, q̈) → τ` and its forward counterpart, 3 × 128 ReLU | 35,716 each |
| Black-box MLP (10k) | Same, 3 × 66, **matched to DeLaN's size** | 10,234 each |
| **DeLaN** | Lagrangian structure, learned `M(q)`, `V(q)` and friction | 10,195 |

## Results

### Tracking the figure-8

<p align="center"><img src="figures/fig09_tracking_metrics.png" width="92%" alt="Tracking error and torque effort for every model, nominal, fast and payload"></p>

End-effector RMSE in mm (KP = 49, KD = 14; learned models averaged over 3 seeds):

| Model | Nominal (3.5 s loop) | Fast (1.8 s loop) | Unknown 100 g payload |
|---|---:|---:|---:|
| Analytical (URDF) | 82 | 79 | 155 |
| Analytical (full) | 0.21 | 0.62 | 20.0 |
| Black-box MLP | 1.17 | 2.82 | 19.3 |
| Black-box MLP (10k) | 1.29 | 3.71 | 19.0 |
| **DeLaN** | **0.70** | **1.12** | 20.3 |

- **Link parameters alone are useless here.** The rotor armature is 95 % of the diagonal of `M(q)`, so the URDF model's torques are far too small and it misses the path by ~80 mm.
- **DeLaN tracks better than the same-size MLP: 1.8× at nominal speed and 3.3× at fast speed.** In the fast run, joint 4 reaches 1.6× the fastest speed seen in training. Structure helps most outside the training data.

<p align="center">
  <img src="media/mlp_vs_delan_fast.gif" width="90%" alt="The parameter-matched MLP controlling the arm on the fast figure-8, with DeLaN overlaid; the MLP's error spikes where it leaves the training distribution">
</p>
<p align="center"><sub>Fast figure-8 driven by the 10k MLP (gold), with DeLaN overlaid (blue). The MLP's error spikes to ~8 mm where the motion is faster than anything in its training data.</sub></p>

### Data efficiency

<p align="center"><img src="figures/fig05_data_efficiency.png" width="95%" alt="Torque and rollout error against training-set size for DeLaN and both MLPs"></p>

With 4,000 samples DeLaN is already close to the analytical floor: 0.019 N·m against 0.017. The MLPs need all 40,000 samples to get there. Within the training range and with the full dataset, the MLPs match DeLaN on one-step error, because a free-form network can fit the stick-slip friction that no smooth model can represent.

### Prediction accuracy

| Model | Torque RMSE, test (N·m) | Torque RMSE, beyond training speed | 2 s rollout RMSE, test (rad) | 2 s rollout RMSE, fast (rad) |
|---|---:|---:|---:|---:|
| Analytical (URDF) | 0.284 | 0.653 | diverges | diverges |
| Analytical (full) | 0.0167 | 0.0198 | 0.044 | 0.061 |
| Black-box MLP | 0.0172 | 0.0392 | 0.184 | 0.625 |
| Black-box MLP (10k) | 0.0157 | 0.0345 | 0.132 | 0.443 |
| **DeLaN** | 0.0173 | **0.0243** | **0.123** | **0.262** |

### What DeLaN actually learned

<p align="center"><img src="figures/fig07_identified_parameters.png" width="95%" alt="DeLaN's learned inertia matrix, gravity torque and friction compared with MuJoCo"></p>

Because the model is structured, its parts can be inspected:
- `M(q)` is within 1.2 % of MuJoCo's;
- the gravity torque is within 0.0036 N·m RMSE;
- Coulomb friction is 0.097–0.099 N·m (true 0.1), and viscous friction ≈ 0.003 N·m·s/rad (true 0).

In unforced, undamped motion its own energy drifts by 1.06 mJ in 0.5 s, the same as MuJoCo's integrator (1.07 mJ).

### Four paths

<p align="center"><img src="figures/fig11_trajectory_paths.png" width="95%" alt="End-effector paths for the figure-8, vertical circle, rounded square and horizontal circle"></p>

| Nominal speed, EE RMSE (mm) | Figure-8 | Vertical circle | Rounded square | Horizontal circle |
|---|---:|---:|---:|---:|
| Black-box MLP (10k) | 1.29 | 1.08 | 1.11 | **0.81** |
| **DeLaN** | **0.70** | **0.86** | **0.89** | 0.94 |

### Adapting to an unknown payload

With a 100 g payload that no model knows about, every model has the same ~20 mm error: the uncompensated gravity torque divided by the feedback stiffness. Fine-tuning on **8 seconds** of payload data brings DeLaN to 2.2–2.7 mm on all four paths, against 2.1–3.4 mm for the 10k MLP. Retraining only `V(q)` is enough to get DeLaN there.

<p align="center"><img src="figures/fig14_payload_adaptation.png" width="95%" alt="Tracking with an unknown payload before and after fine-tuning"></p>

### Stick-slip friction

MuJoCo's joint friction is a soft constraint. While a joint sticks, the friction torque is exactly linear in its velocity and acceleration (R² = 1.000), and it saturates at ±0.1 N·m when the joint slides. `DeLaNSF` replaces the `tanh` friction with

```
f = D q̇ + smooth_clip(a q̇ + b q̈, F_c)        a, b, D, F_c ≥ 0 learned per joint
```

This adds 8 parameters and keeps the Lagrangian part unchanged. Because the torque now depends on `q̈`, forward dynamics is solved by Newton steps with a line search.

| Model | One-step torque RMSE (N·m) | Fig-8 tracking (mm) | Fast fig-8 (mm) | Square (mm) |
|---|---:|---:|---:|---:|
| Black-box MLP (10k) | 0.0146 | 1.29 | 3.71 | 1.11 |
| DeLaN | 0.0173 | 0.698 | 1.12 | 0.885 |
| **DeLaN + stick-slip friction** | **0.0102** | **0.532** | **0.819** | **0.589** |
| Analytical (full, smooth friction) | 0.0167 | 0.207 | 0.618 | 0.44 |

## Quick start

```bash
python3.12 -m venv .venv && source .venv/bin/activate     # Python 3.10–3.12
pip install -r requirements.txt

python scripts/demo.py --shape square            # trained weights, every model, < 1 minute
python scripts/demo.py --shape figure8 --period 1.8
python scripts/demo.py --shape circle --payload 0.1
```

To reproduce every dataset, weight file, table and figure from scratch (≈40–60 min on 2 CPU cores, no GPU):

```bash
export MUJOCO_GL=egl        # only on a headless Linux machine
./run_all.sh
```

`python scripts/03_train.py --quick` trains only the full-data, seed-0 networks (≈3 minutes).

## Repository layout

```
omx/            library: simulator wrapper, Lagrangian models, MLPs, data generation, control
scripts/        numbered experiment pipeline (01 → 13) and the live demo
models/         torque-actuated MuJoCo XML generated from the ROBOTIS model
third_party/    ROBOTIS OpenMANIPULATOR-X MuJoCo model (unchanged, Apache-2.0)
data/           train / val / test / test_fast datasets
weights/        all trained networks: 5 model types × 4 data sizes × 3 seeds
results/        every number in this README, as Markdown and JSON
figures/        every plot, generated by the scripts
media/          demonstration video, per-path clips and the GIFs above
```

Each folder has its own README.

## Simulation setup

- **Arm.** The ROBOTIS OpenMANIPULATOR-X MuJoCo model, with the four position servos replaced by torque motors (limit 4.1 N·m). The gripper is locked closed, leaving exactly 4 DoF.
- **Physics.** Friction loss 0.1 N·m and rotor armature 0.1 kg·m² per joint, as in the ROBOTIS model. Step 2 ms; control and logging at 100 Hz.
- **Data.** A model-free PD controller tracks random sums of sinusoids inside 80 % of each joint range, with random torque perturbations added. The data comprises 50 training trajectories (40,000 samples), plus validation, test and a 2×-speed test set.

## Limitations

- Everything is in simulation, and the data has no measurement noise.
- Inverse kinematics is a damped Newton iteration on MuJoCo's Jacobian, not a closed-form solution.
- The friction-on energy test is weak: friction removes ~100 mJ in 0.5 s, so no model comes close to gaining energy.

## References

- M. Lutter, C. Ritter, J. Peters. *Deep Lagrangian Networks: Using Physics as Model Prior for Deep Learning.* ICLR 2019. DeLaN is implemented here from the paper; no code from the authors is used.
- ROBOTIS, [`robotis_mujoco_menagerie`](https://github.com/ROBOTIS-GIT/robotis_mujoco_menagerie): OpenMANIPULATOR-X model (Apache-2.0).
- E. Todorov, T. Erez, Y. Tassa. *MuJoCo: A physics engine for model-based control.* IROS 2012. Y. Tassa et al. *DeepMind Control Suite.* 2018.
- Code written with the help of Claude (Anthropic).
