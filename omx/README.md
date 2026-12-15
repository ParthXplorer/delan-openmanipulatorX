# omx — library

Everything the scripts import. The model code is shared: the analytical arm and DeLaN are the same `LagrangianModel` class with a different source for `M(q)` and `V(q)`.

| File | What it does |
|---|---|
| `sim.py` | Builds the torque-actuated model from the ROBOTIS XML (torque motors with a 4.1 N·m limit, gripper locked) and wraps dm_control `Physics` |
| `lagrangian.py` | Euler–Lagrange equations by autodiff: `τ = M q̈ + Ṁ q̇ − ∂/∂q(½ q̇ᵀ M q̇ − V) + friction`. Contains `AnalyticalArm` (link parameters read from MuJoCo), `DeLaN` (`M = L Lᵀ + εI`, `V` from networks, learned friction) and `DeLaNSF` (stick-slip friction, with Newton forward dynamics) |
| `nets.py` | Black-box forward and inverse MLPs, the shared training loop (Adam, cosine decay, best-validation checkpoint), weight loading |
| `data.py` | Excitation trajectories (random sums of sinusoids, PD tracking, torque perturbations), collision rejection, dataset generation |
| `evaluate.py` | Model registry, one-step errors, multi-step rollouts with divergence handling, metrics |
| `control.py` | The four end-effector paths, damped-Newton inverse kinematics, the computed-torque controller |
| `plotting.py` | Shared figure style: one colour per model across every figure |
