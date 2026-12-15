# scripts — experiment pipeline

Run from the repository root. `../run_all.sh` runs steps 01–12 in order.

| Script | Produces |
|---|---|
| `01_sanity_checks.py` | Checks the simulation; validates the analytical model against `mj_inverse` (rigid-body part matches to 4e-16 N·m) → Fig. 1 |
| `02_generate_data.py` | `data/*.npz` and `data/summary.json` |
| `03_train.py` | 5 model types × 4 data sizes × 3 seeds → `weights/` (`--quick`: full data, seed 0 only) |
| `04_open_loop.py` | One-step error, rollouts, energy drift, identified parameters, data efficiency → Fig. 2–7 |
| `05_closed_loop.py` | Computed-torque tracking of the figure-8: nominal, fast, unknown payload → Fig. 8–9 |
| `06_render_demo.py` | Rendered DeLaN tracking videos → `figures/demo_*.mp4`, Fig. 10 |
| `07_summary.py` | Collects every number into `results/summary.md` |
| `08_trajectories.py` | Four paths at nominal and fast speed; feedforward-error diagnostic → Fig. 11–13 |
| `09_inertia.py` | Learned `M(q)` with the rotor armature removed → Fig. 7b |
| `10_payload_adaptation.py` | Fine-tuning on 8 s of payload data → Fig. 14 |
| `11_stick_slip_friction.py` | Trains and evaluates DeLaN with the stick-slip friction law → Fig. 16 |
| `12_gain_sweep.py` | Tracking as feedback gains shrink, and time per control step → Fig. 15 |
| `13_render_mlp_demo.py` | MLP controller videos with DeLaN overlaid (≈5 min) |
| `demo.py` | Live demo from the trained weights, under a minute: `--shape figure8|circle|square|horizontal_circle`, `--period`, `--payload`, `--viewer`, `--video` |
