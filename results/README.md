# results

Every number reported in the main README comes from these files. Each one is written by a script, so nothing here is edited by hand.

| File | Written by | Contents |
|---|---|---|
| `summary.md` | `07_summary.py` | All prediction, energy, parameter and tracking tables |
| `sanity.json` | `01_sanity_checks.py` | Simulation checks, analytical model vs `mj_inverse` |
| `open_loop.json` | `04_open_loop.py` | One-step errors, rollouts, energy, data efficiency |
| `closed_loop.json`, `closed_loop_runs.npz` | `05_closed_loop.py` | Figure-8 tracking metrics and full runs |
| `trajectories.md` / `.json` | `08_trajectories.py` | Four paths, nominal and fast, feedforward torque error |
| `inertia.json` | `09_inertia.py` | `M(q)` error with and without the armature |
| `payload_adaptation.md` / `.json` | `10_payload_adaptation.py` | Unknown 100 g payload, before and after fine-tuning |
| `stick_slip_friction.md` / `.json` | `11_stick_slip_friction.py` | Friction law fit and DeLaN + stick-slip results |
| `gain_sweep.md` / `.json` | `12_gain_sweep.py` | Tracking error as the feedback gains shrink |
| `train_log.txt` | `03_train.py` | Validation loss, time and parameter count for every network |
