# weights

Every trained network, written by `scripts/03_train.py` and `scripts/11_stick_slip_friction.py`. Each `.pt` file holds the parameters, and the `.json` beside it holds the normalisation statistics, validation loss and training history.

File names follow `<model>_n<trajectories>_s<seed>`:

| Prefix | Model | Parameters |
|---|---|---:|
| `delan` | DeLaN, tanh friction | 10,195 |
| `delansf` | DeLaN with stick-slip friction (full data only) | 10,203 |
| `mlp_forward`, `mlp_inverse` | Black-box MLP, 3 × 128 | 35,716 each |
| `mlps_forward`, `mlps_inverse` | Black-box MLP (10k), 3 × 66 | 10,234 each |

`n01 / n05 / n15 / n50` = 1, 5, 15, 50 training trajectories (800, 4,000, 12,000, 40,000 samples); `s0–s2` are the three seeds. Training: Adam, learning rate 2e-3 with cosine decay, 10,000 steps, batch 256, best validation loss kept.
