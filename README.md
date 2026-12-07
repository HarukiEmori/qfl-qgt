# QFedQGT

Code and data of the paper

> Haruki Emori, Masaki Uchihara, and Yuuki Tokunaga,
> "Quantum Federated Learning Based on Bures--Uhlmann Geometry for Heterogeneous Noisy Clients,"
> arXiv:2608.28379.

QFedQGT is a quantum federated learning method for clients whose quantum devices differ in their noise.
A client preconditions its gradient with the Bures metric and multiplies the result by a calibration factor
that it measures with echo circuits on its own device.
Under global depolarizing noise this factor is the attenuation of the ratio of the mean Uhlmann curvature
to the metric, and the calibrated update does not depend on the noise strength.
The server weights the updates by their precision.

The repository contains the implementation (`qfedqgt/`), the numerical experiments in a gate-level noise
model, and the complete record of the demonstration on the Quantinuum emulator H2-2E.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_mnist.py     # MNIST (11 MB) to data/mnist.npz
python -m pytest -q                  # under a minute
```

`requirements.txt` lists the versions with which the results of the paper were produced (Python 3.13).
The commands below run offline unless they are marked otherwise.

## Demonstration on the emulator H2-2E

The task is the classification of the MNIST digits 0 and 1 with a one-layer circuit on four qubits
(scenario `demonstration2` in `qfedqgt/scenarios.py`).
Eight clients train for 20 rounds.
Two reference clients use the emulator with its own error rates and 64 shots per circuit.
Six noisy clients use the emulator with 600-fold fault probabilities of the gates and 4 shots per circuit.
Eight runs (seeds 0 to 7) compare QFedAvg, QFedFisher, and QFedQGT.
All circuits of the training and of the evaluation ran on the emulator (683 jobs).

| Method | Accuracy on the emulator | Accuracy of the noiseless circuit |
| :-- | :-- | :-- |
| QFedAvg | 0.856 ± 0.016 | 0.855 ± 0.017 |
| QFedFisher | 0.827 ± 0.022 | 0.826 ± 0.019 |
| QFedQGT | 0.931 ± 0.013 | 0.951 ± 0.011 |

The values are the final test accuracies, as the mean and the standard error over the eight runs.

The folder `results/demonstration-H2-2E/` is the record of the campaign: one `.npz` file per run, the job
log and the shot tables of the jobs (`cache/`; identical programs share one table), the description of the emulator at the time of the runs
(`device-info.json`), and the run record (`provenance.json`).
The results are reproduced from the recorded shots with

```bash
python scripts/run_emulator.py --backend nexus --name demonstration-H2-2E --cached-only
python scripts/demonstration_summary.py --name demonstration-H2-2E --check
python scripts/make_figures.py
```

The first command replays the training from the shot tables, submits no job, and compares the outcome with
the stored files.
The second recomputes `results/demonstration-H2-2E-summary.json`: the accuracies, the sizes of the client
updates, the attenuation factors, and the weights of the server.
The third draws `figures/demonstration-H2-2E.pdf`.

A new campaign needs an account of Quantinuum Nexus (`qnx login`) and credits.

```bash
scripts/emulator_campaign_after_precheck.sh <pre-check name> <campaign name> --seeds 900 --rounds 1 --no-eval --budget 1200
python scripts/emulator_status.py --name <campaign name>
```

The first script executes a short pre-check run, tests its results, and then runs the campaign.
It restarts the campaign after an interruption, and finished jobs are read from the cache.
The executor submits nothing beyond the credit budget of the scenario.
`scripts/device_attenuation.py` measured the attenuation of the features on the emulator
(`results/device-attenuation/`, replayed with `--cached-only`), and `scripts/nexus_device_info.py` recorded
the description of the emulator.

## Numerical experiments in the gate-level model

`qfedqgt/sim.py` simulates the circuits with density matrices and gate-level noise: depolarizing faults of
the gates, memory errors, and errors of the preparation and of the readout, with the error rates that the
service lists for H2-2E and, for the memory error, for the hardware H2-2.
The multiplier 450 of the model reproduces the attenuation of the features that was measured on the
emulator at the multiplier 600.

| Result | Command | Output |
| :-- | :-- | :-- |
| The runs of the demonstration in the model | `python scripts/run_emulator.py --backend local --name demonstration-H2-2E-local` | `results/demonstration-H2-2E-local/` |
| Step sizes | `python scripts/run_campaign.py tune`, then `select` | `results/tuning/` |
| Components of the method | `python scripts/run_campaign.py main` | `results/sim-demonstration2/` |
| Numbers of shots and of rounds | `python scripts/demonstration2_design.py`, also with `--variants` | `results/demonstration2-design.json`, `results/demonstration2-variants.json` |
| Tensor and update of a client under gate-level noise | `python scripts/device_geometry.py` | `results/geometry/device_geometry-demonstration2.json` |
| Capacity of the noiseless circuit | `python scripts/capacity_check.py` | `results/capacity-demonstration2.json` |
| Statements of the paper | `python scripts/verify_theory.py` | 17 numerical checks |

`scripts/run_campaign.py` skips finished tasks, and `--workers` sets the number of processes of
`scripts/run_campaign.py` and `scripts/demonstration2_design.py`.
`scripts/device_geometry.py --check` compares its result with the stored file.

## Package

| Module | Content |
| :-- | :-- |
| `qfedqgt/sim.py` | Circuits, exact simulators, gate-level noise model |
| `qfedqgt/geometry.py` | Bures metric, mean Uhlmann curvature, closed forms for global depolarizing noise |
| `qfedqgt/model.py` | Classifier and estimators of the features and of the gradients |
| `qfedqgt/data.py` | MNIST, principal components, partition among the clients |
| `qfedqgt/federated.py` | Federated loop, update rules, aggregation |
| `qfedqgt/experiment.py`, `qfedqgt/scenarios.py` | Scenario of the paper, seeds, step sizes |
| `qfedqgt/nexus.py` | Native-gate programs, executors for Quantinuum Nexus and Aer |
| `qfedqgt/provenance.py` | Run records |

## License

MIT License (`LICENSE`).
