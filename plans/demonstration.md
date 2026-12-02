# Plan of the demonstration on the emulator `reimei-E` (second revision)

This file fixes the design, the step sizes, the seeds and the analysis of the demonstration
`demonstration` (results folder `results/demonstration-reimei-E/`).  It was committed before the first
job of the demonstration was submitted.  The commit that contains this file is the record of what was
decided in advance; later changes of this file are visible in the history of the repository.

The runs execute circuits on an emulator of a quantum computer through a cloud service.  We call them
a demonstration, not an experiment.

## Method under test

QFedQGT of the second revision (`qfedqgt/federated.py`, rule `QFedQGT`):

- Local update: natural gradient with the Bures metric of the client, multiplied by the attenuation
  `chi_k` of the incompatibility ratio (mean Uhlmann curvature).  The client estimates the attenuation
  `kappa_k` of its metric from the purity (frequency of the all-zero outcome of echo circuits), the
  attenuation `alpha_k` of its features from the polarization of the measured qubits after the echo, and
  sets `chi_k = kappa_k / alpha_k`.  The loss derivative is evaluated at the features divided by `alpha_k`.
- Aggregation: weights proportional to the inverse of the variances that the clients reported in earlier
  rounds (the first round only collects the reports).

The rule of the first revision (Bures metric without `chi_k`, random-effects weights) is kept as
`QFedQGT-r1`; in the scenarios of the first revision the name `QFedQGT` still denotes it.

## Questions

1. Does QFedQGT reach a higher test accuracy than QFedAvg and QFedFisher when the clients differ only in
   the noise of their devices?
2. Do the measured updates of the clients behave as Theorem 1 of the paper states: the plain gradient of a
   noisy client attenuated by `alpha_k`, the natural gradient with the Bures metric alone too long by
   `1 / chi_k`, and the update with both parts equal to the update of the noiseless circuit?

## Design (fixed)

| Item | Value |
| :-- | :-- |
| Task | MNIST digits 0 and 1, 400 training and 100 test images per class and seed |
| Model | 4 qubits, 1 layer, 8 parameters, 17 circuits per image, readout `<Z>` of two qubits, `beta = 4` |
| Clients | 8 clients with 40 images each, IID data, equal data shares |
| Reference clients | 2 clients on the emulator with its own error parameters |
| Noisy clients | 6 clients with the one-qubit, two-qubit and memory error parameters multiplied by 300 |
| Shots | 16 shots per circuit for every client |
| Training | minibatch of 8 images per client and round, 10 rounds, 20 shots per echo circuit (QFedQGT only) |
| Methods | QFedAvg, QFedFisher, QFedQGT with the same circuits, minibatches and shots |
| Step sizes | QFedAvg 2, QFedFisher 1, QFedQGT 0.2 (selected on the tuning seeds 100 to 131 in the local model) |
| Seeds on the emulator | 0 to 11 (12 seeds), all in one campaign |
| Evaluation on the emulator | the models of the last 5 rounds, each on its own class-balanced block of 40 test images, 100 shots per image, reference error parameters |
| Recorded data | every client stores the features and the Jacobians that it measured, and its update |

The scenario is `demonstration` in `qfedqgt/scenarios.py`; the metric is evaluated on the first 8 images
of the local dataset of a client (`metric_fixed`), the regularizer is 0.05, and the estimate `alpha_k` is
bounded from below by 0.1.  The command of the campaign is

```bash
PYTHON=python scripts/emulator_campaign_after_precheck.sh demonstration-smoke demonstration-reimei-E \
    --scenarios demonstration --seeds 900 901 --rounds 1 --no-eval
```

## How the design was chosen

All choices were made in the local gate-level model (`qfedqgt/sim.py`), in which the noisy clients have
the multiplier 370.  At this multiplier the model reproduces the echo survival of the same circuit that
was measured on the emulator at the multiplier 300 (`results/nexus-geometry/reimei-E-emulator_iid.json`:
0.124 +- 0.012 on the emulator, matched multiplier 369).

1. The clients differ only in the noise of their devices.  All clients have the same number of shots, the
   data are IID, and no labels are altered.
2. Circuit: four qubits and one layer.  Without noise it reaches a test accuracy of 0.99 on this task
   (full-batch training; with stable step sizes it needs 20 to 40 steps for an accuracy above 0.9).
3. Shots and minibatch.  In the model the accuracy of QFedQGT after 10 to 15 rounds changes little
   between 8, 16 and 64 shots per circuit, and it drops when the minibatch is reduced from 8 to 4 images.
   The cost on the emulator is proportional to clients x images x circuits x shots.  We chose 16 shots
   and 8 images.
4. Number of rounds.  The cost is proportional to the number of rounds.  With 16 shots the differences
   between QFedQGT and the other two methods are of the same size after 8, 10, 12 and 15 rounds in the
   model; we chose 10 rounds.
5. Step sizes: selected for every method on the tuning seeds 100 to 131
   (`scripts/run_campaign.py tune` and `select`, `results/tuning/`), from the grids
   {0.15, 0.3, 0.6, 1, 2, 4} (plain gradient) and {0.025, 0.05, 0.1, 0.2, 0.3, 0.5} (natural gradient).
6. Candidate designs were compared on the design seeds 200 to 215.  The seeds 0 to 11 of the emulator
   were used for neither choice.
7. Number of seeds: 12, which keeps the campaign at about 7 million executions of a circuit
   (previous campaign: 3.9 million with a two-qubit circuit).

Observations of the design study that the paper should not hide:

- With 64 shots per circuit QFedFisher reaches the accuracy of QFedQGT after 15 rounds in the model
  (0.81 against 0.81), while the difference to QFedAvg remains (+5.5 +- 1.5 points).  After 8 rounds the
  differences are +7.8 +- 0.8 (QFedAvg) and +9.2 +- 1.2 (QFedFisher) points.
- With data shares in place of the precisions the calibrated natural gradient loses about 12 points
  (rule `QFedQGT-data`).  The rule with the attenuation of the features taken from the purity alone
  (`QFedQGT-purity`) reaches the accuracy of QFedQGT within the standard error, and the rule of the first
  revision (`QFedQGT-r1`) is 4.3 +- 2.0 points below it.  The accuracy therefore depends mainly on the
  weights, and the calibration of the update is tested by question 2.
- All accuracies after 10 rounds are far below the accuracy 0.99 that the circuit can reach.  The training
  of this circuit is slow even with exact gradients (0.88 after 10 natural-gradient steps with the step
  size 0.2).  The demonstration compares the methods at this early stage.

## Prediction of the local model (made before the runs)

Seeds 0 to 11, selected step sizes.

Procedure of the emulator (runs in lockstep, evaluation of the last 5 rounds on blocks of 40 test images;
`results/demonstration-local/`, `results/demonstration-local-summary.json`):

| Method | Accuracy | QFedQGT minus the method (points) |
| :-- | :-: | :-: |
| QFedAvg | 0.700 +- 0.012 | +9.7 +- 1.8 |
| QFedFisher | 0.717 +- 0.015 | +8.0 +- 1.7 |
| QFedQGT | 0.797 +- 0.012 | |

Independent runs with the evaluation on all 200 test images (`results/sim-demonstration/`):
0.697 +- 0.012, 0.740 +- 0.014 and 0.806 +- 0.015, with differences of +10.9 +- 2.0 and +6.6 +- 1.9 points.
The variants reach 0.681 +- 0.020 (data shares), 0.800 +- 0.012 (attenuation from the purity alone) and
0.763 +- 0.020 (rule of the first revision).

Update rule (question 2), size of the update relative to the update of the noiseless circuit for the same
minibatch, from the recorded Jacobians and the exact loss derivative:

| Clients | Plain gradient | Bures metric alone | Both parts |
| :-- | :-: | :-: | :-: |
| Reference | 1.00 +- 0.03 | 1.00 +- 0.03 | 1.00 +- 0.03 |
| Noisy | 0.39 +- 0.02 | 1.81 +- 0.20 | 0.89 +- 0.10 |

Estimates of the noisy clients from their echo circuits in the model: `alpha` 0.374 (polarization),
0.254 (purity alone), `kappa` 0.186, `chi` 0.498.  Measured attenuation of the features: 0.36.
With exact outcome probabilities (`scripts/device_geometry.py`, `results/geometry/device_geometry.json`)
the factors computed directly from the density matrices are `kappa` 0.171, `alpha` 0.378 and
`R_k / R` 0.503, and the relative sizes of the update are 0.36, 1.97 and 0.98.

In the first revision the differences of the accuracies measured on the emulator were smaller than the
values of the local model.  The differences of this demonstration may be smaller than the values above.

## Analysis (fixed)

- Primary outcome: the final test accuracy measured on the emulator (mean over the evaluated rounds) for
  every seed and method.
- Secondary outcome: the accuracy of the noiseless circuit with the parameters trained on the emulator,
  on all 200 test images, as the mean over the last 5 rounds, and for every round (learning curves).
- Comparison: for each of QFedAvg and QFedFisher, the mean over the 12 seeds of the paired difference
  QFedQGT minus the method and its standard error.
- Update rule: least-squares coefficient of the measured direction with respect to the direction of the
  noiseless circuit, over the rounds and the clients of a group, for every seed; mean and standard error
  over the seeds; for the plain gradient, the Bures metric alone and both parts, computed from the Jacobians
  that the clients of QFedQGT recorded, the exact loss derivative, and the factors that the clients
  estimated in the same round (`scripts/demonstration_summary.py`).
- All 12 seeds are reported.  No seed is added or removed after the results are known.  Jobs that end
  with an error of the service are submitted again, up to three times; an interrupted campaign continues
  from the cache.
- The results are reported whatever their sign and size.

## Cost and duration (estimate)

- Training: 12 runs x 3 methods x 10 rounds x 8 clients x 8 images x 17 circuits x 16 shots
  = 6.27 million executions of a circuit, about 103,000 HQC by the cost formula.
- Echo circuits of QFedQGT: 12 x 10 x 8 x 8 x 20 = 0.15 million executions, about 5,000 HQC.
- Evaluation: 12 runs x 3 methods x 200 images x 100 shots = 0.72 million executions, about 12,000 HQC.
- Constant of 5 HQC per program: about 500 programs of at most 816 circuits, 2,500 HQC.
- Total: about 122,000 HQC and 7.1 million executions.  Duration: about one day.

## Pre-check on the emulator

The campaign is started by `scripts/emulator_campaign_after_precheck.sh`.  It first completes one round of
two runs with other seeds (900 and 901; folder `results/demonstration-smoke/`), which use the circuits, the
programs and the devices of the demonstration, and tests their results with `scripts/emulator_precheck.py`:
every job completed, finite results, and the noise strengths estimated from the purity as expected (at most
0.1 on average for the reference clients, between 0.4 and 0.95 for the noisy clients).  The campaign starts
only if these tests pass.  The runs of the pre-check are not part of the demonstration, and their accuracies
are not used.

The description of the device at the time of the campaign is stored by
`scripts/nexus_device_info.py` in `results/demonstration-reimei-E/device-info.json`.
