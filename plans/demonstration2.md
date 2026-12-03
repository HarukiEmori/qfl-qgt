# Plan of the second design of the demonstration on the emulator `reimei-E` (second revision)

This file fixes the design, the step sizes, the seeds and the analysis of the demonstration `demonstration2`
(results folder `results/demonstration2-reimei-E/`).  It was committed before the first job of this design was
submitted.  The commit that contains this file is the record of what was decided in advance; later changes
of this file are visible in the history of the repository.

The runs execute circuits on an emulator of a quantum computer through a cloud service.  We call them
a demonstration, not an experiment.

## Why there is a second design

The first design (`plans/demonstration.md`, scenario `demonstration`) was run on the emulator for
7 of 10 rounds and then stopped; its open jobs were cancelled, and
its records are kept in `results/demonstration-reimei-E/` (replayed from the cache up to the last complete round).
Three observations led to the revision.

1. The noise of the first design attenuated the two features of a noisy client by different factors.
   The readout qubits 0 and 1 of the chain take part in one and in two entangling gates, and the memory error,
   which that design multiplied together with the gate faults, acts on the idle qubits.  On the emulator the
   measured attenuations of the two features were 0.551 +- 0.003 and 0.297 +- 0.004.
   QFedQGT calibrates the features with one factor, and the calibrated update of the noisy clients was
   1.32 +- 0.11 times the noiseless update on the emulator (plain gradient
   0.51 +- 0.02, Bures metric alone 2.67 +- 0.22).
2. The accuracies of that design were low: after 7 rounds the accuracy of the noiseless circuit with the trained
   parameters was 0.659 (QFedAvg), 0.660 (QFedFisher) and
   0.739 (QFedQGT), as the mean over the rounds 3 to 7 and the 12 seeds.  The local model predicted
   0.700, 0.717 and 0.797 for that design after 10 rounds (`results/demonstration-local-summary.json`),
   and in its design studies the accuracy of QFedQGT stayed between 0.797 and 0.836 for 8, 16 or 64 shots per circuit
   and 10 or 15 rounds (`results/demonstration-design.json`, `results/demonstration-rounds.json`).
3. A design was required in which the proposed method reaches an accuracy of at least 0.9 in the local model
   before the campaign, so that the methods are compared as trained models.

## Method under test

QFedQGT of the second revision (`qfedqgt/federated.py`, rule `QFedQGT`), unchanged:

- Local update: natural gradient with the Bures metric of the client, multiplied by the factor `chi_k`.
  The client estimates the attenuation `kappa_k` of its metric from the purity (frequency of the all-zero
  outcome of echo circuits), the attenuation `alpha_k` of its features from the polarization of the readout
  qubits after the echo, and sets `chi_k = kappa_k / alpha_k`.  The loss derivative is evaluated at the features
  divided by `alpha_k`.
- Aggregation: weights proportional to the inverse of the variances that the clients reported in earlier
  rounds (the first round only collects the reports).

## Questions

1. Does QFedQGT reach a higher test accuracy than QFedAvg and QFedFisher when the clients differ in the noise
   of their devices and in their numbers of shots?
2. Do the measured updates of the clients behave as Theorem 1 of the paper states: the plain gradient of a
   noisy client attenuated by `alpha_k`, the natural gradient with the Bures metric alone too long by
   `1 / chi_k`, and the update with both parts equal to the update of the noiseless circuit?
3. Does the noise of the emulator attenuate the two features of a noisy client by the same factor, as the
   calibration with one factor requires?

## Design (fixed)

| Item | Value |
| :-- | :-- |
| Task | MNIST digits 0 and 1, 400 training and 100 test images per class and seed |
| Circuit | 4 qubits, 1 layer, 8 parameters, 17 circuits per image; `ry` encoding, `ZZ(pi/2)` on the pairs (1,2), then (0,1) and (2,3), `rz ry` on every qubit |
| Encoding | principal components 1 and 2 on the qubits 1 and 2, components 3 and 4 on the qubits 0 and 3 |
| Readout | `<Z>` of the qubits 1 and 2 (one per class), scores `beta <Z>` with `beta = 2` |
| Loss | square loss of the scores with the targets +1 (class of the image) and -1 (other class) |
| Clients | 8 clients with 40 images each, IID data, equal data shares |
| Reference clients | 2 clients on the emulator with its own error parameters, 64 shots per circuit |
| Noisy clients | 6 clients with the one-qubit and two-qubit fault probabilities multiplied by 400 and the probability of a spontaneous emission kept at the value of the emulator, 4 shots per circuit |
| Training | class-balanced minibatch of 8 images per client and round, 20 rounds, constant step size, 20 shots per echo circuit (QFedQGT only) |
| Methods | QFedAvg, QFedFisher, QFedQGT with the same circuits, minibatches and shots |
| Step sizes | QFedAvg 1, QFedFisher 0.35, QFedQGT 0.1 (selected on the tuning seeds 100 to 131 in the local model) |
| Seeds on the emulator | 0 to 11 (12 seeds), all in one campaign |
| Evaluation on the emulator | the models of the last 5 rounds, each on its own class-balanced block of 20 test images, 400 shots per image, reference error parameters |
| Recorded data | every client stores the features and the Jacobians that it measured, and its update |

The scenario is `demonstration2` in `qfedqgt/scenarios.py`; the metric is evaluated on the first 8 images of the local
dataset of a client (`metric_fixed`), the regularizer is 0.05, and the estimate `alpha_k` is bounded from below
by 0.1.  The noisy devices are `DeviceProfile(gate_scale=400, memory_scaled=False, emission_fixed=True)`:
the options `p1_scale` and `p2_scale` of the emulator are 400, the fractions of the gate faults that are
spontaneous emissions are divided by 400 (their probability stays that of the emulator), and the memory, preparation and
measurement errors are not multiplied.  The command of the campaign is

```bash
PYTHON=python scripts/emulator_campaign_after_precheck.sh demonstration2-smoke demonstration2-reimei-E \
    --scenarios demonstration2 --seeds 900 901 --rounds 1 --no-eval
```

## How the design was chosen

**Measurements on the emulator** (`scripts/device_attenuation.py`, `results/device-attenuation/`), made before the
design was fixed: the circuit and its echo circuit for 12 inputs and 4 random parameter vectors with 150 shots each.

| Multiplier | Attenuation of `<Z>`, qubit 1 | Echo estimate | Attenuation, qubit 2 | Echo estimate | Local model at the same multiplier |
| :-- | :-: | :-: | :-: | :-: | :-: |
| 100 | 0.801 +- 0.017 | 0.779 | 0.817 +- 0.014 | 0.800 | 0.751, 0.753 |
| 200 | 0.580 +- 0.019 | 0.613 | 0.621 +- 0.016 | 0.627 | 0.541, 0.543 |
| 300 | 0.489 +- 0.019 | 0.448 | 0.503 +- 0.017 | 0.475 | 0.368, 0.369 |
| 400 | 0.345 +- 0.020 | 0.338 | 0.387 +- 0.017 | 0.363 | 0.229, 0.231 |

At every multiplier the attenuations of the two readout qubits agree within 1.7 standard errors; the qubit 2
is the less attenuated one at all 4 multipliers, by 0.028 on average.  The echo estimate (square root of the
polarization after the echo) differs from the direct measurement by at most 9 percent.  The emulator attenuates
less than the local model at the same multiplier; the model reproduces the attenuation of the emulator at the
multiplier 400 with the multiplier 300, which the noisy clients of the model use (`local_scales`).
The documentation of the emulator describes the faults of its gates as asymmetric depolarizing channels, except
for a fraction that is a spontaneous emission (a Pauli operator X or Y, or a leakage of the ion;
https://docs.quantinuum.com/systems/user_guide/emulator_user_guide/noise_model.html).  The devices of the table multiply
the fault probabilities of the gates and divide the fraction of spontaneous emissions by the same number, so that the
probability of a spontaneous emission stays that of the emulator and the added faults belong to the depolarizing part.
With the fraction unchanged (spontaneous emissions multiplied as well; `reimei-E-demonstration2.json`) a fit `measured = a * noiseless + b`
gave at the multiplier 300 the constants -0.061 +- 0.014 and -0.130 +- 0.025
for the two readout qubits and echo polarizations compatible with zero, so that the echo estimate failed; with the
emission probability not multiplied the constants are -0.018 +- 0.014 and +0.020 +- 0.025.
The noisy devices of this design therefore keep the probability of a spontaneous emission at the value of the emulator.

**Choices made in the local gate-level model** (`qfedqgt/sim.py`):

1. Readout on the two central qubits, with the central pair entangled first.  For depolarizing faults of the
   entangling gates with equally likely Pauli operators both features are then attenuated by exactly the same
   factor for all inputs and parameters (the faults of the gates (0,1) and (2,3) each meet one readout qubit, the
   fault of the gate (1,2) both; `tests/test_design2.py`).  The channels of the emulator are asymmetric, and the
   measurement above is the test of the common attenuation on the emulator.
2. Square loss of the scores.  Its derivative is linear in the features, so that the gradient estimate has no
   bias from the finite number of shots.  Without noise and with exact gradients the circuit reaches a test
   accuracy of 0.980 with this loss (mean of 3 seeds, 150 steps; `results/capacity-demonstration2.json`).
3. Class-balanced minibatches (four images of each class).
4. Heterogeneity.  The clients differ in the noise of their devices and in their numbers of shots
   (64 and 4 shots per circuit).  The table of item 6 gives the accuracies for other pairs of shot numbers,
   equal numbers included, and the following table compares QFedQGT with two variants for the shot numbers of the
   demonstration and for equal shot numbers (`scripts/demonstration2_design.py --variants`,
   `results/demonstration2-variants.json`; 20 rounds, design seeds; `QNG+data`: natural gradient with the metric of the
   noiseless circuit, no calibration, data shares; `QFedQGT-data`: QFedQGT with data shares in place of the
   precision weights):

| Shots (reference / noisy) | QNG+data | QFedQGT-data | QFedQGT | QFedQGT minus QNG+data | QFedQGT minus QFedQGT-data |
| :-- | :-: | :-: | :-: | :-: | :-: |
| 64 / 4 | 0.885 | 0.776 | 0.944 | +5.8 +- 2.0 | +16.8 +- 2.3 |
| 16 / 16 | 0.943 | 0.918 | 0.949 | +0.6 +- 0.7 | +3.1 +- 1.5 |

   For the shot numbers of the demonstration QFedQGT is more accurate than both variants.  For equal shot numbers
   (16 and 16) the natural gradient without the calibration reaches the accuracy of QFedQGT within the standard
   error, and the gain over QFedAvg and QFedFisher then comes from the natural gradient; the precision weights
   add to it when the shot numbers of the clients differ.  No variant isolates the calibration: with the data
   shares it lowers the accuracy (`QFedQGT-data`), and the test of the calibration is the size of the update
   (question 2).
5. Step sizes: selected for every method on the tuning seeds from grids of seven values with the ratio sqrt(2)
   (`scripts/run_campaign.py tune` and `select`, `results/tuning/`).  Final accuracy (reference device, all
   test images) on the tuning seeds:

| Rule | Step size: accuracy | Selected |
| :-- | :-- | :-: |
| QFedAvg | 0.18: 0.636, 0.25: 0.687, 0.35: 0.755, 0.5: 0.815, 0.7: 0.856, 1: 0.861, 1.4: 0.805 | 1 |
| QFedFisher | 0.18: 0.748, 0.25: 0.801, 0.35: 0.877, 0.5: 0.858, 0.7: 0.781, 1: 0.674, 1.4: 0.609 | 0.35 |
| QFedQGT | 0.025: 0.734, 0.035: 0.812, 0.05: 0.889, 0.07: 0.933, 0.1: 0.943, 0.14: 0.915, 0.2: 0.758 | 0.1 |
| QNG+data | 0.05: 0.727, 0.07: 0.826, 0.1: 0.872, 0.14: 0.886, 0.2: 0.882, 0.28: 0.837, 0.4: 0.745 | 0.14 |
| QFedQGT-data | 0.0125: 0.637, 0.018: 0.768, 0.025: 0.824, 0.035: 0.795, 0.05: 0.738, 0.07: 0.636, 0.1: 0.583 | 0.025 |
| QFedAvg-shots | 0.18: 0.745, 0.25: 0.818, 0.35: 0.844, 0.5: 0.901, 0.7: 0.898, 1: 0.683, 1.4: 0.615 | 0.5 |
| QFedQGT-purity | 0.025: 0.748, 0.035: 0.834, 0.05: 0.914, 0.07: 0.938, 0.1: 0.949, 0.14: 0.916, 0.2: 0.751 | 0.1 |

6. Numbers of shots and of rounds (`scripts/demonstration2_design.py`, `results/demonstration2-design.json`; step sizes
   selected for every row on the tuning seeds, comparison on the design seeds 200 to 215):

| Shots (reference / noisy) | Rounds | QFedAvg | QFedFisher | QFedQGT | vs QFedAvg | vs QFedFisher |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: |
| 64 / 4 | 10 | 0.788 | 0.767 | 0.867 | +7.9 +- 2.3 | +10.0 +- 2.7 |
| 64 / 4 | 15 | 0.843 | 0.834 | 0.923 | +8.0 +- 1.9 | +8.8 +- 2.0 |
| 64 / 4 | 20 | 0.870 | 0.863 | 0.944 | +7.4 +- 1.5 | +8.1 +- 1.7 |
| 64 / 8 | 10 | 0.824 | 0.822 | 0.886 | +6.2 +- 2.3 | +6.4 +- 2.8 |
| 64 / 8 | 15 | 0.866 | 0.901 | 0.935 | +6.9 +- 1.9 | +3.4 +- 1.8 |
| 64 / 8 | 20 | 0.898 | 0.908 | 0.952 | +5.4 +- 1.2 | +4.5 +- 1.5 |
| 64 / 16 | 10 | 0.821 | 0.833 | 0.888 | +6.8 +- 2.3 | +5.6 +- 2.5 |
| 64 / 16 | 15 | 0.856 | 0.916 | 0.939 | +8.4 +- 2.0 | +2.3 +- 1.1 |
| 64 / 16 | 20 | 0.908 | 0.924 | 0.952 | +4.4 +- 1.1 | +2.9 +- 1.2 |
| 64 / 64 | 10 | 0.848 | 0.846 | 0.883 | +3.5 +- 1.4 | +3.7 +- 2.2 |
| 64 / 64 | 15 | 0.913 | 0.898 | 0.955 | +4.2 +- 0.9 | +5.7 +- 1.0 |
| 64 / 64 | 20 | 0.935 | 0.944 | 0.965 | +3.0 +- 0.9 | +2.2 +- 1.0 |
| 16 / 16 | 10 | 0.830 | 0.797 | 0.867 | +3.7 +- 2.2 | +7.0 +- 2.6 |
| 16 / 16 | 15 | 0.880 | 0.900 | 0.933 | +5.4 +- 1.6 | +3.4 +- 1.4 |
| 16 / 16 | 20 | 0.885 | 0.904 | 0.949 | +6.4 +- 1.3 | +4.5 +- 1.1 |

7. Number of seeds: 12.  The campaign has about 16.6 million executions of a circuit.

Observations of the design study that the paper should not hide:

- In the local model the relation between the two parts of the tensor is approximate for this circuit.  With the
  exact tensor of a client at the multiplier 300, the natural gradient with the Bures metric alone is
  1.63 times the noiseless direction, and multiplied by `R_k / R` it is 0.80 times
  (`results/geometry/device_geometry-demonstration2.json`).  The directly computed attenuation `R_k / R` is 0.489,
  against `kappa_k / alpha_k` = 0.787.  The factor `chi_k = kappa_k / alpha_k` of the algorithm is the
  ratio of the two measured attenuations.
- The echo estimate of `alpha_k` lies a few percent below the attenuation of the features (the component of the
  readout observable that the encoding turns into `X` meets two faults more in the echo circuit), so that the
  calibrated update of a noisy client is expected slightly above one.
- The noisy clients receive a small total weight (table below): with 4 shots per circuit and an attenuation
  near 0.35 their updates are about 265 times less precise than those of the reference clients.

## Prediction of the local model (made before the runs)

Seeds 0 to 11, selected step sizes, procedure of the emulator (runs in lockstep, evaluation of the last
5 rounds on blocks of 20 test images with 400 shots; `results/demonstration2-local/`, `results/demonstration2-local-summary.json`):

| Method | Accuracy (device) | Accuracy (noiseless circuit) | QFedQGT minus the method (points, device) |
| :-- | :-: | :-: | :-: |
| QFedAvg | 0.871 +- 0.016 | 0.876 +- 0.017 | +7.7 +- 1.8 |
| QFedFisher | 0.809 +- 0.031 | 0.814 +- 0.031 | +13.8 +- 2.9 |
| QFedQGT | 0.948 +- 0.009 | 0.961 +- 0.007 | |

The accuracy of QFedQGT is above 0.9, as the instruction requires before the campaign.

Independent runs with the evaluation on all 200 test images (`results/sim-demonstration2/`), and variants:

| Rule | Accuracy | QFedQGT minus the rule (points) |
| :-- | :-: | :-: |
| QFedAvg | 0.863 +- 0.012 | +7.8 +- 1.4 |
| QFedFisher | 0.842 +- 0.018 | +9.9 +- 1.9 |
| QFedQGT | 0.941 +- 0.007 |  |
| QNG+data | 0.887 +- 0.016 | +5.5 +- 1.5 |
| QFedQGT-data | 0.766 +- 0.034 | +17.6 +- 3.6 |
| QFedAvg-shots | 0.913 +- 0.015 | +2.8 +- 1.3 |
| QFedQGT-purity | 0.939 +- 0.012 | +0.2 +- 1.0 |

(`QNG+data`: natural gradient with the metric of the noiseless circuit, no calibration, data shares;
`QFedQGT-data`: QFedQGT with data shares in place of the precision weights; `QFedAvg-shots`: QFedAvg with weights
proportional to the numbers of shots; `QFedQGT-purity`: attenuation of the features from the purity alone.)

Update rule (question 2), size of the update relative to the update of the noiseless circuit for the same
minibatch, from the recorded Jacobians and the exact loss derivative:

| Clients | Plain gradient | Bures metric alone | Both parts |
| :-- | :-: | :-: | :-: |
| Reference | 1.00 +- 0.01 | 1.01 +- 0.00 | 1.01 +- 0.00 |
| Noisy | 0.36 +- 0.01 | 1.32 +- 0.05 | 1.04 +- 0.05 |

Estimates of the noisy clients from their echo circuits in the model: `alpha` 0.348 (polarization),
0.338 (purity alone), `kappa` 0.271, `chi` 0.782.  Measured attenuation of the two features:
0.346 +- 0.009 and 0.358 +- 0.009 (question 3).  Weights: 0.494 for a reference client and
0.0021 for a noisy client; efficiency of the average with data shares 0.044.

In the first revision and in the first design of this revision the differences of the accuracies measured on the
emulator were smaller than the values of the local model.  The differences of this demonstration may be smaller
than the values above.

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
- Attenuation of the features: least-squares coefficient of the measured features with respect to the features
  of the noiseless circuit, for every readout qubit and group of clients.
- All 12 seeds are reported.  No seed is added or removed after the results are known.  Jobs that end
  with an error of the service are submitted again, up to three times; an interrupted campaign continues
  from the cache.
- The results are reported whatever their sign and size.

## Cost and duration (estimate)

- Training: 12 runs x 3 methods x 20 rounds x 136 circuits x (2 x 64 + 6 x 4) shots
  = 14.88 million executions of a circuit.
- Echo circuits of QFedQGT: 12 x 20 x 8 x 8 x 20 = 0.31 million executions.
- Evaluation: 12 runs x 3 methods x 5 rounds x 20 images x 400 shots = 1.44 million executions.
- Total: about 16.6 million executions.  At the rate of the first campaign (about 140 executions per second
  of wall-clock time) this is about 33 hours.

## Pre-check on the emulator

The campaign is started by `scripts/emulator_campaign_after_precheck.sh`.  It first completes one round of
two runs with other seeds (900 and 901; folder `results/demonstration2-smoke/`), which use the circuits, the
programs and the devices of the demonstration, and tests their results with `scripts/emulator_precheck.py`:
every job completed, finite results, and the noise strengths estimated from the purity as expected (at most
0.1 on average for the reference clients, between 0.4 and 0.95 for the noisy clients).  The campaign starts
only if these tests pass.  The runs of the pre-check are not part of the demonstration, and their accuracies
are not used.

The description of the device at the time of the campaign is stored by
`scripts/nexus_device_info.py` in `results/demonstration2-reimei-E/device-info.json`.

## Changes of this file after the first job

The design, the step sizes, the seeds, the analysis and the predictions above are unchanged.  The commit
`0ec7fc7` holds the file as it was when the first job of this design was submitted.

- 2026-12-02, while the pre-check run was queued: the wording of item 3 of "Why there is a second design" and
  the reading of the variants table in item 4 of "How the design was chosen" were made more precise.  The former
  text of item 4 said that the calibration and the precision weights matter when the precision of the clients
  differs; no variant isolates the calibration.
- 2026-12-02: `results/geometry/device_geometry-demonstration2.json` was recomputed with 200 training
  images (`scripts/device_geometry.py --scenario demonstration2 --inputs 200`).  The 12 images of the
  first version had untypical encoding angles on one readout qubit, and the echo estimate of `alpha_k` depends on
  these angles.  With 200 images the values quoted in "Observations of the design study" at the
  multiplier 300 are: Bures metric alone 1.60 times the noiseless direction, multiplied by
  `R_k / R` 0.77 times; `R_k / R` = 0.482 against `kappa_k / alpha_k` = 0.771; the echo
  estimate of `alpha_k` (0.344) lies 4 percent below the attenuation of the Jacobian (0.359) and
  7 percent below that of the features (0.369).
