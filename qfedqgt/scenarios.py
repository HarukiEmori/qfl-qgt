"""Scenario, run configuration, seeds, and step sizes of the paper.

The paper reports one scenario, ``demonstration2``: the two-class MNIST task (digits 0 and 1) with a one-layer
circuit on four qubits, and clients that differ in the noise of their devices and in their numbers of shots.
The demonstration executes the scenario on the Quantinuum emulator H2-2E, and the numerical experiments execute
it in the gate-level model of this repository.  The data are IID, and no labels are altered.
"""
from __future__ import annotations

import json
import os

from .experiment import Scenario
from .federated import RunConfig

# --------------------------------------------------------------------------- scenario of the demonstration
# Two-class task on four qubits with one layer (8 parameters, 17 circuits per image).  The readout qubits are the
# two central qubits of the chain, the central pair is entangled first, and the two most informative principal
# components are encoded on the readout qubits, so that the gate faults attenuate the two features by the same
# factor (qfedqgt.sim.entangling_pairs).  The loss is the square loss of the scores, whose derivative is affine in
# the features, and the minibatches are class-balanced.  The clients differ in the noise of their devices and in
# their numbers of shots: two reference clients with the emulator as it is and 64 shots per circuit, and six noisy
# clients with 4 shots per circuit.  The multiplier of a noisy device scales the fault probabilities of its gates;
# the added faults belong to the depolarizing part of the error model, and the memory error and the probability of
# a spontaneous emission keep the values of the emulator.
# ``DEMO2_SCALE`` is the multiplier of the noisy clients on the emulator, and ``DEMO2_LOCAL_SCALE`` is the multiplier
# of the local gate-level model at which the model reproduces the attenuation of the readout features measured on the
# emulator at that multiplier (results/device-attenuation/H2-2E-demonstration2-depol.json).
DEMO2_DEVICE = "H2-2E"
DEMO2_SCALE = 600.0
DEMO2_LOCAL_SCALE = 450.0
DEMO2_SHOTS_REFERENCE, DEMO2_SHOTS_NOISY = 64, 4
DEMO2_BATCH, DEMO2_ROUNDS, DEMO2_ECHO_SHOTS, DEMO2_EVAL_SHOTS = 8, 20, 20, 400
_DEMO2 = dict(classes=(0, 1), n_qubits=4, layers=1, beta=2.0, angle_scale=0.5, n_per_client=40, n_train_per_class=400,
              n_test_per_class=100, gate_scales=(1.0,) * 2 + (DEMO2_SCALE,) * 6,
              local_scales=(1.0,) * 2 + (DEMO2_LOCAL_SCALE,) * 6,
              shots=(DEMO2_SHOTS_REFERENCE,) * 2 + (DEMO2_SHOTS_NOISY,) * 6,
              readout=(1, 2), encoding=(2, 0, 1, 3), entangler="center", memory_scaled=False, loss="square",
              emission_fixed=True, device=DEMO2_DEVICE)
SCENARIOS = {"demonstration2": Scenario(name="demonstration2", **_DEMO2)}
DEMO2_SCENARIOS = ("demonstration2",)
DEMO2_RUN = RunConfig(rounds=DEMO2_ROUNDS, batch=DEMO2_BATCH, local_steps=1, echo_shots=DEMO2_ECHO_SHOTS,
                      eval_shots=DEMO2_EVAL_SHOTS, eval_every=1, metric_fixed=True, record_data=True, balanced=True)
DEMO2_SEEDS = tuple(range(8))                      # seeds of the demonstration
DEMO2_TUNING_SEEDS = tuple(range(100, 132))        # seeds of the step-size selection
DEMO2_DESIGN_SEEDS = tuple(range(200, 216))        # seeds of the comparison of the shot numbers (scripts/demonstration2_design.py)
REPORT_SEEDS = tuple(range(16))                    # seeds of the numerical experiments (results/sim-demonstration2)
# upper limit of the credits (HQC, by the formula of qfedqgt.nexus.program_cost) of all jobs of the campaign
DEMO2_BUDGET = 192000.0

# Settings of the runs on the emulator: scenarios, run configuration, number of final rounds of the reported
# accuracy (``tail``), and number of test images of the evaluation on the emulator.  ``eval_inputs`` is the number
# of test images of one evaluated round; with ``eval_rotate`` every evaluated round uses its own block of test
# images.  ``segments`` and ``programs_per_job`` are the default packing of the circuits into programs and jobs.
EMULATOR_EXPERIMENTS = {
    "demonstration2": dict(scenarios=DEMO2_SCENARIOS, run=DEMO2_RUN, tail=5, eval_inputs=20, eval_rotate=True,
                           segments=816, programs_per_job=1, budget=DEMO2_BUDGET),
}
# campaign folders (results/<name>) of the paper and their seeds
DEMO2_CAMPAIGNS = {"demonstration-H2-2E": DEMO2_SEEDS}           # on the emulator
DEMO2_LOCAL = {"demonstration-H2-2E-local": DEMO2_SEEDS}         # the same runs in the local model

# step-size grids (ratio sqrt(2) between neighbors)
DEMO2_GRID_EUCLID = (0.18, 0.25, 0.35, 0.5, 0.7, 1.0, 1.4, 2.0, 2.8)  # plain-gradient methods
DEMO2_GRID_NATURAL = (0.025, 0.035, 0.05, 0.07, 0.1, 0.14, 0.2)       # calibrated natural-gradient methods
DEMO2_GRID_UNCALIBRATED = (0.05, 0.07, 0.1, 0.14, 0.2, 0.28, 0.4)     # natural gradient without the calibration (QNG+data)
DEMO2_GRID_DATA = (0.0125, 0.018, 0.025, 0.035, 0.05, 0.07, 0.1)      # calibrated natural gradient with data shares (QFedQGT-data)
NATURAL = ("QFedQGT", "QFedQGT-data", "QFedQGT-purity", "QNG+data")   # natural-gradient methods


def experiment_of(scenario: str) -> dict:
    """Settings of the runs of ``scenario`` on the emulator (an entry of ``EMULATOR_EXPERIMENTS``)."""
    return next(e for e in EMULATOR_EXPERIMENTS.values() if scenario in e["scenarios"])


def campaign_scenarios(name: str) -> tuple:
    """Scenarios of the campaign folder ``name``: the scenario of the demonstration, for every name."""
    return tuple(DEMO2_SCENARIOS)


def campaign_seeds(name: str) -> tuple:
    """Seeds of the campaign folder ``name`` (those of the demonstration for names that are not listed)."""
    for table in (DEMO2_CAMPAIGNS, DEMO2_LOCAL):
        if name in table:
            return tuple(table[name])
    return tuple(DEMO2_SEEDS)


def run_config(scenario: str) -> RunConfig:
    return experiment_of(scenario)["run"]


def tail(scenario: str) -> int:
    """Number of final rounds over which the reported accuracy is averaged."""
    return experiment_of(scenario)["tail"]


def eval_inputs(scenario: str) -> int:
    """Number of test images of the evaluation on the emulator."""
    return experiment_of(scenario)["eval_inputs"]


def tuning_seeds(scenario: str) -> tuple:
    """Tuning seeds of ``scenario``."""
    return DEMO2_TUNING_SEEDS


def grid(method: str, scenario: str | None = None) -> tuple:
    """Step-size grid of ``method``."""
    if method == "QNG+data":
        return DEMO2_GRID_UNCALIBRATED
    if method == "QFedQGT-data":
        return DEMO2_GRID_DATA
    return DEMO2_GRID_NATURAL if method in NATURAL else DEMO2_GRID_EUCLID


_LR_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "results", "tuning", "learning_rates.json")


def learning_rates(scenario: str) -> dict:
    """Step sizes selected on the tuning seeds for ``scenario`` (written by ``scripts/run_campaign.py select``)."""
    lrs = {}
    if os.path.exists(_LR_FILE):
        with open(_LR_FILE) as f:
            lrs.update(json.load(f).get(scenario, {}))
    return lrs
