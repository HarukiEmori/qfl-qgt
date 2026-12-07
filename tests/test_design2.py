"""Second design of the demonstration: options of the circuit, of the devices and of the training."""
import os
import sys
from dataclasses import asdict, replace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qfedqgt import scenarios as S, sim                                    # noqa: E402
from qfedqgt.experiment import Scenario, build, scenario_dict              # noqa: E402
from qfedqgt.federated import RunConfig, minibatch_indices, run_dict, step_scale   # noqa: E402
from qfedqgt.model import VQC                                               # noqa: E402
from qfedqgt.nexus import EMISSION_RATIOS, DeviceProfile                    # noqa: E402


def test_order_of_the_entangling_gates():
    assert sim.entangling_pairs(4, "linear") == [(0, 1), (1, 2), (2, 3)]
    assert sim.entangling_pairs(4, "ring") == [(0, 1), (1, 2), (2, 3), (3, 0)]
    assert sim.entangling_pairs(4, "center") == [(1, 2), (0, 1), (2, 3)]
    t = sim.layered_ansatz(4, 1, "center", (2, 0, 1, 3))
    assert [g.qubits for g in t.gates if g.kind == "zz"] == [(1, 2), (0, 1), (2, 3)]
    assert [g.index for g in t.gates if g.src == "data"] == [2, 0, 1, 3]
    # the default arguments give the circuit of the earlier scenarios
    assert sim.layered_ansatz(4, 1).gates == sim.layered_ansatz(4, 1, "linear", None).gates


def test_depolarizing_faults_attenuate_the_readout_features_uniformly():
    """Lemma of the paper: with depolarizing faults of the entangling gates alone, both features of the central
    qubits are multiplied by (1 - 16 p / 15)^2 for every input and parameter vector (order "center")."""
    t = sim.layered_ansatz(4, 1, "center")
    obs = sim.z_observables(4, pairs=False)
    rng = np.random.default_rng(0)
    X = rng.normal(0.0, 0.5, size=(6, 4))
    theta = rng.uniform(-np.pi, np.pi, size=(6, t.n_params))
    A = t.angles(X, theta)
    p2 = 0.3
    noise = sim.NoiseModel(p2=p2, przz_a=0.0, przz_b=1.0)                    # the same fault probability for every gate
    exact = (np.abs(sim.statevector(t, A)) ** 2) @ obs
    noisy = sim.probabilities(sim.density(t, A, noise), noise, 4) @ obs
    lam = 1 - 16 * p2 / 15
    assert np.allclose(noisy[:, [1, 2]], lam ** 2 * exact[:, [1, 2]], atol=1e-12)
    # the chain executed from one end attenuates the second central qubit differently
    t2 = sim.layered_ansatz(4, 1, "linear")
    A2 = t2.angles(X, theta)
    exact2 = (np.abs(sim.statevector(t2, A2)) ** 2) @ obs
    noisy2 = sim.probabilities(sim.density(t2, A2, noise), noise, 4) @ obs
    assert np.allclose(noisy2[:, 1], lam ** 2 * exact2[:, 1], atol=1e-12)
    assert not np.allclose(noisy2[:, 2], lam ** 2 * exact2[:, 2], atol=1e-3)
    # polarization of a readout qubit after the echo: lambda^4 cos^2 x + lambda^6 sin^2 x (x: its encoding angle)
    e = t.echo()
    pe = sim.probabilities(sim.density(e, e.angles(X, theta), noise), noise, 4) @ obs
    for q in (1, 2):
        x = A[:, q]                                                           # the first gates are the encoding rotations
        assert np.allclose(pe[:, q], lam ** 4 * np.cos(x) ** 2 + lam ** 6 * np.sin(x) ** 2, atol=1e-12)


def test_readout_qubits_and_square_loss():
    t = sim.layered_ansatz(4, 1, "center")
    m = VQC(t, 2, beta=2.0, readout=(1, 2), loss="square")
    z = sim.z_observables(4, pairs=False)
    assert np.array_equal(m.obs, z[:, [1, 2]])
    phi = np.array([[0.3, -0.1], [0.2, 0.4]])
    y = np.array([0, 1])
    loss, u = m.loss_and_dphi(phi, y)
    target = np.array([[1.0, -1.0], [-1.0, 1.0]])
    assert np.allclose(loss, 0.5 * ((2.0 * phi - target) ** 2).sum(axis=1))
    assert np.allclose(u, 2.0 * (2.0 * phi - target))                         # linear in the features
    # the default is the cross-entropy of the first qubits
    m0 = VQC(sim.layered_ansatz(4, 1), 2)
    assert m0.loss == "ce" and np.array_equal(m0.obs, z[:, :2])


def test_device_profiles():
    old = DeviceProfile("reimei-E", 300.0)
    assert old.error_params() == dict(p1_scale=300.0, p2_scale=300.0, memory_scale=300.0)
    assert old.key_dict() == dict(device_name="reimei-E", gate_scale=300.0, noisy=True)       # keys of the earlier campaigns
    new = DeviceProfile("reimei-E", 400.0, memory_scaled=False, emission_fixed=True)
    params = new.error_params()
    assert params["p1_scale"] == params["p2_scale"] == 400.0 and "memory_scale" not in params
    assert np.isclose(params["p2_emission_ratio"] * 400.0, EMISSION_RATIOS["reimei-E"]["p2"])   # emission probability unchanged
    assert np.isclose(params["p1_emission_ratio"] * 400.0, EMISSION_RATIOS["reimei-E"]["p1"])
    assert new.key_dict() != old.key_dict() and new.tag != DeviceProfile("reimei-E", 400.0).tag
    assert DeviceProfile("reimei-E", 1.0, memory_scaled=False, emission_fixed=True).error_params() is None


def test_records_of_the_earlier_scenarios_are_unchanged():
    sc = S.SCENARIOS["demonstration"]
    assert not {"readout", "encoding", "entangler", "memory_scaled", "loss", "emission_fixed"} & set(scenario_dict(sc))
    assert set(scenario_dict(S.SCENARIOS["demonstration2"])) >= {"readout", "encoding", "entangler", "memory_scaled", "loss", "emission_fixed"}
    assert "lr_halflife" not in run_dict(S.DEMO_RUN) and "balanced" not in run_dict(S.DEMO_RUN)
    assert run_dict(S.DEMO2_RUN)["balanced"] is True
    assert set(asdict(sc)) == set(asdict(Scenario()))


def test_balanced_minibatches_and_step_scale():
    y = np.array([0] * 20 + [1] * 20)
    rng = np.random.default_rng(1)
    for _ in range(20):
        idx = minibatch_indices(y, 8, True, rng)
        assert len(idx) == 8 and len(set(idx)) == 8 and (y[idx] == 0).sum() == 4
    # the unbalanced draw is the draw of the earlier scenarios
    a = minibatch_indices(y, 8, False, np.random.default_rng(5))
    b = np.random.default_rng(5).choice(len(y), size=8, replace=False)
    assert np.array_equal(a, b)
    assert step_scale(RunConfig(), 7) == 1.0
    cfg = RunConfig(lr_halflife=10.0)
    assert step_scale(cfg, 1) == 1.0 and np.isclose(step_scale(cfg, 11), 0.5)


def test_second_design():
    sc, cfg = S.SCENARIOS["demonstration2"], S.run_config("demonstration2")
    assert sc.readout == (1, 2) and sc.entangler == "center" and sc.loss == "square" and not sc.memory_scaled and sc.emission_fixed
    assert cfg.balanced and cfg.metric_fixed and cfg.record_data and cfg.lr_halflife == 0.0
    assert S.campaign_scenarios("demonstration-H2-2E") == ("demonstration2",)
    assert S.campaign_seeds("demonstration-H2-2E") == S.DEMO2_SEEDS == S.campaign_seeds("demonstration-H2-2E-local")
    assert S.campaign_scenarios("demonstration-H2-2E-smoke") == ("demonstration2",) and sc.device == S.DEMO2_DEVICE == "H2-2E"
    assert S.tuning_seeds("demonstration2") == S.DEMO2_TUNING_SEEDS
    assert not set(S.DEMO2_SEEDS) & set(S.DEMO2_TUNING_SEEDS) and not set(S.DEMO2_SEEDS) & set(S.DEMO2_DESIGN_SEEDS)
    assert S.grid("QFedAvg", "demonstration2") == S.DEMO2_GRID_EUCLID and S.grid("QFedQGT", "demonstration2") == S.DEMO2_GRID_NATURAL
    assert S.grid("QFedAvg") == S.GRID_EUCLID and S.grid("QFedQGT") == S.GRID_NATURAL
    model, clients, theta0, ds, _ = build(sc, 0)
    assert [c.shots for c in clients] == [S.DEMO2_SHOTS_REFERENCE] * 2 + [S.DEMO2_SHOTS_NOISY] * 6
    # the multiplier of the local model scales the gate faults and leaves the idling faults
    base = sim.NoiseModel.for_device(sc.device)
    assert np.isclose(clients[2].device.noise.p2, base.p2 * S.DEMO2_LOCAL_SCALE) and clients[2].device.noise.p_idle == base.p_idle
    assert "demonstration2" not in S.simulation_scenarios()
