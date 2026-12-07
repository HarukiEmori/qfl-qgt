"""Error parameters of the emulators, and their use by the device profiles and by the local model."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qfedqgt import sim                                    # noqa: E402
from qfedqgt.experiment import Scenario, build, scenario_dict   # noqa: E402
from qfedqgt.nexus import DeviceProfile                    # noqa: E402


def test_emission_fixed_profile_uses_the_emission_ratios_of_its_emulator():
    p = DeviceProfile("H2-2E", 600.0, memory_scaled=False, emission_fixed=True).error_params()
    assert p["p1_scale"] == p["p2_scale"] == 600.0 and "memory_scale" not in p
    assert np.isclose(p["p1_emission_ratio"] * 600.0, 0.36) and np.isclose(p["p2_emission_ratio"] * 600.0, 0.16)
    q = DeviceProfile("reimei-E", 400.0, memory_scaled=False, emission_fixed=True).error_params()
    assert np.isclose(q["p1_emission_ratio"] * 400.0, 0.32) and np.isclose(q["p2_emission_ratio"] * 400.0, 0.30)


def test_emission_fixed_profile_of_an_unknown_emulator_is_refused():
    with pytest.raises(KeyError):
        DeviceProfile("H9-9E", 100.0, emission_fixed=True).error_params()


def test_local_model_has_the_error_parameters_of_the_named_emulator():
    h2 = sim.NoiseModel.for_device("H2-2E")
    assert (h2.p1, h2.p2, h2.p_meas0, h2.p_meas1, h2.p_init, h2.p_idle) == (3.4e-5, 8.0e-4, 9.0e-4, 1.9e-3, 4.0e-5, 3.7e-4)
    assert (h2.przz_a, h2.przz_b, h2.przz_power) == (1.518, 0.241, 1.0)
    assert np.isclose(h2.p2_at(np.pi / 2), h2.p2)                  # the angle dependence is normalized at the ZZMax angle
    assert sim.NoiseModel.for_device("reimei-E") == sim.NoiseModel.reimei()
    with pytest.raises(KeyError):
        sim.NoiseModel.for_device("H9-9E")


def test_scenario_builds_its_local_devices_from_its_emulator():
    sc = Scenario(name="t", layers=1, gate_scales=(1.0, 600.0), local_scales=(1.0, 450.0), shots=(8, 8), device="H2-2E",
                  memory_scaled=False)
    clients = build(sc, 0)[1]
    base = sim.NoiseModel.for_device("H2-2E")
    assert np.isclose(clients[1].device.noise.p2, 450.0 * base.p2) and clients[1].device.noise.p_idle == base.p_idle
    assert clients[1].device.noise.przz_b == base.przz_b and scenario_dict(sc)["device"] == "H2-2E"
    old = Scenario(name="t", layers=1, gate_scales=(1.0, 2.0), shots=(8, 8))
    assert build(old, 0)[1][1].device.noise.p2 == 2.0 * sim.NoiseModel.reimei().p2
    assert "device" not in scenario_dict(old)                      # records of scenarios without the field are unchanged


def _runner(tmp_path, monkeypatch):
    """scripts/run_emulator.py with a stand-in for qnexus and its results under ``tmp_path``."""
    import importlib.util

    from test_nexus_resume import FakeQnx

    fake = FakeQnx()
    monkeypatch.setitem(sys.modules, "qnexus", fake)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    spec = importlib.util.spec_from_file_location("run_emulator_devices", os.path.join(root, "scripts", "run_emulator.py"))
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    monkeypatch.setattr(runner, "ROOT", str(tmp_path))
    args = ["--backend", "nexus", "--name", "tiny", "--scenarios", "demonstration2", "--seeds", "900", "--rounds", "1",
            "--no-eval", "--stall-timeout", "0"]
    return fake, runner, args


def test_runner_uses_the_emulator_of_the_scenario_and_refuses_another(tmp_path, monkeypatch):
    from qfedqgt import scenarios as S

    fake, runner, args = _runner(tmp_path, monkeypatch)
    assert S.SCENARIOS["demonstration2"].device == "H2-2E"
    with pytest.raises(SystemExit):
        runner.main(args + ["--device", "reimei-E"])
    assert fake.started == []
    runner.main(args + ["--budget", "1e9"])
    assert fake.started and {c["device_name"] for c in fake.configs} == {"H2-2E"}


def test_runner_takes_the_budget_of_the_experiment(tmp_path, monkeypatch):
    from qfedqgt import scenarios as S
    from qfedqgt.nexus import NexusJobFatal

    fake, runner, args = _runner(tmp_path, monkeypatch)
    assert S.EMULATOR_EXPERIMENTS["demonstration2"]["budget"] == S.DEMO2_BUDGET
    monkeypatch.setitem(S.EMULATOR_EXPERIMENTS["demonstration2"], "budget", 10.0)
    with pytest.raises(NexusJobFatal, match="budget"):
        runner.main(args)                          # one round of one run needs more than ten credits
    assert fake.started == []
    runner.main(args + ["--budget", "1e9"])        # the option replaces the value of the experiment
    assert fake.started


def test_campaign_of_the_demonstration_fits_its_budget():
    """Credits of all programs of the campaign by the formula of ``program_cost``: eight runs, twenty rounds, evaluation."""
    from qfedqgt import scenarios as S
    from qfedqgt.nexus import program_cost

    sc = S.SCENARIOS["demonstration2"]
    t = sim.layered_ansatz(sc.n_qubits, sc.layers, sc.entangler, sc.encoding)
    cfg, exp = S.run_config("demonstration2"), S.EMULATOR_EXPERIMENTS["demonstration2"]
    runs, seg = len(S.DEMO2_SEEDS), exp["segments"]

    def cost(template, circuits, shots):           # programs of at most ``seg`` circuits
        return sum(program_cost(template, min(seg, circuits - s), shots) for s in range(0, circuits, seg))

    per_client = (2 * t.n_params + 1) * cfg.batch                  # shifted circuits and the features of a minibatch
    reference = cost(t, runs * 3 * 2 * per_client, S.DEMO2_SHOTS_REFERENCE)
    noisy = cost(t, runs * 3 * 6 * per_client, S.DEMO2_SHOTS_NOISY)
    echo = cost(t.echo(), runs * 2 * 8, cfg.echo_shots) + cost(t.echo(), runs * 6 * 8, cfg.echo_shots)
    evaluation = cost(t, runs * 3 * exp["tail"] * exp["eval_inputs"], cfg.eval_shots)
    total = cfg.rounds * (reference + noisy + echo) + evaluation
    assert runs == 8 and cfg.rounds == 20
    assert 0.95 * S.DEMO2_BUDGET < total < S.DEMO2_BUDGET < 195000.0
