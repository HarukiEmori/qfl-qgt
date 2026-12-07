"""Experiment definitions shared by the local simulations and the emulator runs."""
from __future__ import annotations

from dataclasses import dataclass, asdict, fields, replace

import numpy as np

from . import data, sim
from .federated import Client, LocalBackend, LocalExecutor, Method, RunConfig, method_spec, run_federated
from .model import VQC

__all__ = ["Scenario", "build", "make_methods", "simulate", "scenario_dict"]


@dataclass(frozen=True)
class Scenario:
    """A federated task: model, data partition, and the device profile of every client."""
    name: str = "default"
    classes: tuple = (0, 1)
    n_qubits: int = 4
    layers: int = 2
    beta: float = 4.0
    angle_scale: float = 0.5
    n_train_per_class: int = 400
    n_test_per_class: int = 100
    n_per_client: int = 40
    alpha: float | None = None            # Dirichlet concentration of the label partition (None: IID)
    gate_scales: tuple = (1.0, 1.0) + (120.0,) * 8      # noise scale of each client's device
    shots: tuple = (50, 50) + (2,) * 8                  # shots per circuit of each client
    eval_scale: float = 1.0               # noise scale of the reference device used for evaluation
    local_scales: tuple | None = None     # noise scales of the local model, if they differ from gate_scales
    init_width: float = 0.5               # initial parameters are uniform in [-init_width, init_width]
    # fields of the second design of the demonstration (the defaults reproduce the earlier scenarios)
    readout: tuple | None = None          # readout qubit of every class (None: the first qubits)
    encoding: tuple | None = None         # input component encoded by every qubit (None: component q on qubit q)
    entangler: str = "linear"             # pairs and order of the entangling gates (qfedqgt.sim.entangling_pairs)
    memory_scaled: bool = True            # False: the multiplier of a device scales its gate faults only
    loss: str = "ce"                      # loss of the classifier (qfedqgt.model.VQC)
    emission_fixed: bool = False          # True: on the emulator the multiplier does not scale the spontaneous emission
    device: str = "reimei-E"              # emulator of the scenario: its error parameters define the local model

    @property
    def n_clients(self) -> int:
        return len(self.gate_scales)


SECOND_DESIGN_FIELDS = ("readout", "encoding", "entangler", "memory_scaled", "loss", "emission_fixed", "device")


def scenario_dict(sc: Scenario) -> dict:
    """``sc`` as a dictionary.  The fields of the second design are left out while they have their default values,
    so that the records of the earlier scenarios are reproduced unchanged."""
    out = asdict(sc)
    defaults = {f.name: f.default for f in fields(Scenario)}
    for name in SECOND_DESIGN_FIELDS:
        if out[name] == defaults[name]:
            del out[name]
    return out


def build(sc: Scenario, seed: int, base_noise: sim.NoiseModel | None = None, device_factory=None):
    """Model, clients, initial parameters, data, and the evaluation device.

    By default every client owns a :class:`LocalBackend` with the gate-level noise model
    scaled by its ``gate_scale`` (or by its entry of ``local_scales``, which holds the multipliers
    of the local model that reproduce the echo survival of the emulator at ``gate_scales``).
    ``device_factory(gate_scale, role, index)`` can supply other device objects, for example
    emulator profiles for :class:`qfedqgt.nexus.NexusExecutor`.
    """
    base = base_noise or sim.NoiseModel.for_device(sc.device)
    t = sim.layered_ansatz(sc.n_qubits, sc.layers, sc.entangler, sc.encoding)
    model = VQC(t, len(sc.classes), beta=sc.beta, readout=sc.readout, loss=sc.loss)
    memory = None if sc.memory_scaled else 1.0     # multiplier of the idling faults (None: that of the gates)
    ds = data.load_mnist(sc.classes, t.n_data, sc.n_train_per_class, sc.n_test_per_class,
                         angle_scale=sc.angle_scale, seed=seed)
    parts = data.partition(ds.y_train, sc.n_clients, sc.n_per_client, sc.alpha, seed=seed)
    clients = []
    local = sc.local_scales or sc.gate_scales
    for k, idx in enumerate(parts):
        if device_factory is None:
            device = LocalBackend(base.scaled(local[k], memory=memory), seed=10_000 * (seed + 1) + k)
        else:
            device = device_factory(sc.gate_scales[k], "client", k)
        clients.append(Client(ds.X_train[idx], ds.y_train[idx], device, sc.shots[k], name=f"client{k}"))
    theta0 = np.random.default_rng(1000 + seed).uniform(-sc.init_width, sc.init_width, size=t.n_params)
    if device_factory is None:
        eval_device = LocalBackend(base.scaled(sc.eval_scale, memory=memory), seed=777 + seed)
    else:
        eval_device = device_factory(sc.eval_scale, "eval", -1)
    return model, clients, theta0, ds, eval_device


def make_methods(lrs: dict, eps: float = 0.05, scenario: str | None = None) -> list:
    """``{name: learning rate}`` -> list of :class:`Method`, with the rules as used in the results of ``scenario``."""
    return [Method(name=name, lr=lr, eps=eps, **method_spec(name, scenario)) for name, lr in lrs.items()]


def simulate(sc: Scenario, lrs: dict, cfg: RunConfig, seed: int, eps: float = 0.05,
             base_noise: sim.NoiseModel | None = None, evaluate_on_device: bool = True) -> dict:
    """One federated run of several methods on the local simulator (methods run in lockstep)."""
    model, clients, theta0, ds, eval_backend = build(sc, seed, base_noise)
    cfg = replace(cfg, seed=seed)
    return run_federated(model, clients, make_methods(lrs, eps, sc.name), cfg, theta0, ds.X_test, ds.y_test,
                         LocalExecutor(), eval_backend if evaluate_on_device else None)
