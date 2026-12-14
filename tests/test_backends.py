"""The Torino simulation: layout, routing bookkeeping, native gates, noise and readout."""

import numpy as np
import pytest
from qiskit import QuantumCircuit

from schwinger.backends import LAYOUT, TorinoSimulator, apply_readout_error, ideal_probabilities
from schwinger.evolution import TrotterSpec, default_recipe, evolution_circuit
from schwinger.model import SchwingerParams, background, build_pauli_hamiltonian
from schwinger.observables import measurement_circuit, probability_observables, sample_shots

PARAMS = SchwingerParams(n_sites=4, m=1.0, J=2.0, ell=1.0)
PH = build_pauli_hamiltonian(PARAMS)


@pytest.fixture(scope="module")
def noisy():
    return TorinoSimulator(seed=1)


@pytest.fixture(scope="module")
def clean():
    return TorinoSimulator(seed=1, noise=False)


def test_layout_is_a_connected_path_on_torino(noisy):
    edges = {tuple(e) for e in noisy.backend.coupling_map.get_edges()}
    for a, b in zip(LAYOUT[:-1], LAYOUT[1:]):
        assert (a, b) in edges or (b, a) in edges


def test_routed_circuit_probabilities_match_the_statevector(clean):
    """A circuit the transpiler must permute (two-qubit gates between non-neighbours)."""
    qc = QuantumCircuit(4)
    qc.x([1, 3])
    qc.h(0)
    qc.rzz(0.7, 0, 2)
    qc.rzz(0.4, 1, 3)
    qc.cx(0, 3)
    qc.ry(0.3, 2)
    qc.rzz(0.5, 0, 2)
    qc.cx(3, 1)
    measured = measurement_circuit(qc, "Z")
    final = clean.compile(measured).layout.final_index_layout()
    assert sorted(final) == sorted(LAYOUT) and tuple(final) != LAYOUT
    assert np.abs(clean.probabilities(measured) - ideal_probabilities(measured)).max() < 1e-10


def test_evolution_circuit_compiles_to_native_gates_on_the_chosen_qubits(clean):
    qc = measurement_circuit(evolution_circuit(PH, default_recipe(1.5), background(4), True), "Z")
    compiled = clean.compile(qc)
    assert set(compiled.count_ops()) <= {"cz", "rz", "sx", "x", "measure", "barrier"}
    assert sorted(compiled.layout.final_index_layout()) == sorted(LAYOUT)
    assert 0 < clean.two_qubit_gates(qc) <= 2 * qc.count_ops()["cx"]
    assert np.abs(clean.probabilities(qc) - ideal_probabilities(qc)).max() < 1e-10


def test_noise_leaks_charge_and_postselection_recovers_part_of_it(noisy):
    qc = measurement_circuit(
        evolution_circuit(PH, TrotterSpec(4, 1.5, partition="grouped"), background(4), True), "Z"
    )
    exact = probability_observables(ideal_probabilities(qc), PARAMS)
    raw = probability_observables(noisy.probabilities(qc), PARAMS)
    kept = probability_observables(noisy.probabilities(qc), PARAMS, postselect=True)
    assert exact["neutral_fraction"] == pytest.approx(1.0, abs=1e-12)
    assert 0.8 < raw["neutral_fraction"] < 0.99
    assert abs(kept["pair_number"] - exact["pair_number"]) < abs(
        raw["pair_number"] - exact["pair_number"]
    )
    assert abs(raw["pair_number"] - exact["pair_number"]) < 0.1


def test_noisy_probabilities_are_reproducible_and_sampled_shots_follow_them(noisy):
    qc = measurement_circuit(
        evolution_circuit(PH, TrotterSpec(2, 1.0, partition="grouped"), background(4), True), "Z"
    )
    probs = noisy.probabilities(qc)
    assert np.allclose(probs, noisy.probabilities(qc))
    assert probs.sum() == pytest.approx(1.0) and probs.min() >= 0
    shots = sample_shots(probs, 50000, np.random.default_rng(0))
    assert np.allclose(
        shots.weights @ shots.rows,
        probability_observables(probs, PARAMS)["site_occupation"],
        atol=0.01,
    )


def test_readout_error_mixing_is_a_stochastic_map():
    probs = np.array([0.5, 0.3, 0.2, 0.0])
    identity = np.eye(2)
    assert np.allclose(apply_readout_error(probs, [identity, identity]), probs)
    flip = np.array([[0.9, 0.1], [0.2, 0.8]])  # P(read j | true i) in row i
    mixed = apply_readout_error(probs, [flip, identity])
    assert mixed.sum() == pytest.approx(1.0)
    # reading 00 means the true 00 was kept or the true 01 was flipped on qubit 0
    assert mixed[0] == pytest.approx(0.9 * 0.5 + 0.2 * 0.3)
    assert mixed[1] == pytest.approx(0.8 * 0.3 + 0.1 * 0.5)
