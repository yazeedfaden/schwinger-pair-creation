"""Observables from states and from shots agree with operator expectation values; decoding,
postselection and the bootstrap behave."""

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

from schwinger.evolution import TrotterSpec, circuit_state, evolution_circuit, exact_evolve
from schwinger.model import (
    PauliSum,
    SchwingerParams,
    all_occupancies,
    bare_vacuum,
    build_pauli_hamiltonian,
    pauli_sum_matrix,
    product_state,
    reference_hamiltonian,
    total_charge_operator,
)
from schwinger.observables import (
    Shots,
    bootstrap_std,
    diagonal_observables,
    hopping_from_shots,
    measurement_circuit,
    observable_pauli_sums,
    postselect_neutral,
    probability_observables,
    sample_shots,
    shots_from_counts,
    state_observables,
)

PARAMS = SchwingerParams(n_sites=4, m=0.5, J=1.0, ell=0.5)
PH = build_pauli_hamiltonian(PARAMS)


def random_state(rng, dim=16):
    psi = rng.normal(size=dim) + 1j * rng.normal(size=dim)
    return psi / np.linalg.norm(psi)


def test_bare_vacuum_has_no_pairs_and_a_uniform_field():
    obs = state_observables(bare_vacuum(4), PARAMS, PH)
    assert obs["site_occupation"] == [0, 1, 0, 1]
    assert obs["link_field"] == [0.5, 0.5, 0.5]
    assert obs["pair_number"] == 0 and obs["total_charge"] == 0 and obs["neutral_fraction"] == 1
    assert obs["electric_energy"] == pytest.approx(PARAMS.J * 3 * 0.25)
    assert obs["mass_energy"] == pytest.approx(-2 * PARAMS.m)
    assert obs["hopping_energy"] == 0.0


def test_observables_match_operator_expectation_values():
    rng = np.random.default_rng(11)
    H = reference_hamiltonian(PARAMS).toarray()
    Q = total_charge_operator(4).toarray()
    sums = observable_pauli_sums(PARAMS)
    for _ in range(5):
        psi = random_state(rng)
        obs = state_observables(psi, PARAMS, PH)

        def expect(M):
            return np.real(np.vdot(psi, M @ psi))

        assert obs["total_charge"] == pytest.approx(expect(Q))
        assert obs["energy"] == pytest.approx(expect(H))
        assert obs["pair_number"] == pytest.approx(expect(pauli_sum_matrix(sums["pair_number"], 4)))
        assert obs["electric_energy"] == pytest.approx(
            expect(pauli_sum_matrix(sums["electric_energy"], 4))
        )
        for j in range(3):
            assert obs["link_field"][j] == pytest.approx(
                expect(pauli_sum_matrix(sums[f"link_{j}"], 4))
            )
        for j in range(4):
            n_j = pauli_sum_matrix(PauliSum({(): 0.5, ((j, "Z"),): -0.5}), 4)
            assert obs["site_occupation"][j] == pytest.approx(expect(n_j))


def test_electric_energy_averages_the_square_of_the_field_per_shot():
    psi = (product_state([1, 0, 0, 1]) + bare_vacuum(4)) / np.sqrt(2)
    obs = probability_observables(np.abs(psi) ** 2, SchwingerParams(4, 0.0, 1.0, 0.0))
    assert obs["link_field"][0] == pytest.approx(0.5)
    assert obs["electric_energy"] == pytest.approx(0.5)  # not 0.25


def test_postselected_probabilities_drop_charged_patterns():
    psi = np.sqrt(0.9) * bare_vacuum(4) + np.sqrt(0.1) * product_state([1, 1, 1, 0])
    raw = probability_observables(np.abs(psi) ** 2, PARAMS)
    assert raw["neutral_fraction"] == pytest.approx(0.9) and raw["total_charge"] == pytest.approx(
        0.1
    )
    kept = probability_observables(np.abs(psi) ** 2, PARAMS, postselect=True)
    assert kept["pair_number"] == pytest.approx(0.0) and kept["neutral_fraction"] == 1.0


def test_hopping_from_x_and_y_probabilities_is_exact():
    base = evolution_circuit(PH, TrotterSpec(2, 0.9))
    psi = circuit_state(base)
    rows = all_occupancies(4)
    settings = {}
    for basis in ("X", "Y"):
        probs = Statevector(
            measurement_circuit(base, basis).remove_final_measurements(inplace=False)
        ).probabilities()
        counts = np.round(probs * 1e9).astype(int)  # a billion shots, no sampling noise
        settings[basis] = Shots(rows[counts > 0], counts[counts > 0])
    estimate = hopping_from_shots(settings["X"], settings["Y"], PH)
    assert estimate == pytest.approx(state_observables(psi, PARAMS, PH)["hopping_energy"], abs=1e-6)


def test_counts_decode_with_site_zero_on_the_right():
    shots = shots_from_counts({"0011": 30, "1100": 70}, 4)
    assert shots.total == 100
    by_row = {tuple(r): c for r, c in zip(shots.rows.tolist(), shots.counts.tolist())}
    assert by_row == {(1, 1, 0, 0): 30, (0, 0, 1, 1): 70}
    prep = QuantumCircuit(4)
    prep.x([0, 2, 3])
    qc = measurement_circuit(prep, "Z")
    probs = Statevector(qc.remove_final_measurements(inplace=False)).probabilities_dict()
    assert probs == {"1101": pytest.approx(1.0)}


def test_sampled_shots_reproduce_the_distribution_and_postselection_keeps_neutral_rows():
    probs = np.abs(random_state(np.random.default_rng(2))) ** 2
    shots = sample_shots(probs, 200000, np.random.default_rng(0))
    assert shots.total == 200000
    assert np.allclose(shots.weights @ shots.rows, probs @ all_occupancies(4), atol=0.01)
    kept, fraction = postselect_neutral(shots)
    assert np.all(np.sum(kept.rows - [0, 1, 0, 1], axis=1) == 0)
    assert fraction == pytest.approx(
        probability_observables(probs, PARAMS)["neutral_fraction"], abs=0.01
    )
    assert diagonal_observables(kept.rows, kept.weights, PARAMS)["neutral_fraction"] == 1.0


def test_bootstrap_std_shrinks_with_more_shots():
    psi = (product_state([1, 0, 0, 1]) + bare_vacuum(4)) / np.sqrt(2)
    probs = np.abs(psi) ** 2

    def pair(s):
        return diagonal_observables(s.rows, s.weights, PARAMS)["pair_number"]

    stds = [
        bootstrap_std(sample_shots(probs, n, np.random.default_rng(1)), pair, 300, 3)
        for n in (200, 3200)
    ]
    assert stds[1] < stds[0] / 2.5
    assert stds[0] == pytest.approx(0.5 / np.sqrt(200), rel=0.3)  # a coin flip between 0 and 1 pair


def test_exact_dynamics_conserve_energy_and_charge():
    H = reference_hamiltonian(PARAMS)
    series = [
        state_observables(psi, PARAMS, PH)
        for psi in exact_evolve(H, bare_vacuum(4), np.linspace(0, 3, 7))
    ]
    assert np.allclose([s["energy"] for s in series], series[0]["energy"], atol=1e-10)
    assert np.allclose([s["total_charge"] for s in series], 0.0, atol=1e-12)
    assert max(s["pair_number"] for s in series) > 0.05
