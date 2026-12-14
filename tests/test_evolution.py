"""Every gate gadget equals its matrix exponential, the circuit equals the product formula,
and the formula converges to the exact dynamics at the expected rate."""

import itertools

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit.library import XXPlusYYGate
from qiskit.quantum_info import Operator
from scipy.linalg import expm

from schwinger.evolution import (
    TrotterSpec,
    append_diagonal,
    append_grouped_block,
    append_xy_bond,
    circuit_state,
    circuit_unitary,
    euler_zxz,
    evolution_circuit,
    exact_evolve,
    grouped_partition,
    plan_parity_network,
    step_sequence,
    trotter_unitary,
)
from schwinger.model import (
    PauliSum,
    SchwingerParams,
    background,
    bare_vacuum,
    build_pauli_hamiltonian,
    index_from_occupancy,
    pauli_sum_matrix,
    product_state,
    reference_hamiltonian,
)
from schwinger.observables import measurement_circuit

PARAMS = SchwingerParams(n_sites=4, m=1.0, J=2.0, ell=1.0)
PH = build_pauli_hamiltonian(PARAMS)
ORDERINGS = [tuple(o) for o in itertools.permutations(("Z", "even", "odd"))]


def same_up_to_phase(a, b, tol=1e-11):
    a, b = np.asarray(a).ravel(), np.asarray(b).ravel()
    k = np.argmax(np.abs(a))
    return np.abs(a * (b[k] / a[k]) - b).max() < tol


@pytest.mark.parametrize("w,dt", [(1.0, 0.37), (0.8, -1.1), (1.0, 0.0), (1.3, np.pi)])
def test_xy_bond_matches_expm_and_the_library_gate(w, dt):
    hop = PauliSum({((0, "X"), (1, "X")): w / 2, ((0, "Y"), (1, "Y")): w / 2})
    expected = expm(-1j * dt * pauli_sum_matrix(hop, 2))
    qc = QuantumCircuit(2)
    append_xy_bond(qc, 0, 1, w / 2, dt)
    assert np.abs(circuit_unitary(qc) - expected).max() < 1e-12
    assert np.abs(Operator(XXPlusYYGate(2 * w * dt, 0)).data - expected).max() < 1e-12
    assert qc.count_ops().get("cx", 0) == 2


@pytest.mark.parametrize(
    "w,za,zb,dt",
    [
        (1.0, 0.7, -0.3, 0.37),
        (0.8, 0.0, 0.0, 1.1),
        (1.3, 0.5, 0.5, 0.9),
        (1e-9, 0.6, -0.4, 0.8),
        (1.0, -0.9, 0.2, -0.7),
    ],
)
def test_grouped_block_matches_expm_with_two_cnots(w, za, zb, dt):
    block = PauliSum(
        {((0, "X"), (1, "X")): w / 2, ((0, "Y"), (1, "Y")): w / 2, ((0, "Z"),): za, ((1, "Z"),): zb}
    )
    expected = expm(-1j * dt * pauli_sum_matrix(block, 2))
    qc = QuantumCircuit(2)
    append_grouped_block(qc, 0, 1, w, za, zb, dt)
    assert np.abs(circuit_unitary(qc) - expected).max() < 1e-11
    assert qc.count_ops().get("cx", 0) == 2
    qc = QuantumCircuit(3)
    append_grouped_block(qc, 2, 1, w, za, zb, dt)
    on_other_pair = PauliSum(
        {((2, "X"), (1, "X")): w / 2, ((2, "Y"), (1, "Y")): w / 2, ((2, "Z"),): za, ((1, "Z"),): zb}
    )
    assert (
        np.abs(circuit_unitary(qc) - expm(-1j * dt * pauli_sum_matrix(on_other_pair, 3))).max()
        < 1e-11
    )


def test_euler_zxz_reconstructs_random_su2():
    rng = np.random.default_rng(5)
    Z, X = np.diag([1, -1]), np.array([[0, 1], [1, 0]])
    for _ in range(30):
        h = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
        U = expm(-1j * (h + h.conj().T))
        alpha, theta, beta = euler_zxz(U)
        R = expm(-1j * alpha * Z / 2) @ expm(-1j * theta * X / 2) @ expm(-1j * beta * Z / 2)
        assert same_up_to_phase(U, R, 1e-10)


@pytest.mark.parametrize("allocation", [0.0, 0.5, 1.0, 0.3])
def test_grouped_partition_sums_to_the_hamiltonian(allocation):
    pieces = grouped_partition(PH, allocation)
    total = pieces["Z"] + pieces["even"] + pieces["odd"]
    H = reference_hamiltonian(PARAMS).toarray()
    assert np.abs(pauli_sum_matrix(total, 4) + PH.constant * np.eye(16) - H).max() < 1e-10
    assert all(len(key) == 2 for key in pieces["Z"].terms)  # only ZZ terms stay behind
    assert ((0, "Z"), (2, "Z")) in pieces["Z"].terms
    assert pieces["even"].terms[((0, "Z"),)] == PH.diagonal.terms[((0, "Z"),)]  # a boundary site
    assert pieces["even"].terms.get(((1, "Z"),), 0.0) == pytest.approx(
        allocation * PH.diagonal.terms[((1, "Z"),)]
    )


@pytest.mark.parametrize("n_sites", [4, 6])
@pytest.mark.parametrize("dt", [0.37, -1.1])
def test_diagonal_synthesis_matches_expm_using_neighbour_cnots_only(n_sites, dt):
    hz = build_pauli_hamiltonian(SchwingerParams(n_sites=n_sites)).diagonal.without_identity()
    qc = QuantumCircuit(n_sites)
    append_diagonal(qc, hz, dt)
    assert (
        np.abs(circuit_unitary(qc) - expm(-1j * dt * pauli_sum_matrix(hz, n_sites))).max() < 1e-12
    )
    for inst in qc.data:
        if inst.operation.name == "cx":
            a, b = (qc.find_bit(q).index for q in inst.qubits)
            assert abs(a - b) == 1


def test_four_site_diagonal_block_costs_six_cnots():
    assert plan_parity_network(frozenset({0b011, 0b101, 0b110}), 4) == ((1, 0), (2, 1), (0, 1))
    qc = QuantumCircuit(4)
    append_diagonal(qc, PH.diagonal, 0.2)
    assert qc.count_ops()["cx"] == 6
    with pytest.raises(RuntimeError):
        plan_parity_network(frozenset({0b1001}), 4, beam=1)


def test_step_sequence_merges_touching_half_steps():
    seq = step_sequence(TrotterSpec(3, 1.0))
    assert seq[0] == ("Z", 0.5) and seq[-1] == ("Z", 0.5)
    assert [f for piece, f in seq[1:-1] if piece == "Z"] == [1.0, 1.0]
    assert sum(f for piece, f in seq if piece == "even") == pytest.approx(3.0)
    assert (
        step_sequence(TrotterSpec(2, 1.0, order=1)) == [("Z", 1.0), ("even", 1.0), ("odd", 1.0)] * 2
    )


@pytest.mark.parametrize("ordering", ORDERINGS)
@pytest.mark.parametrize("partition", ["standard", "grouped"])
@pytest.mark.parametrize("order", [1, 2])
def test_circuit_unitary_equals_the_matrix_product_formula(ordering, partition, order):
    spec = TrotterSpec(3, 1.1, order=order, ordering=ordering, partition=partition)
    assert (
        np.abs(circuit_unitary(evolution_circuit(PH, spec)) - trotter_unitary(PH, spec)).max()
        < 1e-10
    )


def test_standard_and_grouped_are_different_formulas_with_the_same_gate_count():
    standard, grouped = TrotterSpec(2, 1.6), TrotterSpec(2, 1.6, partition="grouped")
    assert np.abs(trotter_unitary(PH, standard) - trotter_unitary(PH, grouped)).max() > 1e-3

    def count(spec):
        return evolution_circuit(PH, spec, background(4)).count_ops()["cx"]

    assert count(standard) == count(grouped)


@pytest.mark.parametrize("partition", ["standard", "grouped"])
@pytest.mark.parametrize("order,ratio", [(1, 2.0), (2, 4.0)])
def test_approximation_error_shrinks_at_the_order_of_the_formula(partition, order, ratio):
    psi0 = bare_vacuum(4)
    exact = exact_evolve(reference_hamiltonian(PARAMS), psi0, [1.0])[0]
    errors = []
    for n_steps in (8, 16, 32):
        psi = (
            trotter_unitary(PH, TrotterSpec(n_steps, 1.0, order=order, partition=partition)) @ psi0
        )
        errors.append(np.linalg.norm(psi * np.exp(-1j * PH.constant) - exact))
    assert errors[0] / errors[1] == pytest.approx(ratio, rel=0.3)
    assert errors[1] / errors[2] == pytest.approx(ratio, rel=0.3)


def test_circuit_state_converges_to_the_exact_state():
    exact = exact_evolve(reference_hamiltonian(PARAMS), bare_vacuum(4), [1.5])[0]
    fidelities = []
    for n_steps in (2, 8, 32):
        psi = circuit_state(evolution_circuit(PH, TrotterSpec(n_steps, 1.5), background(4)))
        fidelities.append(abs(np.vdot(exact, psi)) ** 2)
    assert fidelities[0] < fidelities[1] < fidelities[2] and fidelities[2] > 1 - 1e-4


def test_exact_evolution_is_unitary_and_conserves_energy():
    H = reference_hamiltonian(PARAMS)
    states = exact_evolve(H, bare_vacuum(4), [0.0, 0.4, 1.3])
    assert np.allclose(np.linalg.norm(states, axis=1), 1.0)
    assert np.allclose(states[0], bare_vacuum(4))
    energies = [np.real(np.vdot(s, H @ s)) for s in states]
    assert np.allclose(energies, energies[0], atol=1e-10)


@pytest.mark.parametrize("w,t", [(1.0, 0.4), (0.37, 2.9), (2.5, -1.3)])
def test_two_site_hopping_reproduces_the_closed_form(w, t):
    """Two sites, m = J = 0: a fermion on site 0 stays with probability cos^2(w t)."""
    p = SchwingerParams(n_sites=2, m=0.0, J=0.0, ell=0.0, w=w)
    ph = build_pauli_hamiltonian(p)
    for n_steps in (1, 3):
        psi = circuit_state(evolution_circuit(ph, TrotterSpec(n_steps, abs(t)), initial_occ=[1, 0]))
        assert abs(psi[index_from_occupancy([1, 0])]) ** 2 == pytest.approx(
            np.cos(w * t) ** 2, abs=1e-12
        )
    exact = exact_evolve(reference_hamiltonian(p), product_state([1, 0]), [t])[0]
    assert abs(exact[index_from_occupancy([1, 0])]) ** 2 == pytest.approx(
        np.cos(w * t) ** 2, abs=1e-12
    )


def test_one_grouped_block_is_exact_for_two_sites_with_a_mass():
    """Rabi formula: with H = w(c0^dag c1 + h.c.) + m(n_0 - n_1) the fermion stays on site 0
    with probability 1 - w^2 sin^2(Omega t) / Omega^2, Omega = sqrt(m^2 + w^2)."""
    w, m, t = 1.0, 0.8, 1.7
    p = SchwingerParams(n_sites=2, m=m, J=0.0, ell=0.0, w=w)
    ph = build_pauli_hamiltonian(p)
    omega = np.hypot(m, w)
    stay = 1.0 - (w / omega) ** 2 * np.sin(omega * t) ** 2
    grouped = circuit_state(
        evolution_circuit(ph, TrotterSpec(1, t, order=1, partition="grouped"), [1, 0])
    )
    assert abs(grouped[index_from_occupancy([1, 0])]) ** 2 == pytest.approx(stay, abs=1e-12)
    plain = circuit_state(evolution_circuit(ph, TrotterSpec(1, t, order=1), [1, 0]))
    assert abs(abs(plain[index_from_occupancy([1, 0])]) ** 2 - stay) > 1e-3


def test_boundary_diagonal_pieces_can_be_left_out_without_changing_the_answer():
    spec = TrotterSpec(3, 1.2)
    full = QuantumCircuit(4)
    full.x([1, 3])
    full.compose(evolution_circuit(PH, spec), inplace=True)
    prepared = evolution_circuit(PH, spec, background(4))
    assert prepared.count_ops()["cx"] < full.count_ops()["cx"]
    assert same_up_to_phase(circuit_state(prepared), circuit_state(full))
    z_only = evolution_circuit(PH, spec, background(4), drop_trailing_diagonal=True)
    assert z_only.count_ops()["cx"] < prepared.count_ops()["cx"]

    def probabilities(qc, basis):
        measured = measurement_circuit(qc, basis).remove_final_measurements(inplace=False)
        return np.abs(circuit_state(measured)) ** 2

    assert np.allclose(probabilities(z_only, "Z"), probabilities(prepared, "Z"), atol=1e-12)
    assert not np.allclose(probabilities(z_only, "X"), probabilities(prepared, "X"), atol=1e-6)


def test_spec_validation():
    with pytest.raises(ValueError):
        TrotterSpec(0, 1.0)
    with pytest.raises(ValueError):
        TrotterSpec(1, 1.0, order=3)
    with pytest.raises(ValueError):
        TrotterSpec(1, 1.0, ordering=("Z", "Z", "even"))
    with pytest.raises(ValueError):
        TrotterSpec(1, 1.0, partition="magic")
    assert TrotterSpec(4, 2.0).at_time(1.0).dt == 0.25
