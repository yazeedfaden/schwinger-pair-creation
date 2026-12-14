"""The two Hamiltonian constructions agree with each other, with Martinez et al. and with
things I can work out by hand."""

import itertools

import numpy as np
import pytest
from qiskit.quantum_info import Statevector

from schwinger.model import (
    PauliSum,
    SchwingerParams,
    ZPolynomial,
    all_occupancies,
    background,
    bare_vacuum,
    build_pauli_hamiltonian,
    charges,
    diagonal_energy,
    excitation_number,
    ground_state,
    hopping_matrix,
    index_from_occupancy,
    link_field_polynomial,
    link_fields,
    pauli_matrix,
    pauli_sum_matrix,
    reference_hamiltonian,
    to_sparse_pauli_op,
    total_charge,
    total_charge_operator,
)

TOL = 1e-10
PARAM_SETS = [
    dict(m=0.5, J=1.0, ell=0.0),
    dict(m=1.0, J=2.0, ell=1.0),
    dict(m=-0.3, J=0.7, ell=0.5),
    dict(m=1.2, J=0.4, ell=-0.5, w=0.8),
    dict(m=0.0, J=0.0, ell=0.0),
]


def both(p):
    H_ref = reference_hamiltonian(p).toarray().astype(complex)
    H_pauli = pauli_sum_matrix(build_pauli_hamiltonian(p).total, p.n_sites)
    return H_ref, H_pauli


@pytest.mark.parametrize("n_sites", [2, 4, 6])
@pytest.mark.parametrize("kw", PARAM_SETS)
def test_occupation_and_pauli_hamiltonians_agree(n_sites, kw):
    H_ref, H_pauli = both(SchwingerParams(n_sites=n_sites, **kw))
    assert np.abs(H_ref - H_pauli).max() < TOL
    assert np.abs(H_ref - H_ref.conj().T).max() < TOL
    assert np.abs(H_ref.imag).max() < TOL


@pytest.mark.parametrize("n_sites", [2, 4, 6])
def test_total_charge_is_conserved_but_pair_number_is_not(n_sites):
    p = SchwingerParams(n_sites=n_sites, m=0.5, J=1.0, ell=0.5)
    Q = total_charge_operator(n_sites).toarray()
    for H in both(p):
        assert np.abs(H @ Q - Q @ H).max() < TOL
    N_ex = np.diag(excitation_number(all_occupancies(n_sites)).astype(float))
    H_ref, _ = both(p)
    assert np.abs(H_ref @ N_ex - N_ex @ H_ref).max() > 0.1


def martinez_equation_3(n_sites, w, m, J, epsilon_0):
    """Eq. 3 of Martinez et al. (2016) typed in literally, their site n on our qubit n - 1."""
    dim = 1 << n_sites

    def single(n, letter):
        return pauli_matrix(((n - 1, letter),), n_sites)

    def sigma(n, sign):
        return (single(n, "X") + sign * 1j * single(n, "Y")) / 2

    H = np.zeros((dim, dim), dtype=complex)
    for n in range(1, n_sites):
        H += w * (sigma(n, +1) @ sigma(n + 1, -1) + sigma(n, -1) @ sigma(n + 1, +1))
    for n in range(1, n_sites + 1):
        H += (m / 2) * (-1) ** n * single(n, "Z")
    for n in range(1, n_sites):
        L = epsilon_0 * np.eye(dim)
        for site in range(1, n + 1):
            L = L + 0.5 * (single(site, "Z") + (-1) ** site * np.eye(dim))
        H += J * L @ L
    return H


@pytest.mark.parametrize("n_sites", [2, 4, 6])
def test_matches_martinez_equation_3_with_epsilon_0_equal_minus_ell(n_sites):
    p = SchwingerParams(n_sites=n_sites, m=1.0, J=2.0, ell=1.0)
    H_ref, _ = both(p)
    assert np.abs(martinez_equation_3(n_sites, 1.0, 1.0, 2.0, -1.0) - H_ref).max() < 1e-12
    assert np.abs(martinez_equation_3(n_sites, 1.0, 1.0, 2.0, +1.0) - H_ref).max() > 1.0


@pytest.mark.parametrize("n_sites", [2, 4])
def test_qiskit_sparse_pauli_op_agrees_and_puts_qubit_zero_rightmost(n_sites):
    p = SchwingerParams(n_sites=n_sites, m=0.5, J=1.0, ell=0.5)
    H_lib = to_sparse_pauli_op(build_pauli_hamiltonian(p).total, n_sites).to_matrix()
    assert np.abs(H_lib - both(p)[0]).max() < TOL
    assert to_sparse_pauli_op(PauliSum({((0, "X"),): 1.0}), 2).paulis.to_labels() == ["IX"]


def test_occupying_an_even_site_costs_plus_m_and_an_odd_site_minus_m():
    p = SchwingerParams(n_sites=2, m=0.9, J=0.0)
    for H in both(p):
        assert H[1, 1] == pytest.approx(0.9)  # index 1 = site 0 filled
        assert H[2, 2] == pytest.approx(-0.9)  # index 2 = site 1 filled


def test_nearest_neighbour_hopping_elements_are_plus_w():
    H = reference_hamiltonian(SchwingerParams(n_sites=4, m=0.0, J=0.0, w=1.5)).toarray()
    i, j = index_from_occupancy([0, 1, 0, 1]), index_from_occupancy([1, 0, 0, 1])
    assert H[i, j] == pytest.approx(1.5) and H[j, i] == pytest.approx(1.5)
    assert H[i, index_from_occupancy([1, 1, 0, 0])] == 0.0  # sites 1 and 3 are not neighbours
    assert H[i, index_from_occupancy([0, 0, 0, 1])] == 0.0  # the number of fermions changed


def test_fermion_sign_matches_the_jordan_wigner_string():
    """c_j^dag c_{j+2} + h.c. = (X_j Z_{j+1} X_{j+2} + Y_j Z_{j+1} Y_{j+2}) / 2."""
    H_nnn = hopping_matrix(4, distance=2).toarray()
    with_string, without = PauliSum(), PauliSum()
    for j in range(2):
        for letter in "XY":
            with_string.add(((j, letter), (j + 1, "Z"), (j + 2, letter)), 0.5)
            without.add(((j, letter), (j + 2, letter)), 0.5)
    assert np.abs(H_nnn - pauli_sum_matrix(with_string, 4)).max() < TOL
    assert np.abs(H_nnn - pauli_sum_matrix(without, 4)).max() > 0.5
    assert H_nnn[index_from_occupancy([1, 1, 0, 0]), index_from_occupancy([0, 1, 1, 0])] == -1.0


@pytest.mark.parametrize("n_sites", [2, 4, 6])
def test_free_fermion_spectrum_at_zero_coupling(n_sites):
    p = SchwingerParams(n_sites=n_sites, m=0.6, J=0.0, w=1.1)
    h = np.diag(p.m * (-1.0) ** np.arange(n_sites)) + p.w * (
        np.eye(n_sites, k=1) + np.eye(n_sites, k=-1)
    )
    single = np.linalg.eigvalsh(h)
    subset_sums = sorted(
        sum(single[list(c)])
        for r in range(n_sites + 1)
        for c in itertools.combinations(range(n_sites), r)
    )
    for H in both(p):
        assert np.allclose(np.linalg.eigvalsh(H), subset_sums, atol=1e-9)


def test_pauli_term_structure_for_four_sites():
    ph = build_pauli_hamiltonian(SchwingerParams(n_sites=4, m=0.5, J=1.0, ell=0.3))
    counts = {}
    for key in ph.total.terms:
        label = "".join(letter for _, letter in key) or "I"
        counts[label] = counts.get(label, 0) + 1
    assert counts == {"I": 1, "Z": 4, "ZZ": 3, "XX": 3, "YY": 3}
    assert len(ph.even_bonds) == 4 and len(ph.odd_bonds) == 2


def test_electric_term_for_two_sites_matches_the_hand_expansion():
    p = SchwingerParams(n_sites=2, m=0.0, J=0.8, ell=0.3)
    # L_0 = ell + (1 - Z_0)/2, so J L_0^2 = J[(ell + 1/2)^2 + 1/4] - J (ell + 1/2) Z_0
    terms = build_pauli_hamiltonian(p).diagonal.terms
    assert terms[()] == pytest.approx(p.J * ((p.ell + 0.5) ** 2 + 0.25))
    assert terms[((0, "Z"),)] == pytest.approx(-p.J * (p.ell + 0.5))


def test_link_field_polynomial_evaluates_like_the_classical_field():
    rng = np.random.default_rng(3)
    for _ in range(10):
        occ = rng.integers(0, 2, size=6)
        z = 1 - 2 * occ
        fields = link_fields(occ, 0.4)
        for j in range(5):
            poly = link_field_polynomial(j, 0.4)
            value = sum(c * np.prod([z[q] for q in key]) for key, c in poly.terms.items())
            assert value == pytest.approx(fields[j])
    sq = (ZPolynomial.z(0) + ZPolynomial.z(1)) * (ZPolynomial.z(0) + ZPolynomial.z(1))
    assert sq.terms == {frozenset(): 2.0, frozenset([0, 1]): 2.0}


def test_bit_order_conventions_match_qiskit():
    assert background(4).tolist() == [0, 1, 0, 1]
    assert index_from_occupancy([0, 1, 0, 1]) == 10
    assert all_occupancies(4)[10].tolist() == [0, 1, 0, 1]
    assert index_from_occupancy(all_occupancies(4)).tolist() == list(range(16))
    assert Statevector(bare_vacuum(4)).probabilities_dict() == {"1010": pytest.approx(1.0)}


def test_charges_fields_and_pairs_of_a_pattern():
    occ = np.array([1, 0, 0, 1])  # the fermion on site 1 moved to site 0
    assert charges(occ).tolist() == [1, -1, 0, 0]
    assert link_fields(occ, 0.0).tolist() == [1.0, 0.0, 0.0]
    assert link_fields(occ, -1.0).tolist() == [0.0, -1.0, -1.0]
    assert excitation_number(occ) == 2 and total_charge(occ) == 0
    assert excitation_number(background(6)) == 0
    assert diagonal_energy(background(4), SchwingerParams(4, 0.7, 1.3, 0.4)) == pytest.approx(
        -1.4 + 1.3 * 3 * 0.16
    )


def test_bare_vacuum_is_not_the_ground_state_unless_the_mass_is_large():
    psi0 = bare_vacuum(4)
    for m, expected in ((0.5, 0.95), (50.0, 0.999)):
        H = reference_hamiltonian(SchwingerParams(4, m, 1.0, 0.0))
        energy, ground = ground_state(H, 4)
        assert np.allclose(H @ ground, energy * ground, atol=1e-10)
        overlap = abs(np.vdot(ground, psi0)) ** 2
        assert (overlap < expected) if m < 1 else (overlap > expected)


def test_parameter_validation():
    with pytest.raises(ValueError):
        SchwingerParams(n_sites=3)
    with pytest.raises(ValueError):
        SchwingerParams(J=-1.0)
    with pytest.raises(ValueError):
        SchwingerParams(w=0.0)
