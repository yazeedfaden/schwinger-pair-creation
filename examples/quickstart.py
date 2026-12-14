"""Build the 4-site Hamiltonian two ways, evolve the bare vacuum exactly, then run one
Trotter circuit with 4000 shots and compare. Runs in a few seconds without any noise model."""

import numpy as np

from schwinger.evolution import circuit_state, default_recipe, evolution_circuit, exact_evolve
from schwinger.model import (
    SchwingerParams,
    background,
    bare_vacuum,
    build_pauli_hamiltonian,
    ground_state,
    pauli_sum_matrix,
    reference_hamiltonian,
)
from schwinger.observables import (
    diagonal_observables,
    postselect_neutral,
    sample_shots,
    state_observables,
)

p = SchwingerParams(n_sites=4, m=1.0, J=2.0, ell=1.0)
H = reference_hamiltonian(p).toarray()
ph = build_pauli_hamiltonian(p)
difference = np.abs(H - pauli_sum_matrix(ph.total, 4)).max()
print(f"largest difference between the two Hamiltonians: {difference:.1e}")

psi0 = bare_vacuum(4)
energy, ground = ground_state(H, 4)
overlap = abs(np.vdot(ground, psi0)) ** 2
print(f"bare vacuum energy {np.real(psi0 @ H @ psi0):+.3f} w, true ground state {energy:+.3f} w")
print(f"overlap of the bare vacuum with the ground state: {overlap:.2f}")

t = 1.5
exact = state_observables(exact_evolve(H, psi0, [t])[0], p, ph)
fields = np.round(exact["link_field"], 3)
print(f"exact at t = {t}: pair number {exact['pair_number']:.3f}, link fields {fields}")

spec = default_recipe(t)
qc = evolution_circuit(ph, spec, initial_occ=background(4))
ideal = state_observables(circuit_state(qc), p, ph)
print(f"circuit with {spec.n_steps} Trotter steps: pair number {ideal['pair_number']:.3f}")

shots = sample_shots(np.abs(circuit_state(qc)) ** 2, 4000, np.random.default_rng(1))
kept, fraction = postselect_neutral(shots)
sampled = diagonal_observables(kept.rows, kept.weights, p)
print(
    f"4000 ideal shots, {fraction:.0%} with charge zero: pair number {sampled['pair_number']:.3f}"
)
