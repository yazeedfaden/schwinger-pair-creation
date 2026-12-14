"""Pair number, electric energy and link fields from exact states or from measured shots,
the three measurement settings, charge postselection and a bootstrap for error bars."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit

from .model import (
    PauliHamiltonian,
    SchwingerParams,
    ZPolynomial,
    all_occupancies,
    background,
    build_pauli_hamiltonian,
    link_field_polynomial,
    link_fields,
    occupancy_polynomial,
    pauli_sum_matrix,
    total_charge,
)


def diagonal_observables(rows, weights, p: SchwingerParams) -> dict:
    """Everything that can be read from Z-basis outcomes: weighted occupancy rows in."""
    rows = np.asarray(rows, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    q = rows - background(p.n_sites)
    L = link_fields(rows, p.ell)
    Q = q.sum(axis=1)
    signs = (-1.0) ** np.arange(p.n_sites)
    return {
        "pair_number": float(weights @ np.abs(q).sum(axis=1)) / 2.0,
        "electric_energy": float(p.J * (weights @ (L**2).sum(axis=1))),
        "link_field": (weights @ L).tolist(),
        "site_occupation": (weights @ rows).tolist(),
        "mass_energy": float(p.m * (weights @ (rows @ signs))),
        "total_charge": float(weights @ Q),
        "neutral_fraction": float(weights[Q == 0].sum()),
    }


def probability_observables(probs, p: SchwingerParams, postselect: bool = False) -> dict:
    """Observables of a Z-basis outcome distribution, optionally conditioned on charge zero."""
    probs = np.asarray(probs, dtype=np.float64)
    rows = all_occupancies(p.n_sites)
    if postselect:
        probs = np.where(total_charge(rows) == 0, probs, 0.0)
    return diagonal_observables(rows, probs / probs.sum(), p)


def state_observables(psi: np.ndarray, p: SchwingerParams, ph: PauliHamiltonian) -> dict:
    """Exact observables of a statevector, including the hopping and total energy."""
    out = probability_observables(np.abs(psi) ** 2, p)
    hop = pauli_sum_matrix(ph.hopping, p.n_sites)
    out["hopping_energy"] = float(np.real(np.vdot(psi, hop @ psi)))
    out["energy"] = out["mass_energy"] + out["electric_energy"] + out["hopping_energy"]
    return out


def observable_pauli_sums(p: SchwingerParams) -> dict:
    """Pair number, electric energy, energy and each link field as Pauli sums (for the export)."""
    n = p.n_sites
    excitations = ZPolynomial()
    for j in range(n):
        occ = occupancy_polynomial(j)
        excitations = excitations + (occ if j % 2 == 0 else ZPolynomial.constant(1.0) + occ * -1.0)
    electric = ZPolynomial()
    for j in range(n - 1):
        field = link_field_polynomial(j, p.ell)
        electric = electric + field * field * p.J
    out = {
        "pair_number": (excitations * 0.5).to_pauli_sum(),
        "electric_energy": electric.to_pauli_sum(),
        "energy": build_pauli_hamiltonian(p).total,
    }
    for j in range(n - 1):
        out[f"link_{j}"] = link_field_polynomial(j, p.ell).to_pauli_sum()
    return out


def measurement_circuit(base: QuantumCircuit, basis: str) -> QuantumCircuit:
    """Rotate every qubit into the X, Y or Z basis and measure qubit j into classical bit j."""
    qc = base.copy()
    n = qc.num_qubits
    qc.add_register(ClassicalRegister(n, "c"))
    for q in range(n):
        if basis == "Y":
            qc.sdg(q)
        if basis in ("X", "Y"):
            qc.h(q)
    qc.measure(range(n), range(n))
    return qc


@dataclass
class Shots:
    """The distinct measured occupancy rows and how often each came up."""

    rows: np.ndarray
    counts: np.ndarray

    @property
    def total(self) -> int:
        return int(self.counts.sum())

    @property
    def weights(self) -> np.ndarray:
        return self.counts / self.total

    def resampled(self, rng: np.random.Generator) -> "Shots":
        counts = rng.multinomial(self.total, self.weights)
        return Shots(self.rows[counts > 0], counts[counts > 0])


def shots_from_counts(counts: dict, n_sites: int) -> Shots:
    """Qiskit counts to rows; the rightmost label character is classical bit 0, so site 0."""
    rows = np.array([[int(ch) for ch in label[::-1]] for label in counts], dtype=np.int8)
    return Shots(rows.reshape(-1, n_sites), np.array(list(counts.values()), dtype=np.int64))


def sample_shots(probs, n_shots: int, rng: np.random.Generator) -> Shots:
    """Draw outcomes from a Z-basis probability distribution."""
    probs = np.asarray(probs, dtype=np.float64)
    counts = rng.multinomial(n_shots, probs / probs.sum())
    keep = counts > 0
    return Shots(all_occupancies(int(np.log2(probs.size)))[keep], counts[keep])


def postselect_neutral(shots: Shots) -> tuple[Shots, float]:
    """Keep only the shots with total charge zero; also returns the fraction kept."""
    keep = total_charge(shots.rows) == 0
    return Shots(shots.rows[keep], shots.counts[keep]), shots.counts[keep].sum() / shots.total


def hopping_from_shots(x: Shots, y: Shots, ph: PauliHamiltonian) -> float:
    """Hopping energy from the X and Y settings: <X_j X_j+1> is the product of two outcomes."""
    sx, sy = 1.0 - 2.0 * x.rows, 1.0 - 2.0 * y.rows
    total = 0.0
    for key, coeff in ph.hopping.items():
        (a, letter), (b, _) = key
        signs, weights = (sx, x.weights) if letter == "X" else (sy, y.weights)
        total += coeff * float(weights @ (signs[:, a] * signs[:, b]))
    return total


def bootstrap_std(shots: Shots, estimate, n_boot: int = 200, seed: int = 0):
    """Standard deviation of estimate(shots) when the shots are redrawn from themselves."""
    rng = np.random.default_rng(seed)
    draws = np.array([estimate(shots.resampled(rng)) for _ in range(n_boot)])
    return draws.std(axis=0, ddof=1)
