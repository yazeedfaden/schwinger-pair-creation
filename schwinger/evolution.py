"""Exact time evolution and the second-order product-formula (Trotter) circuits."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, Statevector
from scipy.linalg import expm

from .model import PauliHamiltonian, PauliSum, pauli_sum_matrix

DEFAULT_STEPS = 3  # chosen from the step sweep in scripts/run_experiments.py (figure 3)


def exact_evolve(H, psi0: np.ndarray, times) -> np.ndarray:
    """psi(t) = exp(-iHt) psi0 for every t, as an array of shape (len(times), dim)."""
    Hd = H.toarray() if hasattr(H, "toarray") else np.asarray(H)
    energies, vectors = np.linalg.eigh(Hd)
    coeffs = vectors.conj().T @ np.asarray(psi0, dtype=complex)
    phases = np.exp(-1j * np.outer(np.atleast_1d(times), energies))
    return (phases * coeffs) @ vectors.T


@dataclass(frozen=True)
class TrotterSpec:
    """One product-formula schedule: n_steps steps of size t_final / n_steps."""

    n_steps: int
    t_final: float
    order: int = 2
    ordering: tuple = ("Z", "even", "odd")
    partition: str = "standard"  # "standard": Z terms / even bonds / odd bonds
    allocation: float = 0.5  # "grouped": share of an interior site's Z term given to its even bond

    def __post_init__(self):
        if self.order not in (1, 2) or self.n_steps < 1 or self.t_final < 0:
            raise ValueError("order must be 1 or 2, n_steps at least 1, t_final not negative")
        if sorted(self.ordering) != ["Z", "even", "odd"]:
            raise ValueError("ordering must be a permutation of Z, even, odd")
        if self.partition not in ("standard", "grouped"):
            raise ValueError("partition must be 'standard' or 'grouped'")

    @property
    def dt(self) -> float:
        return self.t_final / self.n_steps

    def at_time(self, t: float) -> "TrotterSpec":
        return replace(self, t_final=t)


def default_recipe(t_final: float) -> TrotterSpec:
    """The schedule used for every result: the grouped partition with the chosen step count."""
    return TrotterSpec(DEFAULT_STEPS, t_final, partition="grouped")


def step_sequence(spec: TrotterSpec) -> list[tuple[str, float]]:
    """The pieces in time order as (piece, fraction of dt); touching equal pieces are merged."""
    a, b, c = spec.ordering
    if spec.order == 1:
        one = [(a, 1.0), (b, 1.0), (c, 1.0)]
    else:
        one = [(a, 0.5), (b, 0.5), (c, 1.0), (b, 0.5), (a, 0.5)]
    seq: list[tuple[str, float]] = []
    for _ in range(spec.n_steps):
        for piece, frac in one:
            if seq and seq[-1][0] == piece:
                seq[-1] = (piece, seq[-1][1] + frac)
            else:
                seq.append((piece, frac))
    return seq


def grouped_partition(ph: PauliHamiltonian, allocation: float = 0.5) -> dict[str, PauliSum]:
    """Move every single-site Z term into the bond layers so each bond block carries the
    hopping and the mass and field terms of its two sites. A boundary site belongs to one
    bond; an interior site's term is split between its even and odd bond by `allocation`.
    Only the ZZ terms stay in the diagonal piece."""
    n = ph.n_sites
    pieces = {
        "Z": PauliSum(),
        "even": PauliSum(ph.even_bonds.terms),
        "odd": PauliSum(ph.odd_bonds.terms),
    }
    for key, coeff in ph.diagonal.items():
        if len(key) != 1:
            if key:
                pieces["Z"].add(key, coeff)
            continue
        j = key[0][0]
        share_even = allocation if 0 < j < n - 1 else 1.0
        if share_even > 0:
            pieces["even"].add(key, coeff * share_even)
        if share_even < 1:
            pieces["odd"].add(key, coeff * (1.0 - share_even))
    return pieces


def partition_pieces(ph: PauliHamiltonian, spec: TrotterSpec) -> dict[str, PauliSum]:
    if spec.partition == "grouped":
        return grouped_partition(ph, spec.allocation)
    return {"Z": ph.diagonal.without_identity(), "even": ph.even_bonds, "odd": ph.odd_bonds}


def trotter_unitary(ph: PauliHamiltonian, spec: TrotterSpec) -> np.ndarray:
    """The product formula as a dense matrix of exponentials, with no gates involved."""
    n = ph.n_sites
    mats = {name: pauli_sum_matrix(piece, n) for name, piece in partition_pieces(ph, spec).items()}
    U = np.eye(1 << n, dtype=complex)
    for piece, frac in step_sequence(spec):
        U = expm(-1j * frac * spec.dt * mats[piece]) @ U
    return U


def append_xy_bond(qc: QuantumCircuit, a: int, b: int, coeff: float, dt: float) -> None:
    """exp(-i coeff (X_a X_b + Y_a Y_b) dt) with two CNOTs."""
    phi = 2.0 * coeff * dt
    qc.sdg(a)
    qc.h(a)
    qc.cx(a, b)
    qc.ry(phi, a)
    qc.ry(phi, b)
    qc.cx(a, b)
    qc.h(a)
    qc.s(a)


def euler_zxz(U: np.ndarray) -> tuple[float, float, float]:
    """Angles with U = Rz(alpha) Rx(theta) Rz(beta) up to a global phase."""
    V = U / np.sqrt(np.linalg.det(U))
    u00, u10 = V[0, 0], V[1, 0]
    theta = 2.0 * np.arctan2(abs(u10), abs(u00))
    total = -2.0 * np.angle(u00) if abs(u00) > 1e-12 else 0.0  # alpha + beta
    diff = 2.0 * (np.angle(u10) + np.pi / 2) if abs(u10) > 1e-12 else 0.0  # alpha - beta
    return (total + diff) / 2, float(theta), (total - diff) / 2


def append_grouped_block(qc: QuantumCircuit, a: int, b: int, w: float, za: float, zb: float, dt):
    """exp(-i dt [(w/2)(X_a X_b + Y_a Y_b) + za Z_a + zb Z_b]) exactly, still with two CNOTs.
    The block is a phase on |00> and |11> and a tilted 2x2 rotation on {|01>, |10>}; a ZXZ
    Euler decomposition turns the tilt into single-qubit Rz gates around the plain XY bond."""
    shift = (za + zb) / 2.0
    if shift:
        qc.rz(2.0 * shift * dt, a)
        qc.rz(2.0 * shift * dt, b)
    delta = zb - za
    omega = float(np.hypot(w, delta))
    if omega == 0.0:
        return
    cos, sin = np.cos(omega * dt), np.sin(omega * dt)
    nx, nz = w / omega, delta / omega
    middle = np.array(
        [[cos - 1j * sin * nz, -1j * sin * nx], [-1j * sin * nx, cos + 1j * sin * nz]]
    )
    alpha, theta, beta = euler_zxz(middle)
    qc.rz(beta / 2, b)
    qc.rz(-beta / 2, a)
    append_xy_bond(qc, a, b, 0.25, theta)  # exp(-i theta (XX + YY)/4) is Rx'(theta)
    qc.rz(alpha / 2, b)
    qc.rz(-alpha / 2, a)


def append_bond_layer(qc: QuantumCircuit, psum: PauliSum, dt: float) -> None:
    """exp(-i H dt) for a layer of disjoint bonds, each XX + YY plus any Z terms on its sites."""
    bonds: dict[tuple[int, int], float] = {}
    singles: dict[int, float] = {}
    for key, coeff in psum.items():
        if len(key) == 2:
            bonds[(key[0][0], key[1][0])] = coeff  # XX and YY carry the same coefficient
        else:
            singles[key[0][0]] = coeff
    for (a, b), coeff in sorted(bonds.items()):
        za, zb = singles.get(a, 0.0), singles.get(b, 0.0)
        if za or zb:
            append_grouped_block(qc, a, b, 2.0 * coeff, za, zb, dt)
        else:
            append_xy_bond(qc, a, b, coeff, dt)


@lru_cache(maxsize=None)
def plan_parity_network(required: frozenset, n_qubits: int, beam: int = 64) -> tuple:
    """A short CNOT sequence between neighbours on the line after which every required parity
    (a bitmask of qubits) sits in some register, found by a small deterministic beam search."""
    moves = sorted(
        [(q, q + 1) for q in range(n_qubits - 1)] + [(q + 1, q) for q in range(n_qubits - 1)]
    )
    start = tuple(1 << i for i in range(n_qubits))
    frontier = [((), start, frozenset(m for m in required if m in start))]

    def lookahead(regs, covered):
        return sum(1 for a, b in moves if (regs[a] ^ regs[b]) in required - covered)

    for _ in range(3 * len(required) + n_qubits):
        done = [f for f in frontier if f[2] == required]
        if done:
            return min(done, key=lambda f: (len(f[0]), f[0]))[0]
        seen, candidates = set(), []
        for seq, regs, covered in frontier:
            for a, b in moves:
                new = list(regs)
                new[b] = regs[a] ^ regs[b]
                new = tuple(new)
                cov = covered | {new[b]} if new[b] in required else covered
                if (new, cov) not in seen:
                    seen.add((new, cov))
                    candidates.append((seq + ((a, b),), new, cov))
        candidates.sort(
            key=lambda c: (len(required - c[2]), -lookahead(c[1], c[2]), len(c[0]), c[0])
        )
        frontier = candidates[:beam]
    raise RuntimeError("no parity network found")


def append_diagonal(qc: QuantumCircuit, psum: PauliSum, dt: float) -> None:
    """exp(-i H_Z dt) for commuting Z and ZZ terms. Single Z terms are RZ gates; each pair
    parity is computed in place with neighbour CNOTs, rotated once with RZ, and the CNOTs
    are undone in reverse. On a line this never needs a SWAP, unlike one RZZ per term."""
    singles: dict[int, float] = {}
    pairs: dict[int, float] = {}
    for key, coeff in psum.items():
        if len(key) == 1:
            singles[key[0][0]] = coeff
        elif key:
            pairs[sum(1 << q for q, _ in key)] = coeff
    for q, coeff in sorted(singles.items()):
        qc.rz(2.0 * coeff * dt, q)
    forward = plan_parity_network(frozenset(pairs), qc.num_qubits)
    regs = [1 << i for i in range(qc.num_qubits)]
    applied = set()
    for a, b in forward:
        qc.cx(a, b)
        regs[b] ^= regs[a]
        if regs[b] in pairs and regs[b] not in applied:
            qc.rz(2.0 * pairs[regs[b]] * dt, b)
            applied.add(regs[b])
    for a, b in reversed(forward):
        qc.cx(a, b)


def evolution_circuit(
    ph: PauliHamiltonian, spec: TrotterSpec, initial_occ=None, drop_trailing_diagonal: bool = False
) -> QuantumCircuit:
    """State preparation (X on every filled site) followed by the product formula. A leading
    diagonal piece is left out after a basis state (it is only a global phase) and, with
    drop_trailing_diagonal, so is the last one, which is exact for Z-basis outcomes only."""
    qc = QuantumCircuit(ph.n_sites)
    seq = step_sequence(spec)
    if initial_occ is not None:
        for j in np.flatnonzero(initial_occ):
            qc.x(int(j))
        if seq[0][0] == "Z":
            seq = seq[1:]
    if drop_trailing_diagonal and seq and seq[-1][0] == "Z":
        seq = seq[:-1]
    pieces = partition_pieces(ph, spec)
    for piece, frac in seq:
        if piece == "Z":
            append_diagonal(qc, pieces["Z"], frac * spec.dt)
        else:
            append_bond_layer(qc, pieces[piece], frac * spec.dt)
    return qc


def circuit_state(qc: QuantumCircuit) -> np.ndarray:
    return Statevector(qc).data


def circuit_unitary(qc: QuantumCircuit) -> np.ndarray:
    return Operator(qc).data
