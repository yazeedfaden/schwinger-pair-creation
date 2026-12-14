"""The lattice Schwinger model on an open chain with the gauge field eliminated.

Site j lives on qubit j (Qiskit order, so site 0 is the rightmost character of a label).
With n_j = (1 - Z_j)/2, the staggered background b_j = (1 - (-1)^j)/2, the charge
q_j = n_j - b_j and the field L_j = ell + sum_{k<=j} q_k on link j:

    H = (w/2) sum_j (X_j X_{j+1} + Y_j Y_{j+1}) + m sum_j (-1)^j n_j + J sum_j L_j^2

The Hamiltonian is built two independent ways here, once with fermion operators in the
occupation basis and once as a sum of Pauli terms, and the tests check that they agree.
Our ell = +1 is epsilon_0 = -1 in Martinez et al. (2016): they count sites from 1, which
flips the staggering sign (-1)^n and with it the sign of every charge and of the field.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

PAULI = {
    "I": np.eye(2, dtype=complex),
    "X": np.array([[0, 1], [1, 0]], dtype=complex),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
    "Z": np.array([[1, 0], [0, -1]], dtype=complex),
}


@dataclass(frozen=True)
class SchwingerParams:
    """Parameters of one chain. Energies are in units of w and times in units of 1/w."""

    n_sites: int = 4
    m: float = 1.0
    J: float = 2.0
    ell: float = 1.0
    w: float = 1.0

    def __post_init__(self):
        if self.n_sites < 2 or self.n_sites % 2:
            raise ValueError("n_sites must be an even number of at least 2")
        if self.w <= 0 or self.J < 0:
            raise ValueError("w must be positive and J must not be negative")

    @property
    def n_links(self) -> int:
        return self.n_sites - 1


def background(n_sites: int) -> np.ndarray:
    """The staggered background b_j: empty even sites, filled odd sites."""
    return (np.arange(n_sites) % 2).astype(np.int8)


def index_from_occupancy(occ) -> int | np.ndarray:
    """Basis index sum_j n_j 2^j of one occupancy row, or of every row of a 2-D array."""
    occ = np.asarray(occ, dtype=np.int64)
    return occ @ (1 << np.arange(occ.shape[-1]))


def all_occupancies(n_sites: int) -> np.ndarray:
    """Every occupancy row, in basis-index order."""
    idx = np.arange(1 << n_sites)
    return ((idx[:, None] >> np.arange(n_sites)) & 1).astype(np.int8)


def charges(occ) -> np.ndarray:
    occ = np.asarray(occ)
    return occ - background(occ.shape[-1])


def link_fields(occ, ell: float) -> np.ndarray:
    """L_j = ell + sum_{k<=j} q_k on the links j = 0..N-2."""
    return ell + np.cumsum(charges(occ), axis=-1)[..., :-1]


def excitation_number(occ) -> int | np.ndarray:
    """Particles plus antiparticles relative to the background; the pair number is half of it."""
    return np.abs(charges(occ)).sum(axis=-1)


def total_charge(occ) -> int | np.ndarray:
    return charges(occ).sum(axis=-1)


def diagonal_energy(occ, p: SchwingerParams) -> np.ndarray:
    """Mass plus electric energy of a bit pattern: the diagonal of H in the occupancy basis."""
    occ = np.asarray(occ, dtype=np.float64)
    signs = (-1.0) ** np.arange(occ.shape[-1])
    return p.m * (occ @ signs) + p.J * (link_fields(occ, p.ell) ** 2).sum(axis=-1)


def _apply(occ: np.ndarray, k: int, create: int):
    """c_k^dag (create=1) or c_k (create=0) on a pattern: (sign, new pattern) or None."""
    if occ[k] == create:
        return None
    sign = -1 if occ[:k].sum() % 2 else 1
    new = occ.copy()
    new[k] = create
    return sign, new


def hopping_matrix(n_sites: int, amplitude: float = 1.0, distance: int = 1) -> sp.csr_matrix:
    """amplitude * sum_j (c_j^dag c_{j+distance} + h.c.) with the fermion signs tracked."""
    rows, cols, vals = [], [], []
    for col, occ in enumerate(all_occupancies(n_sites)):
        for j in range(n_sites - distance):
            for to_site, from_site in ((j, j + distance), (j + distance, j)):
                step = _apply(occ, from_site, 0)
                if step is None:
                    continue
                sign_a, mid = step
                step = _apply(mid, to_site, 1)
                if step is None:
                    continue
                sign_c, new = step
                rows.append(int(index_from_occupancy(new)))
                cols.append(col)
                vals.append(amplitude * sign_a * sign_c)
    dim = 1 << n_sites
    return sp.csr_matrix((np.array(vals, dtype=float), (rows, cols)), shape=(dim, dim))


def reference_hamiltonian(p: SchwingerParams) -> sp.csr_matrix:
    """H built pattern by pattern in occupation space."""
    diagonal = sp.diags(diagonal_energy(all_occupancies(p.n_sites), p))
    return (diagonal + hopping_matrix(p.n_sites, p.w)).tocsr()


def total_charge_operator(n_sites: int) -> sp.csr_matrix:
    return sp.diags(total_charge(all_occupancies(n_sites)).astype(float)).tocsr()


class PauliSum:
    """A real linear combination of Pauli strings keyed by ((qubit, letter), ...)."""

    def __init__(self, terms: dict | None = None):
        self.terms: dict[tuple, float] = {}
        for key, coeff in (terms or {}).items():
            self.add(key, coeff)

    def add(self, key, coeff: float) -> "PauliSum":
        key = tuple(sorted((int(q), str(p)) for q, p in key))
        new = self.terms.get(key, 0.0) + coeff
        if new == 0:
            self.terms.pop(key, None)
        else:
            self.terms[key] = new
        return self

    def __add__(self, other: "PauliSum") -> "PauliSum":
        out = PauliSum(self.terms)
        for key, coeff in other.terms.items():
            out.add(key, coeff)
        return out

    def items(self):
        return self.terms.items()

    def __len__(self) -> int:
        return len(self.terms)

    @property
    def constant(self) -> float:
        return self.terms.get((), 0.0)

    def without_identity(self) -> "PauliSum":
        return PauliSum({k: v for k, v in self.terms.items() if k})


class ZPolynomial:
    """A polynomial in the Z_j with Z_j^2 = 1, keyed by the set of qubits in each monomial."""

    def __init__(self, terms: dict | None = None):
        self.terms: dict[frozenset, float] = {}
        for key, coeff in (terms or {}).items():
            self.add(key, coeff)

    @classmethod
    def constant(cls, value: float) -> "ZPolynomial":
        return cls({frozenset(): value})

    @classmethod
    def z(cls, qubit: int, coeff: float = 1.0) -> "ZPolynomial":
        return cls({frozenset([qubit]): coeff})

    def add(self, key, coeff: float) -> "ZPolynomial":
        key = frozenset(key)
        new = self.terms.get(key, 0.0) + coeff
        if new == 0:
            self.terms.pop(key, None)
        else:
            self.terms[key] = new
        return self

    def __add__(self, other: "ZPolynomial") -> "ZPolynomial":
        out = ZPolynomial(self.terms)
        for key, coeff in other.terms.items():
            out.add(key, coeff)
        return out

    def __mul__(self, other) -> "ZPolynomial":
        if not isinstance(other, ZPolynomial):
            return ZPolynomial({k: v * other for k, v in self.terms.items()})
        out = ZPolynomial()
        for ka, va in self.terms.items():
            for kb, vb in other.terms.items():
                out.add(ka ^ kb, va * vb)  # the symmetric difference is where Z_j^2 = 1 acts
        return out

    __rmul__ = __mul__

    def to_pauli_sum(self) -> PauliSum:
        return PauliSum({tuple((q, "Z") for q in sorted(k)): v for k, v in self.terms.items()})


def occupancy_polynomial(j: int) -> ZPolynomial:
    """n_j = (1 - Z_j)/2."""
    return ZPolynomial.constant(0.5) + ZPolynomial.z(j, -0.5)


def charge_polynomial(j: int) -> ZPolynomial:
    """q_j = n_j - b_j."""
    return occupancy_polynomial(j) + ZPolynomial.constant(-float(j % 2))


def link_field_polynomial(j: int, ell: float) -> ZPolynomial:
    poly = ZPolynomial.constant(ell)
    for k in range(j + 1):
        poly = poly + charge_polynomial(k)
    return poly


@dataclass
class PauliHamiltonian:
    """H split the way the product formula needs it."""

    params: SchwingerParams
    diagonal: PauliSum  # identity, Z and ZZ terms: mass plus electric energy
    even_bonds: PauliSum  # XX + YY on the bonds (j, j+1) with j even
    odd_bonds: PauliSum  # the same with j odd

    @property
    def n_sites(self) -> int:
        return self.params.n_sites

    @property
    def hopping(self) -> PauliSum:
        return self.even_bonds + self.odd_bonds

    @property
    def total(self) -> PauliSum:
        return self.diagonal + self.even_bonds + self.odd_bonds

    @property
    def constant(self) -> float:
        return float(self.diagonal.constant)


def build_pauli_hamiltonian(p: SchwingerParams) -> PauliHamiltonian:
    """Expand H into Pauli terms, squaring the link fields symbolically."""
    n = p.n_sites
    diagonal = ZPolynomial()
    for j in range(n):
        diagonal = diagonal + occupancy_polynomial(j) * (p.m * (-1.0) ** j)
    for j in range(n - 1):
        field = link_field_polynomial(j, p.ell)
        diagonal = diagonal + field * field * p.J
    even, odd = PauliSum(), PauliSum()
    for j in range(n - 1):
        layer = even if j % 2 == 0 else odd
        layer.add(((j, "X"), (j + 1, "X")), p.w / 2)
        layer.add(((j, "Y"), (j + 1, "Y")), p.w / 2)
    return PauliHamiltonian(p, diagonal.to_pauli_sum(), even, odd)


def pauli_matrix(key, n_qubits: int) -> np.ndarray:
    """Dense matrix of one Pauli string; qubit 0 is the rightmost Kronecker factor."""
    letters = dict(key)
    out = np.ones((1, 1), dtype=complex)
    for q in reversed(range(n_qubits)):
        out = np.kron(out, PAULI[letters.get(q, "I")])
    return out


def pauli_sum_matrix(psum: PauliSum, n_qubits: int) -> np.ndarray:
    dim = 1 << n_qubits
    out = np.zeros((dim, dim), dtype=complex)
    for key, coeff in psum.items():
        out += coeff * pauli_matrix(key, n_qubits)
    return out


def to_sparse_pauli_op(psum: PauliSum, n_qubits: int):
    """Qiskit SparsePauliOp with labels written qubit 0 rightmost."""
    from qiskit.quantum_info import SparsePauliOp

    labels, coeffs = [], []
    for key, coeff in psum.items():
        letters = ["I"] * n_qubits
        for q, letter in key:
            letters[q] = letter
        labels.append("".join(reversed(letters)))
        coeffs.append(coeff)
    return SparsePauliOp(labels or ["I" * n_qubits], np.array(coeffs or [0.0], dtype=complex))


def product_state(occ) -> np.ndarray:
    """The computational basis state with the given occupancy."""
    psi = np.zeros(1 << len(occ), dtype=complex)
    psi[int(index_from_occupancy(occ))] = 1.0
    return psi


def bare_vacuum(n_sites: int) -> np.ndarray:
    """The starting state [0, 1, 0, 1, ...]: the background itself, with no pairs."""
    return product_state(background(n_sites))


def ground_state(H, n_sites: int, charge: int = 0) -> tuple[float, np.ndarray]:
    """Lowest eigenpair of H within one total-charge sector (H commutes with Q)."""
    Hd = H.toarray() if sp.issparse(H) else np.asarray(H)
    idx = np.flatnonzero(total_charge(all_occupancies(n_sites)) == charge)
    energies, vectors = np.linalg.eigh(Hd[np.ix_(idx, idx)])
    psi = np.zeros(Hd.shape[0], dtype=complex)
    psi[idx] = vectors[:, 0]
    return float(energies[0]), psi
