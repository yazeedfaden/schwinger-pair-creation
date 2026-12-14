"""Export a circuit for the error-mitigation project (zne-on-a-shot-budget): state preparation
plus evolution with no measurements, the operators to measure, and the exact values."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from qiskit import QuantumCircuit, qasm3, qpy
from qiskit.quantum_info import SparsePauliOp, Statevector

from .evolution import TrotterSpec, evolution_circuit
from .model import SchwingerParams, background, build_pauli_hamiltonian, to_sparse_pauli_op
from .observables import observable_pauli_sums

UNITS = {"pair_number": "", "electric_energy": "w", "energy": "w", "link_1": "", "link_2": ""}
QUANTITIES = [
    {"id": "pair_number", "kind": "mean", "operators": ["pair_number"]},
    {"id": "electric_energy", "kind": "mean", "operators": ["electric_energy"]},
    {"id": "energy", "kind": "mean", "operators": ["energy"]},
    {"id": "pair_number_variance", "kind": "variance", "operators": ["pair_number"]},
    {"id": "link_correlation", "kind": "covariance", "operators": ["link_1", "link_2"]},
]


def operator_entry(psum, n_qubits: int, units: str) -> dict:
    op = to_sparse_pauli_op(psum.without_identity(), n_qubits)
    terms = [[label, float(c.real)] for label, c in zip(op.paulis.to_labels(), op.coeffs) if c != 0]
    return {"units": units, "constant": float(psum.constant), "terms": terms}


def operator_from_entry(entry: dict, n_qubits: int) -> SparsePauliOp:
    labels = [label for label, _ in entry["terms"]] + ["I" * n_qubits]
    coeffs = [coeff for _, coeff in entry["terms"]] + [entry["constant"]]
    return SparsePauliOp(labels, np.array(coeffs, dtype=complex)).simplify()


def evaluate(quantity: dict, operators: dict, state: Statevector) -> float:
    """Mean, variance or covariance of the named operators in a state."""
    ops = [operators[name] for name in quantity["operators"]]

    def mean(op):
        return float(np.real(state.expectation_value(op)))

    if quantity["kind"] == "mean":
        return mean(ops[0])
    if quantity["kind"] == "variance":
        return mean((ops[0] @ ops[0]).simplify()) - mean(ops[0]) ** 2
    return mean((ops[0] @ ops[1]).simplify()) - mean(ops[0]) * mean(ops[1])


def export_workload(out_dir: Path, p: SchwingerParams, spec: TrotterSpec, name: str) -> Path:
    """Write circuit.qpy, circuit.qasm and workload.json into out_dir."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n = p.n_sites
    circuit = evolution_circuit(build_pauli_hamiltonian(p), spec, initial_occ=background(n))
    circuit.name = name.replace(" ", "_").replace(",", "")
    with open(out_dir / "circuit.qpy", "wb") as fh:
        qpy.dump(circuit, fh)
    (out_dir / "circuit.qasm").write_text(qasm3.dumps(circuit), encoding="utf-8", newline="\n")
    sums = observable_pauli_sums(p)
    operators = {key: operator_entry(sums[key], n, units) for key, units in UNITS.items()}
    sparse = {key: operator_from_entry(entry, n) for key, entry in operators.items()}
    state = Statevector(circuit)
    workload = {
        "name": name,
        "n_qubits": n,
        "circuit": "circuit.qpy",
        "parameters": {
            "m": p.m,
            "J": p.J,
            "ell": p.ell,
            "w": p.w,
            "time": spec.t_final,
            "steps": spec.n_steps,
        },
        "operators": operators,
        "quantities": QUANTITIES,
        "exact": {q["id"]: evaluate(q, sparse, state) for q in QUANTITIES},
    }
    text = json.dumps(workload, indent=2) + "\n"
    (out_dir / "workload.json").write_text(text, encoding="utf-8", newline="\n")
    return out_dir


def load_workload(out_dir: Path) -> tuple[dict, QuantumCircuit, dict]:
    """Read a workload back: the json entry, the circuit and the operators as SparsePauliOps."""
    out_dir = Path(out_dir)
    entry = json.loads((out_dir / "workload.json").read_text(encoding="utf-8"))
    with open(out_dir / entry["circuit"], "rb") as fh:
        circuit = qpy.load(fh)[0]
    operators = {
        key: operator_from_entry(op, entry["n_qubits"]) for key, op in entry["operators"].items()
    }
    return entry, circuit, operators
