"""The exported workload loads back and its exact values come out of a fresh statevector."""

from pathlib import Path

import numpy as np
import pytest
from qiskit.quantum_info import Operator, Statevector

from schwinger.evolution import TrotterSpec, evolution_circuit
from schwinger.model import SchwingerParams, background, bare_vacuum, build_pauli_hamiltonian
from schwinger.observables import state_observables
from schwinger.workload import evaluate, export_workload, load_workload

PARAMS = SchwingerParams(n_sites=4, m=1.0, J=2.0, ell=1.0)
SPEC = TrotterSpec(3, 1.2, partition="grouped")
SHIPPED = Path(__file__).resolve().parents[1] / "workloads"


def check_workload(folder):
    entry, circuit, operators = load_workload(folder)
    assert entry["n_qubits"] == circuit.num_qubits == 4
    assert circuit.num_clbits == 0 and "measure" not in circuit.count_ops()
    state = Statevector(circuit)
    for quantity in entry["quantities"]:
        assert entry["exact"][quantity["id"]] == pytest.approx(
            evaluate(quantity, operators, state), abs=1e-10
        )
    p = SchwingerParams(n_sites=4, **{k: entry["parameters"][k] for k in ("m", "J", "ell", "w")})
    obs = state_observables(state.data, p, build_pauli_hamiltonian(p))
    assert entry["exact"]["pair_number"] == pytest.approx(obs["pair_number"], abs=1e-10)
    assert entry["exact"]["electric_energy"] == pytest.approx(obs["electric_energy"], abs=1e-10)
    assert entry["exact"]["energy"] == pytest.approx(obs["energy"], abs=1e-10)
    assert (folder / "circuit.qasm").read_text().startswith("OPENQASM 3")
    return entry, circuit, operators


def test_export_then_load_reproduces_the_exact_values(tmp_path):
    export_workload(tmp_path / "w", PARAMS, SPEC, "test workload")
    entry, circuit, operators = check_workload(tmp_path / "w")
    direct = evolution_circuit(build_pauli_hamiltonian(PARAMS), SPEC, background(4))
    assert np.allclose(Operator(circuit).data, Operator(direct).data, atol=1e-12)
    assert entry["name"] == "test workload" and entry["parameters"]["time"] == 1.2


def test_operator_labels_use_qiskit_order():
    entry, _, operators = export_workload_entry()
    pair = operators["pair_number"]
    assert Statevector(bare_vacuum(4)).expectation_value(pair) == pytest.approx(0.0)
    one_pair = Statevector.from_label("1001")  # sites 0 and 3 filled
    assert one_pair.expectation_value(pair) == pytest.approx(1.0)
    lone_charge = Statevector.from_label("1011")  # half a pair
    assert lone_charge.expectation_value(pair) == pytest.approx(0.5)
    assert [t[0] for t in entry["operators"]["link_1"]["terms"]] == ["IIIZ", "IIZI"]
    assert entry["operators"]["link_1"]["constant"] == pytest.approx(PARAMS.ell)


def export_workload_entry():
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        folder = export_workload(Path(tmp) / "w", PARAMS, SPEC, "x")
        return load_workload(folder)


@pytest.mark.parametrize("field", ["field_on", "field_off"])
def test_shipped_workloads_match_a_fresh_statevector(field):
    folder = SHIPPED / f"{field}_t1.5"
    if not folder.exists():
        pytest.skip("run `python -m schwinger export` first")
    entry, _, _ = check_workload(folder)
    assert entry["parameters"]["ell"] == (1.0 if field == "field_on" else 0.0)
    assert entry["parameters"]["time"] == 1.5
