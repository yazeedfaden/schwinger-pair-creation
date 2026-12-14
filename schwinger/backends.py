"""Where the circuits run: an ideal statevector, or Aer loaded with the noise model of IBM's
Torino chip, with the circuits compiled to its native gates on a fixed line of four qubits."""

from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from qiskit.transpiler import generate_preset_pass_manager

LAYOUT = (32, 33, 37, 52)  # a connected line on Torino with low two-qubit and readout errors


def ideal_probabilities(circuit: QuantumCircuit) -> np.ndarray:
    """Z-basis outcome probabilities of the state just before the final measurements."""
    return Statevector(circuit.remove_final_measurements(inplace=False)).probabilities()


def apply_readout_error(probs: np.ndarray, matrices: list) -> np.ndarray:
    """Mix outcome probabilities with each qubit's P(read | true) matrix; qubit q is bit q."""
    p = np.asarray(probs, dtype=np.float64)
    idx = np.arange(p.size)
    for q, M in enumerate(matrices):
        bit = (idx >> q) & 1
        p = M[bit, bit] * p + M[1 - bit, bit] * p[idx ^ (1 << q)]
    return p


class TorinoSimulator:
    """Aer with FakeTorino's calibration data (gate errors, relaxation, readout error).

    With noise=False the same compilation runs on a clean density-matrix simulator, which
    is how the tests check that the routing bookkeeping is right.
    """

    def __init__(self, seed: int = 0, noise: bool = True):
        from qiskit_aer import AerSimulator
        from qiskit_ibm_runtime.fake_provider import FakeTorino

        self.backend = FakeTorino()
        self.seed = seed
        self.pass_manager = generate_preset_pass_manager(
            optimization_level=2,
            backend=self.backend,
            initial_layout=list(LAYOUT),
            seed_transpiler=seed,
        )
        if noise:
            self.simulator = AerSimulator.from_backend(self.backend, method="density_matrix")
            self.readout = {
                err["gate_qubits"][0][0]: np.asarray(err["probabilities"])
                for err in self.simulator.options.noise_model.to_dict()["errors"]
                if err["type"] == "roerror"
            }
        else:
            self.simulator = AerSimulator(method="density_matrix")
            self.readout = {}

    def compile(self, circuit: QuantumCircuit) -> QuantumCircuit:
        return self.pass_manager.run(circuit)

    def two_qubit_gates(self, circuit: QuantumCircuit) -> int:
        return int(self.compile(circuit).count_ops().get("cz", 0))

    def probabilities(self, circuit: QuantumCircuit) -> np.ndarray:
        """Exact outcome probabilities of the compiled circuit under the noise model.

        The transpiler may end with the logical qubits on different physical qubits than
        it started with, so the probabilities are read in the final layout's order.
        """
        compiled = self.compile(circuit)
        final = compiled.layout.final_index_layout()
        body = compiled.remove_final_measurements(inplace=False)
        body.save_probabilities(qubits=final, label="p")
        result = self.simulator.run(body, seed_simulator=self.seed).result()
        probs = np.asarray(result.data(0)["p"], dtype=np.float64)
        if self.readout:
            probs = apply_readout_error(probs, [self.readout[q] for q in final])
        return probs / probs.sum()
