"""Send the exported field-on circuit to a real IBM backend and print its pair number.

Needs an IBM Quantum account saved with QiskitRuntimeService.save_account(...). I have not
run this myself; it is here for whoever wants to try the real chip.
"""

import sys
from pathlib import Path

from qiskit.transpiler import generate_preset_pass_manager
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2

from schwinger.model import SchwingerParams
from schwinger.observables import (
    diagonal_observables,
    measurement_circuit,
    postselect_neutral,
    shots_from_counts,
)
from schwinger.workload import load_workload

workload = Path(__file__).resolve().parents[1] / "workloads" / "field_on_t1.5"
entry, circuit, _ = load_workload(workload)
p = SchwingerParams(
    n_sites=entry["n_qubits"], **{k: entry["parameters"][k] for k in ("m", "J", "ell", "w")}
)

service = QiskitRuntimeService()
backend = (
    service.backend(sys.argv[1])
    if len(sys.argv) > 1
    else service.least_busy(operational=True, simulator=False, min_num_qubits=4)
)
print(f"backend {backend.name}")
isa = generate_preset_pass_manager(optimization_level=2, backend=backend).run(
    measurement_circuit(circuit, "Z")
)
print(f"{isa.count_ops()} after compilation")

job = SamplerV2(mode=backend).run([isa], shots=4000)
print(f"job {job.job_id()} submitted, waiting")
counts = job.result()[0].data.c.get_counts()
shots = shots_from_counts(counts, p.n_sites)
kept, fraction = postselect_neutral(shots)
raw = diagonal_observables(shots.rows, shots.weights, p)["pair_number"]
neutral = diagonal_observables(kept.rows, kept.weights, p)["pair_number"]
print(
    f"pair number at t = {entry['parameters']['time']}: exact {entry['exact']['pair_number']:.3f}, "
    f"hardware {raw:.3f} (all shots), {neutral:.3f} ({fraction:.0%} of shots with charge zero)"
)
