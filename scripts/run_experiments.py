"""Compute every result into results/: the exact dynamics, the Trotter step sweep and the
circuit runs on the ideal and the noisy Torino simulator. Takes about five minutes."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from schwinger.backends import TorinoSimulator, ideal_probabilities
from schwinger.evolution import (
    DEFAULT_STEPS,
    TrotterSpec,
    circuit_state,
    evolution_circuit,
    exact_evolve,
)
from schwinger.model import (
    SchwingerParams,
    background,
    bare_vacuum,
    build_pauli_hamiltonian,
    reference_hamiltonian,
)
from schwinger.observables import (
    bootstrap_std,
    diagonal_observables,
    hopping_from_shots,
    measurement_circuit,
    postselect_neutral,
    probability_observables,
    sample_shots,
    state_observables,
)

RESULTS = Path(__file__).resolve().parents[1] / "results"
FIELDS = {"field_on": 1.0, "field_off": 0.0}
TIMES = [round(float(t), 3) for t in np.linspace(0.0, 2.0, 9)]
STEPS = list(range(1, 9))
SHOTS_Z, SHOTS_XY, N_BOOT, SEED = 4000, 2000, 200, 7
ESTIMATES = (
    "exact",
    "ideal",
    "noisy_raw",
    "noisy_postselected",
    "sampled_raw",
    "sampled_postselected",
)


def params(field: str, n_sites: int = 4) -> SchwingerParams:
    return SchwingerParams(n_sites=n_sites, m=1.0, J=2.0, ell=FIELDS[field])


def save(name: str, data: dict) -> None:
    RESULTS.mkdir(exist_ok=True)
    text = json.dumps(data, indent=1) + "\n"
    (RESULTS / name).write_text(text, encoding="utf-8", newline="\n")


def exact_states(p: SchwingerParams, times) -> np.ndarray:
    return exact_evolve(reference_hamiltonian(p), bare_vacuum(p.n_sites), times)


def exact_dynamics() -> None:
    """Pair number and link fields on a dense time grid, for 4, 6 and 8 sites."""
    times = np.linspace(0.0, 2.0, 201).tolist()
    out = {"times": times, "pair_number": {}, "link_field": {}}
    for field in FIELDS:
        for n in (4, 6, 8):
            p = params(field, n)
            series = [
                probability_observables(np.abs(psi) ** 2, p) for psi in exact_states(p, times)
            ]
            out["pair_number"][f"{field}_N{n}"] = [s["pair_number"] for s in series]
            out["link_field"][f"{field}_N{n}"] = [s["link_field"] for s in series]
    save("exact_dynamics.json", out)


def z_circuit(ph, spec):
    return measurement_circuit(
        evolution_circuit(ph, spec, background(4), drop_trailing_diagonal=True), "Z"
    )


def step_sweep(sim: TorinoSimulator) -> int:
    """Pair-number error of the circuit against the step count, ideal and noisy, for both
    partitions, averaged over the time grid and both field settings (the worst case over the
    grid is kept too). Returns the step count with the lowest noisy postselected error for
    the grouped partition."""
    times = TIMES[1:]
    estimates = ("ideal", "noisy_raw", "noisy_postselected")
    out = {"steps": STEPS, "times": times, "partitions": {}}
    exact = {}
    for field in FIELDS:
        states = exact_states(params(field), times)
        exact[field] = [
            probability_observables(np.abs(psi) ** 2, params(field))["pair_number"]
            for psi in states
        ]
    for partition in ("standard", "grouped"):
        rows = {key: [] for key in estimates}
        rows.update({f"max_{key}": [] for key in estimates})
        rows["two_qubit_gates"] = []
        by_field = {field: {key: [] for key in estimates} for field in FIELDS}
        for n_steps in STEPS:
            errors = {key: [] for key in estimates}
            gates = []
            for field in FIELDS:
                p, ph = params(field), build_pauli_hamiltonian(params(field))
                here = {key: [] for key in estimates}
                for t, ex in zip(times, exact[field]):
                    qc = z_circuit(ph, TrotterSpec(n_steps, t, partition=partition))
                    noisy = sim.probabilities(qc)
                    ideal = probability_observables(ideal_probabilities(qc), p)["pair_number"]
                    here["ideal"].append(abs(ideal - ex))
                    here["noisy_raw"].append(
                        abs(probability_observables(noisy, p)["pair_number"] - ex)
                    )
                    kept = probability_observables(noisy, p, postselect=True)["pair_number"]
                    here["noisy_postselected"].append(abs(kept - ex))
                    gates.append(sim.two_qubit_gates(qc))
                for key in estimates:
                    by_field[field][key].append(float(np.mean(here[key])))
                    errors[key] += here[key]
            for key in estimates:
                rows[key].append(float(np.mean(errors[key])))
                rows[f"max_{key}"].append(float(np.max(errors[key])))
            rows["two_qubit_gates"].append(int(max(gates)))
            gates_now, noisy_now = rows["two_qubit_gates"][-1], rows["noisy_postselected"][-1]
            print(
                f"  {partition:8} {n_steps} steps: {gates_now:3d} two-qubit gates,"
                f" mean error ideal {rows['ideal'][-1]:.4f} (worst {rows['max_ideal'][-1]:.4f}),"
                f" noisy {noisy_now:.4f}"
            )
        out["partitions"][partition] = {**rows, "by_field": by_field}
    chosen = STEPS[int(np.argmin(out["partitions"]["grouped"]["noisy_postselected"]))]
    out["chosen_steps"] = chosen
    save("trotter_steps.json", out)
    return chosen


def circuit_runs(sim: TorinoSimulator, n_steps: int) -> dict:
    """Exact, ideal-circuit, noisy and sampled observables at every time, both fields."""
    rng = np.random.default_rng(SEED)
    out = {"times": TIMES, "steps": n_steps, "shots": {"Z": SHOTS_Z, "X": SHOTS_XY, "Y": SHOTS_XY}}
    for field in FIELDS:
        p, ph = params(field), build_pauli_hamiltonian(params(field))
        estimates = {key: [] for key in ESTIMATES}
        extra = {
            key: [] for key in ("sampled_raw_std", "sampled_postselected_std", "kept_fraction")
        }
        extra["two_qubit_gates"] = []
        for t, psi in zip(TIMES, exact_states(p, TIMES)):
            spec = TrotterSpec(n_steps, t, partition="grouped")
            base = evolution_circuit(ph, spec, background(4))
            zc = z_circuit(ph, spec)
            noisy = sim.probabilities(zc)
            shots = sample_shots(noisy, SHOTS_Z, rng)
            kept, fraction = postselect_neutral(shots)
            x = sample_shots(sim.probabilities(measurement_circuit(base, "X")), SHOTS_XY, rng)
            y = sample_shots(sim.probabilities(measurement_circuit(base, "Y")), SHOTS_XY, rng)
            raw = diagonal_observables(shots.rows, shots.weights, p)
            raw["energy"] = (
                raw["mass_energy"] + raw["electric_energy"] + hopping_from_shots(x, y, ph)
            )
            estimates["exact"].append(state_observables(psi, p, ph))
            estimates["ideal"].append(state_observables(circuit_state(base), p, ph))
            estimates["noisy_raw"].append(probability_observables(noisy, p))
            estimates["noisy_postselected"].append(
                probability_observables(noisy, p, postselect=True)
            )
            estimates["sampled_raw"].append(raw)
            estimates["sampled_postselected"].append(
                diagonal_observables(kept.rows, kept.weights, p)
            )

            def pair_and_field(s, postselect):
                s = postselect_neutral(s)[0] if postselect else s
                d = diagonal_observables(s.rows, s.weights, p)
                return [d["pair_number"], d["electric_energy"]]

            extra["sampled_raw_std"].append(
                bootstrap_std(shots, lambda s: pair_and_field(s, False), N_BOOT, SEED).tolist()
            )
            extra["sampled_postselected_std"].append(
                bootstrap_std(shots, lambda s: pair_and_field(s, True), N_BOOT, SEED).tolist()
            )
            extra["kept_fraction"].append(float(fraction))
            extra["two_qubit_gates"].append(sim.two_qubit_gates(zc))
            last = {key: values[-1]["pair_number"] for key, values in estimates.items()}
            print(
                f"  {field} t = {t:.2f}: exact {last['exact']:.3f}, circuit {last['ideal']:.3f},"
                f" noisy {last['noisy_postselected']:.3f},"
                f" sampled {last['sampled_postselected']:.3f}, kept {fraction:.3f}"
            )
        out[field] = {**estimates, **extra}
    save("circuit_vs_exact.json", out)
    return out


def summary(runs: dict, chosen: int) -> None:
    """A few headline numbers for the README."""
    out = {"chosen_steps": chosen, "default_steps_in_package": DEFAULT_STEPS}
    for field in FIELDS:
        r = runs[field]
        exact = np.array([o["pair_number"] for o in r["exact"]])
        errors = {
            estimate: np.abs(np.array([o["pair_number"] for o in r[estimate]]) - exact)
            for estimate in ESTIMATES[1:]
        }
        out[field] = {
            "two_qubit_gates": r["two_qubit_gates"],
            "max_exact_pair_number": float(exact.max()),
            "mean_abs_error": {estimate: float(e.mean()) for estimate, e in errors.items()},
            "max_abs_error": {estimate: float(e.max()) for estimate, e in errors.items()},
            "mean_kept_fraction": float(np.mean(r["kept_fraction"][1:])),
            "mean_sampled_postselected_std": float(
                np.mean([s[0] for s in r["sampled_postselected_std"]])
            ),
        }
    save("summary.json", out)
    print(json.dumps(out, indent=1))


def main() -> None:
    start = time.perf_counter()
    print("exact dynamics")
    exact_dynamics()
    sim = TorinoSimulator(seed=SEED)
    print("step sweep")
    chosen = step_sweep(sim)
    print(f"  lowest noisy error with the grouped partition: {chosen} steps")
    if chosen != DEFAULT_STEPS:
        print(f"  note: the package default is {DEFAULT_STEPS}; update DEFAULT_STEPS to match")
    print("circuit runs")
    runs = circuit_runs(sim, chosen)
    summary(runs, chosen)
    print(f"done in {time.perf_counter() - start:.0f} s")


if __name__ == "__main__":
    main()
