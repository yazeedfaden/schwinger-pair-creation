"""Command line: python -m schwinger check | run | export."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .evolution import DEFAULT_STEPS, TrotterSpec, circuit_state, evolution_circuit, exact_evolve
from .model import (
    SchwingerParams,
    background,
    bare_vacuum,
    build_pauli_hamiltonian,
    ground_state,
    pauli_sum_matrix,
    reference_hamiltonian,
    total_charge_operator,
)
from .observables import (
    diagonal_observables,
    postselect_neutral,
    probability_observables,
    sample_shots,
    state_observables,
)


def params_for(field: str, n_sites: int = 4) -> SchwingerParams:
    return SchwingerParams(n_sites=n_sites, m=1.0, J=2.0, ell=1.0 if field == "on" else 0.0)


def cmd_check(args):
    for field in ("on", "off"):
        p = params_for(field, args.sites)
        H_ref = reference_hamiltonian(p).toarray()
        ph = build_pauli_hamiltonian(p)
        H_pauli = pauli_sum_matrix(ph.total, p.n_sites)
        Q = total_charge_operator(p.n_sites).toarray()
        energy, vector = ground_state(H_ref, p.n_sites)
        psi0 = bare_vacuum(p.n_sites)
        print(f"field {field} (ell = {p.ell:g}), {p.n_sites} sites, m/w = {p.m:g}, J/w = {p.J:g}")
        difference = np.abs(H_ref - H_pauli).max()
        print(f"  largest difference between the two Hamiltonians: {difference:.1e}")
        print(f"  largest entry of [H, Q]: {np.abs(H_ref @ Q - Q @ H_ref).max():.1e}")
        bare = np.real(psi0 @ H_ref @ psi0)
        overlap = abs(np.vdot(vector, psi0)) ** 2
        print(f"  bare vacuum energy {bare:+.3f} w, ground state {energy:+.3f} w,")
        print(f"  overlap of the bare vacuum with the ground state {overlap:.3f}")


def cmd_run(args):
    p = params_for(args.field)
    ph = build_pauli_hamiltonian(p)
    H = reference_hamiltonian(p)
    rng = np.random.default_rng(args.seed)
    sim = None
    if args.noise == "torino":
        from .backends import TorinoSimulator

        sim = TorinoSimulator(seed=args.seed)
    print(f"field {args.field}, {args.steps} Trotter steps, {args.shots} shots, noise {args.noise}")
    print(f"{'t':>5} {'exact':>8} {'circuit':>8} {'sampled':>8} {'kept Q=0':>9} {'fraction':>8}")
    for t in args.times:
        exact = state_observables(exact_evolve(H, bare_vacuum(4), [t])[0], p, ph)["pair_number"]
        spec = TrotterSpec(args.steps, t, partition="grouped")
        qc = evolution_circuit(ph, spec, initial_occ=background(4), drop_trailing_diagonal=True)
        probs = sim.probabilities(qc) if sim else np.abs(circuit_state(qc)) ** 2
        circuit = probability_observables(np.abs(circuit_state(qc)) ** 2, p)["pair_number"]
        shots = sample_shots(probs, args.shots, rng)
        raw = diagonal_observables(shots.rows, shots.weights, p)["pair_number"]
        kept, fraction = postselect_neutral(shots)
        neutral = diagonal_observables(kept.rows, kept.weights, p)["pair_number"]
        print(f"{t:5.2f} {exact:8.3f} {circuit:8.3f} {raw:8.3f} {neutral:9.3f} {fraction:8.3f}")


def cmd_export(args):
    from .workload import export_workload

    for field in ("on", "off"):
        spec = TrotterSpec(args.steps, args.time, partition="grouped")
        out = Path(args.out) / f"field_{field}_t{args.time:g}"
        export_workload(out, params_for(field), spec, f"schwinger field {field}, t = {args.time:g}")
        print(f"wrote {out}")


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="schwinger", description="4-site Schwinger model simulations"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("check", help="build the Hamiltonian two ways and compare them")
    p.add_argument("--sites", type=int, default=4)
    p.set_defaults(func=cmd_check)

    p = sub.add_parser(
        "run", help="pair number from the exact solution, the circuit and sampled shots"
    )
    p.add_argument(
        "--field", choices=["on", "off"], default="on", help="background field on (ell = 1) or off"
    )
    p.add_argument("--steps", type=int, default=DEFAULT_STEPS, help="Trotter steps")
    p.add_argument("--shots", type=int, default=4000, help="Z-basis shots per time")
    p.add_argument(
        "--noise", choices=["none", "torino"], default="none", help="ideal or noisy Torino model"
    )
    p.add_argument(
        "--times", type=float, nargs="+", default=[0.5, 1.0, 1.5, 2.0], help="times in 1/w"
    )
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("export", help="write the circuits for the error-mitigation project")
    p.add_argument("--time", type=float, default=1.5)
    p.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    p.add_argument("--out", default="workloads")
    p.set_defaults(func=cmd_export)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
