# Pair creation in the Schwinger model: recreating a 2016 quantum simulation with Qiskit

My recreation of Martinez et al. (Nature, 2016): watching particle and antiparticle pairs appear in a 4-qubit lattice Schwinger model, run on a simulated noisy IBM chip.

![Pair number against time: exact, noiseless circuit, noisy shots with and without charge postselection, field on and off](figures/circuit_vs_exact.png)

*Pair number against time with the background field on (left) and off (right). The line is the exact solution on a fine time grid, the open circles are the noiseless three-step Trotter circuit, and the triangles and squares are 4,000 noisy shots per point on the Torino noise model, keeping all shots or only those with total charge zero (error bars are bootstrap standard deviations). With the field on, the charge-zero shots are within 0.026 of the exact curve on average (all shots: 0.046); the largest miss is 0.09 at t = 2, and that one is mostly the Trotter approximation. With the field off the exact curve peaks at 0.48 near t = 0.63, noise pushes the raw pair number up by about 0.1, and postselection brings the mean error from 0.109 down to 0.049.*

## What this is

I started this after reading about the Schwinger effect: a strong enough electric field can pull electron and positron pairs out of empty space. In 2016 a group in Innsbruck simulated a tiny version of it with four trapped-ion qubits [1], and I wanted to rebuild their setup in Qiskit and run it on a simulated IBM chip, as Klco et al. [3] did on real IBM hardware with a two-site version. The model is one-dimensional quantum electrodynamics on four sites, started in the bare vacuum.

Five things differ from the original: the circuits run on a noise model of IBM's Torino chip, compiled to its native gates (rz, sx, x, cz) on four connected qubits; the background field is switched on and off; the total error is split into Trotter approximation, hardware noise and finite shots; the gates inside each Trotter step are grouped differently (the grouped partition below); and charge conservation is a free error check, since a shot with nonzero total charge cannot come from a correct run and is thrown away.

## The model in a nutshell

Every site is one qubit. Particles sit on even sites and antiparticles are holes on odd sites (Kogut-Susskind staggered fermions [2]), a Jordan-Wigner transformation turns the fermions into Pauli operators, and with open boundaries the field on each link is fixed by the charges to its left, so the gauge field needs no qubits. With the occupation n_j = (1 - Z_j)/2, the background b_j = (1 - (-1)^j)/2, the charge q_j = n_j - b_j and the link field L_j = ell + sum_{k<=j} q_k:

```
H = (w/2) sum_j (X_j X_{j+1} + Y_j Y_{j+1}) + m sum_j (-1)^j n_j + J sum_j L_j^2
```

The terms are hopping, rest mass and field energy; energies are in units of w, times in 1/w. I use m = w and J = 2w, a heavier and more strongly coupled chain than the paper's main run at m = 0.5 w and J = w. The field-off run (ell = 0) is their epsilon_0 = 0 and the field-on run (ell = 1) is their epsilon_0 = -1, because they count sites from 1, which flips the staggering sign and so the sign of every charge and of the field. The code builds H twice (fermion operators in the occupation basis, and Pauli terms), checks that the two agree to 1e-12, and a test compares equation 3 of the paper with epsilon_0 = -1 against mine.

## From Hamiltonian to circuit

The exact dynamics come from diagonalising the 16 by 16 Hamiltonian. The circuit uses a second-order Trotter formula: H is split into the diagonal Z and ZZ terms, the even bonds (0,1) and (2,3) and the odd bond (1,2), applied in each step in the order Z/2, even/2, odd, even/2, Z/2. A bond block costs two CNOTs. The diagonal piece's three ZZ terms (one of them Z_0 Z_2, between non-neighbours on the chip) are done with a parity network of six neighbour CNOTs and no SWAP. The first diagonal block is only a phase on the starting basis state and is always left out; the last one does not change Z-basis outcomes and is left out of the Z-basis circuits. Those compile to 38 native two-qubit gates on qubits 32, 33, 37 and 52 of Torino (two-qubit gate errors 0.2 to 0.4 percent, readout errors 0.6 to 3 percent); the X- and Y-basis circuits and the exported ones keep the last block and compile to 43.

The grouped partition moves the single-site Z terms (mass and field) into the bond blocks, so each block evolves the hopping, mass and field of its two sites exactly; an Euler-angle decomposition keeps it at two CNOTs plus single-qubit rotations. Only the ZZ terms stay in the diagonal piece. At four steps the mean noiseless error of the pair number over the time grid falls from 0.034 to 0.011 and the worst case from 0.27 to 0.057, for the same gate count.

The step count comes from the sweep in the third figure: with the grouped partition, three steps has the lowest charge-zero error on the noisy model averaged over the time grid and both fields (four steps is about 0.001 behind), and the same recipe is used for both fields.

## Results

![Exact pair number against time, field on and off, and for 4, 6 and 8 sites](figures/pair_number_exact.png)

*Exact pair number for the 4-site chain with the field on and off (left) and pairs per site with the field on for 4, 6 and 8 sites (right). With the field on the pair number climbs to 0.99 at t = 1.6/w and then starts to fall; with the field off it oscillates between 0 and 0.48 with a period of about 1.25/w. Longer chains make more pairs per site (0.25, 0.31 and 0.34 at the peak), so four sites is still far from the bulk.*

The circuit comparison at the top is the main result. With the field on, the noiseless three-step circuit is within 0.015 of the exact pair number on average, the raw noisy shots within 0.046 and the charge-zero shots within 0.026; the bootstrap error bars are about 0.006, so what is left is bias rather than shot noise. With the field off the three numbers are 0.023, 0.109 and 0.049. Noise pushes small pair numbers up and large ones slightly down: with the field on the raw bias is +0.11 at t = 0.25, about -0.03 near the peak and +0.025 on average, while the field-off curve stays low and its bias averages +0.10.

![Error against the number of Trotter steps, and two-qubit gate count](figures/trotter_steps.png)

*Left: the mean absolute error of the pair number over the time grid against the number of Trotter steps, for the noiseless circuit (dashed) and the charge-zero shots on the noisy Torino model (solid), standard and grouped partitions; the dotted line marks the chosen step count. Right: native two-qubit gates after compilation (the two partitions cost the same, so the lines coincide). Without noise the grouped partition is three to four times more accurate from three steps on (1.7 times at one step, 2.7 at two). With noise both curves turn around: the grouped partition is best at three steps (0.044) with four a close second (0.045), and from five steps on the extra gates cost more than the finer steps gain.*

![Signed error budget of the pair number with the field on](figures/error_budget.png)

*The signed error of the pair number with the field on, split into the Trotter approximation (noiseless circuit minus exact), hardware noise (noisy expectation minus noiseless circuit) and finite shots (4,000-shot estimate minus noisy expectation), all after postselection; the diamonds are the total, and the error bars on the shot part and the total are bootstrap standard deviations of about 0.006. Noise dominates at early times (+0.032 at t = 0.5) and the approximation at late times (+0.086 at t = 2, where each of the three steps is 0.67/w long); the shot part never exceeds 0.01. The parts have different signs, so at t = 1.5 the total (-0.015) is smaller than its noise part (-0.019).*

![Absolute error with and without postselection, and the fraction of shots kept](figures/postselection.png)

*Left: absolute error of the sampled pair number keeping all shots versus only the charge-zero shots, with bootstrap error bars. Right: the fraction of shots kept. Throwing away the charged shots costs about 16 percent of them (0.82 to 0.85 are kept after the first time step, 0.93 at t = 0 where only readout errors act) and roughly halves the error: the mean drops from 0.046 to 0.026 with the field on and from 0.109 to 0.049 with the field off.*

![Exact electric field on every link against time, field on, 8 sites](figures/link_fields.png)

*The exact field on each link of an 8-site chain with the background field on. A pair forms when a fermion hops to the right across an odd link, so links 1, 3 and 5 lose their field (down to 0.05 at t = 1.6/w) while the even links keep theirs, and the field returns as the pairs recombine.*

## What I learned

The grouped partition was the best trick in the project: the same 38 gates, three to four times more accurate, because the mass and field terms are no longer split from the hopping they compete with. Noise and approximation pull in opposite directions, so the best step count under noise (three) is far from the best noiseless one and depends on the chip. Charge postselection is almost free and halves the error, because most single errors push a shot out of the charge-zero sector. The total energy, exactly 4.0 w with the field on, separates the two error sources: noise adds a roughly constant 0.9 to 1.3 w at every t > 0 (5.52 w against 4.19 w for the noiseless circuit at t = 1.5), while the climb to 7.2 w at t = 2 is mostly Trotter error, since the noiseless circuit already reaches 6.28 w there. Four sites is trivial for a laptop; the interesting part is telling the three errors apart on a 38-gate circuit.

## Limitations and next steps

Everything here is a simulation: one calibration snapshot of Torino (gate errors, relaxation and readout errors; no crosstalk or drift) on a chain a laptop solves exactly in a millisecond. Next steps: run the exported circuit on a real IBM backend (`scripts/run_on_ibm.py`; no hardware results are shown), apply error mitigation to it in the companion project zne-on-a-shot-budget, and try longer chains.

## Run it

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
python -m schwinger check
python scripts/run_experiments.py
python scripts/make_figures.py
pytest
```

`check` takes a second, `run_experiments.py` about five minutes on an idle laptop (mostly the step sweep) and `make_figures.py` a few seconds; the tests take about ten seconds idle, up to three times that on a busy machine. Also: `python -m schwinger run --field on --noise torino` prints exact, circuit and sampled pair numbers; `python -m schwinger export` writes the circuits in `workloads/` for the error-mitigation project (43 two-qubit gates each after compilation; `link_1` and `link_2` are the middle and right links, counting from 0); `python examples/quickstart.py` is the shortest end-to-end example.

## References

1. E. A. Martinez et al., Real-time dynamics of lattice gauge theories with a few-qubit quantum computer, Nature 534, 516 (2016), [arXiv:1605.04570](https://arxiv.org/abs/1605.04570).
2. J. Kogut and L. Susskind, Hamiltonian formulation of Wilson's lattice gauge theories, Phys. Rev. D 11, 395 (1975).
3. N. Klco et al., Quantum-classical computation of Schwinger model dynamics using quantum computers, Phys. Rev. A 98, 032331 (2018), [arXiv:1803.03326](https://arxiv.org/abs/1803.03326).
4. [Qiskit](https://github.com/Qiskit/qiskit) and [Qiskit Aer](https://github.com/Qiskit/qiskit-aer).
