"""Draw every figure in figures/ from the saved results in results/."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS, FIGURES = ROOT / "results", ROOT / "figures"
BLUE, VERMILLION, GREEN, ORANGE, BLACK = "#0072B2", "#D55E00", "#009E73", "#E69F00", "#000000"
plt.rcParams.update({"font.size": 11, "legend.fontsize": 10, "savefig.dpi": 150})
plt.rcParams.update({"xtick.labelsize": 10, "ytick.labelsize": 10})


def load(name: str) -> dict:
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def save(fig, name: str) -> None:
    FIGURES.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURES / name)
    plt.close(fig)


def pair_number(runs: dict, field: str, estimate: str) -> np.ndarray:
    return np.array([o["pair_number"] for o in runs[field][estimate]])


def pair_number_std(runs: dict, field: str, estimate: str) -> np.ndarray:
    return np.array([s[0] for s in runs[field][f"{estimate}_std"]])


def pair_number_exact(exact: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    t, pairs = exact["times"], exact["pair_number"]
    ax1.plot(t, pairs["field_on_N4"], color=BLUE, label="field on (ell = 1)")
    ax1.plot(
        t, pairs["field_off_N4"], color=VERMILLION, linestyle="--", label="field off (ell = 0)"
    )
    ax1.set(xlabel="time t (1/w)", ylabel="pair number, 4 sites")
    ax1.legend()
    for n, color, style in ((4, BLUE, "-"), (6, GREEN, "--"), (8, ORANGE, ":")):
        per_site = np.array(pairs[f"field_on_N{n}"]) / n
        ax2.plot(t, per_site, color=color, linestyle=style, label=f"{n} sites")
    ax2.set(xlabel="time t (1/w)", ylabel="pairs per site, field on")
    ax2.legend()
    save(fig, "pair_number_exact.png")


def circuit_vs_exact(runs: dict, exact: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    t = np.array(runs["times"])
    bars = dict(markersize=6, capsize=3)
    for ax, field in zip(axes, ("field_on", "field_off")):
        ax.plot(exact["times"], exact["pair_number"][f"{field}_N4"], color=BLACK, label="exact")
        label = f"circuit, no noise ({runs['steps']} steps)"
        ax.plot(
            t, pair_number(runs, field, "ideal"), "o", color=BLUE, mfc="none", ms=7, label=label
        )
        raw, kept = pair_number(runs, field, "sampled_raw"), pair_number(
            runs, field, "sampled_postselected"
        )
        raw_std, kept_std = pair_number_std(runs, field, "sampled_raw"), pair_number_std(
            runs, field, "sampled_postselected"
        )
        ax.errorbar(
            t, raw, raw_std, fmt="^", color=VERMILLION, label="noisy Torino, all shots", **bars
        )
        ax.errorbar(
            t, kept, kept_std, fmt="s", color=GREEN, label="noisy Torino, charge-zero shots", **bars
        )
        ax.text(0.03, 0.95, field.replace("_", " "), transform=ax.transAxes, va="top")
        ax.set(xlabel="time t (1/w)")
    axes[0].set_ylabel("pair number")
    axes[0].legend(loc="lower right")
    save(fig, "circuit_vs_exact.png")


def trotter_steps(sweep: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    steps = sweep["steps"]
    for name, color, marker in (("standard", VERMILLION, "^"), ("grouped", BLUE, "o")):
        part = sweep["partitions"][name]
        style = dict(color=color, marker=marker)
        ax1.plot(
            steps, part["ideal"], linestyle="--", mfc="none", label=f"{name}, no noise", **style
        )
        noisy_label = f"{name}, noisy Torino, charge-zero shots"
        ax1.plot(steps, part["noisy_postselected"], linestyle="-", label=noisy_label, **style)
        dashed = name == "standard"
        gate_style = dict(linestyle="--" if dashed else "-", mfc="none" if dashed else color)
        ax2.plot(steps, part["two_qubit_gates"], label=name, **gate_style, **style)
    ax1.axvline(sweep["chosen_steps"], color=BLACK, linestyle=":", linewidth=1)
    ax1.set(xlabel="Trotter steps", ylabel="mean |pair number error|", yscale="log")
    ax1.legend()
    ax2.set(xlabel="Trotter steps", ylabel="native two-qubit gates (cz)")
    ax2.legend()
    save(fig, "trotter_steps.png")


def error_budget(runs: dict) -> None:
    idx = [2, 4, 6, 8]
    t = np.array(runs["times"])[idx]

    def value(estimate):
        return pair_number(runs, "field_on", estimate)[idx]

    std = pair_number_std(runs, "field_on", "sampled_postselected")[idx]
    parts = {
        "Trotter approximation": value("ideal") - value("exact"),
        "hardware noise": value("noisy_postselected") - value("ideal"),
        "finite shots": value("sampled_postselected") - value("noisy_postselected"),
    }
    fig, ax = plt.subplots(figsize=(7, 4.5))
    x, width = np.arange(len(idx)), 0.25
    for k, ((name, values), color, hatch) in enumerate(
        zip(parts.items(), (BLUE, VERMILLION, GREEN), ("", "//", ".."))
    ):
        style = dict(color=color, hatch=hatch, edgecolor=BLACK, linewidth=0.5)
        yerr = std if name == "finite shots" else None
        ax.bar(x + (k - 1) * width, values, width, yerr=yerr, capsize=3, label=name, **style)
    total = value("sampled_postselected") - value("exact")
    ax.errorbar(x, total, std, fmt="D", color=BLACK, markersize=7, capsize=3, label="total error")
    ax.axhline(0, color=BLACK, linewidth=0.8)
    ax.set(xticks=x, xticklabels=[f"{v:g}" for v in t], xlabel="time t (1/w)")
    ax.set_ylabel("signed error in the pair number")
    ax.legend()
    save(fig, "error_budget.png")


def postselection(runs: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    t = np.array(runs["times"])
    for field, style, label in (("field_on", "-", "field on"), ("field_off", "--", "field off")):
        exact = pair_number(runs, field, "exact")
        common = dict(linestyle=style, markersize=5, capsize=2)
        for estimate, color, marker, name in (
            ("sampled_raw", VERMILLION, "^", "all shots"),
            ("sampled_postselected", GREEN, "s", "charge-zero shots"),
        ):
            err = np.abs(pair_number(runs, field, estimate) - exact)
            std = pair_number_std(runs, field, estimate)
            ax1.errorbar(
                t, err, std, color=color, marker=marker, label=f"{name}, {label}", **common
            )
        on = field == "field_on"
        kept = runs[field]["kept_fraction"]
        ax2.plot(
            t,
            kept,
            color=BLUE if on else ORANGE,
            linestyle=style,
            marker="o" if on else "s",
            markersize=5,
            label=label,
        )
    ax1.set(xlabel="time t (1/w)", ylabel="|pair number error|")
    ax1.legend()
    ax2.set(xlabel="time t (1/w)", ylabel="fraction of shots kept", ylim=(0.8, 1.0))
    ax2.legend()
    save(fig, "postselection.png")


def link_fields(exact: dict) -> None:
    fields = np.array(exact["link_field"]["field_on_N8"]).T
    fig, ax = plt.subplots(figsize=(7, 4.5))
    extent = (exact["times"][0], exact["times"][-1], -0.5, fields.shape[0] - 0.5)
    im = ax.imshow(
        fields, aspect="auto", origin="lower", cmap="cividis", extent=extent, vmin=0, vmax=1
    )
    ax.set(xlabel="time t (1/w)", ylabel="link", yticks=range(fields.shape[0]))
    fig.colorbar(im, ax=ax, label="electric field on the link")
    save(fig, "link_fields.png")


def main() -> None:
    exact, sweep, runs = (
        load("exact_dynamics.json"),
        load("trotter_steps.json"),
        load("circuit_vs_exact.json"),
    )
    pair_number_exact(exact)
    circuit_vs_exact(runs, exact)
    trotter_steps(sweep)
    error_budget(runs)
    postselection(runs)
    link_fields(exact)
    print("figures written to", FIGURES)


if __name__ == "__main__":
    main()
