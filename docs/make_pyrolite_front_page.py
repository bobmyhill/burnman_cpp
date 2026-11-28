"""Plot relaxed pyrolite expansivity from a completed natural-bulk diagram.

The scalar cache lives under build/; no equilibrium fixtures are added to docs.
"""

import argparse
from collections import Counter
import hashlib
from pathlib import Path
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LogNorm, SymLogNorm
from matplotlib.ticker import FuncFormatter
import numpy as np

import burnman_cpp as bm
from burnman_cpp.minerals import model_sets

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "examples/pyrolite_four_sections_output/PT/refined.json"
CACHE = ROOT / "build/docs/front_page_pyrolite.npz"
OUTPUT = ROOT / "docs/_static/figures/front_page_pt.png"
PRESSURES = np.linspace(0.0, 40e9, 201)
TEMPERATURES = np.linspace(1000.0, 2500.0, 161)


def calculate(source, cache, *, recalculate=False):
    digest = hashlib.sha256()
    with source.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    fingerprint = digest.hexdigest()
    values = None
    if cache.exists() and not recalculate:
        with np.load(cache) as saved:
            if (
                str(saved["source_sha256"]) == fingerprint
                and np.array_equal(saved["x"], PRESSURES)
                and np.array_equal(saved["y"], TEMPERATURES)
            ):
                values = saved["alpha"].copy()
                print(f"Reusing {cache}", flush=True)
                if "boundaries" in saved:
                    return
    models = model_sets.slb2024()
    diagram = bm.load_phase_diagram(source)
    assert diagram["resolved"] and diagram["diagram_type"] == "PT"
    assert {"Mg", "Fe", "Si", "Al", "Ca", "Na", "Cr", "O"} <= diagram[
        "composition_start"
    ].keys()
    stride = diagram["settings"]["max_phase_instances"]
    expected = [
        p.name + (f" #{i + 1}" if i else "")
        for p in models.phases
        for i in range(stride)
    ]
    assert diagram["phase_names"] == expected
    if values is None:
        print(
            "Gridding natural pyrolite: relaxed thermal expansivity, 201 × 161",
            flush=True,
        )
        diagram["settings"]["verbose"] = True
        grid = bm.phase_diagram_grid(
            diagram,
            models.phases,
            "thermal_expansivity",
            x=PRESSURES,
            y=TEMPERATURES,
            relaxed=True,
        )
        values = np.where(
            grid.success, grid.values["thermal_expansivity"] * 1e5, np.nan
        )
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            cache, x=PRESSURES, y=TEMPERATURES, alpha=values, source_sha256=fingerprint
        )
    finite = values[np.isfinite(values)]
    print(
        f"Finite alpha: {finite.size}/{values.size}; range {finite.min():g} to {finite.max():g} × 10^-5/K",
        flush=True,
    )
    geometry = bm.phase_diagram_field_polygons(diagram)
    lines = [np.asarray(line)[:, ::-1] / [1, 1e9] for line in geometry.boundary_lines]
    offsets = np.cumsum([0, *(len(line) for line in lines)])
    labels = []
    for polygon in geometry.polygons:
        if not polygon.phases or polygon.outside_model_domain:
            continue
        pressure, temperature = polygon.label_position
        if not (
            PRESSURES[0] <= pressure <= PRESSURES[-1]
            and TEMPERATURES[0] <= temperature <= TEMPERATURES[-1]
        ):
            continue
        counts = Counter(models.phases[i // stride].name for i in polygon.phases)
        name = " ".join(
            (str(n) if n > 1 else "") + phase for phase, n in counts.items()
        )
        labels.append((polygon.area, name, temperature, pressure / 1e9))
    labels = sorted(labels, reverse=True)[:3]
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache,
        x=PRESSURES,
        y=TEMPERATURES,
        alpha=values,
        boundaries=np.concatenate(lines),
        offsets=offsets,
        labels=np.array([row[1] for row in labels]),
        positions=np.array([row[2:] for row in labels]),
        source_sha256=fingerprint,
    )


def plot(cache, output):
    with np.load(cache) as data:
        values = np.ma.masked_invalid(data["alpha"])
        signed = values.min() <= 0
        limit = float(np.max(np.abs(values)))
        norm = SymLogNorm(linthresh=1, vmin=-limit, vmax=limit) if signed else LogNorm()
        figure, ax = plt.subplots(figsize=(5.2, 4.7), layout="constrained")
        image = ax.pcolormesh(
            data["y"],
            data["x"] / 1e9,
            values.T,
            shading="nearest",
            cmap="coolwarm" if signed else "plasma",
            norm=norm,
        )
        offsets = data["offsets"]
        ax.add_collection(
            LineCollection(
                [data["boundaries"][a:b] for a, b in zip(offsets[:-1], offsets[1:])],
                colors=".15",
                linewidths=0.4,
                alpha=0.65,
            )
        )
        for name, position in zip(data["labels"], data["positions"]):
            ax.annotate(
                textwrap.fill(
                    str(name), width=16, break_long_words=False, break_on_hyphens=False
                ),
                xy=position,
                xytext=position,
                ha="center",
                va="center",
                fontsize=8,
                bbox=dict(boxstyle="round,pad=.15", fc="white", ec="none", alpha=0.85),
                arrowprops=dict(arrowstyle="-", lw=0.5, color=".2"),
            )
        ticks = [-100, -10, 0, 10, 100] if signed else [2, 5, 10, 20, 50, 100]
        scale = "symlog" if signed else "log"
        bar = figure.colorbar(
            image,
            ax=ax,
            ticks=ticks,
            format=FuncFormatter(lambda v, _: f"{v:g}"),
            label=r"$\alpha$ ($10^{-5}$ K$^{-1}$; " + scale + ")",
        )
        bar.ax.minorticks_off()
        ax.set(
            xlim=(TEMPERATURES[0], TEMPERATURES[-1]),
            ylim=(0, 40),
            xlabel="Temperature (K)",
            ylabel="Pressure (GPa)",
            title="Natural pyrolite · relaxed α",
        )
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        frame = ax.get_window_extent()
        for text in ax.texts:
            bounds = text.get_window_extent(renderer)
            shift = max(frame.x0 + 6 - bounds.x0, 0) + min(frame.x1 - 6 - bounds.x1, 0)
            if shift:
                position = ax.transData.transform(text.get_position()) + [shift, 0]
                text.set_position(ax.transData.inverted().transform(position))
        output.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output, dpi=170, facecolor="white")
        plt.close(figure)
    print(output, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagram", type=Path, default=SOURCE)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument(
        "--recalculate",
        action="store_true",
        help="Re-evaluate the property grid instead of reusing its cache.",
    )
    args = parser.parse_args()
    plt.rcParams.update(
        {"font.size": 10, "axes.titlesize": 11, "axes.spines.top": False}
    )
    calculate(args.diagram, args.cache, recalculate=args.recalculate)
    plot(args.cache, args.output)
