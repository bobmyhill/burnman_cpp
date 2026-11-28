"""Regenerate the small native calculations illustrated in the user guide.

Run ``python docs/make_figures.py`` with burnman_cpp and the docs extra installed.
No example outputs or saved simulation fixtures are needed.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as path_effects
from matplotlib.collections import LineCollection
from matplotlib.colors import BoundaryNorm
import numpy as np
from shapely.geometry import Polygon, box

import burnman_cpp as bm
from burnman_cpp.minerals import SLB_2011, SLB_2024, mp50NCKFMASHTO

OUTPUT = Path(__file__).parent / "_static" / "figures"
BULK = {"Mg": 1.8, "Fe": 0.2, "Si": 1.0, "O": 4.0}
PHASES = [SLB_2024.olivine(), SLB_2024.wadsleyite(), SLB_2024.ringwoodite()]
ALIASES = dict(zip((p.name for p in PHASES), ("ol", "wa", "ri")))
MODE_COLOURS = dict(zip((p.name for p in PHASES), ("#fae7b2", "#cce8d7", "#d0e2f3")))
GRID_RESOLUTION = (201, 161)  # Native P, T order.


def save(figure, name):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / f"{name}.png"
    figure.savefig(path, dpi=170, facecolor="white")
    plt.close(figure)
    print(path, flush=True)


def field_plot(
    diagram, ax, *, fill=True, colorbar=False, window=None, label_fontsize=8
):
    bm.plot_phase_diagram(
        diagram,
        ax=ax,
        pressure_unit="GPa",
        fill_alpha=0.75 if fill else 0.0,
        colorbar=colorbar,
        phase_aliases=ALIASES,
        label_assemblages=window is None,
        label_fontsize=label_fontsize,
        label_key_path=None,
    )
    # Keep the actual assemblages visible in these small, uncrowded examples.
    for text in ax.texts:
        key = text.get_text()
        if key == "ri":
            # Leave room for the vertical temperature-contour labels.
            text.set_position((1550, 21))
        if key.isdigit() and int(key) in ax.phase_diagram_label_key:
            text.set_text(ax.phase_diagram_label_key[int(key)])
            if text.get_position()[0] > ax.get_xlim()[1] - 0.1 * np.ptp(ax.get_xlim()):
                text.set_ha("right")
    if not fill:
        for collection in ax.collections:
            if isinstance(collection, LineCollection):
                collection.set_path_effects(
                    [path_effects.withStroke(linewidth=2.5, foreground="white")]
                )
    if window is not None:
        ax.set(xlim=window[0], ylim=window[1])
        viewport = box(window[0][0], window[1][0], window[0][1], window[1][1])
        for polygon in ax.phase_diagram_geometry.polygons:
            name = ax.phase_diagram_field_labels.get(polygon.field_number)
            if not name:
                continue
            rings = [
                np.asarray(ring)[:, ::-1] / [1, 1e9]
                for ring in [polygon.vertices, *polygon.holes]
            ]
            visible = Polygon(rings[0], rings[1:]).intersection(viewport)
            if visible.is_empty or visible.area == 0:
                continue
            point = visible.representative_point()
            ax.annotate(
                name,
                (point.x, point.y),
                xytext=(0, 15 if polygon.n_phases > 1 else 0),
                textcoords="offset points",
                ha="center",
                va="center",
                fontsize=8,
                bbox=dict(boxstyle="round,pad=.12", fc="white", ec="none", alpha=0.8),
                arrowprops=(
                    dict(arrowstyle="-", lw=0.5) if polygon.n_phases > 1 else None
                ),
                zorder=5,
            )


def contour_plot(
    diagram,
    grid,
    phases,
    expression,
    levels,
    ax,
    *,
    phase=None,
    label_temperatures=None,
    window=None,
):
    scalar = (
        bm.phase_composition_grid(grid, phases, phase, expression, diagram=diagram)
        if phase is not None
        else bm.phase_diagram_property_grid(grid, phases, expression)
    )
    field_plot(diagram, ax, window=window)
    records = bm.phase_diagram_grid_contours(
        scalar, levels, diagram=diagram, phases=phases
    )
    for index, record in enumerate(records):
        before = len(ax.collections)
        bm.plot_phase_diagram_contours(
            diagram,
            record["contours"],
            ax,
            color="#176a80",
            value=record["value"],
            label_fontsize=8,
            label_placement="single",
            inline_labels=label_temperatures is None,
        )
        if label_temperatures is not None and len(ax.collections) > before:
            points = np.array(
                [
                    [point["temperature"], point["pressure"] / 1e9]
                    for line in record["contours"]["lines"]
                    for point in line["points"]
                ]
            )
            position = points[np.argmin(abs(points[:, 0] - label_temperatures[index]))]
            ax.collections[-1].clabel(
                fmt={0.0: f"{record['value']:g}"},
                fontsize=8,
                inline=True,
                manual=[position],
            )
        for collection in ax.collections[before:]:
            halo = [path_effects.withStroke(linewidth=2.5, foreground="white")]
            collection.set_path_effects(halo)
            for label in collection.labelTexts:
                label.set_path_effects(halo)


def response_comparison(diagram, grid, expression, unit_label, name):
    responses = [
        bm.phase_diagram_property_grid(
            grid,
            PHASES,
            expression,
            relaxed=relaxed,
            averaging_scheme=bm.AveragingType.VRH,
        )
        for relaxed in (False, True)
    ]
    values = [
        np.ma.masked_where(~scalar.success, next(iter(scalar.values.values())))
        for scalar in responses
    ]
    low = min(value.min() for value in values)
    high = max(value.max() for value in values)
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, value, title in zip(axes, values, ("Unrelaxed (frozen)", "Relaxed")):
        image = ax.pcolormesh(
            grid.y,
            grid.x / 1e9,
            value.T,
            shading="nearest",
            vmin=low,
            vmax=high,
            cmap="magma",
        )
        field_plot(diagram, ax, fill=False, window=((1300, 1700), (12, 14)))
        ax.set_title(title)
    figure.colorbar(image, ax=axes, label=unit_label)
    save(figure, name)


def olivine_composition_section():
    phases = [
        SLB_2011.mg_fe_olivine(),
        SLB_2011.mg_fe_wadsleyite(),
        SLB_2011.mg_fe_ringwoodite(),
    ]
    aliases = dict(zip((p.name for p in phases), ("ol", "wa", "ri")))
    settings = bm.PhaseDiagramSettings()
    settings.pressure_seeds = settings.composition_seeds = 5
    settings.max_phase_instances = 1
    diagram = bm.phase_diagram(
        {"Mg": 2.0, "Si": 1.0, "O": 4.0},
        phases,
        diagram="PX",
        composition_end={"Fe": 2.0, "Si": 1.0, "O": 4.0},
        composition_range=(0.0, 1.0),
        pressure_range=(0.0, 20.0e9),
        temperature=1673.0,
        settings=settings,
    )
    assert diagram.resolved, diagram.diagnostics
    for name, size, font, title in (
        ("composition_section", (7, 5.4), 9, "Olivine polymorphs at 1673 K (SLB2011)"),
        ("front_page_px", (5.2, 4.7), 10, "Olivine polymorphs · 1673 K"),
    ):
        figure, ax = plt.subplots(figsize=size, layout="constrained")
        bm.plot_phase_diagram(
            diagram,
            ax=ax,
            pressure_unit="GPa",
            phase_aliases=aliases,
            composition_label=r"$X_{\mathrm{Fe}} = \mathrm{Fe}/(\mathrm{Mg}+\mathrm{Fe})$",
            label_fontsize=font,
            label_key_path=None,
            show_nodes=True,
        )
        for text in ax.texts:
            key = text.get_text()
            if key.isdigit() and int(key) in ax.phase_diagram_label_key:
                text.set_text(ax.phase_diagram_label_key[int(key)])
        ax.set_title(title)
        save(figure, name)


def forsterite_sections():
    phases = [
        SLB_2011.periclase(),
        SLB_2011.mg_perovskite(),
        SLB_2011.mg_akimotoite(),
        SLB_2011.mg_ringwoodite(),
    ]
    aliases = dict(zip((p.name for p in phases), ("per", "bdg", "aki", "rw")))
    bulk = bm.Composition({"Mg2SiO4": 1.0}, "molar")
    mass = sum(bulk.mass_composition.values())
    entropy_scale = sum(bulk.atomic_composition.values()) * bm.constants.gas_constant
    entropy_range = (5.2 * entropy_scale, 5.8 * entropy_scale)
    volume_range = (mass / 4500, mass / 3600)
    domains = {
        "PT": dict(pressure_range=(23.2e9, 23.9e9), temperature_range=(1400, 1700)),
        "PS": dict(
            pressure_range=(23.2e9, 23.9e9),
            entropy_range=entropy_range,
            temperature_range=(500, 3000),
        ),
        "TV": dict(
            temperature_range=(1400, 1700),
            volume_range=volume_range,
            pressure_range=(0, 100e9),
        ),
        "SV": dict(
            entropy_range=entropy_range,
            volume_range=volume_range,
            pressure_range=(0, 100e9),
            temperature_range=(500, 3000),
        ),
    }
    settings = bm.PhaseDiagramSettings()
    settings.pressure_seeds = settings.temperature_seeds = 9
    settings.entropy_seeds = settings.volume_seeds = 9
    settings.max_phase_instances = 1
    figure, axes = plt.subplots(2, 2, figsize=(10, 7.5), layout="constrained")
    collections = []
    counts = set()
    for ax, (section, domain) in zip(axes.flat, domains.items()):
        print(f"Calculating forsterite {section}", flush=True)
        diagram = bm.phase_diagram(
            bulk.atomic_composition,
            phases,
            diagram=section,
            settings=settings,
            **domain,
        )
        assert diagram.resolved, (section, diagram.diagnostics)
        bm.plot_phase_diagram(
            diagram,
            ax=ax,
            pressure_unit="GPa",
            entropy_unit="kB/atom",
            volume_unit="kg/m3",
            swap_axes=section in ("TV", "SV"),
            phase_aliases=aliases,
            colorbar=False,
            label_fontsize=8,
            label_key_path=None,
        )
        collections.append(ax.collections[0])
        counts.update(
            p.n_phases for p in ax.phase_diagram_geometry.polygons if p.n_phases > 0
        )
        for text in ax.texts:
            key = text.get_text()
            if key.isdigit() and int(key) in ax.phase_diagram_label_key:
                text.set_text(ax.phase_diagram_label_key[int(key)])
            if text.get_text() == "per bdg aki rw":
                polygon = next(
                    p for p in ax.phase_diagram_geometry.polygons if p.n_phases == 4
                )
                entropy, volume = polygon.label_position
                text.remove()
                ax.annotate(
                    "per bdg\naki rw",
                    xy=(entropy / entropy_scale, mass / volume),
                    xytext=(5.62, 4140),
                    ha="center",
                    va="center",
                    fontsize=8,
                    bbox=dict(
                        boxstyle="round,pad=.12", fc="white", ec="none", alpha=0.8
                    ),
                    arrowprops=dict(arrowstyle="->", lw=0.65),
                    zorder=5,
                )
        ax.set_title(
            {
                "PT": "P–T",
                "PS": "P–S",
                "TV": "Density–T (native TV)",
                "SV": "Density–S (native SV)",
            }[section]
        )
    # Use the native phase-count palette with one scale across all four panels.
    low, high = min(counts), max(counts)
    palette = plt.get_cmap("viridis", high - low + 1)
    norm = BoundaryNorm(np.arange(low - 0.5, high + 1.5), palette.N)
    for collection in collections:
        collection.set_cmap(palette)
        collection.set_norm(norm)
    figure.colorbar(
        collections[0], ax=axes, ticks=sorted(counts), label="Number of phases"
    )
    # Keep expanded assemblage callouts inside the final shared-colourbar layout.
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    for ax in axes.flat:
        frame = ax.get_window_extent()
        for text in ax.texts:
            bounds = text.get_window_extent(renderer)
            shift = max(frame.x0 + 4 - bounds.x0, 0) + min(frame.x1 - 4 - bounds.x1, 0)
            if shift:
                position = ax.transData.transform(text.get_position()) + [shift, 0]
                text.set_position(ax.transData.inverted().transform(position))
    save(figure, "forsterite_sections")


def solution_branch_comparison():
    feldspar = mp50NCKFMASHTO.pl4tr()
    feldspar.set_name("fsp")
    settings = bm.PhaseDiagramSettings()
    settings.pressure_seeds = 5
    settings.composition_seeds = 9
    settings.max_phase_instances = 2
    diagram = bm.phase_diagram(
        {"Na": 1.0, "Al": 1.0, "Si": 3.0, "O": 8.0},
        [feldspar],
        diagram="PX",
        composition_end={"K": 1.0, "Al": 1.0, "Si": 3.0, "O": 8.0},
        composition_range=(0.0, 1.0),
        pressure_range=(0.5e9, 1.2e9),
        temperature=950.0,
        settings=settings,
    )
    assert diagram.resolved, diagram.diagnostics
    labelled = bm.label_phase_diagram_solutions(diagram)
    groups = labelled["secondary_phase_labels"]["groups"]
    assert len(groups) == 2, groups
    assert not labelled["secondary_phase_labels"]["diagnostics"]
    print(
        "Feldspar branches:",
        [(g["label"], g["mean_composition"]) for g in groups],
        flush=True,
    )
    figure, axes = plt.subplots(
        1, 2, figsize=(10, 4.2), sharey=True, layout="constrained"
    )
    for ax, result, secondary, title in zip(
        axes,
        (diagram, labelled),
        (False, True),
        ("Before: solution-model names", "After: tracked composition branches"),
    ):
        bm.plot_phase_diagram(
            result,
            ax=ax,
            pressure_unit="kbar",
            colorbar=False,
            composition_label="Bulk K/(Na + K)",
            secondary_labels=secondary,
            label_fontsize=10,
            label_key_path=None,
        )
        ax.set_title(title)
    axes[1].set_ylabel("")
    figure.colorbar(
        axes[0].collections[0], ax=axes, ticks=[1, 2], label="Number of phases"
    )
    figure.suptitle("Na–K feldspar at 950 K", fontsize=12)
    save(figure, "solution_branch_labels")


def main():
    plt.rcParams.update(
        {"font.size": 10, "axes.titlesize": 11, "axes.spines.top": False}
    )
    settings = bm.PhaseDiagramSettings()
    settings.pressure_seeds = settings.temperature_seeds = 5
    diagram = bm.phase_diagram(
        BULK, PHASES, (10.0e9, 24.0e9), (1300.0, 1700.0), settings
    )
    assert diagram.resolved, diagram.diagnostics
    path = bm.calculate_equilibrium_path(
        BULK,
        PHASES,
        {"P": 10.0e9, "T": 1500.0},
        {"P": 24.0e9, "T": 1500.0},
        n_points=101,
        properties=("density",),
    )
    assert path.success.all(), path.diagnostics

    figure, ax = plt.subplots(figsize=(6.5, 3.7), layout="constrained")
    ax.plot(path.coordinates("P") / 1e9, path.values["density"] / 1000, lw=2)
    ax.set(
        xlabel="Pressure (GPa)",
        ylabel="Density (g/cm³)",
        title="Equilibrium density along a 1500 K isotherm",
    )
    ax.grid(alpha=0.18)
    save(figure, "xy_plot")

    figure, axes = plt.subplots(1, 2, figsize=(9, 3.7), layout="constrained")
    for ax, basis in zip(axes, ("mass", "volume")):
        bm.plot_mode_box(
            path,
            ax=ax,
            x=path.coordinates("P") / 1e9,
            xlabel="Pressure (GPa)",
            basis=basis,
            phase_aliases=ALIASES,
            colors=MODE_COLOURS,
        )
        ax.legend(loc="upper left", ncol=3)
        ax.set_title(f"{basis.capitalize()} modes at 1500 K")
    save(figure, "mode_box")

    figure, ax = plt.subplots(figsize=(6.5, 4.2), layout="constrained")
    field_plot(diagram, ax, colorbar=True)
    ax.set_title("Fixed-bulk P–T phase fields")
    save(figure, "pt_diagram")

    olivine_composition_section()
    forsterite_sections()
    solution_branch_comparison()

    refined = bm.refine_phase_diagram(BULK, PHASES, diagram, resolution=(101, 101))
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.4), layout="constrained")
    for ax, result, title in zip(axes, (diagram, refined), ("Original", "Refined")):
        field_plot(result, ax, window=((1450, 1550), (12.5, 13.3)))
        count = 0
        for boundary in result.boundaries[:2]:
            t = np.array([p.temperature for p in boundary.points])
            p = np.array([p.pressure for p in boundary.points]) / 1e9
            ax.plot(t, p, ".-", lw=0.8, ms=4)
            count += int(((t >= 1450) & (t <= 1550)).sum())
        ax.set(
            xlim=(1450, 1550),
            ylim=(12.5, 13.3),
            xlabel="Temperature (K)",
            ylabel="Pressure (GPa)",
            title=f"{title}: {count} points in this window",
        )
    save(figure, "refinement")

    grid = bm.phase_diagram_grid(
        refined, PHASES, "density", resolution=GRID_RESOLUTION, store_solutions=True
    )
    assert grid.equilibrium_success.any(), grid.diagnostics
    scalar = bm.phase_diagram_property_grid(grid, PHASES, "density / 1000")
    values = np.ma.masked_where(~scalar.success, next(iter(scalar.values.values())))
    figure, ax = plt.subplots(figsize=(6.5, 4.0), layout="constrained")
    image = ax.pcolormesh(grid.y, grid.x / 1e9, values.T, shading="nearest")
    field_plot(refined, ax, fill=False)
    figure.colorbar(image, ax=ax, label="Density (g/cm³)")
    ax.set_title(f"Retained equilibria on a {grid.x.size} × {grid.y.size} grid")
    save(figure, "property_map")

    # Resolve the narrow coexistence band at the scale of the comparison panels.
    response_grid = bm.phase_diagram_grid(
        refined,
        PHASES,
        "density",
        store_solutions=True,
        x=np.linspace(12e9, 14e9, GRID_RESOLUTION[0]),
        y=np.linspace(1300, 1700, GRID_RESOLUTION[1]),
    )
    assert response_grid.equilibrium_success.all(), response_grid.diagnostics
    response_comparison(
        refined,
        response_grid,
        "heat_capacity_p / mass / 1000",
        "Specific Cp (kJ/kg/K)",
        "relaxed_heat_capacity",
    )
    response_comparison(
        refined,
        response_grid,
        "p_wave_velocity / 1000",
        "Vp (km/s)",
        "relaxed_velocity",
    )

    figure, axes = plt.subplots(2, 2, figsize=(9, 7), layout="constrained")
    quantities = (
        ("pressure / 1e9", [12, 16, 20], "P (GPa)"),
        ("temperature", [1400, 1500, 1600], "T (K)"),
        ("entropy", [310, 330, 350], "Total S (J/K)"),
        ("volume * 1e6", [38, 40, 42], "Total V (cm³)"),
    )
    for ax, (expression, levels, title) in zip(axes.flat, quantities):
        contour_plot(refined, grid, PHASES, expression, levels, ax)
        ax.set_title(title)
    save(figure, "thermodynamic_contours")

    figure, ax = plt.subplots(figsize=(6.5, 3.7), layout="constrained")
    contour_plot(
        refined,
        grid,
        PHASES,
        "p_wave_velocity / 1000",
        [8.5, 9, 9.5, 10],
        ax,
        label_temperatures=[1570, 1360, 1650, 1470],
    )
    ax.set_title("Vp (km/s), frozen response with VRH averaging")
    save(figure, "velocity_contours")
    figure, ax = plt.subplots(figsize=(6.5, 3.7), layout="constrained")
    contour_plot(
        refined,
        grid,
        PHASES,
        "volume_fraction",
        [0.25, 0.5, 0.75],
        ax,
        phase=PHASES[0].name,
        label_temperatures=[1380, 1500, 1620],
        window=((1300, 1700), (12, 14)),
    )
    ax.set(title="Olivine volume fraction", ylim=(12.0, 14.0))
    save(figure, "phase_proportion_contours")
    figure, ax = plt.subplots(figsize=(6.5, 3.7), layout="constrained")
    contour_plot(
        refined,
        grid,
        PHASES,
        "Mg_A",
        [0.905, 0.910, 0.915],
        ax,
        phase=PHASES[0].name,
        label_temperatures=[1400, 1515, 1650],
        window=((1350, 1700), (12, 14)),
    )
    ax.set(
        title="Mg fraction on olivine site A", ylim=(12.0, 14.0), xlim=(1350.0, 1700.0)
    )
    save(figure, "site_composition_contours")

    rock = bm.Assemblage([SLB_2024.forsterite(), SLB_2024.st()], [0.5, 0.5])
    rock.set_state(10.0e9, 1500.0)
    x = np.linspace(0, 1, 41)
    figure, ax = plt.subplots(figsize=(6.5, 3.7), layout="constrained")
    for scheme in (
        bm.AveragingType.Voigt,
        bm.AveragingType.Reuss,
        bm.AveragingType.SelfConsistent,
    ):
        rock.set_averaging_scheme(scheme)
        values = []
        for fraction in x:
            rock.set_fractions([fraction, 1 - fraction])
            values.append(rock.K_eff / 1e9)
        ax.plot(x, values, label=scheme.name, lw=1.8)
    ax.set(
        xlabel="Forsterite molar fraction in a frozen fo–st mixture",
        ylabel="Effective bulk modulus (GPa)",
        title="Elastic averaging at 10 GPa and 1500 K",
    )
    ax.legend()
    ax.grid(alpha=0.18)
    save(figure, "averaging")


if __name__ == "__main__":
    main()
