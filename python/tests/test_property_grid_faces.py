# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: Copyright (C) 2026 by the BurnMan Team.
"""A grid warm start must not freeze sites that become populated on heating."""

import numpy as np
import pytest
import burnman_cpp as bm
import json
from pathlib import Path
from burnman_cpp.minerals import load_dataset

from test_property_grid import exchange_phases, equilibrated


@pytest.mark.parametrize(
    "scheme",
    [
        bm.AveragingType.VRH,
        bm.AveragingType.Voigt,
        bm.AveragingType.Reuss,
        bm.AveragingType.SelfConsistent,
    ],
)
@pytest.mark.parametrize("chunked", [False, True])
def test_grid_releases_cold_solution_faces_on_heating(scheme, chunked, tmp_path):
    bulk = {"Mg": 0.5, "Fe": 0.5, "O": 1.0}
    settings = bm.PhaseDiagramSettings()
    settings.pressure_seeds = settings.temperature_seeds = 2
    phases = exchange_phases()
    diagram = bm.phase_diagram(bulk, phases, (3.0e9, 5.0e9), (0.0, 1200.0), settings)
    assert diagram.resolved, diagram.diagnostics
    arguments = dict(
        x=[4.0e9],
        y=[0.0, 1200.0],
        store_solutions=True,
        relaxed=False,
        averaging_scheme=scheme,
    )
    names = [
        "molar_gibbs",
        "molar_entropy",
        "density",
        "shear_wave_velocity",
        "p_wave_velocity",
    ]
    if chunked:
        grids = [
            g
            for _, _, g in bm.phase_diagram_grid_chunks(
                diagram, phases, names, chunk_size=1, **arguments
            )
        ]
        cold, hot = grids[0].solution_at(0, 0), grids[1].solution_at(0, 0)
        grid = grids[1]
        hot_row = 0
    else:
        grid = bm.phase_diagram_grid(diagram, phases, names, **arguments)
        cold, hot = grid.solution_at(0, 0), grid.solution_at(1, 0)
        hot_row = 1
    assert grid.averaging_scheme == scheme
    assert grid.success.all(), grid.diagnostics
    assert all(b.shape == (1, 2) for b in cold.phase_bases)
    assert all(b.shape == (2, 2) for b in hot.phase_bases)
    reference = equilibrated(4.0e9, 1200.0)
    reference.set_averaging_scheme(scheme)
    for name in names:
        np.testing.assert_allclose(
            grid.values[name][hot_row, 0], getattr(reference, name), rtol=1.0e-10
        )

    path = bm.save_property_grid(grid, tmp_path / "grid.json.gz")
    loaded = bm.load_property_grid(path)
    assert loaded.averaging_scheme == scheme
    replay = bm.evaluate_property_grid(loaded, phases, names)
    assert replay.averaging_scheme == scheme and replay.equilibrium_solves == 0
    for name in names:
        np.testing.assert_allclose(replay.values[name], grid.values[name], rtol=1.0e-10)
    scalar = bm.phase_diagram_property_grid(loaded, phases, "p_wave_velocity")
    assert scalar.averaging_scheme == scheme and scalar.equilibrium_solves == 0
    np.testing.assert_allclose(
        next(iter(scalar.values.values())), grid.values["p_wave_velocity"], rtol=1.0e-10
    )
    if scheme != bm.AveragingType.VRH:
        assert (
            json.loads(next(iter(scalar.values)).split("; options=")[1])[
                "averaging_scheme"
            ]
            == scheme.name
        )
    override = bm.evaluate_property_grid(
        loaded, phases, names, averaging_scheme=bm.AveragingType.Voigt
    )
    assert loaded.averaging_scheme == scheme
    reference.set_averaging_scheme(bm.AveragingType.Voigt)
    for name in names:
        assert override.values[name][hot_row, 0] == pytest.approx(
            getattr(reference, name)
        )

    # Force a missing hot state: retry must reopen its cold seed's sites and
    # recover velocities with the saved average, including after a disk round trip.
    data = loaded.to_dict()
    data["solutions"][hot_row][0] = None
    data["equilibrium_success"][hot_row][0] = data["success"][hot_row][0] = False
    for values in data["values"].values():
        values[hot_row][0] = None
    retry = bm.PhaseDiagramPropertyGrid.from_dict(data)
    prepared = bm._core._PropertyGridder(
        diagram, phases, arguments["x"], arguments["y"]
    )
    prepared.retry(retry)
    assert retry.success.all(), retry.diagnostics
    reference.set_averaging_scheme(scheme)
    for name in names:
        np.testing.assert_allclose(
            retry.values[name][hot_row, 0], getattr(reference, name), rtol=1.0e-10
        )


def test_default_grid_average_is_vrh():
    phases = exchange_phases()
    settings = bm.PhaseDiagramSettings()
    settings.pressure_seeds = settings.temperature_seeds = 2
    diagram = bm.phase_diagram(
        {"Mg": 0.5, "Fe": 0.5, "O": 1.0},
        phases,
        (3.0e9, 5.0e9),
        (800.0, 1200.0),
        settings,
    )
    grid = bm.phase_diagram_grid(
        diagram,
        phases,
        ["p_wave_velocity"],
        x=[4.0e9],
        y=[1200.0],
        relaxed=False,
    )
    assert grid.success.all(), grid.diagnostics
    assert grid.averaging_scheme == bm.AveragingType.VRH
    reference = equilibrated(4.0e9, 1200.0)
    assert grid.values["p_wave_velocity"][0, 0] == pytest.approx(
        reference.p_wave_velocity
    )
    reference.set_averaging_scheme(bm.AveragingType.Voigt)
    assert not np.isclose(
        grid.values["p_wave_velocity"][0, 0], reference.p_wave_velocity, rtol=1.0e-8
    )
    for function in [bm.phase_diagram_grid, bm.phase_diagram_grid_chunks]:
        with pytest.raises(TypeError, match="averaging_scheme"):
            result = function(diagram, phases, "density", averaging_scheme="Voigt")
            if function is bm.phase_diagram_grid_chunks:
                next(result)


def test_basalt_ps_grid_releases_frozen_bridgmanite_and_trace_sites():
    data = json.loads(
        (Path(__file__).parent / "data/basalt_grid_frozen_faces.json").read_text()
    )
    phases, _ = load_dataset("SLB_2024", data["models"]["phase_names"])
    ref = data["reference"]
    grid = bm.phase_diagram_grid(
        data["diagram"],
        phases,
        ["enthalpy", "temperature"],
        x=[ref["pressure_Pa"]],
        y=[ref["entropy_J_K"]],
        store_solutions=True,
    )
    assert grid.success.all(), grid.diagnostics
    assert abs(grid.values["enthalpy"][0, 0] - ref["enthalpy_J"]) < 1.0e-3
    assert abs(grid.values["temperature"][0, 0] - ref["temperature_K"]) < 1.0e-3
    assert grid.values["enthalpy"][0, 0] < ref["restricted_enthalpy_J"] - 1.0
    solution = grid.solution_at(0, 0)
    bridgmanite = next(
        i for i, p in enumerate(solution.state.phases) if p.candidate_index == 2
    )
    assert solution.phase_bases[bridgmanite].shape[0] > 1


def test_reopening_sites_can_use_a_shorter_feasible_starting_step():
    data = json.loads(
        (Path(__file__).parent / "data/basalt_grid_face_release_step.json").read_text()
    )
    phases, _ = load_dataset("SLB_2024", data["models"]["phase_names"])
    target = data["target"]
    grid = bm.phase_diagram_grid(
        data["diagram"],
        phases,
        ["temperature"],
        x=[target["pressure_Pa"]],
        y=[target["entropy_J_K"]],
        store_solutions=True,
    )
    assert grid.equilibrium_success.all(), grid.diagnostics
    state = grid.solution_at(0, 0).state
    assert abs(state.pressure - target["pressure_Pa"]) < 1.0
    assert abs(state.entropy - target["entropy_J_K"]) < 1.0e-7
    assert abs(state.temperature - 476.24036884) < 1.0e-3
