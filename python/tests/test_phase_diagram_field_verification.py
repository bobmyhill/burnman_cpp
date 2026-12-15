# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: Copyright (C) 2026 by the BurnMan Team.
"""Reaction topology can verify an assemblage without resolving its width."""

from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest
import burnman_cpp as bm
from conftest import diagnostic
from burnman_cpp.minerals import model_sets


@pytest.fixture(scope="module")
def perimeter_data():
    return json.loads(
        (Path(__file__).parent / "data/taylor_subpascal_perimeters.json").read_text()
    )


@pytest.fixture
def source(perimeter_data):
    return deepcopy(perimeter_data)


@pytest.fixture(scope="module")
def models(perimeter_data):
    modifiers = perimeter_data["endmember_property_modifiers"]
    phases = model_sets.slb2024().phases
    for index, phase in enumerate(phases):
        if not isinstance(phase, bm.Solution) or not (
            modifiers.keys() & set(phase.endmember_names)
        ):
            continue

        model = phase.solution_model
        members = model.endmembers
        for mineral, _ in members:
            if mineral.name in modifiers:
                mineral.set_property_modifiers(modifiers[mineral.name])

        alphas = model.alphas
        scale = (alphas[:, None] + alphas[None, :]) / 2.0
        interactions = [
            [matrix[i, i + 1 :].tolist() for i in range(len(alphas) - 1)]
            for matrix in (model.We * scale, model.Wv * scale, model.Ws * scale)
        ]
        if isinstance(model, bm.SymmetricRegularSolution):
            solution = bm.SymmetricRegularSolution(members, *interactions)
        else:
            solution = bm.AsymmetricRegularSolution(members, alphas, *interactions)
        phases[index] = bm.Solution(
            solution,
            np.full(len(alphas), 1.0 / len(alphas)),
            name=phase.name,
            endmember_constraints=phase.endmember_constraints,
        )
    return phases


def unresolved_fields(data):
    return [
        p
        for p in bm.phase_diagram_field_polygons(data).polygons
        if p.has_unresolved_interior
    ]


def test_common_vertices_do_not_certify_metastable_reactions(source, models):
    lower_silica = bm.CombinedMineral(
        [models[20]], [1.0], [-1.0e5, 0.0, 0.0], name="lower silica"
    )
    result = bm.verify_phase_diagram_field_perimeters(source, [*models, lower_silica])
    assert not any(c["success"] for c in result.to_dict()["field_verifications"])
    assert all(p.is_provisional for p in unresolved_fields(result))


def test_complete_metasediment_ring_identifies_a_field_without_an_interior():
    source = json.loads(
        (
            Path(__file__).parent / "data/metasediment_thin_reaction_ring.json"
        ).read_text()
    )
    (field,) = unresolved_fields(source)
    assert field.phases == [0, 3, 21, 33, 36, 39, 45, 60, 72, 75]
    assert field.has_closed_reaction_ring
    assert not field.has_verified_reaction_perimeter
    assert not field.is_provisional
    assert not field.has_open_boundary
    assert any(
        "complete reaction ring" in note
        for note in bm.phase_diagram_field_polygons(source).coordinate_diagnostics
    )


@pytest.mark.parametrize(
    "change", ["unknown_reaction", "wrong_vertex", "wrong_assemblage"]
)
def test_incomplete_or_incompatible_metasediment_ring_stays_provisional(change):
    source = json.loads(
        (
            Path(__file__).parent / "data/metasediment_thin_reaction_ring.json"
        ).read_text()
    )
    line = source["boundaries"][0]
    if change == "unknown_reaction":
        line["reaction_kind"] = "unknown"
    elif change == "wrong_vertex":
        line["end_node"] = -1
    else:
        line["assemblage"] = [0, 3]
    assert not any(p.has_closed_reaction_ring for p in unresolved_fields(source))
    assert all(p.is_provisional for p in unresolved_fields(source))


def test_ring_fallback_requires_other_lines_to_meet_at_common_vertices():
    source = json.loads(
        (
            Path(__file__).parent / "data/metasediment_thin_reaction_ring.json"
        ).read_text()
    )
    failed = source["samples"][0]
    source["boundaries"].append(
        dict(
            id=500,
            reaction_kind="unknown",
            points=[
                dict(
                    pressure=failed["pressure"] + offset,
                    temperature=failed["temperature"],
                )
                for offset in [-1.0e5, 1.0e5]
            ],
        )
    )
    (field,) = unresolved_fields(source)
    assert not field.has_closed_reaction_ring
    assert field.is_provisional


def test_common_vertex_identity_is_required(source, models):
    next(b for b in source["boundaries"] if b["id"] == 292)["end_node"] = 223
    result = bm.verify_phase_diagram_field_perimeters(source, models)
    assert not any(
        c["success"] and c["boundary_ids"] == [292, 360, 368]
        for c in result.to_dict()["field_verifications"]
    )


def test_overlapping_unresolved_line_cannot_be_ignored(source, models):
    line = deepcopy(next(b for b in source["boundaries"] if b["id"] == 368))
    line.update(
        id=400,
        start_node=-1,
        end_node=-1,
        zero_phase=-1,
        assemblage=[],
        side_a=[],
        side_b=[],
        reaction_kind="unknown",
    )
    source["boundaries"].append(line)
    result = bm.verify_phase_diagram_field_perimeters(source, models)
    assert not any(
        c["success"] and {292, 360, 368}.issubset(c["boundary_ids"])
        for c in result.to_dict()["field_verifications"]
    )
    field = next(
        p
        for p in bm.phase_diagram_field_polygons(result).polygons
        if p.phases == [6, 18, 27, 28, 39, 45, 60, 78]
    )
    assert field.is_provisional
    assert not field.has_verified_reaction_perimeter


def test_verified_precision_notes_do_not_block_resolution(tmp_path):
    phase = bm.minerals.HGP_2018_ds633.per()
    original = bm.phase_diagram(
        {"Mg": 1.0, "O": 1.0}, [phase], [1.0e9, 2.0e9], [800.0, 1000.0]
    ).to_dict()
    state = deepcopy(original["samples"][0])
    state.update(pressure=1.5e9, temperature=900.0, is_field_verification=True)
    original["samples"] = [state]
    failed = deepcopy(state)
    failed.update(
        pressure=1.6e9,
        temperature=910.0,
        success=False,
        is_field_verification=True,
        phases=[],
        message="Field width could not be resolved above the equilibrium coordinate accuracy",
    )
    original["samples"].append(failed)
    warning = "Unresolved seed P=1.6e+09 Pa, T=910 K: " + failed["message"]
    original["diagnostics"] = [
        diagnostic(warning, "sample", 1),
        diagnostic(
            " has conflicting perimeter reactions; its label is provisional.",
            "field",
            999,
        ),
        diagnostic(category="missing_assemblage", entity_id=999),
    ]
    original["resolved"] = False
    result = bm.verify_phase_diagram_field_perimeters(original, [phase])
    assert result.resolved
    assert not result.diagnostics
    assert list(result.coordinate_diagnostics) == [warning]
    path = bm.save_phase_diagram(result, tmp_path / "precision.json")
    saved = bm.load_phase_diagram(path)
    assert saved["resolved"]
    assert saved["coordinate_diagnostics"] == [diagnostic(warning, "sample", 1)]
    original["diagnostics"].append(diagnostic("A genuine unrelated equilibrium failed"))
    result = bm.verify_phase_diagram_field_perimeters(original, [phase])
    assert not result.resolved
    assert list(result.diagnostics) == ["A genuine unrelated equilibrium failed"]
