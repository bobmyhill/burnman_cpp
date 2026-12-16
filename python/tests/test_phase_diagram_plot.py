# ------------------------------------------------------
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
# SPDX-FileCopyrightText: Copyright (C) 2025-2026 by the BurnMan Team.
#
# This file is part of BurnMan.
#
# Detailed license information governing the source code
# and contributions can be found in the LICENSE document.
#
# ------------------------------------------------------

"""Analytic polygon geometry and phase counts, independent of thermodynamics."""

import json
from collections import Counter
from copy import deepcopy
from pathlib import Path
import random

import numpy as np
import pytest
import burnman_cpp as bm


def line(points, left, right):
    return dict(
        points=[dict(pressure=p, temperature=t) for p, t in points],
        side_b=left,
        side_a=right,
    )


def sample(p, t, phases):
    return dict(
        pressure=p,
        temperature=t,
        success=True,
        phases=[dict(id=i, amount=1.0) for i in phases],
    )


def diagram(lines, samples=()):
    return dict(
        pressure_range=(0.0, 1.0),
        temperature_range=(0.0, 1.0),
        boundaries=lines,
        samples=list(samples),
        fields=[],
        nodes=[],
    )


def native_geometry(data):
    """Construct a native geometry view without restoring calculation states."""
    return bm.PhaseDiagramResult.from_dict(bm._core._phase_diagram_context(data))


def square(low=0.2, high=0.8):
    return [(low, low), (high, low), (high, high), (low, high), (low, low)]


def test_thin_field_label_uses_its_verified_equilibrium_interior():
    width = 1.0e-6
    ring = [
        (0.5 - width, 0.2),
        (0.5 + width, 0.2),
        (0.5 + width, 0.8),
        (0.5 - width, 0.8),
        (0.5 - width, 0.2),
    ]
    verified = dict(sample(0.5, 0.33, [0]), is_field_verification=True)
    data = diagram([line(ring, [0], [3])], [verified])
    # Saving and reading must preserve the distinction between a thermodynamic
    # interior and the pole of the piecewise-linear drawing.
    geometry = bm.phase_diagram_field_polygons(json.loads(json.dumps(data)))
    field = next(p for p in geometry.polygons if p.phases == [0])
    assert not field.is_provisional
    np.testing.assert_allclose(field.label_position, [0.5, 0.33], atol=1.0e-12)
    assert field.label_clearance > 0.0
    assert field.sample_index == 0
    assert field.area == pytest.approx(1.2e-6)


def test_pyrolite_reaction_loops_survive_reversed_drawing_winding():
    data = json.loads(
        (Path(__file__).parent / "data/pyrolite_reversed_loops.json").read_text()
    )
    before = deepcopy(data)
    geometry = bm.phase_diagram_field_polygons(data)
    assert data == before  # Reconstruct without altering any saved reaction.
    expected = {
        (6, 12, 18, 27, 30, 39, 60, 78),
        (6, 18, 27, 28, 39, 45, 60, 78),
        (0, 9, 12, 18, 21, 33, 39, 51),
    }
    restored = [p for p in geometry.polygons if tuple(p.phases) in expected]
    assert {tuple(p.phases) for p in restored} == expected
    assert all(not p.is_provisional and not p.has_open_boundary for p in restored)
    assert all(p.has_unresolved_interior and p.area > 0.0 for p in restored)
    # The cropped reaction neighborhoods leave the surrounding fields incomplete.
    assert not {p.field_number for p in restored}.intersection(
        d.get("entity_id") for d in geometry.diagnostic_records
    )
    assert len(geometry.coordinate_diagnostics) == 3


def test_reversed_chords_cannot_override_conflicting_reaction_evidence():
    data = json.loads(
        (Path(__file__).parent / "data/pyrolite_reversed_loops.json").read_text()
    )
    # Corrupt one required side of the short eight-phase loop. Its clockwise
    # walk is no longer a consistently identified thermodynamic region.
    line = next(b for b in data["boundaries"] if b["id"] == 440)
    line["side_a"] = [0]
    expected = [0, 9, 12, 18, 21, 33, 39, 51]
    assert not any(
        p.phases == expected and not p.is_provisional
        for p in bm.phase_diagram_field_polygons(data).polygons
    )


@pytest.mark.parametrize("independent_interior", [False, True])
def test_clockwise_exterior_requires_an_independent_interior(independent_interior):
    data = json.loads(
        (Path(__file__).parent / "data/taylor_limiting_reaction_loop.json").read_text()
    )
    # A positive limiting amount on a replacement curve does not independently
    # establish a separate field interior in P-T coordinates.
    for state in data["samples"]:
        state["is_field_verification"] = independent_interior
    inventory = [6, 30, 31, 39, 42, 45, 60, 78]
    assert (
        any(
            p.phases == inventory and p.has_unresolved_interior
            for p in bm.phase_diagram_field_polygons(data).polygons
        )
        == independent_interior
    )


def test_unresolved_field_interior_stays_provisional_until_verified():
    ring = [(0.49, 0.2), (0.51, 0.2), (0.51, 0.8), (0.49, 0.8), (0.49, 0.2)]
    failed = dict(
        pressure=0.5,
        temperature=0.33,
        success=False,
        is_field_verification=True,
        phases=[],
        message="Field width is below equilibrium coordinate accuracy",
    )
    data = diagram([line(ring, [0], [3])], [failed])
    geometry = bm.phase_diagram_field_polygons(json.loads(json.dumps(data)))
    field = next(p for p in geometry.polygons if p.phases == [0])
    assert field.is_provisional
    assert any("coordinate accuracy" in message for message in geometry.diagnostics)
    data["samples"].append(dict(sample(0.5, 0.66, [0]), is_field_verification=True))
    field = next(
        p for p in bm.phase_diagram_field_polygons(data).polygons if p.phases == [0]
    )
    assert not field.is_provisional


def test_known_closed_reaction_loop_can_identify_an_unresolved_interior():
    boundary = dict(
        line(square(), [0, 3], [3]),
        id=0,
        assemblage=[0, 3],
        zero_phase=0,
        reaction_kind="phase_out",
        termination="closed loop",
    )
    failed = dict(
        pressure=0.5,
        temperature=0.5,
        success=False,
        is_field_verification=True,
        phases=[],
        message="Field width is below equilibrium coordinate accuracy",
    )
    geometry = bm.phase_diagram_field_polygons(diagram([boundary], [failed]))
    field = next(p for p in geometry.polygons if p.phases == [0, 3])
    assert field.has_unresolved_interior
    assert field.has_closed_reaction_ring
    assert not field.has_verified_reaction_perimeter
    assert not field.is_provisional


@pytest.mark.parametrize("width", [1.0e-6, 1.0e-9])
@pytest.mark.parametrize("reverse", [False, True])
def test_reaction_loop_recovers_a_thin_field_despite_agreed_stale_side_labels(
    width, reverse
):
    # A-out and B-out enclose A+B+C. Both old normal probes skipped that
    # narrow field and reported C alone. Agreement between those probes cannot
    # override the different zero-amount constraints around the closed loop.
    data = diagram(
        [
            dict(
                id=0,
                zero_phase=0,
                **line([(0.5, 0), (0.5 - width, 0.5), (0.5, 1)], [3, 6], [6]),
            ),
            dict(
                id=1,
                zero_phase=3,
                **line([(0.5, 0), (0.5 + width, 0.5), (0.5, 1)], [6], [0, 6]),
            ),
        ]
    )
    for boundary in data["boundaries"]:
        boundary.update(
            assemblage=[0, 3, 6], start_node=0, end_node=1, reaction_kind="phase_out"
        )
    data["nodes"] = [
        dict(
            id=i,
            pressure=0.5,
            temperature=float(i),
            kind="junction",
            assemblage=[0, 3, 6, 9],
            gibbs_variance=1,
            pt_nullity=0,
        )
        for i in range(2)
    ]
    if reverse:
        data["boundaries"].reverse()
        for boundary in data["boundaries"]:
            boundary["points"].reverse()
            boundary["side_a"], boundary["side_b"] = (
                boundary["side_b"],
                boundary["side_a"],
            )
            boundary["start_node"], boundary["end_node"] = 1, 0
    geometry = bm.phase_diagram_field_polygons(data)
    assert not geometry.diagnostics
    assert {tuple(p.phases) for p in geometry.polygons} == {(3, 6), (0, 3, 6), (0, 6)}
    thin = next(p for p in geometry.polygons if p.phases == [0, 3, 6])
    assert thin.area == pytest.approx(width, rel=1.0e-6)
    assert all(sides[0] != sides[1] for sides in geometry.boundary_sides.values())
    assert set(geometry.boundary_sides) == {0, 1}


def test_agreed_probe_labels_cannot_hide_conflicting_verified_reactions():
    data = diagram(
        [
            dict(
                id=0,
                zero_phase=0,
                assemblage=[0, 3],
                reaction_kind="phase_out",
                **line([(0.5, 0), (0.4, 0.5), (0.5, 1)], [3], [0]),
            ),
            dict(
                id=1,
                zero_phase=0,
                assemblage=[0, 6],
                reaction_kind="phase_out",
                **line([(0.5, 0), (0.6, 0.5), (0.5, 1)], [0], [6]),
            ),
        ]
    )
    # The inner side labels agree on A, but the reactions permit {A+B, B}
    # and {A+C, C}. No single field satisfies both: a connection or label is
    # missing. Displaying A must not certify this loop as resolved.
    geometry = bm.phase_diagram_field_polygons(data)
    interior = next(p for p in geometry.polygons if p.phases == [0])
    assert interior.is_provisional
    assert any("conflicting perimeter reactions" in d for d in geometry.diagnostics)
    assert not geometry.boundary_sides


@pytest.mark.parametrize("width", [1.0e-6, 1.0e-9])
@pytest.mark.parametrize("reverse", [False, True])
def test_distinct_phase_out_arcs_keep_a_field_below_drawing_tolerance(width, reverse):
    # Independent zero-amount conditions can bound a field much narrower than
    # the coordinate snapping tolerance. Their shared full assemblage does not
    # make them duplicate reactions.
    boundaries = [
        line([(0.5, 0.0), (0.5, 0.2)], [1, 2], [0, 2]),
        line([(0.5, 0.2), (0.5 - width, 0.5), (0.5, 0.8)], [1, 2], [0, 1, 2]),
        line([(0.5, 0.2), (0.5 + width, 0.5), (0.5, 0.8)], [0, 1, 2], [0, 2]),
        line([(0.5, 0.8), (0.5, 1.0)], [1, 2], [0, 2]),
    ]
    for i, boundary in enumerate(boundaries):
        boundary.update(id=i, assemblage=[0, 1, 2], zero_phase=1 if i == 2 else 0)
    for boundary, start, end in zip(boundaries, [-1, 0, 0, 1], [0, 1, 1, -1]):
        boundary.update(start_node=start, end_node=end)
    data = diagram(boundaries)
    data["settings"] = dict(max_phase_instances=1)
    data["nodes"] = [
        dict(
            id=i,
            pressure=0.5,
            temperature=t,
            kind="junction",
            assemblage=[0, 1, 2, 3],
            gibbs_variance=1,
            pt_nullity=0,
        )
        for i, t in enumerate([0.2, 0.8])
    ]
    if reverse:
        data["boundaries"].reverse()
        for boundary in data["boundaries"]:
            boundary["points"].reverse()
            boundary["side_a"], boundary["side_b"] = (
                boundary["side_b"],
                boundary["side_a"],
            )
            boundary["start_node"], boundary["end_node"] = (
                boundary["end_node"],
                boundary["start_node"],
            )
    geometry = bm.phase_diagram_field_polygons(data)
    assert not geometry.diagnostics
    assert {tuple(p.phases) for p in geometry.polygons} == {(1, 2), (0, 1, 2), (0, 2)}
    thin = next(p for p in geometry.polygons if p.phases == [0, 1, 2])
    assert thin.area == pytest.approx(0.6 * width, rel=1.0e-6)


@pytest.mark.parametrize(
    "offset,provisional", [(0.0, False), (1.0e-12, False), (1.0e-6, True)]
)
def test_uniform_field_classifies_frame_samples_with_the_geometry_tolerance(
    offset, provisional
):
    # All four inverse-coordinate solves can round outward from frame corners.
    points = [
        (-offset, -offset),
        (1 + offset, -offset),
        (1 + offset, 1 + offset),
        (-offset, 1 + offset),
    ]
    geometry = bm.phase_diagram_field_polygons(
        diagram([], [sample(p, t, [0]) for p, t in points])
    )
    assert len(geometry.polygons) == 1
    polygon = geometry.polygons[0]
    assert polygon.phases == [0]
    assert polygon.area == pytest.approx(1.0)
    assert polygon.is_provisional == provisional
    assert bool(geometry.diagnostics) == provisional


def check_joined_edges(geometry):
    def key(a, b):
        return tuple(sorted((tuple(a), tuple(b))))

    expected = Counter(key(*segment) for segment in geometry.boundary_segments)
    actual = Counter(
        key(a, b)
        for path in geometry.boundary_lines
        for a, b in zip(path[:-1], path[1:])
    )
    assert actual == expected


@pytest.mark.parametrize(
    "fixture",
    [
        "basalt_field_verification",
        "basalt_local_amphibole",
        "metasediment_univariant_loop",
        "pyrolite_duplicate_invariant",
        "pyrolite_limiting_neighbours",
        "pyrolite_missing_solution_branch",
        "pyrolite_frame_order",
        "pyrolite_reaction_extents",
        "pyrolite_zoom_reaction_limits",
        "forsterite_latent_interval",
    ],
)
def test_boundary_permutations_and_ids_preserve_polygon_results(fixture):
    data = json.loads(
        (Path(__file__).parent / "data" / (fixture + ".json")).read_text()
    )
    expected = bm.phase_diagram_field_polygons(data)
    for seed in range(5):
        shuffled = deepcopy(data)
        random.Random(seed).shuffle(shuffled["boundaries"])
        ids = {b["id"]: 1000 + i for i, b in enumerate(shuffled["boundaries"])}
        for b in shuffled["boundaries"]:
            b["id"] = ids[b["id"]]
        for node in shuffled.get("nodes", []):
            node["incident_lines"] = [
                ids.get(i, i) for i in node.get("incident_lines", [])
            ]
        actual = bm.phase_diagram_field_polygons(shuffled)
        assert actual.diagnostics == expected.diagnostics
        assert actual.boundary_sides == {
            ids[i]: sides for i, sides in expected.boundary_sides.items()
        }
        assert len(actual.polygons) == len(expected.polygons)
        for a, b in zip(actual.polygons, expected.polygons):
            assert (
                a.field_number,
                a.phases,
                a.is_provisional,
                a.has_open_boundary,
            ) == (b.field_number, b.phases, b.is_provisional, b.has_open_boundary)
            assert sorted(a.boundary_ids) == sorted(ids[i] for i in b.boundary_ids)
            np.testing.assert_array_equal(a.vertices, b.vertices)
            assert len(a.holes) == len(b.holes)
            for ah, bh in zip(a.holes, b.holes):
                np.testing.assert_array_equal(ah, bh)
            np.testing.assert_array_equal(a.label_position, b.label_position)
        np.testing.assert_array_equal(
            actual.boundary_segments, expected.boundary_segments
        )


@pytest.mark.parametrize("reverse", [False, True])
def test_duplicate_geometry_keeps_detail_and_all_boundary_evidence(reverse):
    data = diagram(
        [
            dict(
                id=3,
                zero_phase=0,
                assemblage=[0, 3],
                **line([(0.5, 0), (0.5, 0.5), (0.5, 1)], [0], [3]),
            ),
            dict(
                id=9,
                zero_phase=0,
                assemblage=[0, 3],
                **line([(0.5, 0), (0.5, 0.25), (0.5, 0.5), (0.5, 1)], [0], [3]),
            ),
        ]
    )
    if reverse:
        data["boundaries"].reverse()
    geometry = bm.phase_diagram_field_polygons(data)
    assert not geometry.diagnostics
    assert len(geometry.polygons) == 2
    assert all(set(p.boundary_ids) == {3, 9} for p in geometry.polygons)
    assert any(
        np.array_equal(p, [0.5, 0.25])
        for segment in geometry.boundary_segments
        for p in segment
    )


@pytest.mark.parametrize("reverse", [False, True])
def test_identical_opposed_duplicates_have_stable_field_numbers(reverse):
    points = [(0.5, 0), (0.5, 0.5), (0.5, 1)]
    data = diagram(
        [
            dict(id=3, zero_phase=0, assemblage=[0, 3], **line(points, [0], [3])),
            dict(id=9, zero_phase=0, assemblage=[0, 3], **line(points[::-1], [3], [0])),
        ]
    )
    if reverse:
        data["boundaries"].reverse()
    geometry = bm.phase_diagram_field_polygons(data)
    assert not geometry.diagnostics
    assert [list(p.phases) for p in geometry.polygons] == [[0], [3]]
    assert all(set(p.boundary_ids) == {3, 9} for p in geometry.polygons)


def test_univariant_loop_connections_ignore_exchanged_solution_copy_ids():
    # The repaired metasediment reaction and its perimeter. At node 266 the
    # full trace used ilm ID 36 where the local trace used ID 37.
    path = Path(__file__).parent / "data/metasediment_univariant_loop.json"
    data = json.loads(path.read_text())
    exchanged = bm.phase_diagram_field_polygons(data)
    expected = [0, 3, 18, 21, 36, 37, 45, 51, 60, 63]
    assert any(
        list(p.phases) == expected and not p.is_provisional for p in exchanged.polygons
    )
    next(n for n in data["nodes"] if n["id"] == 266)["zero_phases"] = [42, 37]
    original = bm.phase_diagram_field_polygons(data)
    assert len(exchanged.polygons) == len(original.polygons)
    for a, b in zip(exchanged.polygons, original.polygons):
        assert a.phases == b.phases
        np.testing.assert_allclose(a.vertices, b.vertices)
        assert a.area == pytest.approx(b.area)


def test_retired_junction_does_not_reconnect_crossing_saved_arcs():
    phases = [0, 3, 6]
    data = diagram([])
    endpoints = [(0.2, 0.0), (0.8, 1.0), (0.8, 0.0), (0.2, 1.0)]
    data["nodes"] = [
        dict(id=i, pressure=p, temperature=t) for i, (p, t) in enumerate(endpoints)
    ]
    data["boundaries"] = [
        dict(
            id=i,
            start_node=2 * i,
            end_node=2 * i + 1,
            zero_phase=0,
            assemblage=phases,
            **line(endpoints[2 * i : 2 * i + 2], [3, 6], phases),
        )
        for i in range(2)
    ]
    expected = bm.phase_diagram_field_polygons(data)
    # Duplicate-junction repair preserves old node records and rewrites the
    # surviving endpoints. An unreferenced record must not cut both arcs.
    data["nodes"].append(
        dict(
            id=4,
            pressure=0.5,
            temperature=0.5,
            kind="junction",
            assemblage=phases,
            zero_phases=[0, 3],
            gibbs_variance=1,
            pt_nullity=0,
        )
    )
    actual = bm.phase_diagram_field_polygons(data)
    assert len(actual.polygons) == len(expected.polygons)
    for a, b in zip(actual.polygons, expected.polygons):
        np.testing.assert_array_equal(a.vertices, b.vertices)
        assert a.phases == b.phases
    np.testing.assert_array_equal(actual.boundary_segments, expected.boundary_segments)


@pytest.mark.parametrize("reverse", [False, True])
def test_retired_pyrolite_invariant_does_not_recreate_a_closed_loop(reverse):
    data = json.loads(
        (
            Path(__file__).parent / "data" / "pyrolite_retired_junction_geometry.json"
        ).read_text()
    )
    if reverse:
        for b in data["boundaries"]:
            b["points"].reverse()
            b["start_node"], b["end_node"] = b["end_node"], b["start_node"]
            b["side_a"], b["side_b"] = b["side_b"], b["side_a"]
    for representation in [data, native_geometry(data)]:
        geometry = bm.phase_diagram_field_polygons(representation, close_domain=False)
        assert not geometry.polygons
        check_joined_edges(geometry)


@pytest.mark.parametrize(
    "variance,width,count", [(1, 1.0e-5, 2), (2, 1.0e-5, 3), (1, 0.1, 3)]
)
def test_univariant_duplicates_do_not_erase_finite_or_distinct_branches(
    variance, width, count
):
    phases = [0, 3, 6]
    data = diagram([])
    data["nodes"] = [
        dict(
            id=i,
            pressure=0.5,
            temperature=float(i),
            kind="junction",
            assemblage=phases,
            gibbs_variance=variance,
            pt_nullity=0,
        )
        for i in range(2)
    ]
    data["boundaries"] = [
        dict(
            id=i,
            zero_phase=zero,
            start_node=0,
            end_node=1,
            assemblage=phases,
            **line([(0.5, 0.0), (0.5 + sign * width, 0.5), (0.5, 1.0)], [0, 3], [3, 6]),
        )
        for i, (zero, sign) in enumerate([(0, -1), (6, 1)])
    ]
    geometry = bm.phase_diagram_field_polygons(data)
    assert len(geometry.polygons) == count
    assert sum(p.area for p in geometry.polygons) == pytest.approx(1.0)
    check_joined_edges(geometry)


def test_coincident_reactions_keep_their_outer_field_labels():
    points = [(0.5, t) for t in (0.0, 0.5, 1.0)]
    phase_out = dict(
        id=0,
        start_node=0,
        end_node=1,
        zero_phase=3,
        assemblage=[0, 3],
        reaction_kind="phase_out",
        **line(points, [0], [0, 3]),
    )
    replacement = dict(
        id=1,
        start_node=0,
        end_node=1,
        zero_phase=6,
        assemblage=[0, 3, 6],
        reaction_kind="replacement",
        **line(points, [0, 3], [0, 6]),
    )
    data = diagram([phase_out, replacement])
    data["nodes"] = [
        dict(id=i, pressure=0.5, temperature=float(i), kind="domain_edge")
        for i in range(2)
    ]
    geometry = bm.phase_diagram_field_polygons(data)
    assert not geometry.diagnostics
    assert {tuple(p.phases) for p in geometry.polygons} == {(0,), (0, 6)}


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("native", [False, True])
def test_parallel_curved_arcs_follow_their_neighbouring_assemblages(reverse, native):
    # Real metasediment loops 27/28 share endpoints across chl-out/mt-out
    # branches. Their first chords suggest the opposite cyclic ordering.
    path = Path(__file__).parent / "data/metasediment_parallel_fields.json"
    data = json.loads(path.read_text())
    if reverse:
        for boundary in data["boundaries"]:
            boundary["points"].reverse()
            boundary["side_a"], boundary["side_b"] = (
                boundary["side_b"],
                boundary["side_a"],
            )
            boundary["start_node"], boundary["end_node"] = (
                boundary["end_node"],
                boundary["start_node"],
            )
    geometry = bm.phase_diagram_field_polygons(
        native_geometry(data) if native else data,
        close_domain=False,
    )
    assert len(geometry.polygons) == 2
    assert {tuple(p.phases) for p in geometry.polygons} == {
        (0, 3, 21, 36, 45, 48, 63),
        (0, 3, 6, 21, 36, 39, 45, 48, 63),
    }
    assert all(not p.is_provisional for p in geometry.polygons)
    check_joined_edges(geometry)


@pytest.mark.parametrize("rotation", range(4))
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("native", [False, True])
def test_frame_fan_preserves_thin_pyrolite_loop(rotation, reverse, native):
    data = json.loads(
        (Path(__file__).parent / "data/pyrolite_frame_order.json").read_text()
    )
    origin = np.array([data["pressure_range"][0], data["temperature_range"][0]])
    scale = np.array(
        [np.ptp(data["pressure_range"]), np.ptp(data["temperature_range"])]
    )
    # Exercise every frame edge, including fans whose first angular entry is
    # a phase arc. Rotations preserve the directed side assemblages.
    for records in [data["nodes"], *(b["points"] for b in data["boundaries"])]:
        for p in records:
            x, y = (np.array([p["pressure"], p["temperature"]]) - origin) / scale
            for _ in range(rotation):
                x, y = y, 1 - x
            p["pressure"], p["temperature"] = origin + scale * [x, y]
    if reverse:
        data["boundaries"].reverse()
        for b in data["boundaries"]:
            b["points"].reverse()
            b["start_node"], b["end_node"] = b["end_node"], b["start_node"]
            b["side_a"], b["side_b"] = b["side_b"], b["side_a"]
    before = json.dumps(data)
    geometry = bm.phase_diagram_field_polygons(
        native_geometry(data) if native else data
    )
    assert json.dumps(data) == before
    assert not geometry.diagnostics
    assert len(geometry.polygons) == 9
    assert sum(p.area for p in geometry.polygons) == pytest.approx(1)
    assert all(
        p.phases and not p.is_provisional and not p.has_open_boundary
        for p in geometry.polygons
    )
    thin = next(p for p in geometry.polygons if set(p.boundary_ids) == {1, 2, 10})
    assert list(thin.phases) == [0, 12, 13, 21, 22, 24, 51, 54]
    assert 0 < thin.area < 1.0e-6
    check_joined_edges(geometry)


@pytest.mark.parametrize("endpoint", [False, True])
def test_plot_joins_matching_segments_only_between_endpoint_vertices(endpoint):
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    points = [(0.0, 0.25), (0.3, 0.35), (0.7, 0.65), (1.0, 0.75)]
    data = diagram(
        [
            line(points[:2], [0, 1], [0, 2]),
            line(points[1:3], [0, 1], [0, 2]),
            line(points[2:][::-1], [0, 2], [0, 1]),
        ]
    )
    if endpoint:
        data["nodes"] = [dict(id=0, pressure=0.3, temperature=0.35)]
        data["boundaries"][0]["end_node"] = 0
        data["boundaries"][1]["start_node"] = 0
    fig, ax = bm.plot_phase_diagram(
        data,
        pressure_unit="Pa",
        temperature_unit="K",
        swap_axes=True,
        label_assemblages=False,
        colorbar=False,
    )
    geometry = ax.phase_diagram_geometry
    assert not geometry.diagnostics
    assert {tuple(p.phases) for p in geometry.polygons} == {(0, 1), (0, 2)}
    assert sum(p.area for p in geometry.polygons) == pytest.approx(1.0)
    check_joined_edges(geometry)
    outlines = next(c for c in ax.collections if isinstance(c, LineCollection))
    joined = [path for path in outlines.get_segments() if len(path) > 2]
    assert len(joined) == 1
    expected = np.asarray(points[1:] if endpoint else points)
    assert np.allclose(joined[0], expected) or np.allclose(joined[0], expected[::-1])
    plt.close(fig)


def test_dense_boundary_keeps_all_refined_points_in_rendering_and_svg():
    from io import BytesIO
    import re
    import xml.etree.ElementTree as ET
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    pressure = np.linspace(0.0, 1.0, 257)
    temperature = 0.5 + 0.15 * np.sin(2 * np.pi * pressure)
    points = np.column_stack((pressure, temperature))
    with mpl.rc_context({"path.simplify": True, "path.simplify_threshold": 1.0}):
        fig, ax = bm.plot_phase_diagram(
            diagram([line(points, [0], [1])]),
            pressure_unit="Pa",
            temperature_unit="K",
            swap_axes=True,
            label_assemblages=False,
            colorbar=False,
        )
        try:
            check_joined_edges(ax.phase_diagram_geometry)
            outlines = next(c for c in ax.collections if isinstance(c, LineCollection))
            path = max(outlines.get_paths(), key=lambda p: len(p.vertices))
            assert len(path.vertices) == len(points)
            fig.canvas.draw()
            rendered = np.vstack(
                [v for v, _ in path.iter_segments(transform=ax.transData, curves=False)]
            )
            np.testing.assert_allclose(rendered, ax.transData.transform(path.vertices))
            outlines.set_gid("phase-boundaries")
            output = BytesIO()
            fig.savefig(output, format="svg")
            ns = {"svg": "http://www.w3.org/2000/svg"}
            group = ET.fromstring(output.getvalue()).find(
                ".//svg:g[@id='phase-boundaries']", ns
            )
            counts = [
                len(re.findall(r"[ML]", p.attrib["d"]))
                for p in group.findall(".//svg:path", ns)
            ]
            assert sorted(counts) == sorted(
                len(p.vertices) for p in outlines.get_paths()
            )
        finally:
            plt.close(fig)


def test_joined_lines_keep_closed_loops_and_distinct_paths_between_same_vertices():
    points = square()
    data = diagram([line(points, [0, 1], [0])])
    loop = bm.phase_diagram_field_polygons(data)
    check_joined_edges(loop)
    closed = [path for path in loop.boundary_lines if len(path) > 2]
    assert len(closed) == 1 and len(closed[0]) == 5
    np.testing.assert_array_equal(closed[0][0], closed[0][-1])
    assert sorted(p.area for p in loop.polygons) == pytest.approx([0.36, 0.64])
    # Explicit endpoints keep the two arcs separate, retaining the entire field.
    data["boundaries"] = [
        line(points[:3], [0, 1], [0]) | dict(start_node=0, end_node=1),
        line(points[2:], [0, 1], [0]) | dict(start_node=1, end_node=0),
    ]
    data["nodes"] = [
        dict(id=i, pressure=p, temperature=t)
        for i, (p, t) in enumerate(points[::2][:2])
    ]
    split = bm.phase_diagram_field_polygons(data)
    check_joined_edges(split)
    assert len([path for path in split.boundary_lines if len(path) > 2]) == 2
    assert sorted(p.area for p in split.polygons) == pytest.approx([0.36, 0.64])


def test_joining_does_not_cross_a_change_of_assemblage_with_the_same_phase_count():
    points = [(0.0, 0.3), (0.4, 0.4), (0.6, 0.7), (1.0, 0.8)]
    data = diagram([line(points[:2], [0, 1], [0, 2]), line(points[1:], [0, 1], [0, 3])])
    geometry = bm.phase_diagram_field_polygons(data)
    check_joined_edges(geometry)
    paths = [path for path in geometry.boundary_lines if len(path) > 2]
    assert len(paths) == 1 and len(paths[0]) == 3
    assert np.allclose(paths[0], points[1:]) or np.allclose(paths[0], points[:0:-1])


def test_joining_keeps_intersections_and_disconnected_boundaries_separate():
    vertical = [(0.5, 0.0), (0.5, 0.25), (0.5, 0.75), (0.5, 1.0)]
    horizontal = [(t, p) for p, t in vertical]
    crossing = bm.phase_diagram_field_polygons(
        diagram([line(vertical, [0], [1]), line(horizontal, [0], [1])]),
    )
    check_joined_edges(crossing)
    paths = [path for path in crossing.boundary_lines if len(path) > 2]
    assert len(paths) == 2
    assert all(not any(np.allclose(p, [0.5, 0.5]) for p in path) for path in paths)
    disconnected = bm.phase_diagram_field_polygons(
        diagram(
            [
                line([(0.2, 0.2), (0.3, 0.3), (0.4, 0.4)], [0], [1]),
                line([(0.6, 0.6), (0.7, 0.7), (0.8, 0.8)], [0], [1]),
            ]
        ),
        close_domain=False,
    )
    check_joined_edges(disconnected)
    assert len(disconnected.boundary_lines) == 2
    assert all(len(path) == 3 for path in disconnected.boundary_lines)


@pytest.mark.parametrize("closed", [False, True])
def test_closed_loops_preserve_boundaries_with_identical_phase_names(closed):
    points = square() if closed else [(0.5, 0.0), (0.5, 0.5), (0.5, 1.0)]
    boundary = line(points, [0, 1], [0, 1])
    for replacement in (False, True):
        boundary["is_solution_replacement"] = replacement
        geometry = bm.phase_diagram_field_polygons(diagram([boundary]))
        assert not geometry.diagnostics
        assert len(geometry.polygons) == 2
        assert sorted(p.area for p in geometry.polygons) == pytest.approx(
            [0.36, 0.64] if closed else [0.5, 0.5]
        )
        assert all(p.phases == [0, 1] for p in geometry.polygons)
        check_joined_edges(geometry)


@pytest.mark.parametrize("amount_tolerance", [1.0e-9, 1.0e-7, 1.0e-5])
@pytest.mark.parametrize("trace_fraction", [5.0e-8, 5.0e-6])
@pytest.mark.parametrize("total_amount", [1.0e-6, 1.0e6])
def test_field_counts_use_configured_relative_amount_tolerance(
    amount_tolerance, trace_fraction, total_amount
):
    interior = sample(0.5, 0.5, [0, 1])
    interior["phases"][0]["amount"] = total_amount * (1.0 - trace_fraction)
    interior["phases"][1]["amount"] = total_amount * trace_fraction
    data = diagram([], [interior])
    data["settings"] = dict(amount_tolerance=amount_tolerance)
    geometry = bm.phase_diagram_field_polygons(data)
    assert not geometry.diagnostics
    assert len(geometry.polygons) == 1
    expected = [0, 1] if trace_fraction > amount_tolerance else [0]
    polygon = geometry.polygons[0]
    assert polygon.phases == expected
    assert polygon.n_phases == len(expected)
    assert polygon.area == pytest.approx(1.0)


def test_closed_loop_and_surrounding_field_preserve_hole():
    result = bm.phase_diagram_field_polygons(
        diagram(
            [line(square(), [0, 1, 2], [0])],
            [sample(0.5, 0.5, [0, 1, 2]), sample(0.1, 0.1, [0])],
        )
    )
    assert not result.diagnostics
    assert len(result.polygons) == 2
    by_count = {p.n_phases: p for p in result.polygons}
    assert by_count[1].area == pytest.approx(0.64)
    assert by_count[3].area == pytest.approx(0.36)
    assert len(by_count[1].holes) == 1
    assert not by_count[3].holes
    for polygon in result.polygons:
        np.testing.assert_array_equal(polygon.vertices[0], polygon.vertices[-1])
        assert (polygon.label_position > 0.0).all() and (
            polygon.label_position < 1.0
        ).all()
        in_square = (polygon.label_position > 0.2).all() and (
            polygon.label_position < 0.8
        ).all()
        assert in_square == (polygon.n_phases == 3)
    enclosed = bm.phase_diagram_field_polygons(
        diagram([line(square(), [0, 1, 2], [0])]), close_domain=False
    )
    assert len(enclosed.polygons) == 1 and enclosed.polygons[0].n_phases == 3


def test_tiny_face_area_is_stable_far_from_coordinate_origin():
    low, high = 0.9, 0.9 + 4.0e-8
    result = bm.phase_diagram_field_polygons(
        diagram([line(square(low, high), [0, 1], [0])])
    )
    enclosed = next(p for p in result.polygons if p.n_phases == 2)
    assert enclosed.area == pytest.approx((high - low) ** 2, rel=1.0e-12, abs=0.0)
    assert sum(p.area for p in result.polygons) == pytest.approx(1.0, abs=1.0e-15)


def test_verified_interior_can_identify_face_thinner_than_snap_tolerance():
    triangle = [(0.1, 0.1), (0.9, 0.9), (0.5 + 2.0e-9, 0.5 - 2.0e-9), (0.1, 0.1)]
    interior = sample(0.5 + 2.0e-9 / 3.0, 0.5 - 2.0e-9 / 3.0, [0, 1, 2])
    data = diagram([line(triangle, [0], [0, 1, 2])], [interior])
    ordinary = bm.phase_diagram_field_polygons(data)
    assert {p.n_phases for p in ordinary.polygons} == {1, 3}
    assert all(p.sample_index == -1 for p in ordinary.polygons)
    interior["is_field_verification"] = True
    verified = bm.phase_diagram_field_polygons(data)
    assert not verified.diagnostics
    assert {p.n_phases for p in verified.polygons} == {1, 3}
    enclosed = next(p for p in verified.polygons if p.n_phases == 3)
    assert enclosed.phases == [0, 1, 2]
    assert enclosed.sample_index == 0


@pytest.mark.parametrize("axes", ["PS", "TV"])
@pytest.mark.parametrize("variance,expected_count", [(0, 2), (1, 3)])
def test_latent_invariant_loops_have_no_area_but_univariant_strips_remain(
    axes, variance, expected_count
):
    ranges = dict(
        P=(23.2e9, 23.9e9), T=(1400.0, 1700.0), S=(300.0, 340.0), V=(3.3e-5, 3.7e-5)
    )
    names = dict(P="pressure", T="temperature", S="entropy", V="volume")

    def point(x, y):
        values = dict(pressure=23.5e9, temperature=1532.0)
        for axis, value in zip(axes, (x, y)):
            low, high = ranges[axis]
            values[names[axis]] = low + value * (high - low)
        return values

    phases = [0, 1, 2, 3]
    data = dict(
        diagram_type=axes,
        pressure_range=ranges["P"],
        temperature_range=ranges["T"],
        entropy_range=ranges["S"],
        volume_range=ranges["V"],
        fields=[],
        nodes=[
            dict(
                id=i,
                kind="junction",
                gibbs_variance=variance,
                pt_nullity=0,
                assemblage=phases,
                **point(0.5, y),
            )
            for i, y in enumerate((0.0, 1.0))
        ],
        boundaries=[
            dict(
                id=-1,
                start_node=0,
                end_node=1,
                assemblage=phases,
                side_b=[0, 1, 2],
                side_a=[0, 1, 3],
                points=[point(0.5, 0.0), point(0.5 + delta, 0.5), point(0.5, 1.0)],
            )
            for delta in (-1.0e-12, 1.0e-12)
        ],
        samples=[
            dict(
                success=True,
                **point(x, 0.5),
                phases=[dict(id=i, amount=1.0) for i in ids],
            )
            for x, ids in [(0.25, [0, 1, 2]), (0.75, [0, 1, 3])]
        ],
    )
    before = json.dumps(data, sort_keys=True)
    geometry = bm.phase_diagram_field_polygons(data, tolerance=1.0e-12)
    assert json.dumps(data, sort_keys=True) == before
    assert len(geometry.polygons) == expected_count
    assert sum(p.area for p in geometry.polygons) == pytest.approx(1.0)
    if variance == 0:
        assert not geometry.diagnostics
        assert {tuple(p.phases) for p in geometry.polygons} == {(0, 1, 2), (0, 1, 3)}
    else:
        assert any(0.0 < p.area < 1.0e-11 for p in geometry.polygons)


@pytest.mark.parametrize("axes", ["PS", "TV"])
@pytest.mark.parametrize("variance", [0, 1])
def test_latent_interval_can_change_neighbours_without_conflicting_field_labels(
    axes, variance
):
    # Recorded Mg2SiO4 P-S traces. There are no samples to supply fallback
    # labels: the ordinary perimeter reactions must identify all six fields.
    data = json.loads(
        (Path(__file__).parent / "data/forsterite_latent_interval.json").read_text()
    )
    for node in data["nodes"]:
        if node["kind"] == "junction":
            node["gibbs_variance"] = variance
    if axes == "TV":
        # Exercise the same topology with temperature and volume axes.
        data["diagram_type"] = axes
        p0, p1 = data["pressure_range"]
        s0, s1 = data["entropy_range"]
        data["temperature_range"] = [1400.0, 1700.0]
        data["volume_range"] = [3.3e-5, 3.7e-5]
        for point in data["nodes"] + [
            p for b in data["boundaries"] for p in b["points"]
        ]:
            point["temperature"] = 1400.0 + 300.0 * (point["pressure"] - p0) / (p1 - p0)
            point["volume"] = 3.3e-5 + 4.0e-6 * (point["entropy"] - s0) / (s1 - s0)
    geometry = bm.phase_diagram_field_polygons(data)
    assert sum(p.area for p in geometry.polygons) == pytest.approx(1.0)
    if variance == 0:
        assert len(geometry.polygons) == 6
        assert not geometry.diagnostics
        assert {tuple(p.phases) for p in geometry.polygons} == {
            (0, 1),
            (0, 2),
            (3,),
            (0, 1, 2),
            (0, 1, 3),
            (0, 2, 3),
        }
    else:
        assert any("conflicting perimeter" in d for d in geometry.diagnostics)


def test_nested_and_disconnected_fields():
    data = diagram(
        [line(square(), [0, 1], [0]), line(square(0.4, 0.6), [0, 1, 2], [0, 1])]
    )
    result = bm.phase_diagram_field_polygons(data)
    assert not result.diagnostics
    assert {p.n_phases: p.area for p in result.polygons} == pytest.approx(
        {1: 0.64, 2: 0.32, 3: 0.04}
    )
    first = [(p * 0.25, t * 0.25) for p, t in square()]
    second = [(p * 0.25 + 0.7, t * 0.25 + 0.7) for p, t in square()]
    data = diagram([line(first, [0, 1], [0]), line(second, [0, 1], [0])])
    data["fields"] = [dict(id=37, phases=[0, 1]), dict(id=4, phases=[0])]
    result = bm.phase_diagram_field_polygons(data)
    assert sorted(p.n_phases for p in result.polygons) == [1, 2, 2]
    assert sum(p.area for p in result.polygons) == pytest.approx(1.0)
    assert len(next(p for p in result.polygons if p.n_phases == 1).holes) == 2
    disconnected = [p for p in result.polygons if p.field_id == 37]
    assert len(disconnected) == 2
    assert len({p.field_number for p in disconnected}) == 2


def test_crossing_curves_between_stable_vertices_form_one_field_loop():
    # Crossing coarse chords used to introduce several artificial sliver fields.
    first = [(0.2, 0.2), (0.7, 0.3), (0.3, 0.6), (0.8, 0.8)]
    second = [(0.8, 0.8), (0.2, 0.7), (0.7, 0.4), (0.2, 0.2)]
    data = diagram(
        [
            line(first, [0, 1], [0]) | dict(start_node=0, end_node=1),
            line(second, [0, 1], [0]) | dict(start_node=1, end_node=0),
        ]
    )
    data["nodes"] = [
        dict(id=i, pressure=p, temperature=t)
        for i, (p, t) in enumerate([first[0], first[-1]])
    ]
    before = json.dumps(data, sort_keys=True)
    geometry = bm.phase_diagram_field_polygons(data)
    assert json.dumps(data, sort_keys=True) == before
    assert not geometry.diagnostics
    assert len(geometry.polygons) == 2
    assert {tuple(p.phases) for p in geometry.polygons} == {(0,), (0, 1)}
    assert all(not p.has_open_boundary for p in geometry.polygons)
    assert sum(p.area for p in geometry.polygons) == pytest.approx(1.0)
    assert len(geometry.boundary_lines) == 6  # two saved arcs and four frame sides
    np.testing.assert_array_equal(geometry.boundary_lines[0], first)
    np.testing.assert_array_equal(geometry.boundary_lines[1], second)
    check_joined_edges(geometry)


def test_explicit_junctions_close_adjacent_fields_without_polygon_union():
    data = diagram(
        [
            line(square(), [0, 1], [0]),
            line([(0.5, 0.0), (0.5, 0.2)], [0], [0]) | dict(end_node=0),
            line([(0.5, 0.8), (0.5, 1.0)], [0], [0]) | dict(start_node=1),
        ]
    )
    data["nodes"] = [
        dict(id=i, pressure=0.5, temperature=t) for i, t in enumerate([0.2, 0.8])
    ]
    geometry = bm.phase_diagram_field_polygons(data)
    assert not geometry.diagnostics
    assert len(geometry.polygons) == 3
    assert sorted(p.area for p in geometry.polygons) == pytest.approx(
        [0.32, 0.32, 0.36]
    )
    assert sum(p.area for p in geometry.polygons) == pytest.approx(1.0)


def test_nested_closed_loops_are_retained_even_with_identical_labels():
    data = diagram([line(square(), [0], [0]), line(square(0.4, 0.6), [0, 1], [0])])
    geometry = bm.phase_diagram_field_polygons(data)
    assert not geometry.diagnostics
    assert len(geometry.polygons) == 3
    assert sorted(p.area for p in geometry.polygons) == pytest.approx(
        [0.04, 0.32, 0.64]
    )
    assert sorted(len(p.holes) for p in geometry.polygons) == [0, 1, 1]
    assert sum(p.area for p in geometry.polygons) == pytest.approx(1.0)


def test_same_assemblage_loops_touching_at_a_stable_vertex_remain_separate():
    first = [(0.5, 0.5), (0.2, 0.5), (0.2, 0.2), (0.5, 0.2), (0.5, 0.5)]
    second = [(0.5, 0.5), (0.8, 0.5), (0.8, 0.8), (0.5, 0.8), (0.5, 0.5)]
    data = diagram(
        [line(p, [0, 1], [0]) | dict(start_node=0, end_node=0) for p in (first, second)]
    )
    data["nodes"] = [dict(id=0, pressure=0.5, temperature=0.5)]
    geometry = bm.phase_diagram_field_polygons(data)
    assert not geometry.diagnostics
    assert sorted(p.n_phases for p in geometry.polygons) == [1, 2, 2]
    assert sorted(p.area for p in geometry.polygons) == pytest.approx(
        [0.09, 0.09, 0.82]
    )


def test_hole_is_not_assigned_to_neighbour_touching_its_first_vertex():
    # The clockwise face walk starts at (.4,.4), also on the larger square.
    # That shared vertex alone must not turn the smaller field into its hole.
    first = [(0.4, 0.2), (0.4, 0.4), (0.2, 0.4), (0.2, 0.2), (0.4, 0.2)]
    data = diagram([line(first, [0, 1], [0]), line(square(0.4, 0.7), [0, 1, 2], [0])])
    result = bm.phase_diagram_field_polygons(data)
    assert not result.diagnostics
    fields = {p.n_phases: p for p in result.polygons}
    assert {n: p.area for n, p in fields.items()} == pytest.approx(
        {1: 0.87, 2: 0.04, 3: 0.09}
    )
    assert len(fields[1].holes) == 2
    assert not fields[2].holes and not fields[3].holes


def test_grid_closed_loops_preserve_each_cell_and_assemblage():
    # Saved grid endpoints define cells even where neighbours share a label.
    grid = np.array(
        [
            [0, 0, 0, 1, 1],
            [0, 2, 0, 1, 2],
            [0, 0, 0, 2, 2],
            [1, 1, 1, 2, 1],
            [1, 2, 1, 1, 1],
        ]
    )
    n = len(grid)
    lines = []
    for i in range(1, n):
        for j in range(n):
            lines.append(
                line(
                    [(i / n, j / n), (i / n, (j + 1) / n)],
                    [int(grid[i - 1, j])],
                    [int(grid[i, j])],
                )
            )
    for j in range(1, n):
        for i in range(n):
            lines.append(
                line(
                    [(i / n, j / n), ((i + 1) / n, j / n)],
                    [int(grid[i, j])],
                    [int(grid[i, j - 1])],
                )
            )
    data = diagram(
        lines,
        [
            sample((i + 0.5) / n, (j + 0.5) / n, [int(grid[i, j])])
            for i in range(n)
            for j in range(n)
        ],
    )
    geometry = bm.phase_diagram_field_polygons(data)
    assert not geometry.diagnostics
    assert len(geometry.polygons) == n * n
    assert sum(p.area for p in geometry.polygons) == pytest.approx(1.0)
    for p in geometry.polygons:
        cell = tuple(np.floor(p.label_position * n).astype(int))
        assert p.phases == [int(grid[cell])]
        assert p.area == pytest.approx(1.0 / (n * n))


def test_open_boundary_is_not_extended_to_close_a_field():
    data = diagram(
        [line([(0.5, 0.0), (0.5, 0.7)], [0], [0, 1])], [sample(0.1, 0.1, [0])]
    )
    result = bm.phase_diagram_field_polygons(data, close_domain=False)
    assert not result.polygons
    result = bm.phase_diagram_field_polygons(data)
    assert len(result.polygons) == 1 and result.polygons[0].phases == [0]
    assert result.polygons[0].has_open_boundary
    assert result.polygons[0].is_provisional
    assert result.diagnostics


def test_roundoff_in_repeated_curves_does_not_create_unfinished_fields():
    points = np.array(
        [
            (0.2, 0.0),
            (0.21, 0.025),
            (0.23, 0.05),
            (0.3, 0.1),
            (0.35, 0.2),
            (0.34, 0.3),
            (0.31, 0.4),
            (0.3, 1.0),
        ]
    )
    duplicate = points.copy()
    duplicate[1:-1] += (
        np.array([(3, -13), (9, 4), (-5, 6), (4, 3), (0.3, 5), (-7, -2)]) * 1.0e-15
    )
    geometry = bm.phase_diagram_field_polygons(
        diagram([line(points, [0], [1]), line(duplicate[::-1], [1], [0])])
    )
    assert not geometry.diagnostics
    assert {tuple(p.phases) for p in geometry.polygons} == {(0,), (1,)}
    assert len(geometry.polygons) == 2
    assert sum(p.area for p in geometry.polygons) == pytest.approx(1.0)


@pytest.mark.parametrize("width,expected_count", [(1.0e-16, 1), (2.0e-9, 2)])
def test_roundoff_width_rings_are_removed_but_thin_fields_are_kept(
    width, expected_count
):
    triangle = [(0.15, 0.08), (0.16, 0.28), (0.155 + width, 0.18), (0.15, 0.08)]
    geometry = bm.phase_diagram_field_polygons(
        diagram([line(triangle, [0], [0, 1])], [sample(0.5, 0.5, [0])]),
        tolerance=1.0e-12,
    )
    assert not geometry.diagnostics
    assert len(geometry.polygons) == expected_count
    assert {p.n_phases for p in geometry.polygons} == set(range(1, expected_count + 1))
    assert sum(p.area for p in geometry.polygons) == pytest.approx(1.0)


@pytest.mark.parametrize("width,expected_count", [(0.0, 1), (2.0e-9, 2)])
def test_intersection_roundoff_near_a_metasediment_junction(width, expected_count):
    # Three split chords near the sp/mt/ru event in the metasediment example.
    # Their apparent enclosed width is below the absolute coordinate roundoff
    # band. A wider triangle at the same location must remain a distinct field.
    triangle = [
        (0.003085696724597525, 0.16115956844058948),
        (0.0030856982462141706, 0.16115956405772522),
        (0.0030856976385097486 + width, 0.16115956580818627),
        (0.003085696724597525, 0.16115956844058948),
    ]
    geometry = bm.phase_diagram_field_polygons(
        diagram([line(triangle, [0, 1], [0])], [sample(0.5, 0.5, [0])]),
        tolerance=1.0e-12,
    )
    assert not geometry.diagnostics
    assert len(geometry.polygons) == expected_count
    assert {p.n_phases for p in geometry.polygons} == set(range(1, expected_count + 1))
    assert sum(p.area for p in geometry.polygons) == pytest.approx(1.0)


def test_consistent_perimeter_takes_priority_over_a_near_chord_sample():
    data = diagram(
        [line([(0.5, 0.0), (0.5, 1.0)], [0], [1])],
        [sample(0.8, 0.5, [1]), sample(0.5 + 5.0e-9, 0.5, [1, 2])],
    )
    geometry = bm.phase_diagram_field_polygons(data)
    assert not geometry.diagnostics
    assert {tuple(p.phases) for p in geometry.polygons} == {(0,), (1,)}
    assert all(not p.is_provisional for p in geometry.polygons)


@pytest.mark.parametrize("retains_equations", [False, True])
@pytest.mark.parametrize("trace_fraction", [-5.0e-7, -5.0e-10, 0.0, 5.0e-8])
def test_subcutoff_samples_do_not_override_consistent_perimeter(
    retains_equations, trace_fraction
):
    interior = sample(0.5 + 5.0e-9, 0.5, [0])
    if retains_equations:
        interior["phases"].append(dict(id=1, amount=trace_fraction))
    data = diagram(
        [line([(0.5, 0.0), (0.5, 1.0)], [0], [0, 1])],
        [sample(0.9, 0.5, [0, 1]), interior],
    )
    geometry = bm.phase_diagram_field_polygons(data)
    assert not geometry.diagnostics
    assert {tuple(p.phases) for p in geometry.polygons} == {(0,), (0, 1)}


def test_near_edge_sample_does_not_change_perimeter_labels():
    data = diagram(
        [
            line([(0.3, 0.0), (0.3, 1.0)], [1], [0]),
            line([(0.5, 0.0), (0.5, 1.0)], [0], [1]),
        ],
        [
            sample(0.1, 0.5, [1]),
            sample(0.4, 0.5, [0]),
            sample(0.8, 0.5, [1]),
            sample(0.5 - 5.0e-9, 0.5, [1]),
        ],
    )
    geometry = bm.phase_diagram_field_polygons(data)
    assert not geometry.diagnostics
    assert len(geometry.polygons) == 3
    assert [
        p.phases for p in sorted(geometry.polygons, key=lambda p: p.label_position[0])
    ] == [[1], [0], [1]]


def test_closed_thin_field_survives_without_intersection_snapping():
    width = 2.0e-9
    points = [(0.2, 0.2), (0.8 + width, 0.8), (0.8, 0.8), (0.2, 0.2)]
    geometry = bm.phase_diagram_field_polygons(
        diagram([line(points, [0, 1], [0])]), tolerance=1.0e-12
    )
    assert not geometry.diagnostics
    assert len(geometry.polygons) == 2
    field = next(p for p in geometry.polygons if p.n_phases == 2)
    assert field.area == pytest.approx(0.3 * width, rel=1.0e-6)
    assert not field.has_open_boundary
    assert sum(p.area for p in geometry.polygons) == pytest.approx(1.0)


def test_nearby_frame_phase_outs_keep_distinct_endpoints():
    width = 2.0e-9
    assemblage = [0, 3, 6]
    failed = dict(
        sample(0.3 + width / 2, 0.5, []), success=False, is_field_verification=True
    )
    data = diagram([], [failed])
    for boundary_id, (pressure, zero_phase, left, right) in enumerate(
        [(0.3, 3, [0, 6], assemblage), (0.3 + width, 6, assemblage, [0, 3])]
    ):
        points = [(pressure, 0.0), (pressure, 1.0)]
        first_node = len(data["nodes"])
        for p, t in points:
            data["nodes"].append(
                dict(
                    id=len(data["nodes"]),
                    pressure=p,
                    temperature=t,
                    kind="domain_edge",
                    assemblage=assemblage,
                    zero_phases=[zero_phase],
                )
            )
        data["boundaries"].append(
            dict(
                line(points, left, right),
                id=boundary_id,
                start_node=first_node,
                end_node=first_node + 1,
                assemblage=assemblage,
                zero_phase=zero_phase,
                reaction_kind="phase_out",
            )
        )
    geometry = bm.phase_diagram_field_polygons(data)
    assert not geometry.diagnostics
    field = next(p for p in geometry.polygons if p.phases == assemblage)
    assert field.area == pytest.approx(width, rel=1.0e-7, abs=0.0)
    assert field.has_closed_reaction_ring and field.has_unresolved_interior
    assert not field.has_open_boundary and not field.is_provisional


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("native", [False, True])
def test_pyrolite_loop_uses_common_limiting_neighbours(reverse, native):
    data = json.loads(
        (
            Path(__file__).parent / "data" / "pyrolite_limiting_neighbours.json"
        ).read_text()
    )
    if reverse:
        for b in data["boundaries"]:
            b["points"].reverse()
            b["side_a"], b["side_b"] = b["side_b"], b["side_a"]
            b["start_node"], b["end_node"] = b["end_node"], b["start_node"]
    geometry = bm.phase_diagram_field_polygons(
        native_geometry(data) if native else data
    )
    matches = [
        p
        for p in geometry.polygons
        if p.contains_rectangle(
            [9698567487.547056, 19.524751201924275], [1.0e-5, 1.0e-12]
        )
    ]
    assert len(matches) == 1
    assert matches[0].phases == [3, 12, 15, 18, 19, 39, 72]
    assert not matches[0].is_provisional and not matches[0].has_open_boundary
    assert not data["samples"]  # The perimeter supplies the evidence without a solve.


def test_saved_pyrolite_fragments_296_to_298_belong_to_one_vertex_loop():
    data = json.loads(
        (
            Path(__file__).parent / "data" / "pyrolite_stable_vertex_loop.json"
        ).read_text()
    )
    geometry = bm.phase_diagram_field_polygons(data)
    target = [27, 30, 33, 39, 42, 45, 60, 78]
    matches = []
    for point in data["fragment_label_positions"]:
        containing = [
            i
            for i, polygon in enumerate(geometry.polygons)
            if polygon.contains_rectangle(point, [1.0e-6, 1.0e-12])
        ]
        assert len(containing) == 1
        matches.extend(containing)
    assert len(set(matches)) == 1
    field = geometry.polygons[matches[0]]
    assert field.phases == target
    assert not field.has_open_boundary


@pytest.mark.parametrize("tip,open_count", [((0.1, 0.5), 1), ((0.3, 0.5), 2)])
def test_unfinished_branch_marks_its_field_provisional_and_keeps_both_labels(
    tip, open_count
):
    data = diagram(
        [
            line(square(), [0, 1], [0]),
            line([(0.2, 0.5), tip], [0], [0, 1]) | dict(start_node=0),
        ]
    )
    data["nodes"] = [dict(id=0, pressure=0.2, temperature=0.5)]
    result = bm.phase_diagram_field_polygons(data)
    assert sorted(p.n_phases for p in result.polygons) == [1, 2]
    provisional = [p for p in result.polygons if p.is_provisional]
    assert len(provisional) == 1
    assert provisional[0].n_phases == open_count
    assert provisional[0].has_open_boundary
    assert len(result.diagnostics) == 1
    assert result.diagnostics[0] == (
        f"Field {provisional[0].field_number} contains an unfinished boundary; "
        "its label is provisional."
    )


def test_domain_edges_close_fields_and_count_solution_instances():
    # Different IDs of the same candidate count as distinct coexisting phases.
    data = diagram(
        [line([(0.5, 0.0), (0.5, 1.0)], [0], [0, 1])],
        [sample(0.25, 0.5, [0]), sample(0.75, 0.5, [0, 1])],
    )
    result = bm.phase_diagram_field_polygons(data)
    assert not result.diagnostics
    assert sorted((p.n_phases, p.area) for p in result.polygons) == [(1, 0.5), (2, 0.5)]
    data["samples"][0]["phases"].append(dict(id=2, amount=0.0))
    assert sorted(
        p.n_phases for p in bm.phase_diagram_field_polygons(data).polygons
    ) == [1, 2]


def test_invalid_geometry_is_rejected():
    with pytest.raises(ValueError, match="tolerance"):
        bm.phase_diagram_field_polygons(diagram([]), tolerance=0.0)
    with pytest.raises(ValueError, match="finite"):
        bm.phase_diagram_field_polygons(
            diagram([line([(0.0, 0.0), (np.nan, 1.0)], [0], [1])])
        )


def test_conflicting_perimeter_without_samples_remains_unidentified():
    points = square()
    data = diagram([line(points[:3], [0, 1], [3]), line(points[2:], [0, 2], [3])])
    result = bm.phase_diagram_field_polygons(data)
    inner = next(p for p in result.polygons if p.area == pytest.approx(0.36))
    assert not inner.phases and inner.n_phases == 0
    assert inner.is_provisional
    assert len(result.diagnostics) == 1
    assert "conflicting perimeter assemblages" in result.diagnostics[0]
    assert result.diagnostics[0].startswith(f"Field {inner.field_number} ")


def test_aluminosilicate_polygons_cover_the_native_domain():
    from burnman_cpp.minerals import HP_2011_ds62

    settings = bm.PhaseDiagramSettings()
    settings.pressure_seeds = settings.temperature_seeds = 3
    result = bm.phase_diagram(
        {"Al": 2.0, "Si": 1.0, "O": 5.0},
        [HP_2011_ds62.andalusite(), HP_2011_ds62.ky(), HP_2011_ds62.sill()],
        (1e5, 1e9),
        (500.0, 1200.0),
        settings,
    )
    polygons = bm.phase_diagram_field_polygons(result)
    assert not polygons.diagnostics
    assert len(polygons.polygons) == 3
    assert all(p.n_phases == 1 for p in polygons.polygons)
    assert sum(p.area for p in polygons.polygons) == pytest.approx(1.0)


def test_plot_has_discrete_phase_count_colours_and_hole(tmp_path):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = diagram([line(square(), [0, 1, 2], [0])])
    fig, ax = bm.plot_phase_diagram(
        data, pressure_unit="Pa", temperature_unit="K", fill_alpha=1.0
    )
    assert sorted(ax.collections[0].get_array()) == [1.0, 3.0]
    assert ax.collections[0].norm.boundaries.tolist() == [0.5, 1.5, 2.5, 3.5]
    assert fig.axes[1].get_ylabel() == "Number of phases"
    # Rendered centre must use the inner field's colour, not an outer patch
    # painted across its hole. Check pixels well away from line antialiasing.
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    for point, count in [((0.5, 0.5), 3), ((0.1, 0.1), 1)]:
        x, y = ax.transData.transform(point).astype(int)
        expected = ax.collections[0].cmap(ax.collections[0].norm(count))[:3]
        np.testing.assert_allclose(
            rgba[rgba.shape[0] - 1 - y, x, :3] / 255.0, expected, atol=0.01
        )
    fig.savefig(tmp_path / "filled.svg")
    plt.close(fig)


@pytest.mark.parametrize("named", [False, True])
def test_assemblage_colours_preserve_solution_multiplicity_and_polygon_holes(named):
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgba

    data = diagram([line(square(), [0, 1, 2], [2])])
    data["phase_names"] = ["g", "g #2", "q"]
    colours = (
        {("q", "g", "g"): "red", ("q",): "blue"}
        if named
        else {
            (2, 1, 0): "red",
            (2,): "blue",
        }
    )
    fig, ax = bm.plot_phase_diagram(
        data,
        pressure_unit="Pa",
        temperature_unit="K",
        fill_alpha=1.0,
        assemblage_colors=colours,
        label_assemblages=False,
    )
    # An assemblage palette must not leave a misleading phase-count colourbar.
    assert len(fig.axes) == 1
    assert ax.collections[0].get_array() is None
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    for point, colour in [((0.5, 0.5), "red"), ((0.1, 0.1), "blue")]:
        x, y = ax.transData.transform(point).astype(int)
        np.testing.assert_allclose(
            rgba[rgba.shape[0] - 1 - y, x, :3] / 255.0, to_rgba(colour)[:3], atol=0.01
        )
    plt.close(fig)


@pytest.mark.parametrize("dataset_aliases", [False, True])
def test_plot_labels_assemblages_and_solution_multiplicity(dataset_aliases):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = diagram([line(square(), [0, 1, 2], [3, 4, 5])])
    data["phase_names"] = ["g", "pl", "q", "hb", "hb #2", "q"]
    aliases = {"g": "gt"}
    repeated = "2hb q"
    if dataset_aliases:
        from burnman_cpp.minerals import SLB_2024

        data["phase_names"] = [
            "garnet",
            "plagioclase",
            "Quartz",
            "clinopyroxene",
            "clinopyroxene #2",
            "Quartz",
        ]
        aliases = SLB_2024.phase_aliases
        repeated = "2cpx q"
    fig, ax = bm.plot_phase_diagram(
        data, pressure_unit="Pa", temperature_unit="K", phase_aliases=aliases
    )
    assert {text.get_text() for text in ax.texts} == {"gt pl q", repeated}
    fig.canvas.draw()
    plt.close(fig)
    fig, ax = bm.plot_phase_diagram(
        data, label_assemblages=False, pressure_unit="Pa", temperature_unit="K"
    )
    assert not ax.texts
    plt.close(fig)


@pytest.mark.parametrize("verified", [None, False, True])
def test_plot_marks_only_unverified_critical_endpoints(verified):
    import matplotlib.pyplot as plt

    data = diagram([line([(0, 0.5), (0.5, 0.5)], [0], [0])], [sample(0.25, 0.25, [0])])
    data["boundaries"][0].update(id=0, start_node=0, end_node=1)
    data["nodes"] = [
        dict(id=0, pressure=0, temperature=0.5, kind="domain_edge", incident_lines=[0]),
        dict(
            id=1,
            pressure=0.5,
            temperature=0.5,
            kind="critical_point",
            incident_lines=[0],
            gibbs_variance=1,
        ),
    ]
    if verified is not None:
        data["nodes"][1]["is_verified_critical_endpoint"] = verified
    fig, ax = bm.plot_phase_diagram(
        data, pressure_unit="Pa", temperature_unit="K", label_assemblages=False
    )
    try:
        markers = [
            c for c in ax.collections if c.get_label() == "Unresolved boundary endpoint"
        ]
        assert len(markers) == (0 if verified else 1)
        if markers:
            np.testing.assert_allclose(markers[0].get_offsets(), [[0.5, 0.5]])
    finally:
        plt.close(fig)


def test_plot_labels_each_explicit_closed_loop():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    data = diagram(
        [
            line([(0.0, 0.5), (1.0, 0.5)], [0, 1], [0, 1]),
            line([(0.5, 0.0), (0.5, 1.0)], [0, 1], [0, 1]),
        ]
    )
    data["nodes"] = [dict(id=0, pressure=0.5, temperature=0.5)]
    data["phase_names"] = ["gt", "q"]
    fig, ax = bm.plot_phase_diagram(
        data,
        pressure_unit="Pa",
        temperature_unit="K",
        show_unresolved=False,
        label_key_path=None,
        label_fontsize=10.0,
    )
    assert len(ax.phase_diagram_geometry.polygons) == 4
    assert len(ax.texts) == 4
    assert {t.get_text() for t in ax.texts} == {"gt q"}
    assert {t.get_fontsize() for t in ax.texts} == {10.0}
    outlines = next(c for c in ax.collections if isinstance(c, LineCollection))
    internal = [
        s
        for s in outlines.get_segments()
        if not np.any(np.all(s == 0.0, axis=0) | np.all(s == 1.0, axis=0))
    ]
    assert internal
    plt.close(fig)


def test_label_rectangles_respect_holes_and_concave_edges():
    result = bm.phase_diagram_field_polygons(diagram([line(square(), [0, 1], [0])]))
    outer = next(p for p in result.polygons if p.n_phases == 1)
    assert outer.contains_rectangle([0.1, 0.5], [0.04, 0.3])
    # Every corner is in the outer field, but the rectangle encloses its hole.
    assert not outer.contains_rectangle([0.5, 0.5], [0.45, 0.45])
    inner = next(p for p in result.polygons if p.n_phases == 2)
    assert inner.contains_rectangle([0.5, 0.5], [0.1, 0.2])
    assert not inner.contains_rectangle([0.5, 0.5], [0.4, 0.1])
    points = [
        (0.0, 0.0),
        (1.0, 0.0),
        (1.0, 1.0),
        (0.6, 1.0),
        (0.6, 0.3),
        (0.4, 0.3),
        (0.4, 1.0),
        (0.0, 1.0),
        (0.0, 0.0),
    ]
    concave = bm.phase_diagram_field_polygons(
        diagram([line(points, [0], [1])]), close_domain=False
    ).polygons[0]
    # All corners fit, while the top edge crosses the indentation.
    assert not concave.contains_rectangle([0.5, 0.5], [0.4, 0.4])
    with pytest.raises(ValueError, match="half-sizes"):
        inner.contains_rectangle([0.5, 0.5], [0.0, 1.0])


def test_uniform_font_and_numbered_assemblage_document(tmp_path):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    narrow = [(0.499, 0.1), (0.501, 0.1), (0.501, 0.9), (0.499, 0.9), (0.499, 0.1)]
    data = diagram([line(narrow, list(range(12)), [12])])
    data["phase_names"] = [f"phase{i}" for i in range(12)] + ["background"]
    data["phase_names"][0] = "phase|0"
    key_path = tmp_path / "field_names.md"
    fig, ax = bm.plot_phase_diagram(
        data,
        pressure_unit="Pa",
        temperature_unit="K",
        label_fontsize=11.0,
        label_key_path=key_path,
    )
    assert {text.get_fontsize() for text in ax.texts} == {11.0}
    assert ax.phase_diagram_label_key
    polygons = ax.phase_diagram_geometry.polygons
    assert [p.field_number for p in polygons] == list(range(1, len(polygons) + 1))
    assert set(ax.phase_diagram_label_key) == {
        p.field_number for p in polygons if p.n_phases == 12
    }
    assert " ".join(data["phase_names"][:12]) in ax.phase_diagram_label_key.values()
    assert all(
        str(number) in {text.get_text() for text in ax.texts}
        for number in ax.phase_diagram_label_key
    )
    assert key_path.is_file()
    key = key_path.read_text()
    for number, name in ax.phase_diagram_label_key.items():
        escaped_name = name.replace("|", r"\|")
        assert f"| {number} | {escaped_name} |" in key
    # The number does not fit in the narrow region either: retain the chosen
    # size and show its connection to the correct field.
    assert any(getattr(text, "arrow_patch", None) is not None for text in ax.texts)
    fig.canvas.draw()
    boxes = [text.get_window_extent() for text in ax.texts]
    assert all(not a.overlaps(b) for i, a in enumerate(boxes) for b in boxes[i + 1 :])
    plt.close(fig)
    suppressed = tmp_path / "suppressed.md"
    fig, ax = bm.plot_phase_diagram(
        data,
        label_assemblages=False,
        label_key_path=suppressed,
        pressure_unit="Pa",
        temperature_unit="K",
    )
    assert not ax.texts and not suppressed.exists()
    plt.close(fig)
    with pytest.raises(ValueError, match="label_fontsize"):
        bm.plot_phase_diagram(data, label_fontsize=0.0)


def test_crowded_plot_keeps_small_field_in_key(tmp_path):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = diagram([line(square(0.4, 0.6), [0, 1], [0])])
    data["phase_names"] = ["host", "island"]
    key_path = tmp_path / "fields.md"
    fig, ax = bm.plot_phase_diagram(
        data, max_field_labels=1, label_key_path=key_path, show_unresolved=False
    )
    hidden = ax.phase_diagram_hidden_labels
    assert len(hidden) == 1
    number = next(iter(hidden))
    assert hidden[number][0] == "host island"
    assert all(text.get_text() != str(number) for text in ax.texts)
    assert f"| {number} | host island |" in key_path.read_text()
    assert "Temperature (K) | Pressure (Pa)" in key_path.read_text()
    assert len(ax.phase_diagram_geometry.polygons) == 2
    plt.close(fig)
    with pytest.raises(ValueError, match="max_field_labels"):
        bm.plot_phase_diagram(data, max_field_labels=0)


def test_eos_domain_mask_is_subdivided_and_never_gets_an_assemblage_colour():
    data = diagram([], [sample(0.8, 0.5, [0, 1])])
    data["excluded_regions"] = [[(0.0, 0.4), (0.2, 1.0), (0.0, 1.0), (0.0, 0.4)]]
    result = bm.phase_diagram_field_polygons(data)
    assert not result.diagnostics
    assert len(result.polygons) == 2
    masked = next(p for p in result.polygons if p.outside_model_domain)
    field = next(p for p in result.polygons if not p.outside_model_domain)
    assert masked.n_phases == 0 and not masked.phases
    assert masked.area == pytest.approx(0.06)
    assert field.n_phases == 2 and field.area == pytest.approx(0.94)
    assert sum(p.area for p in result.polygons) == pytest.approx(1.0)


@pytest.mark.parametrize("reverse", [False, True])
def test_model_limit_fans_cannot_join_fields_through_the_excluded_domain(reverse):
    data = json.loads(
        (Path(__file__).parent / "data/phase_diagram_model_limit_fan.json").read_text()
    )
    if reverse:
        data["excluded_regions"][0].reverse()
        data["boundaries"].reverse()
    geometry = bm.phase_diagram_field_polygons(data)
    cold = np.array([12.5e9, 2.0])
    box = np.array([1.0, 0.1])
    containing = [p for p in geometry.polygons if p.contains_rectangle(cold, box)]
    assert containing and all(p.outside_model_domain for p in containing)
    # Accepted phase arcs can be tangent to an approximated model envelope.
    # Their cyclic order must keep valid mineral fields outside the mask.
    assert all(not p.phases for p in containing)


def test_frame_roundoff_does_not_create_zero_kelvin_slivers():
    data = diagram(
        [line([(0.0, 2.0e-15), (0.4, 2.0e-15), (1.0, 0.0)], [0, 1], [0])],
        [sample(0.5, 0.5, [0, 1])],
    )
    geometry = bm.phase_diagram_field_polygons(data)
    assert len(geometry.polygons) == 1
    assert geometry.polygons[0].area == pytest.approx(1.0)
    assert geometry.polygons[0].n_phases == 2


def test_saved_frame_phases_keep_touching_replacement_fields_separate():
    # Two nearly coincident replacement reactions leave the same frame node.
    # Their geometric angles cannot identify the two adjoining fields, but
    # accepted samples on the neighbouring frame intervals can.
    data = json.loads((Path(__file__).parent / "data/mars_frame_fan.json").read_text())
    geometry = bm.phase_diagram_field_polygons(data)
    lower = [p for p in geometry.polygons if set(p.boundary_ids) == {59, 61, 235, 240}]
    upper = [p for p in geometry.polygons if set(p.boundary_ids) == {239, 240, 245}]
    assert len(lower) == len(upper) == 1
    assert lower[0].phases == [3, 6, 12, 15, 18, 19, 39]
    assert upper[0].phases == [6, 12, 15, 18, 19, 39]
    assert not lower[0].is_provisional and not upper[0].is_provisional
    assert lower[0].area == pytest.approx(0.0009710583, rel=1.0e-6)
    assert upper[0].area == pytest.approx(0.0013174873, rel=1.0e-6)


def test_replacement_overtrace_does_not_join_fields_across_a_junction():
    data = json.loads((Path(__file__).parent / "data/mars_frame_fan.json").read_text())
    geometry = bm.phase_diagram_field_polygons(data)
    # Boundary 60 spans the paths 61 and 237. The latter carry different
    # limiting assemblages, certified by both zero phases at junction 84.
    # Its one side pair cannot be used around both fields.
    assert all(60 not in p.boundary_ids for p in geometry.polygons)
    fields = {tuple(p.boundary_ids): p for p in geometry.polygons}
    for ids, phases in [
        ((236, 237, 239, 244), [6, 12, 15, 18, 19, 39, 60]),
        ((59, 61, 235, 240), [3, 6, 12, 15, 18, 19, 39]),
    ]:
        assert fields[ids].phases == phases
        assert not fields[ids].is_provisional

    # Geometry or an unverified zero phase alone must not remove a trace.
    unverified = deepcopy(data)
    next(n for n in unverified["nodes"] if n["id"] == 84)["zero_phases"] = [60]
    assert any(
        60 in p.boundary_ids
        for p in bm.phase_diagram_field_polygons(unverified).polygons
    )


def test_mixed_perimeter_uses_saved_interior_evidence_and_keeps_internal_edges():
    points = square()
    data = diagram(
        [line(points[:3], [0, 1], [3]), line(points[2:], [0, 2], [3])],
        [sample(0.5, 0.5, [0, 2])],
    )
    geometry = bm.phase_diagram_field_polygons(data)
    inner = next(p for p in geometry.polygons if p.area == pytest.approx(0.36))
    assert inner.phases == [0, 2]
    assert inner.is_provisional and not inner.has_open_boundary
    assert "conflicting perimeter assemblages" in geometry.diagnostics[0]
    assert len(geometry.boundary_segments) == 8


def test_conflicting_perimeter_is_not_decided_by_length_or_point_count():
    # Neither a longer arc nor more stored points establishes the assemblage.
    short = [(0.2, y) for y in np.linspace(0.8, 0.2, 101)]
    data = diagram(
        [
            line(square()[:4], [0, 1], [3]),
            line(short, [0, 2], [3]),
        ]
    )
    geometry = bm.phase_diagram_field_polygons(data)
    inner = next(p for p in geometry.polygons if p.area == pytest.approx(0.36))
    assert not inner.phases and inner.n_phases == 0
    assert inner.is_provisional


@pytest.mark.parametrize("case", ["at1", "mix1g"])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("native", [False, True])
def test_loop_constraints_recover_coexisting_solution_instances(case, reverse, native):
    # Actual loops whose finite neighbour probes supplied incorrect labels.
    # Independent equilibria confirmed two spinels / two clinopyroxenes.
    fixture = json.loads(
        (Path(__file__).parent / "data/green_provisional_loops.json").read_text()
    )[case]
    data = fixture["data"]
    if reverse:
        for boundary in data["boundaries"]:
            boundary["points"].reverse()
            boundary["side_a"], boundary["side_b"] = (
                boundary["side_b"],
                boundary["side_a"],
            )
            boundary["start_node"], boundary["end_node"] = (
                boundary["end_node"],
                boundary["start_node"],
            )
    geometry = bm.phase_diagram_field_polygons(
        native_geometry(data) if native else data
    )
    matches = [
        p
        for p in geometry.polygons
        if p.contains_rectangle(fixture["position"], [1.0e-4, 1.0e-8])
    ]
    assert len(matches) == 1
    field = matches[0]
    assert field.phases == fixture["expected"]
    assert field.n_phases == len(fixture["expected"])
    assert not field.is_provisional and not field.has_open_boundary


def test_conflicting_hole_does_not_override_agreed_exterior():
    data = diagram(
        [
            line(square(), [0, 1], [0]),
            line(square(0.4, 0.6), [2], [0, 2]),
        ],
        [sample(0.3, 0.3, [0, 1])],
    )
    geometry = bm.phase_diagram_field_polygons(data)
    surrounding = next(p for p in geometry.polygons if p.holes and p.area < 0.5)
    assert surrounding.phases == [0, 1]
    assert surrounding.is_provisional
    assert len(surrounding.holes) == 1


def test_no_interior_or_perimeter_label_uses_nearest_saved_sample_provisionally():
    data = diagram(
        [line([(0.5, 0.0), (0.5, 1.0)], [], [])],
        [sample(0.2, 0.5, [0]), sample(0.3, 0.5, [1, 2])],
    )
    geometry = bm.phase_diagram_field_polygons(data)
    right = next(p for p in geometry.polygons if p.label_position[0] > 0.5)
    assert right.phases == [1, 2]
    assert right.sample_index == -1
    assert right.is_provisional
    assert len(geometry.polygons) == 2
    assert all(p.is_provisional for p in geometry.polygons)


def test_no_assemblage_evidence_stays_unknown():
    geometry = bm.phase_diagram_field_polygons(diagram([]))
    assert len(geometry.polygons) == 1
    assert geometry.polygons[0].n_phases == 0
    assert not geometry.polygons[0].phases
    assert geometry.polygons[0].is_provisional
    assert "no assemblage evidence" in geometry.diagnostics[0]
