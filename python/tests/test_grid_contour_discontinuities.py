# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: Copyright (C) 2026 by the BurnMan Team.
"""Analytic contour geometry around a discontinuity ending at a critical point."""

from types import SimpleNamespace

import numpy as np
import pytest
from shapely.geometry import LineString, Polygon

from burnman_cpp.tools._grid_contours import (
    field_contours,
    internal_boundary_samples,
    saved_scalar_samples,
)


@pytest.mark.parametrize("reverse_boundary", [False, True])
@pytest.mark.parametrize("physical_coordinates", [False, True])
def test_contours_terminate_on_the_correct_side_of_a_critical_discontinuity(
    reverse_boundary, physical_coordinates
):
    # For x >= 0, the limits at y = 0 are -x and +x. They meet at (0, 0).
    # Every nonzero contour starts at (-1, level), turns at (0, level),
    # and ends at (abs(level), 0) on its own side of the discontinuity.
    gap = 1e-4
    points = np.stack(
        np.meshgrid(
            [-1.0, -0.5, 0.0, 0.25, 0.5, 0.75, 1.0],
            [-1.0, -0.5, -gap, gap, 0.5, 1.0],
        ),
        axis=-1,
    ).reshape(-1, 2)
    points = np.vstack((points, [[0.0, 0.0]]))

    def scalar(coordinates):
        x, y = coordinates.T
        return y + np.sign(y) * np.maximum(x, 0.0)

    values = scalar(points)
    vertices = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
    barrier = np.array([[0.0, 0.0], [1.0, 0.0]])
    origin = np.array([30e9, 1500.0]) if physical_coordinates else np.zeros(2)
    scale = np.array([2e9, 500.0]) if physical_coordinates else np.ones(2)
    polygon = SimpleNamespace(vertices=vertices * scale + origin, holes=[])
    source_barrier = barrier[::-1] if reverse_boundary else barrier
    levels = [-0.6, -0.3, 0.0, 0.3, 0.6]
    lines = list(
        field_contours(
            points * scale + origin,
            values,
            polygon,
            [],
            levels,
            barriers=[source_barrier * scale + origin],
        )
    )

    assert len(lines) == len(levels)
    assert sorted(level for level, _ in lines) == levels
    region, discontinuity = Polygon(vertices), LineString(barrier)
    for level, coordinates in lines:
        segment = (coordinates - origin) / scale
        line = LineString(segment)
        assert region.buffer(1e-12).covers(line)
        assert not line.crosses(discontinuity)
        np.testing.assert_allclose(scalar(segment), level, atol=1e-9, rtol=0.0)

        endpoints = segment[[0, -1]]
        endpoints = endpoints[np.argsort(endpoints[:, 0])]
        np.testing.assert_allclose(endpoints[0], [-1.0, level], atol=1e-12)
        # The saved side observations stop one sampling gap from the boundary.
        np.testing.assert_allclose(endpoints[1], [abs(level), 0.0], atol=2 * gap)
        if level == 0.0:
            np.testing.assert_allclose(endpoints[1], [0.0, 0.0], atol=1e-12)
            assert segment[:, 0].max() <= 1e-12
        else:
            on_replacement_side = segment[:, 0] >= 0.0
            assert np.all(np.sign(level) * segment[on_replacement_side, 1] > 0.0)


def test_nearby_interior_observations_do_not_replace_boundary_vertex_values():
    polygon = SimpleNamespace(
        vertices=np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]), holes=[]
    )
    points = np.array([[x, y] for x in (1e-7, 0.5, 1.0) for y in (0.0, 1.0)])
    lines = list(field_contours(points, points.sum(axis=1), polygon, [], [0.25]))
    assert len(lines) == 1
    _, segment = lines[0]
    np.testing.assert_allclose(segment.sum(axis=1), 0.25, atol=1e-12)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("height", [1.0, 1e-8])
@pytest.mark.parametrize(
    "axes,origin,scale",
    [
        (("pressure", "temperature"), [30e9, 1500.0], [2e9, 500.0]),
        (("entropy", "volume"), [1000.0, 1e-5], [500.0, 2e-6]),
    ],
)
def test_saved_limits_follow_grid_coordinates_in_thin_fields(
    reverse, height, axes, origin, scale
):
    from shapely.geometry import Point

    origin, scale = np.array(origin), np.array(scale)
    vertices = np.array(
        [[-1.0, -height], [1.0, -height], [1.0, height], [-1.0, height]]
    )
    region = Polygon(vertices)
    polygon = SimpleNamespace(
        vertices=origin + vertices * scale,
        holes=[],
        phases=[0],
        contains_rectangle=lambda p, size: region.covers(Point((p - origin) / scale)),
    )

    def state(x, sign):
        return dict(
            zip(axes, origin + np.array([x, 0.0]) * scale),
            success=True,
            scalar=sign * x,
        )

    boundary = dict(
        points=[state(0.0, 0), state(1.0, 0)],
        limiting_curves=[
            dict(assemblage=[0], points=[state(x, sign) for x in (0.0, 0.37, 1.0)])
            for sign in (-1, 1)
        ],
    )
    if reverse:
        boundary["points"].reverse()
        boundary["limiting_curves"].reverse()
        for curve in boundary["limiting_curves"]:
            curve["points"].reverse()
    grid_x = np.array([-1.0, -0.5, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    points, values, junctions = internal_boundary_samples(
        polygon,
        boundary,
        origin - scale,
        2 * scale,
        lambda s, *_: s["scalar"],
        axes=axes,
        grid_axes=(
            origin[0] + grid_x * scale[0],
            origin[1] + np.array([-1.0, 0.0, 1.0]) * scale[1],
        ),
    )
    coordinates = (points - origin) / scale
    lower = coordinates[:, 1] < 0
    upper = coordinates[:, 1] > 0
    assert lower.any() and upper.any()
    np.testing.assert_allclose(values[lower], -coordinates[lower, 0], atol=1e-7)
    np.testing.assert_allclose(values[upper], coordinates[upper, 0], atol=1e-7)
    assert np.all(np.abs(coordinates[:, 1]) <= height)
    for x in [*grid_x[grid_x >= 0], 0.37]:
        assert np.any(np.isclose(coordinates[:, 0], x, atol=1e-7))
    np.testing.assert_allclose((junctions - origin) / scale, [[1.0, 0.0]])
    grid_points = np.stack(
        np.meshgrid(grid_x, [-0.75 * height, 0.75 * height]), axis=-1
    ).reshape(-1, 2)
    grid_values = grid_points[:, 1] / height + np.sign(grid_points[:, 1]) * np.maximum(
        grid_points[:, 0], 0.0
    )
    lines = list(
        field_contours(
            np.vstack([points, origin + grid_points * scale]),
            np.r_[values, grid_values],
            polygon,
            junctions,
            [-0.3, 0.0, 0.3],
            barriers=[origin + np.array([[0.0, 0.0], [1.0, 0.0]]) * scale],
        )
    )
    assert len(lines) == 3
    for level, line in lines:
        normalized = (line - origin) / scale / np.array([1.0, height])
        ends = normalized[[0, -1]]
        ends = ends[np.argsort(ends[:, 0])]
        np.testing.assert_allclose(ends, [[-1.0, level], [abs(level), 0.0]], atol=1e-5)


@pytest.mark.parametrize(
    "diagram,axes", [("PT", ("pressure", "temperature")), ("SV", ("entropy", "volume"))]
)
@pytest.mark.parametrize("scalar_scale", [1.0, 1e-20])
def test_junction_identity_and_conflicting_saved_limits_replace_distance_cutoffs(
    diagram, axes, scalar_scale
):
    def state(x, y, value):
        return dict(
            zip(axes, (x, y)),
            success=True,
            scalar=value * scalar_scale,
            phases=[dict(id=0, candidate_index=0, amount=1.0, composition=[1.0])],
        )

    end = 1.0 + 1e-7
    barrier = dict(
        id=0,
        start_node=10,
        end_node=11,
        points=[state(0.0, 0.0, 0.0), state(1.0, 0.0, 0.0)],
        side_a=[0],
        side_b=[0],
        is_solution_replacement=True,
        limiting_curves=[
            dict(
                assemblage=[0],
                points=[state(x, 0.0, sign * x) for x in (0.0, 0.5, 1.0)],
            )
            for sign in (-1, 1)
        ],
    )
    arm = dict(
        id=1,
        start_node=11,
        end_node=12,
        points=[state(end, 0.0, 1.0), state(end, 1.0, 1.0)],
    )
    data = dict(
        diagram_type=diagram,
        boundaries=[barrier, arm],
        nodes=[dict(id=11, **dict(zip(axes, (1.0, 0.0))))],
        samples=[
            state(0.5, 0.1, -0.5),
            state(0.5, 0.1, 0.5),
            state(-0.5, 0.2, 0.2),
            state(-0.5, 0.2, 0.2),
        ],
        **{a + "_range": [-1.0, 2.0] for a in axes},
    )
    polygon = SimpleNamespace(
        phases=[0],
        vertices=np.array([[-1.0, -1.0], [2.0, -1.0], [2.0, 2.0], [-1.0, 2.0]]),
        holes=[],
        contains_rectangle=lambda *args: True,
    )

    def boundary_states(polygon):
        yield ("boundary", 1, 0), (end, 0.0), arm["points"][0]

    points, values, barriers, invalid, count = saved_scalar_samples(
        data,
        polygon,
        lambda s, p: s["scalar"],
        boundary_states,
        grid_axes=(np.linspace(-1.0, 2.0, 7), np.linspace(-1.0, 2.0, 7)),
    )
    assert count == 0
    assert not np.any(np.all(points == [0.5, 0.1], axis=1))
    assert np.count_nonzero(np.all(points == [-0.5, 0.2], axis=1)) == 1
    assert any(np.array_equal(p, [1.0, 0.0]) for p in invalid)
    assert any(np.array_equal(p, [end, 0.0]) for p in invalid)
    assert len(barriers) == 1


def test_collapsed_replacement_has_no_interpolated_length():
    boundary = dict(
        points=[dict(pressure=0.0, temperature=0.0)] * 2,
        limiting_curves=[dict(assemblage=[0], points=[])] * 2,
    )
    points, values, junctions = internal_boundary_samples(
        SimpleNamespace(phases=[0]),
        boundary,
        np.zeros(2),
        np.ones(2),
        lambda *args: 0.0,
    )
    assert points.shape == junctions.shape == (0, 2)
    assert values.size == 0


def test_separated_natural_coordinate_limits_do_not_create_a_zero_width_barrier():
    def point(s, v):
        return dict(entropy=s, volume=v, success=True)

    line = dict(
        id=0,
        is_solution_replacement=True,
        side_a=[0],
        side_b=[0],
        points=[point(1000.0, 1e-5), point(1500.0, 1e-5)],
        limiting_curves=[
            dict(assemblage=[0], points=[point(1000.0, v), point(1500.0, v)])
            for v in (9e-6, 11e-6)
        ],
    )
    data = dict(
        diagram_type="SV",
        entropy_range=[500.0, 2000.0],
        volume_range=[5e-6, 15e-6],
        boundaries=[line],
    )
    result = saved_scalar_samples(
        data, SimpleNamespace(phases=[0]), lambda *args: 0.0, lambda p: []
    )
    assert result[2] == []
    assert result[0].shape == result[3].shape == (0, 2)
