# ------------------------------------------------------
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
# SPDX-FileCopyrightText: Copyright (C) 2026 by the BurnMan Team.
#
# This file is part of BurnMan.
#
# Detailed license information governing the source code
# and contributions can be found in the LICENSE document.
#
# ------------------------------------------------------

"""Single-point phase discovery uses the same extensive constraints as a grid."""

import pytest
import burnman_cpp as bm
from conftest import oxide_params


@pytest.mark.parametrize("pair", ["PT", "PS", "PV", "TS", "TV", "SV"])
@pytest.mark.parametrize("amount", [1.0, 2.0])
def test_single_point_constraints_preserve_bulk_scale_and_discover_phases(pair, amount):
    stable = bm.Mineral(oxide_params())
    unstable_params = oxide_params(energy_shift=100000.0)
    unstable_params["name"] = "high energy"
    unstable = bm.Mineral(unstable_params)
    bulk = {"Mg": amount, "O": amount}
    stable.set_state(4.0e9, 1000.0)
    targets = dict(
        P=4.0e9,
        T=1000.0,
        S=amount * stable.molar_entropy,
        V=amount * stable.molar_volume,
    )
    names = dict(P="pressure", T="temperature", S="entropy", V="volume")
    options = {names[axis]: targets[axis] for axis in pair}
    state = bm.stable_equilibrium(
        bulk,
        [unstable, stable],
        **options,
        pressure_range=(2.0e9, 5.0e9),
        temperature_range=(500.0, 1300.0),
    )
    assert state.success, state.message
    assert len(state.phases) == 1
    assert state.phases[0].candidate_index == 1
    assert state.phases[0].amount == pytest.approx(amount, rel=1.0e-9)
    for axis, target in targets.items():
        assert getattr(state, names[axis]) == pytest.approx(target, rel=1.0e-7)


@pytest.mark.parametrize("dataset", ["SLB_2022", "SLB_2022_nonnegative_endmembers"])
def test_ferrous_basalt_remains_feasible_with_hematite(dataset):
    basalt = bm.Composition(
        dict(
            Na2O=2.18944,
            MgO=9.75741,
            Al2O3=16.8361,
            SiO2=50.3852,
            CaO=12.6127,
            FeO=8.21919,
        ),
        "mass",
    )
    basalt.renormalize("mass", "total", 0.1)
    bulk = basalt.atomic_composition
    phases, _ = bm.minerals.load_dataset(dataset, ["capv", "pv", "nal", "st", "hem"])
    settings = bm.PhaseDiagramSettings()
    pressure, temperature = 60.0e9, 1650.0

    base = bm.stable_equilibrium(bulk, phases[:-1], pressure, temperature, settings)
    expanded = bm.stable_equilibrium(bulk, phases, pressure, temperature, settings)
    assert base.success, base.message
    assert expanded.success, expanded.message
    assert expanded.mass_balance_error <= settings.mass_balance_tolerance
    assert expanded.gibbs == pytest.approx(base.gibbs, rel=1.0e-10)
    assert expanded.volume == pytest.approx(base.volume, rel=1.0e-10)
    assert expanded.entropy == pytest.approx(base.entropy, rel=1.0e-10)
    assert {phase.candidate_index for phase in expanded.phases} == {
        phase.candidate_index for phase in base.phases
    }

    oxygen_deficit = dict(bulk, O=bulk["O"] - 1.0e-6)
    rejected = bm.stable_equilibrium(
        oxygen_deficit, phases, pressure, temperature, settings
    )
    assert not rejected.success
    assert "Bulk composition cannot be represented" in rejected.message

    oxygen_excess = dict(bulk, O=bulk["O"] + 1.0e-6)
    oxidized = bm.stable_equilibrium(
        oxygen_excess, phases, pressure, temperature, settings
    )
    assert oxidized.success, oxidized.message
    assert any(phase.candidate_index == len(phases) - 1 for phase in oxidized.phases)


@pytest.mark.parametrize(
    "fixed",
    [
        dict(pressure=1.0e9),
        dict(pressure=1.0e9, temperature=1000.0, entropy=10.0),
        dict(pressure=-1.0, entropy=10.0),
        dict(temperature=1000.0, volume=0.0),
        dict(pressure=1.0e9, entropy=float("nan")),
    ],
)
def test_single_point_rejects_invalid_constraints(fixed):
    with pytest.raises(ValueError):
        bm.stable_equilibrium(
            {"Mg": 1.0, "O": 1.0},
            [bm.Mineral(oxide_params())],
            **fixed,
            pressure_range=(0.0, 2.0e9),
        )
