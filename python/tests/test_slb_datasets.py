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

"""SLB and additional core/mantle catalogues, metadata and data limits."""

import importlib

import numpy as np
import pytest

import burnman_cpp as bm
from burnman_cpp import minerals

DATASETS = {"SLB_2005": 7, "SLB_2011_ZSB_2013": 7, "SLB_2022": 153}
ADDITIONAL_DATASETS = {
    "ICL_2018": 2,
    "KMFBZ_2017": 11,
    "Matas_etal_2007": 10,
    "Murakami_2013": 6,
    "Murakami_etal_2012": 11,
    "RS_2014_liquids": 1,
    "Sundman_1991": 2,
    "other": 7,
}


@pytest.mark.parametrize("dataset,count", ADDITIONAL_DATASETS.items())
def test_additional_public_names_and_independent_materials(dataset, count):
    module = importlib.import_module(f"burnman_cpp.minerals.{dataset}")
    assert module is getattr(minerals, dataset)
    names = minerals.available_phase_names(dataset)
    assert len(names) == count
    for name in names:
        first, second = getattr(module, name)(), getattr(module, name)()
        t = 3000.0 if dataset == "RS_2014_liquids" else 1800.0
        first.set_state(10.0e9, t)
        volume = first.molar_volume
        second.set_state(80.0e9, 2.0 * t)
        _ = second.molar_volume
        if isinstance(second, bm.Solution):
            fractions = np.arange(1.0, second.n_endmembers + 1)
            second.set_composition(fractions / fractions.sum())
        first.reset_cache()
        assert first.molar_volume == pytest.approx(volume, rel=1.0e-12)
        assert np.isfinite(volume) and volume > 0.0, f"{dataset}.{name}"
        assert first.isothermal_bulk_modulus_reuss > 0.0, f"{dataset}.{name}"


@pytest.mark.parametrize("dataset,count", DATASETS.items())
def test_public_names_and_independent_materials(dataset, count):
    module = importlib.import_module(f"burnman_cpp.minerals.{dataset}")
    assert module is getattr(minerals, dataset)
    names = minerals.available_phase_names(dataset)
    assert len(names) == count
    for name in names:
        first, second = getattr(module, name)(), getattr(module, name)()
        first.set_state(10e9, 800)
        volume = first.molar_volume
        second.set_state(80e9, 2000)
        first.reset_cache()
        assert first.molar_volume == pytest.approx(volume, rel=1e-12)
        assert np.isfinite(
            [
                first.density,
                first.molar_heat_capacity_p,
                first.molar_heat_capacity_v,
                first.thermal_expansivity,
                first.isothermal_bulk_modulus_reuss,
                first.isentropic_bulk_modulus_reuss,
                first.shear_modulus,
            ]
        ).all(), f"{dataset}.{name}"
        assert volume > 0, f"{dataset}.{name}"
        assert np.isfinite(
            [
                first.p_wave_velocity,
                first.bulk_sound_velocity,
                first.shear_wave_velocity,
            ]
        ).all(), f"{dataset}.{name}"
        if dataset != "SLB_2022":
            assert np.isnan(first.params.F_0)
            assert np.isnan(first.molar_gibbs)
            assert np.isnan(first.molar_enthalpy)
        else:
            assert np.isfinite(first.molar_gibbs)
        if dataset == "SLB_2011_ZSB_2013":
            assert first.params.formula is None
            with pytest.raises(ValueError, match="no formula"):
                _ = first.formula


def test_legacy_aliases_and_uncertainty_copies():
    for module in [minerals.SLB_2005, minerals.SLB_2011_ZSB_2013]:
        for element in ["mg", "fe"]:
            original = getattr(module, f"{element}_perovskite")()
            alias = getattr(module, f"{element}_bridgmanite")()
            assert original.name == alias.name
            assert original.params.K_0 == alias.params.K_0
    phase = minerals.SLB_2011_ZSB_2013.mg_perovskite()
    assert phase.uncertainties["err_K_0"] == 3e9
    assert phase.uncertainties["err_Debye_0"] == 5.0
    view = phase.uncertainties
    view["err_K_0"] = -1
    assert phase.uncertainties["err_K_0"] == 3e9
    copied = phase.copy()
    copied.uncertainties = {"err_K_0": 1e9}
    assert phase.uncertainties["err_K_0"] == 3e9
    copied.uncertainties = None
    assert not hasattr(copied, "uncertainties")
    assert not hasattr(minerals.SLB_2005.stishovite(), "uncertainties")


def test_slb2022_cell_metadata_does_not_rescale_molar_properties():
    phase = minerals.SLB_2022.ab()
    assert phase.params.Z == 4.0
    params = phase.params
    params.Z = 8.0
    other = bm.Mineral(params)
    for mineral in [phase, other]:
        mineral.set_state(10e9, 1000)
    assert other.molar_volume == phase.molar_volume
    assert other.molar_gibbs == phase.molar_gibbs
    assert bm.mineral_params({"Z": 4.0}).Z == 4.0


@pytest.mark.parametrize(
    "dataset, nonnegative",
    [
        ("SLB_2022", False),
        ("SLB_2022_nonnegative_endmembers", True),
        ("SLB_2024", False),
        ("SLB_2024_nonnegative_endmembers", True),
    ],
)
def test_slb_solution_selection(dataset, nonnegative):
    phases, metadata = minerals.load_dataset(dataset)
    module = getattr(minerals, dataset)
    assert metadata["dataset"].rsplit(".", 1)[-1] == dataset
    names = [phase.name for phase in phases]
    assert len(names) == len(set(names))
    assert set(names) == module.phase_aliases.keys()
    assert module.phase_aliases[module.olivine().name] == "ol"
    assert module.phase_aliases[module.qtz().name] == "q"
    if dataset.startswith("SLB_2022"):
        assert module.phase_aliases[module.crst().name] == "crst"
    solutions = [phase for phase in phases if isinstance(phase, bm.Solution)]
    assert solutions
    for phase in solutions:
        if nonnegative:
            np.testing.assert_array_equal(
                phase.endmember_constraints, np.eye(phase.n_endmembers)
            )
        else:
            assert phase.endmember_constraints is None

    olivine = module.olivine()
    olivine.set_composition([0.9, 0.1])
    olivine.set_state(10e9, 1200)
    np.testing.assert_allclose(
        [olivine.formula["Mg"], olivine.formula["Fe"]], [1.8, 0.2]
    )


def test_slb2022_model_sets_share_calibrated_inventory():
    standard = minerals.model_sets.slb2022()
    constrained = minerals.model_sets.slb2022_nonnegative_endmembers()
    assert standard.dataset == "SLB_2022"
    assert constrained.dataset == "SLB_2022_nonnegative_endmembers"
    assert standard.version == constrained.version == "010121"

    labels = (
        "ol wa ri opx cpx hpcpx gt sp pl ak fp bg ppv cf nal capv neph ky q coe st seif"
    ).split()
    for models in (standard, constrained):
        phases, metadata = minerals.load_dataset(models)
        assert [phase.name for phase in phases] == labels
        assert set(metadata["phase_glossary"]) == set(labels)
        assert sum(isinstance(phase, bm.Solution) for phase in phases) == 15

    for phase, bounded in zip(standard.phases, constrained.phases, strict=True):
        if isinstance(phase, bm.Solution):
            assert phase.endmember_names == bounded.endmember_names
            assert phase.endmember_constraints is None
            np.testing.assert_array_equal(
                bounded.endmember_constraints, np.eye(phase.n_endmembers)
            )
    standard.phases[0].set_name("changed")
    assert constrained.phases[0].name == "ol"
    assert minerals.model_sets.slb2022().phases[0].name == "ol"


@pytest.mark.parametrize(
    "dataset, name, entropy",
    [
        (minerals.SLB_2022, "nnal", 34.5788779299),
        (minerals.SLB_2024, "nnal", 34.5788779299),
        (minerals.SLB_2022, "sp", 43.7631895264),
        (minerals.SLB_2024, "sp", 0.0),
    ],
)
def test_slb_disordered_endmember_entropy(dataset, name, entropy):
    phase = getattr(dataset, name)()
    bare = bm.Mineral(phase.params)
    pressure, temperature = 15.0e9, 1400.0
    for mineral in (phase, bare):
        mineral.set_state(pressure, temperature)
    assert phase.molar_entropy - bare.molar_entropy == pytest.approx(entropy)
    assert phase.molar_gibbs - bare.molar_gibbs == pytest.approx(-temperature * entropy)
    assert phase.molar_heat_capacity_p == pytest.approx(bare.molar_heat_capacity_p)
    assert phase.molar_volume == pytest.approx(bare.molar_volume)


@pytest.mark.parametrize(
    "name,critical_volume,entropy,critical_temperature",
    [("neph", 0.8, 10.0, 467.0), ("qtz", 1.35936, 5.76, 847.0)],
)
def test_landau_volume_matches_hefesto_units(
    name, critical_volume, entropy, critical_temperature
):
    phase = getattr(minerals.SLB_2022, name)()
    phase.set_state(10e9, 800)
    # HeFESTo uses GPa and cm^3/mol; both volumes are per chemical formula mole.
    tc = critical_temperature + critical_volume * 10 / (0.001 * entropy)
    q_squared = np.sqrt((tc - 800) / critical_temperature)
    expected_excess_volume = -critical_volume / 1e6 * (q_squared - 1)
    assert phase.get_property_modifiers()["dGdP"] == pytest.approx(
        expected_excess_volume, abs=1e-16
    )
    assert phase.molar_volume > 0
    assert phase.density > 0
    assert np.isfinite(phase.shear_wave_velocity)


def test_slb2011_landau_matches_hefesto_archive():
    # HeFESTo inv251010, 26 GPa and 1000 K, fort.89.
    reference = {
        "quartz": (-421702.9, 16.6340),
        "nepheline": (-924920.7, 41.0287),
        "stishovite": (-508263.4, 13.1622),
    }
    for name, (gibbs, volume_cm3) in reference.items():
        phase = getattr(minerals.SLB_2011, name)()
        phase.set_state(26.0e9, 1000.0)
        assert phase.molar_gibbs == pytest.approx(gibbs, abs=1.0)
        assert phase.molar_volume * 1.0e6 == pytest.approx(volume_cm3, abs=0.001)


@pytest.mark.parametrize("dataset", DATASETS)
def test_adapter_retains_metadata_and_undefined_energies(dataset):
    burnman = pytest.importorskip("burnman")
    from burnman_cpp.adapters import from_burnman

    name = "ab" if dataset == "SLB_2022" else "mg_perovskite"
    reference = getattr(getattr(burnman.minerals, dataset), name)()
    adapted = from_burnman(reference)
    native = getattr(getattr(minerals, dataset), name)()
    for phase in [adapted, native]:
        phase.set_state(25e9, 1500)
    assert adapted.molar_volume == native.molar_volume
    np.testing.assert_allclose(adapted.molar_gibbs, native.molar_gibbs)
    if "Z" in reference.params:
        assert adapted.params.Z == reference.params["Z"]
    if hasattr(reference, "uncertainties"):
        assert adapted.uncertainties == reference.uncertainties
