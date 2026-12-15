Choosing model sets
===================

An equilibrium calculation needs candidate mineral and solution models. Their
calibrations, represented elements and validity ranges determine the scope of
the answer. Model sets keep the intended candidates and their provenance together.
The calibrated collections below provide matched candidate inventories. The
individual catalogues listed afterwards expose additional mineral, solution,
liquid and fluid models for explicit selection.

Standard calibrated collections
-------------------------------

.. testcode:: models

   import burnman_cpp as bm
   from burnman_cpp.minerals import model_sets, load_dataset, SLB_2024

   models = model_sets.slb2024()
   phases, provenance = load_dataset(models)
   assert len(phases) == 27
   assert len({phase.name for phase in phases}) == len(phases)

.. list-table:: Standard factories
   :header-rows: 1

   * - Factory
     - Collection
   * - ``model_sets.slb2022()``
     - The 22 calibrated SLB2022 HeFESTo solids for chromium-free, all-ferrous bulk.
   * - ``model_sets.slb2022_nonnegative_endmembers()``
     - The same SLB2022 solids with nonnegative endmember amounts in equilibrium.
   * - ``model_sets.slb2024()``
     - Active SLB2024 HeFESTo solids, including iron; no melts or fluids.
   * - ``model_sets.slb2024_nonnegative_endmembers()``
     - Active SLB2024 solids with nonnegative endmember amounts in equilibrium.
   * - ``model_sets.metapelite()``
     - Matched metapelite models, HP dataset 6.2 and PS94 water.
   * - ``model_sets.metabasite("dio")`` or
       ``model_sets.metabasite("aug")``
     - Matched metabasite models with the selected clinopyroxene calibration.
   * - ``model_sets.igneous("G25")``
     - Hydrous igneous models with HP dataset 6.36.
   * - ``model_sets.igneous("W24")``
     - Dry igneous models with HP dataset 6.36.
   * - ``model_sets.hhph2013()``
     - Archived dry NCFMAS solids; no melt or fluid.

Inspect ``models.to_dict()`` for calibration, source, citation, fluid model and
pressure guidance. Guidance does not override an individual equation of state's
domain. Separate factory calls supply independent model objects.

Both SLB2024 model sets count first-site Fe in the high-pressure magnetite
endmember of calcium ferrite (``hmag``) and the magnetite endmember of spinel
(``smag``) as ``Fex``, following HeFESTo's configurational entropy convention.
``Fex`` distinguishes this population from the first-site ``Fe`` in ``fecf``
and ``hc`` for mixing. Both labels refer to ferrous iron.

``metabasite()`` defaults to ``"dio"`` and ``igneous()`` to ``"G25"``. The
metapelite factory uses the Mn-free NCKFMASHTO family. The Mn-bearing and
KFMASH families are available through their individual catalogues.

Loading a catalogue
-------------------

Automatic candidate selection
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Call ``load_dataset`` without ``phase_names`` to load a catalogue's candidate
collection:

.. testcode:: models

   from burnman_cpp.minerals import available_phase_names, load_dataset, SLB_2024

   catalogue = "SLB_2024"
   phases, provenance = load_dataset(catalogue)
   assert phases

``catalogue`` can also be the imported module: ``load_dataset(SLB_2024)``.
The returned ``phases`` list can be passed directly to ``stable_equilibrium``
or ``phase_diagram``; ``provenance`` records the selected names and their order.
``EquilibratedComposite`` and ``calculate_phase_diagram_grid`` also accept the
catalogue module or its name directly.

Automatic selection collapses aliases, keeps ordinary solution models and
omits pure endmembers already represented by those solutions. Relaxed spin
wrappers are excluded because equilibrium determines the spin populations
using the ordinary models. The raw ``SLB_2024`` selection includes unused
lppv; ``model_sets.slb2024()`` supplies the authors' active 27-phase inventory.

Every selectable catalogue entry
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To include every selectable name, including aliases and the solutions' pure
endmembers, supply the full list returned by ``available_phase_names``:

.. testcode:: models

   names = available_phase_names(catalogue)
   all_phases, all_provenance = load_dataset(catalogue, phase_names=names)
   assert len(all_phases) == len(names)

This explicit selection preserves the supplied order and performs no alias or
endmember deduplication. It is useful for inspecting the whole catalogue;
choose a candidate inventory appropriate to equilibrium calculations.
``available_phase_names`` also excludes relaxed wrappers.

Implemented mineral and fluid catalogues
----------------------------------------

All 31 catalogue modules below are available from ``burnman_cpp.minerals``.
Each exposes factories for its individual materials, for example
``SE_2015.hcp_iron()`` or ``DKS_2013_liquids.MgSiO3_liquid()``. A catalogue
can contain endmembers, aliases and alternative solution calibrations; choose
the candidates appropriate to your calculation rather than assuming that every
entry belongs in one equilibrium assemblage.

Holland–Powell endmembers and solution families
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1

   * - Catalogue
     - Models
   * - ``HP_2011_ds62``
     - Holland–Powell endmember dataset 6.2.
   * - ``HGP_2018_ds633``
     - Endmember dataset 6.33, including liquid endmembers.
   * - ``HPx_ds636``
     - Endmember dataset 6.36, used by W24 and G25.
   * - ``mp50NCKFMASHTO``
     - NCKFMASHTO metapelite solutions and melt, using dataset 6.2.
   * - ``mp50MnNCKFMASHTO``
     - Mn-bearing metapelite solutions and melt, using dataset 6.2.
   * - ``mp50KFMASH``
     - KFMASH metapelite solutions and melt, using dataset 6.2.
   * - ``mb50NCKFMASHTO``
     - Metabasite solutions and melt, using dataset 6.2.
   * - ``ig50NCKFMASHTOCr``
     - Earlier hydrous igneous solutions and aqueous fluid, using dataset 6.33.
   * - ``ig50NCKFMASTOCr``
     - Earlier dry igneous solutions, using dataset 6.33.
   * - ``ig51W24``
     - W24 dry igneous solutions and melt, using dataset 6.36.
   * - ``ig51G25``
     - G25 hydrous igneous solutions, melt and aqueous fluid, using dataset 6.36.

Mantle solids and solutions
~~~~~~~~~~~~~~~~~~~~~~~~~~~

SLB2011 plagioclase uses the Ca–Na mixing site and 26 kJ/mol interaction
parameter from the HeFESTo ``inv251010`` calibration.

.. list-table::
   :header-rows: 1

   * - Catalogue
     - Models
   * - ``SLB_2005``
     - Earlier SLB thermoelastic endmember models.
   * - ``SLB_2011``
     - SLB2011 mantle endmembers and solid solutions.
   * - ``SLB_2011_ZSB_2013``
     - SLB2011 and ZSB2013 thermoelastic endmember parameterizations.
   * - ``SLB_2022``
     - SLB2022 mantle endmembers and solid solutions.
   * - ``SLB_2024``
     - SLB2024 endmembers, solid solutions, spin models and metallic iron.
   * - ``SLB_2022_nonnegative_endmembers``
     - SLB2022 models with nonnegative endmember amounts in equilibrium.
   * - ``SLB_2024_nonnegative_endmembers``
     - SLB2024 models with nonnegative endmember amounts in equilibrium.
   * - ``JH_2015``
     - Jennings–Holland mantle solution models and associated endmembers.
   * - ``HHPH_2013``
     - High-pressure endmembers and archived dry NCFMAS solutions.
   * - ``KMFBZ_2017``
     - Bridgmanite and ferropericlase solutions and associated endmembers.
   * - ``Matas_etal_2007``
     - Lower-mantle thermoelastic endmember models.
   * - ``Murakami_2013``
     - Perovskite and oxide thermoelastic endmember models.
   * - ``Murakami_etal_2012``
     - Perovskite and oxide models, including high- and low-spin Fe endmembers.

Silicate and oxide solids and liquids
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1

   * - Catalogue
     - Models
   * - ``DKS_2013_solids``
     - Stishovite, perovskite and periclase.
   * - ``DKS_2013_liquids``
     - MgO–SiO2 liquid compositions.
   * - ``RS_2014_liquids``
     - Magnetic fayalite liquid.

Fluids, iron and core models
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1

   * - Catalogue
     - Models
   * - ``HP_2011_fluids``
     - Water and six gases with Holland–Powell thermal references.
   * - ``Pitzer_Sterner_1994``
     - Pitzer–Sterner water with the Python BurnMan Debye thermal reference.
   * - ``SE_2015``
     - Saxena–Eriksson bcc, fcc, hcp and liquid iron.
   * - ``Sundman_1991``
     - Magnetic bcc and fcc iron.
   * - ``ICL_2018``
     - Seismically derived EPOC outer-core equations of state.
   * - ``other``
     - Additional iron, ferropericlase and ZSB2013 perovskite models.

Some catalogues provide thermoelastic parameterizations without complete
chemical reference data. For example, ``SLB_2005`` lacks reference free
energies, and ``SLB_2011_ZSB_2013`` also lacks chemical formulae. These can be
used for their available elastic and thermal properties; equilibrium candidate
selection additionally requires consistent formulae and energy references.

Fluid thermal references also matter. ``HP_2011_fluids.H2O()`` supplies the
Holland–Powell reference used by the curated metapelite and metabasite sets.
``Pitzer_Sterner_1994.H2O_Pitzer_Sterner()`` uses a different thermal reference;
construct it directly when that reference is required and pass the material
in an explicit phase list.

Selecting models from a dataset
-------------------------------

Supply selected names when you want a particular subset and order:

.. testcode:: models

   assert "olivine" in available_phase_names(SLB_2024)
   phases, provenance = load_dataset(
       SLB_2024, phase_names=["olivine", "wadsleyite", "ringwoodite"]
   )
   assert len(phases) == 3

``phase_names`` cannot override a curated model set; make a custom collection
for that purpose.

User-defined collections
------------------------

Low-level equilibrium and diagram functions accept a list of native materials:

.. testcode:: models

   phases = [SLB_2024.qtz(), SLB_2024.coes(), SLB_2024.st()]
   result = bm.stable_equilibrium(
       {"Si": 1.0, "O": 2.0}, phases, 5.0e9, 1000.0
   )
   assert result.success, result.message

For high-level drivers, a collection can expose ``phases`` and ``to_dict()``;
it need not construct the native ``ModelSet`` class:

.. testcode:: models

   class SilicaModels:
       def __init__(self):
           self.phases = [SLB_2024.qtz(), SLB_2024.coes(), SLB_2024.st()]

       def to_dict(self):
           return {
               "name": "Silica polymorph comparison",
               "dataset": "SLB_2024",
               "phase_names": [phase.name for phase in self.phases],
               "notes": "Only quartz, coesite and stishovite compete.",
           }

   custom = SilicaModels()
   phases, provenance = load_dataset(custom)
   assert len(phases) == 3

Pass ``custom`` to ``EquilibratedComposite`` or ``calculate_phase_diagram_grid``;
pass its phase list to ``stable_equilibrium`` and ``phase_diagram``. These three
phases illustrate selection, not a complete SiO2 phase inventory.

Modifying or defining a model
-----------------------------

Retrieve a mineral parameter record, change it and apply it through
``set_parameters`` so its equation of state and caches are updated consistently:

.. testcode:: models

   original = SLB_2024.forsterite()
   modified = original.copy()
   parameters = modified.params
   parameters.F_0 += 1000.0  # Illustrative perturbation, J/mol.
   modified.set_parameters(parameters)
   modified.set_name("forsterite + 1 kJ/mol")
   original.set_state(1.0e9, 1000.0)
   modified.set_state(1.0e9, 1000.0)
   assert abs(modified.molar_gibbs - original.molar_gibbs - 1000.0) < 1e-5

``bm.Mineral(parameters)`` accepts a parameter dictionary or native record.
You can also define a solution mixing law explicitly:

.. testcode:: models

   mixing = bm.IdealSolution([
       (SLB_2024.forsterite(), "[Mg]2SiO4"),
       (SLB_2024.fayalite(), "[Fe]2SiO4"),
   ])
   solution = bm.Solution(mixing, [0.9, 0.1], name="illustrative ideal olivine")
   solution.set_state(1.0e9, 1000.0)
   assert solution.molar_volume > 0

This illustrative ideal model does not reproduce the published SLB olivine
mixing law. ``SymmetricRegularSolution`` and other native models additionally
support their documented interactions. Consistent formulae, multiplicities,
energy references and interactions are part of defining a thermodynamic
model, not an automatic consequence of combining objects in a list.
Preserve parameter changes and candidate order with your results; see
:doc:`saved_data`.
