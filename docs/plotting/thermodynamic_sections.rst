Thermodynamic phase diagrams
============================

A phase diagram combines candidate discovery and traced reaction boundaries.
The network defines filled fields and phase labels, independently of a
regular property grid.

.. figure:: ../_static/figures/pt_diagram.png
   :alt: Olivine, wadsleyite and ringwoodite fields with narrow coexistence bands.
   :width: 680px

   P–T fields for the tutorial's three candidate solutions. Default colours
   indicate the number of phases; labels identify olivine (ol), wadsleyite
   (wa), ringwoodite (ri) and their coexistence fields.

Calculate and plot
------------------

.. code-block:: python

   diagram = bm.phase_diagram(
       bulk, phases, (10.0e9, 24.0e9), (1300.0, 1700.0), settings
   )
   fig, ax = bm.plot_phase_diagram(
       diagram, pressure_unit="GPa", temperature_unit="K",
       phase_aliases={phase.name: name for phase, name in zip(phases, ("ol", "wa", "ri"))},
       label_key_path="assemblages.md",
   )

The :doc:`../tutorial` defines ``bulk``, ``phases`` and ``settings``. Inspect
resolution and diagnostics before interpreting the fields; plotting performs
no equilibrium solves.

Other thermodynamic sections
----------------------------

The low-level interface supports PT, PS, PV, TS, TV and SV. Supply the plotted
ranges, and physical P/T search bounds for unplotted coordinates:

.. code-block:: python

   reference = bm.stable_equilibrium(bulk, phases, 14.0e9, 1500.0)
   if not reference.success:
       raise RuntimeError(reference.message)
   diagram_ps = bm.phase_diagram(
       bulk, phases, diagram="PS", pressure_range=(12.0e9, 16.0e9),
       entropy_range=(reference.entropy - 5, reference.entropy + 5),
       temperature_range=(1000.0, 2000.0), settings=settings,
   )
   fig, ax = bm.plot_phase_diagram(diagram_ps, pressure_unit="GPa")

S and V are totals on the supplied bulk scale. The high-level
``calculate_phase_diagram_grid`` driver can instead convert P–T corner
conditions to the requested coordinates and save its checkpoints.

Four sections for a forsterite bulk
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. figure:: ../_static/figures/forsterite_sections.png
   :alt: PT, PS, density–T and density–S phase diagrams for an Mg2SiO4 bulk, with assemblage labels and a shared phase-count colour scale.
   :width: 900px

   One mole of Mg2SiO4 in four coordinate systems, using SLB2011 periclase
   (per), bridgmanite (bdg), akimotoite (aki) and ringwoodite (rw). The lower
   panels calculate TV and SV sections and display density in place of V.
   All four panels share the same number-of-phases colour scale.

A reaction line in PT can occupy a coexistence region when S or V is
specified: phase amounts accommodate the extensive coordinate. The forsterite
bulk here denotes the composition; the four candidates above represent its
high-pressure assemblages.

The following recipe calculates all four boundary networks. The volume ranges
correspond to densities of 4500–3600 kg/m³ for this fixed bulk:

.. code-block:: python

   from burnman_cpp.minerals import SLB_2011

   fo_bulk = bm.Composition({"Mg2SiO4": 1.0}, "molar")
   fo_phases = [
       SLB_2011.periclase(), SLB_2011.mg_perovskite(),
       SLB_2011.mg_akimotoite(), SLB_2011.mg_ringwoodite(),
   ]
   aliases = dict(zip((p.name for p in fo_phases), ("per", "bdg", "aki", "rw")))
   mass = sum(fo_bulk.mass_composition.values())
   entropy_scale = sum(fo_bulk.atomic_composition.values()) * bm.constants.gas_constant
   entropy_range = (5.2 * entropy_scale, 5.8 * entropy_scale)
   volume_range = (mass / 4500, mass / 3600)
   domains = {
       "PT": dict(pressure_range=(23.2e9, 23.9e9), temperature_range=(1400, 1700)),
       "PS": dict(pressure_range=(23.2e9, 23.9e9), entropy_range=entropy_range,
                  temperature_range=(500, 3000)),
       "TV": dict(temperature_range=(1400, 1700), volume_range=volume_range,
                  pressure_range=(0, 100e9)),
       "SV": dict(entropy_range=entropy_range, volume_range=volume_range,
                  pressure_range=(0, 100e9), temperature_range=(500, 3000)),
   }
   settings = bm.PhaseDiagramSettings()
   settings.pressure_seeds = settings.temperature_seeds = 9
   settings.entropy_seeds = settings.volume_seeds = 9
   settings.max_phase_instances = 1
   sections = {
       name: bm.phase_diagram(
           fo_bulk.atomic_composition, fo_phases, diagram=name,
           settings=settings, **domain,
       )
       for name, domain in domains.items()
   }
   for name, result in sections.items():
       fig, ax = bm.plot_phase_diagram(
           result, pressure_unit="GPa", entropy_unit="kB/atom",
           volume_unit="kg/m3", swap_axes=name in ("TV", "SV"),
           phase_aliases=aliases,
       )

``volume_unit="kg/m3"`` converts the displayed volume coordinate to
``mass / volume``; it does not change the native TV or SV calculation.
``entropy_unit="kB/atom"`` displays total entropy divided by the bulk atom
amount and the gas constant. For the contour overlays, see
:doc:`../contours/thermodynamic` and the forsterite source in :doc:`../examples`.

Composition section: the full olivine-polymorph diagram
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Changing the bulk introduces an X coordinate as well. This P–X example spans
the full Mg2SiO4–Fe2SiO4 range at fixed temperature:

.. figure:: ../_static/figures/composition_section.png
   :alt: Complete SLB2011 olivine-polymorph P–X diagram from Mg2SiO4 to Fe2SiO4 at 1673 K.
   :width: 760px

   Olivine (ol), wadsleyite (wa) and ringwoodite (ri), including their
   coexistence fields, over 0–20 GPa and X_Fe = 0–1.

Here X_Fe is the bulk Fe/(Mg+Fe) molar ratio. The full calculation and the
other composition-section choices are in :doc:`composition_sections`.

Display choices
---------------

The second native coordinate is horizontal by default: T in PT, S in PS.
``swap_axes=True`` reverses this order. Units follow the physical coordinate:
options include ``pressure_unit="kbar"``, ``temperature_unit="C"``,
``entropy_unit="kB/atom"`` and ``volume_unit="kg/m3"``. The last displays
density using bulk mass divided by total volume.

The default colouring and colourbar show integer phase counts.
``assemblage_colors`` optionally maps tuples of model names to custom colours;
``phase_aliases`` changes labels. ``secondary_labels=True`` follows composition branches.
Numbered fields are listed in the assemblage key. Exclusions are hatched;
provisional labels and unresolved geometry remain identifiable.

Next: :doc:`../refinement`, :doc:`property_maps`, or :doc:`../contours/index`.
