Bulk-composition sections
=========================

P–X, T–X, S–X and V–X sections vary the bulk between two endpoint inventories.
X is a dimensionless bulk coordinate, not a mineral site or endmember fraction.

.. figure:: ../_static/figures/composition_section.png
   :alt: Full Mg2SiO4–Fe2SiO4 P–X diagram showing olivine, wadsleyite, ringwoodite and coexistence fields.
   :width: 760px

   The full olivine-polymorph P–X section from Mg2SiO4 to Fe2SiO4 at 1673 K,
   using SLB2011 olivine (ol), wadsleyite (wa) and ringwoodite (ri).
   X is the bulk Fe/(Mg+Fe) molar ratio. Labels name the assemblages;
   colours show the number of coexisting phases.

.. code-block:: python

   import burnman_cpp as bm
   from burnman_cpp.minerals import SLB_2011

   phases = [
       SLB_2011.mg_fe_olivine(),
       SLB_2011.mg_fe_wadsleyite(),
       SLB_2011.mg_fe_ringwoodite(),
   ]
   settings = bm.PhaseDiagramSettings()
   settings.pressure_seeds = settings.composition_seeds = 5
   settings.max_phase_instances = 1
   start = {"Mg": 2.0, "Si": 1.0, "O": 4.0}
   end = {"Fe": 2.0, "Si": 1.0, "O": 4.0}
   diagram = bm.phase_diagram(
       start, phases, diagram="PX", composition_end=end,
       composition_range=(0.0, 1.0), pressure_range=(0.0, 20.0e9),
       temperature=1673.0, settings=settings,
   )
   fig, ax = bm.plot_phase_diagram(
       diagram, pressure_unit="GPa", composition_label="X_Fe = Fe/(Mg+Fe)",
       phase_aliases={phase.name: name for phase, name in zip(phases, ("ol", "wa", "ri"))},
   )

The bulk is ``(1 - X) * start + X * end`` without normalization. If endpoint
totals differ, the supplied amount scale varies too. PX fixes T; TX fixes P;
SX and VX also require an unplotted thermodynamic coordinate to be fixed.
Entropy and volume coordinates remain extensive totals.

The same :doc:`../refinement`, :doc:`../gridding` and :doc:`../contours/index`
tools apply with the matching native axes. Natural-potential processing does
not apply to changing-bulk X sections.
