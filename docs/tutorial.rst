Tutorial: Calculate, interrogate, plot and contour phase diagram
================================================================

This small calculation follows the olivine, wadsleyite and ringwoodite
solutions at a fixed Mg–Fe silicate bulk. Only those three models compete;
the candidate list defines the physical scope of the calculation.
Each Python block below runs in sequence. The documentation's doctest build
executes these blocks against the native extension.

Select candidates and bulk composition
--------------------------------------

.. testcode:: tutorial

   import numpy as np
   import burnman_cpp as bm
   from burnman_cpp.minerals import SLB_2024

   phases = [
       SLB_2024.olivine(),
       SLB_2024.wadsleyite(),
       SLB_2024.ringwoodite(),
   ]
   bulk = {"Mg": 1.8, "Fe": 0.2, "Si": 1.0, "O": 4.0}
   settings = bm.PhaseDiagramSettings()
   settings.pressure_seeds = settings.temperature_seeds = 5

Discover a stable assemblage
----------------------------

.. testcode:: tutorial

   state = bm.stable_equilibrium(bulk, phases, 14.0e9, 1500.0, settings)
   assert state.success, state.message
   assert state.mass_balance_error <= settings.mass_balance_tolerance

``state.phases`` contains each phase's candidate index, mole amount and
composition in its original endmember basis. Competing phases can enter the
assemblage; this is different from equilibrating a prescribed assemblage.

Calculate the phase-boundary network
------------------------------------

.. testcode:: tutorial

   diagram = bm.phase_diagram(
       bulk, phases, (10.0e9, 24.0e9), (1300.0, 1700.0), settings
   )
   assert diagram.resolved, diagram.diagnostics
   geometry = bm.phase_diagram_field_polygons(diagram)
   assert geometry.polygons

Discovery seeds propose assemblages; continuation traces their reactions.
Closed polygons define the displayed fields. A resolved result has passed
the implemented checks, but finite discovery seeds cannot prove that every
disconnected field was found. See :doc:`refinement` for refinement and
local recalculation.

For solutions with coexisting compositions, assign
:doc:`secondary_phase_labels` after refinement. Pass the returned labelled
diagram to later branch-specific scalar and contour calculations. This
three-polymorph tutorial does not require branch labels.

Retain equilibria on a grid
---------------------------

.. testcode:: tutorial

   equilibria = bm.phase_diagram_grid(
       diagram, phases, "density", resolution=(9, 7), store_solutions=True
   )
   assert equilibria.has_solutions
   assert equilibria.equilibrium_success.any()
   assert equilibria.values["density"].shape == (7, 9)

``equilibrium_success`` describes the accepted equilibria. ``success`` also
requires the requested properties to be defined. A failed elastic response,
for example, need not discard a valid saved equilibrium. The small grid here
keeps the tutorial quick; contour accuracy depends on sampling density.

Evaluate compositions and phase proportions
-------------------------------------------

The site identifiers come from the solution model. Olivine's ``Mg_A`` is the
Mg fractional occupancy on its A site, not a phase proportion:

.. testcode:: tutorial

   assert "Mg_A" in phases[0].solution_model.site_names
   composition = bm.phase_composition_grid(
       equilibria, phases, phases[0].name, "Mg_A"
   )
   mode = bm.phase_composition_grid(
       equilibria, phases, phases[0].name, "volume_fraction"
   )
   density = bm.phase_diagram_property_grid(
       equilibria, phases, "density / 1000"
   )
   assert composition.equilibrium_solves == mode.equilibrium_solves == 0
   assert density.equilibrium_solves == 0

All three reuse the retained equilibria. The density expression converts
kg/m³ to g/cm³. A chemical composition is undefined where the phase is absent;
its volume fraction is zero there. Continue with :doc:`contours/phase_compositions`
for chemical ratios and endmembers, :doc:`contours/phase_proportions` for
reference-state volumes, and :doc:`contours/thermodynamic` for phase filters.

.. figure:: _static/figures/property_map.png
   :alt: Density on the same small three-candidate silicate calculation.
   :width: 640px

   A denser version of this tutorial grid, with the independent boundary
   network overlaid. The figure recipes use the same bulk and candidates.

Extract and draw contours
-------------------------

.. testcode:: tutorial

   records = bm.phase_diagram_grid_contours(
       density, [3.4, 3.6, 3.8], diagram=diagram, phases=phases
   )
   assert all(record["contours"]["equilibrium_solves"] == 0 for record in records)

The original candidate models allow the contour evaluator to use the saved
limiting states on the correct side of each reaction. Interpolation stays
within each phase field and respects internal compositional discontinuities.

.. code-block:: python

   fig, ax = bm.plot_phase_diagram(diagram, pressure_unit="GPa")
   for record in records:
       bm.plot_phase_diagram_contours(
           diagram, record["contours"], ax, value=record["value"]
       )
   fig.savefig("density_contours.png", dpi=200)

Save and reload the expensive calculation
-----------------------------------------

.. code-block:: python

   bm.save_phase_diagram(diagram, "diagram.json")
   bm.save_property_grid(equilibria, "equilibria.json.gz")

   diagram = bm.load_phase_diagram("diagram.json")
   equilibria = bm.load_property_grid("equilibria.json.gz", phases=phases)

Saved equilibria retain active solution bases and coexisting copies. Supply
the same original candidate models in the same order when replaying them;
the files store equilibrium data rather than complete thermodynamic model
definitions. New scalar grids and contour lines can then be calculated
without repeating phase discovery or equilibrium solves.
