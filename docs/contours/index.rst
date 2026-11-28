Adding contours
===============

Every kind of contour uses the same three steps: evaluate one scalar on
retained equilibria, extract field-clipped lines, and plot them. A new choice
of scalar or level does not require another equilibrium calculation.

For coexisting copies of one solution, :doc:`../secondary_phase_labels` comes
first. Use that labelled diagram for both composition evaluation and line
extraction so each contour follows the intended branch across fields.

Common workflow
---------------

Use ``diagram``, the original ``phases`` and ``equilibria`` from
:doc:`../tutorial` or load them as described in :doc:`../gridding`:

.. code-block:: python

   scalar = bm.phase_diagram_property_grid(
       equilibria, phases, "density / 1000"
   )
   records = bm.phase_diagram_grid_contours(
       scalar, [3.4, 3.6, 3.8], diagram=diagram, phases=phases
   )
   fig, ax = bm.plot_phase_diagram(diagram, pressure_unit="GPa")
   for record in records:
       bm.plot_phase_diagram_contours(
           diagram, record["contours"], ax,
           value=record["value"], label_format=".2f", color="crimson",
       )

``phase_diagram_property_grid`` evaluates material properties.
``phase_composition_grid`` evaluates site/element/endmember expressions and
phase proportions. Both return the single scalar grid accepted by
``phase_diagram_grid_contours`` (also called ``phase_composition_contours``).
Levels use the evaluated expression's units.

.. toctree::
   :maxdepth: 1

   thermodynamic
   elastic
   phase_proportions
   phase_compositions
   oxygen_fugacity

Edges, gaps and labels
----------------------

Supply the original candidates through ``phases=`` so extraction can evaluate
saved interior and field-side boundary states with the same expression. Lines
are interpolated separately inside each field and clipped to its boundary and
holes. Internal replacements retain their separate limiting compositions.

Boundary observations take precedence over coincident grid nodes. Where a
boundary vertex has no saved value, extraction uses a local affine estimate
from that field's other observations. Each field needs enough independent
samples to define its piecewise linear interpolant. No boundary state is
solved or rebalanced during contour extraction; unverified limits are omitted.
See :doc:`../phase_diagrams` for the saved limiting-curve conventions.

Invalid nodes mask neighbouring triangles. Missing phase compositions stay
undefined, whereas phase volume fractions are zero when the phase is absent.
Sparse sampling can still miss a narrow feature. Improve boundary sampling
with :doc:`../refinement` and interior sampling with :doc:`../gridding`.
An unrelated saved property's failure does not discard a valid equilibrium
composition; equilibrium and property masks remain separate.

For plotting, set colour, style, width and ``label_format`` explicitly as needed.
``label_placement="single"`` chooses one long segment;
``"coexistence"`` prefers a field with more coexisting phases.
``variable="P"`` (or T/S/V/X) converts an SI target label to the panel's units;
omit ``variable`` when levels are already scaled by the expression.

Use :doc:`thermodynamic` for property expressions and phase filters,
:doc:`phase_compositions` for chemical expressions, and :doc:`oxygen_fugacity`
for comparisons of chemical potentials between compositions.
