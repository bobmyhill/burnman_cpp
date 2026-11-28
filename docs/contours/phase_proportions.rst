Phase-proportion contours
=========================

Use ``phase_composition_grid`` with a volume-fraction expression:

.. list-table:: Volume-fraction expressions
   :header-rows: 1

   * - Quantity
     - Expression
   * - Phase volume fraction at the saved P–T
     - ``volume_fraction``
   * - Phase volume fraction at 1 bar and 298.15 K, with frozen amounts
       and compositions
     - ``standard_volume_fraction``

.. code-block:: python

   mode = bm.phase_composition_grid(
       equilibria, phases, phases[0].name, "volume_fraction"
   )
   records = bm.phase_diagram_grid_contours(
       mode, [0.25, 0.50, 0.75], diagram=diagram, phases=phases
   )

Here the first candidate can be olivine from :doc:`../tutorial`. In a
coexistence field its amount varies continuously; absent olivine has zero
volume fraction.

.. figure:: ../_static/figures/phase_proportion_contours.png
   :alt: Olivine volume fractions of 0.25, 0.50 and 0.75 in its coexistence field.
   :width: 680px

   Olivine volume fractions in the olivine–wadsleyite coexistence field.
   The view is restricted to 12–14 GPa to resolve the narrow interval.

Reference state and denominator
-------------------------------

``volume_fraction`` is the selected phase's volume divided by the total
assemblage volume at the saved P and T. ``standard_volume_fraction`` evaluates
all phase volumes at 1 bar and 298.15 K while freezing the saved amounts and
compositions. Multiply by 100 for volume percent and choose levels accordingly.

.. code-block:: python

   mode = bm.phase_composition_grid(
       equilibria, phases, "bi", "100 * standard_volume_fraction",
       exclude_phases=("melt", "H2O"),
   )

This second recipe assumes a matching collection containing biotite, melt and
H2O. Exclusions remove all copies of named candidates from the denominator;
the numerator's phase must remain included. A model outside its reference-state
EOS domain produces a masked value. Excluding a fluid may therefore be needed
for a physically defined standard-state solid normalization.

Coexisting copies and other amount bases
----------------------------------------

An unnumbered candidate name sums its coexisting copies in a volume-fraction
expression. ``instance=2`` selects a local solver copy; a secondary label such
as ``cf_1`` with ``diagram=`` follows a tracked composition branch. The
expression and denominator choices are saved and reused for boundary values.

Along paths, ``EquilibriumPath.fractions`` and :doc:`../plotting/mode_boxes`
support atomic, molar, mass and volume bases. The saved-grid contour expressions
above select volume fractions; other amount bases are different quantities.
