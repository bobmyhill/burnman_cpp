Tracking solution branches
==========================

Secondary labels distinguish coexisting compositions of one solution model,
such as ``fsp_1 fsp_2``, and follow them into neighbouring fields where only
one instance remains. Assign them after :doc:`refinement` and before evaluating
branch-specific contours. Labelling uses the saved boundary network, requires
no property grid and performs no equilibrium solves.

Before and after
----------------

.. figure:: _static/figures/solution_branch_labels.png
   :alt: The same Na–K feldspar solvus before and after tracking its Na-rich and K-rich branches into single-feldspar fields.
   :width: 1000px

   The Na–K join of ``mp50NCKFMASHTO.pl4tr()`` at 950 K. Ordinary labels
   ``fsp`` and ``2fsp`` become ``fsp_1`` and ``fsp_2``; the boundaries and
   phase-count colours are unchanged.

Here ``fsp_1`` follows the K-rich branch and ``fsp_2`` the Na-rich branch,
including where each occurs alone. Suffixes follow composition continuity,
rather than local solver-copy numbers or fixed compositional cutoffs.

Label once and reuse
--------------------

For a completed diagram containing coexisting feldspars:

.. code-block:: python

   import burnman_cpp as bm

   labelled = bm.label_phase_diagram_solutions(diagram)
   bm.save_phase_diagram(labelled, "labelled.json")
   fig, ax = bm.plot_phase_diagram(labelled, secondary_labels=True)

Retain equilibria on a :doc:`grid <gridding>`, then pass the same labelled
diagram to scalar evaluation and contour extraction:

.. code-block:: python

   equilibria = bm.phase_diagram_grid(
       labelled, phases, "density", resolution=(201, 161), store_solutions=True
   )
   scalar = bm.phase_composition_grid(
       equilibria, phases, "fsp_1", "Na/(Na+Ca+K)", diagram=labelled
   )
   records = bm.phase_diagram_grid_contours(
       scalar, [0.25, 0.5, 0.75], diagram=labelled, phases=phases
   )
   for record in records:
       bm.plot_phase_diagram_contours(
           labelled, record["contours"], ax, value=record["value"]
       )

Use the original candidate models in their original order. An existing retained
grid can also be reused: labels annotate the diagram without changing its
equilibria. ``secondary_labels=True`` computes labels on demand for a plot;
retaining ``labelled`` explicitly makes them available to later calculations.
See :doc:`contours/phase_compositions` for site and endmember expressions.

Continuity and ambiguity
------------------------

Matching uses original endmember coefficients from saved interior and
field-side boundary equilibria, including signed coefficients. It assigns
coexisting instances one-to-one, follows their changing compositions through
each field, and joins tracks with shared boundary evidence. A disappearing
phase contributes only on the side where that branch is present.

Two coexisting instances must retain distinct labels. Sparse observations,
disconnected fields or critical coalescence can leave continuity ambiguous;
inspect ``labelled["secondary_phase_labels"]["diagnostics"]``. Suffixes identify
composition branches, not formal mineral species. The saved annotations include
composition summaries and are invalidated when the source diagram changes.
