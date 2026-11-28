Refining a phase diagram
========================

Decide whether the problem is boundary spacing, missing equilibrium evidence
or insufficient interior property samples. These require different operations.

Refining existing boundaries
----------------------------

.. figure:: _static/figures/refinement.png
   :alt: The same two reaction lines with their original and refined solved points.
   :width: 850px

   Refinement inserts solved points along the existing reactions. It does not
   discover new fields or change the connectivity shown in this window.

.. code-block:: python

   refined = bm.refine_phase_diagram(
       bulk, phases, diagram, resolution=(101, 101)
   )
   bm.save_phase_diagram(refined, "refined.json")

The input can be a native result, saved dictionary or JSON path. Supply the
original bulk and candidates. Without ``settings``, the saved numerical and
EOS-domain policy is reused. The source diagram and original points remain.

Once refinement is finished, :doc:`secondary_phase_labels` can assign consistent
composition branches for use in grids and contours.

``resolution`` subdivides the spans in **plot axis order**, T then P for the
default PT display. It bounds the successive boundary-coordinate spacing;
it is not an equilibrium grid resolution. You can restrict the insertion to
a display window:

.. code-block:: python

   refined = bm.refine_phase_diagram(
       bulk, phases, diagram, resolution=(51, 51),
       region=((1450.0, 1550.0), (12.0, 14.0)),
       temperature_unit="K", pressure_unit="GPa",
   )

Check ``refined.spacing_resolved`` and ``spacing_diagnostics`` separately from
``resolved``. Spacing failures need not invalidate the assemblage identification.
Without ``resolution``, refinement performs a read-only audit without further
equilibrium solves. It does not retrace, repair or relabel the network.

Investigating missing or unresolved fields
------------------------------------------

More boundary points cannot discover a missing field. Increase the discovery
seeds when creating the diagram, or recalculate a local region with new seeds:

.. code-block:: python

   windows = bm.phase_diagram_problem_regions(diagram, pressure_unit="GPa")
   for name, region in windows.items():
       patch = bm.calculate_phase_diagram_patch(
           diagram, phases, region, settings,
           pressure_unit="GPa", resolution=(51, 51),
       )
       if patch.resolved:
           merged, report = bm.merge_phase_diagrams(diagram, patch, phases=phases)
           # Inspect merged diagnostics and report before replacing your checkpoint.

``phase_diagram_field_regions`` can select particular displayed field numbers
instead. Windows use the chosen plot units and axis order. A patch is a fresh
native calculation. Its seam and the merged geometry need inspection; joining
lines alone does not verify equilibrium along the join.

The high-level ``calculate_phase_diagram_grid`` driver accepts ``patch_regions``
and writes patch checkpoints and merge reports. See :doc:`phase_diagrams` for
the meaning of diagnostic records and :doc:`gridding` for interior sampling.
