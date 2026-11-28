Gridding a phase diagram
========================

A grid adds interior equilibria to a completed boundary network. Retain those
equilibria when you want to reuse them for properties, phase proportions,
compositions, contours or reconstructed assemblages.

.. figure:: _static/figures/property_map.png
   :alt: A density map illustrates interior grid sampling and separate phase boundaries.
   :width: 680px

   A 201 × 161 PT grid. Its rectangular sampling is independent of the number
   of solved points along the overlaid reaction lines.

Choose coordinates and resolution
---------------------------------

.. code-block:: python

   equilibria = bm.phase_diagram_grid(
       diagram, phases, "density", resolution=(201, 161),
       store_solutions=True, relaxed=False,
   )

Native ``resolution=(nx, ny)`` follows the calculation axes, P then T for PT.
Arrays have shape ``(ny, nx)``. This differs from the default displayed T–P
axis order used by boundary refinement. Supply ``x=`` and ``y=`` increasing
arrays for nonuniform sampling instead of ``resolution``.

Choose the initial property names from ``bm.thermodynamic_property_names()``.
``store_solutions=True`` preserves accepted amounts, compositions, active bases
and physical P/T even in non-PT sections. A property failure need not discard
the equilibrium. ``equilibrium_success`` and ``success`` therefore have
different meanings; inspect both masks and their diagnostics.

Reuse the equilibria
--------------------

.. code-block:: python

   additional = bm.evaluate_property_grid(
       equilibria, phases, ["entropy", "thermal_expansivity"], relaxed=True
   )
   scalar = bm.phase_diagram_property_grid(
       equilibria, phases, "p_wave_velocity / 1000"
   )
   saved = equilibria.solution_at(0, 0)
   if saved is not None:
       assemblage = bm.reconstruct_assemblage(saved, phases=phases)

These operations reuse the retained snapshots without equilibrium solves.
Response, selection and unit-conversion options are in :doc:`properties`.
Scalar grids contain values rather than another copy of every equilibrium.

Save, reload or use chunks
--------------------------

.. code-block:: python

   bm.save_property_grid(equilibria, "equilibria.json.gz")
   equilibria = bm.load_property_grid("equilibria.json.gz", phases=phases)

Use the same original candidates and order. Preserve custom model definitions
and parameter changes separately, as described in :doc:`saved_data`.

``phase_diagram_grid_chunks`` yields ``(rows, columns, grid)`` batches bounded
by ``chunk_size``; process each batch rather than collecting the iterator.
The high-level ``calculate_phase_diagram_grid(..., make_grid=True)`` driver
saves a journalled manifest and compressed batches, runs the reverse retry
pass and audits the settled neighbours. Load a completed manifest with
``load_property_grid_chunks``. The expression and contour tools also accept
completed manifests and directories.

A complete manifest means the batches were written, not that every node
succeeded. Exclusions remain masked. Gridding uses the assigned phase fields,
nearby alternatives when necessary and energy/derivative consistency checks;
it is not a replacement for adequate assemblage discovery. Interpret its
``thermodynamic_validation`` scope with :doc:`phase_diagrams`.

Compare relaxed and unrelaxed responses in :doc:`plotting/property_maps`, or
add :doc:`contours/index`. For branch-specific contours, use the diagram from
:doc:`secondary_phase_labels`; an existing retained grid can be reused.
