Saved data and reproducibility
==============================

Preserve the scientific inputs as well as the sampled outputs. Equilibrium
files do not serialize arbitrary mineral and solution model implementations.

.. list-table:: Result types
   :header-rows: 1

   * - Result
     - Saved information
     - Helpers
   * - Phase diagram
     - Bulk endpoints, settings, samples, boundary limits, nodes and diagnostics.
     - ``save_phase_diagram``, ``load_phase_diagram``
   * - Equilibrium grid
     - Coordinates, masks, property values and optional retained solutions.
     - ``save_property_grid``, ``load_property_grid``
   * - Chunk manifest
     - Full axes, batch locations, progress and final audit records.
     - ``load_property_grid_chunks``
   * - Scalar grid and contours
     - Evaluated expression/selection and interpolated line geometry.
     - Grid save helpers and JSON-ready contour records.
   * - Potential grid
     - Natural coordinates, potential values, derivatives and masks.
     - ``save_potential_grid``, ``load_potential_grid`` (NPZ).

Keep dataset versions, candidate names and order, custom parameters, supplied
bulk scale and response/averaging choices with the files. Pass the same original
candidate models when replaying retained states, even if the output property
selects only some of them. ``ModelSet.to_dict()`` records calibration provenance;
it is not a complete serialization of every custom material parameter.

Native data use SI units and native calculation axes. Display units belong
to plots. A PT grid is indexed ``(T, P)``; natural-potential processing can
transpose TV and SV arrays into V,T and V,S order. Preserve coordinate metadata
instead of guessing orientation from a plot.

Current phase diagrams use schema 6 and property grids use schema 2.
The loader rejects unsupported schemas. Empty or unsuccessful boundary limits
remain explicit rather than being reconstructed during plotting. Check
equilibrium masks, property masks, exclusions and audit scope separately;
writing all batches does not imply that every node succeeded.

The two-dimensional :doc:`gridding` and :doc:`potential_grids` guides describe
the processing stages. Infilled and smoothed values are estimates, not new
equilibrium observations. Keep their raw inputs and processing reports.

Restore an individual assemblage
--------------------------------

Retained equilibria preserve P–T, total moles, phase amounts, coexisting copies
and active endmember bases. Restore an independent native assemblage to
interrogate those quantities without solving again:

.. code-block:: python

   import burnman_cpp as bm

   grid = bm.load_property_grid("equilibria.json.gz", phases=phases)
   saved = grid.solution_at(0, 0)
   if saved is not None:
       assemblage = bm.reconstruct_assemblage(saved)
       density = assemblage.density

Newly calculated grids bind their original models automatically. When loading
files, provide ``phases=`` to ``load_property_grid`` or
``load_property_grid_chunks``. Existing grids can use ``grid.bind_phases(phases)``;
individual snapshots can instead pass ``phases=`` to ``reconstruct_assemblage``.
Candidate names and order must match the saved calculation.

Each reconstruction owns its material copies, including reduced solution
bases; a pure endmember face can be restored as a mineral. Elastic averaging
defaults to VRH and accepts an ``averaging_scheme`` override. Examples of
further interrogation are in :doc:`contours/oxygen_fugacity`.
