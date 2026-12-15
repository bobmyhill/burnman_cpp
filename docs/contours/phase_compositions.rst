Phase-composition contours
==========================

Use ``phase_composition_grid`` to evaluate site occupancies, elemental ratios
or original endmember coefficients. A phase must be present for its chemical
composition to be defined.

Site fraction or normalized ratio?
----------------------------------

Choose the quantity before selecting contour levels. For SLB2024 cf's first
(A) site:

.. list-table:: Site-composition expressions
   :header-rows: 1

   * - Quantity
     - Expression
   * - Mg fraction of all occupants on the site
     - ``Mg_A``
   * - Mg relative to Mg + Fe on that site
     - ``Mg_A/(Mg_A+Fe_A)``

The same identifiers apply to olivine in :doc:`../tutorial`:

.. code-block:: python

   phase_name = phases[0].name  # Olivine in the tutorial.
   scalar = bm.phase_composition_grid(
       equilibria, phases, phase_name, "Mg_A"
   )
   records = bm.phase_diagram_grid_contours(
       scalar, [0.905, 0.910, 0.915], diagram=diagram, phases=phases
   )

``Mg_A`` is Mg's fractional occupancy among all A-site occupants.
``Mg_A/(Mg_A+Fe_A)`` instead normalizes to Mg and Fe on that site.
They coincide only if no other species occupies the site. Site names are
model-specific: inspect ``phase.solution_model.site_names``. Metapelite garnet
uses ``Mgx_A`` and ``Fex_A``. SLB2024 calcium ferrite and spinel split
first-site ferrous iron between ``Fe_A`` and ``Fex_A``. For these phases, use
``Mg_A/(Mg_A+Fe_A+Fex_A)`` to normalize Mg to Mg plus all ferrous iron on site A.

.. figure:: ../_static/figures/site_composition_contours.png
   :alt: Three Mg occupancy contours on olivine site A in the coexistence field.
   :width: 680px

   Mg occupancy on olivine site A in the same coexistence field. Values above
   the bulk Mg/(Mg+Fe) of 0.9 reflect equilibrium partitioning between phases.

Elements and endmembers
-----------------------

``Mg/(Mg+Fe)`` uses elemental atom counts per formula unit, including all Fe
oxidation states. An explicitly named site species can distinguish ferrous
and ferric iron. Original endmember coefficients use ``X_<endmember_name>``
where that name is a valid identifier. Inspect ``phase.endmember_names``.
These coefficients can be signed for models whose original basis requires it;
they are not always nonnegative fractions of independent mineral species.

Numbers, parentheses, unary signs and ``+``, ``-``, ``*``, ``/`` are supported.
Calls, indexing and attribute access are not expression syntax. Undefined
arithmetic and absent phases are masked, while valid equilibrium metadata is
preserved.
Unknown names produce an error listing the available symbols. Site fractions
are not atom counts: multiply by the site multiplicity explicitly when needed.

Choosing a coexisting branch
----------------------------

Chemical expressions require a choice when a solution has multiple copies.
``instance=2`` or an exact name such as ``"fsp #2"`` selects its local solver
copy. To follow a composition across fields and changing copy IDs, use a
secondary label with the matching diagram:

.. code-block:: python

   labelled = bm.label_phase_diagram_solutions(diagram)
   scalar = bm.phase_composition_grid(
       equilibria, phases, "cf_1", "Mg_A", diagram=labelled
   )
   records = bm.phase_diagram_grid_contours(
       scalar, [0.25, 0.5, 0.75], diagram=labelled, phases=phases
   )

This recipe requires a collection and diagram containing labelled cf branches,
such as the pyrolite calculation. ``cf_1`` selects the branch; ``_A`` in
``Mg_A`` selects the site. Tracking follows composition continuity, including
through a critical endpoint when the evidence supports that connection.
Perform :doc:`../secondary_phase_labels` after refinement and before evaluating
these expressions. Pass its returned diagram to extraction as well as scalar
evaluation; it also records ambiguity diagnostics.

At replacement lines, extraction uses the field's saved limiting curve.
It does not take compositions from a fixed geometric side or interpolate a
single scalar across a discontinuous composition jump. Boundary refinement
and interior sampling both matter for thin fields.
