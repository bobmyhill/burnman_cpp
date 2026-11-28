Numerical settings and diagnostics
==================================

The task guides cover :doc:`plotting/thermodynamic_sections`,
:doc:`plotting/composition_sections`, :doc:`refinement` and :doc:`gridding`.
This page collects the settings and status conventions used by all of them.

Choosing numerical controls
---------------------------

``PhaseDiagramSettings.to_dict()`` lists all current controls.
``PhaseDiagramSettings.from_dict()`` accepts a partial configuration and rejects
unknown option names. Save the numerical settings with each calculation.

.. list-table:: Controls act at different stages
   :header-rows: 1

   * - Stage
     - Relevant choices
   * - Initial discovery
     - Coordinate seed counts, ``minimization_starts``, ``max_phase_instances``.
   * - Reaction tracing
     - ``step``, ``min_step``, ``max_trace_steps`` and recovery limits.
   * - Numerical acceptance
     - Affinity, mass-balance, phase-amount, composition and node tolerances.
   * - Model-domain policy
     - ``exclude_invalid_eos``, ``required_eos_phases``, ``required_thermal_phases``.
   * - Boundary refinement
     - ``refine_phase_diagram`` resolution and optional region.
   * - Interior sampling
     - ``phase_diagram_grid`` resolution or explicit coordinate arrays.

Tracing steps and node distances are scaled by the diagram domain. Physical
error criteria retain their documented units; they are not interchangeable
with geometric tolerances. Denser seeds, finer boundary spacing and denser
property grids resolve different sources of uncertainty.

Model and parameter uncertainty
-------------------------------

Numerical resolution does not quantify uncertainty in thermodynamic parameters
or model choice. To sample parameter uncertainty, change the model parameters
and recalculate equilibrium for each draw, preserving shared parameters across
all related phase competitions and compositions. Independently perturbing
already calculated boundaries does not preserve those relationships.

State the parameter distribution and covariance assumptions. When measuring
coexistence widths, distinguish an absent field in a resolved calculation
(zero width), a failed calculation (missing width) and an interval cut off by
the pressure window (a censored width). Parameter-sampling frequencies depend
on those assumptions; they are not a recovered posterior from the original
thermodynamic inversion.

Interpreting diagnostics
------------------------

``resolved`` means that the implemented blocking checks have no outstanding
messages. Finite discovery sampling cannot certify that all disconnected
stability fields have been found. Polygon geometry can also have provisional,
open or unresolved interiors. Inspect those flags before interpreting a field.

``spacing_resolved`` records boundary-spacing checks separately.
``coordinate_diagnostics`` report precision limits without automatically
invalidating the assemblage. Saved diagnostics are category/message records,
with optional entity or grid-point ownership; native message views provide
readable text.

``thermodynamic_validation`` describes the scope of energy/derivative checks
and the number of checked and skipped pairs and remaining violations.
``scope="not_checked"`` is explicit; a zero violation count alone is not a
stability certificate. EOS-domain exclusions are distinct from numerical
failures and are not silently filled with invented equilibria.

Saved boundary sides
--------------------

Every reaction boundary stores two ``limiting_curves``, associated with
``side_a`` and ``side_b``. These retain field-specific amounts, compositions
and physical coordinates. When following a line in native coordinate order,
``side_a`` is on the right and ``side_b`` on the left. Contouring chooses the
side belonging to the field, rather than always choosing the geometric right.

At an internal solution replacement, adjacent fields can have the same phase
names but different compositions. Separate limiting curves preserve that jump.
At S/V transitions, the two limiting coordinates need not coincide. Failed
limits remain marked unsuccessful. Current phase-diagram files use schema 6;
older schemas are rejected rather than reconstructed during contouring.

