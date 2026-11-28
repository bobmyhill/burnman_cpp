Equilibrium paths and mineral modes
===================================

Calculate a path
----------------

``calculate_equilibrium_path`` discovers candidate-phase equilibria along a
straight path in any two of P, T, total S and total V. It reuses accepted
neighbours as starting guesses while checking competing phases and local
stability. A phase diagram is not required.

.. code-block:: python

   import burnman_cpp as bm
   from burnman_cpp.minerals import SLB_2024

   phases = [SLB_2024.qtz(), SLB_2024.coes(), SLB_2024.st()]
   bulk = {"Si": 1.0, "O": 2.0}
   reference = bm.stable_equilibrium(bulk, phases, 1.0e9, 1000.0)
   if not reference.success:
       raise RuntimeError(reference.message)

   path = bm.calculate_equilibrium_path(
       bulk, phases,
       {"P": 1.0e9, "S": reference.entropy},
       {"P": 20.0e9, "S": reference.entropy},
       n_points=21, temperature_range=(500.0, 3000.0),
       properties=("density",),
   )
   pressure = path.coordinates("P")
   temperature = path.coordinates("T")
   atomic_modes = path.fractions("atomic")
   mass_modes = path.fractions("mass")
   volume_modes = path.fractions("volume")

The endpoints specify the same two coordinates; either or both can vary.
``sample_equilibrium_path`` instead accepts explicitly sampled coordinate
arrays. Pressure and temperature search ranges guide inverse S/V solves.

Amounts and missing states
--------------------------

``molar_amounts``, ``atomic_amounts``, ``mass_amounts`` and ``volume_amounts`` have shape
``(number_of_points, number_of_candidates)``. Coexisting copies of a candidate
are summed for these mode arrays; the original states retain each composition
separately. Atomic fractions weight each formula-unit mole by its atom count,
so they are independent of an arbitrary formula-unit convention. Mass amounts
are in kg, and volume amounts in m³ at the solved P and T, on the supplied
bulk scale. Each solution copy contributes its own equilibrated molar mass
and volume. ``path.fractions(basis)`` normalizes the selected amounts over the
whole assemblage, with ``basis`` set to ``"atomic"``, ``"molar"``, ``"mass"``
or ``"volume"``. These choices reuse the solved path without additional solves.

``path.success`` identifies accepted states within the model domain.
Failed states retain diagnostics and NaN modes; property failures are
reported separately. Plotting and downstream processing should respect these
gaps rather than joining them with implied equilibria.

Use :doc:`plotting/mode_boxes` to draw stacked modes, and
:doc:`plotting/xy_plots` for property curves. For phase-fraction and site-composition
contours on a phase diagram, use the saved-grid workflows in :doc:`contours/index`.
The :doc:`averaging_schemes` options also apply to elastic path properties.
