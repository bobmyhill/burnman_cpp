Velocity and elastic-property contours
======================================

Vp, Vs, bulk sound speed, moduli and velocity ratios use
``phase_diagram_property_grid``. Evaluate them on the saved equilibria with
an explicit response and averaging choice.

.. figure:: ../_static/figures/velocity_contours.png
   :alt: Frozen-response Vp contours in km/s across the three silicate phase fields.
   :width: 680px

   Frozen-response Vp with VRH averaging on the retained tutorial grid.

For paired gridded maps of unrelaxed and relaxed Vp on a shared colour scale,
see :doc:`../plotting/property_maps`.

.. code-block:: python

   vp = bm.phase_diagram_property_grid(
       equilibria, phases, "p_wave_velocity / 1000",
       relaxed=False, averaging_scheme=bm.AveragingType.SelfConsistent,
   )
   records = bm.phase_diagram_grid_contours(
       vp, [8.5, 9.0, 9.5, 10.0], diagram=diagram, phases=phases
   )

Other expressions include ``shear_wave_velocity / 1000`` (km/s),
``bulk_sound_velocity / 1000`` (km/s),
``p_wave_velocity / shear_wave_velocity`` (dimensionless) and
``K_eff / 1e9`` (effective bulk modulus in GPa).

Frozen effective moduli use the selected elastic average. ``relaxed=True``
uses the available native equilibrium response, including chemical reactions;
its acoustic velocities use the relaxed adiabatic bulk response and the
existing composite shear modulus. A scalar averaging scheme and chemical
relaxation represent different physical choices. See :doc:`../properties`
and :doc:`../averaging_schemes`.

``phase=`` selects an individual phase or tracked branch. Bulk
``include_phases``/``exclude_phases`` filters retain the selected phases'
amount ratios without re-equilibrating the filtered bulk. A selected absent
phase has no velocity, and its values remain masked.
