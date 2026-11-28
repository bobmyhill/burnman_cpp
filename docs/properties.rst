Choosing properties and calculation options
===========================================

Choose the quantity, amount basis and response convention before calculating
a curve or grid. A retained equilibrium grid lets you revisit these choices
without solving its equilibria again.

Available properties and units
------------------------------

``bm.thermodynamic_property_names()`` lists scalar names accepted by native
gridding and replay. ``phase_diagram_property_grid`` also accepts public scalar
numeric attributes and arithmetic expressions.

.. list-table:: Common property families
   :header-rows: 1

   * - Family
     - Examples
     - SI units
   * - Conditions and density
     - ``pressure``, ``temperature``, ``density``
     - Pa, K, kg/m³
   * - Totals on the supplied bulk scale
     - ``entropy``, ``volume``, ``enthalpy``, ``heat_capacity_p``
     - J/K, m³, J, J/K
   * - Molar quantities
     - ``molar_entropy``, ``molar_volume``, ``molar_heat_capacity_p``
     - J/(mol K), m³/mol, J/(mol K)
   * - Response coefficients
     - ``thermal_expansivity``, ``isothermal_compressibility_reuss``
     - 1/K, 1/Pa
   * - Elastic quantities
     - ``p_wave_velocity``, ``shear_wave_velocity``, ``shear_modulus``
     - m/s, m/s, Pa

Totals, molar and specific quantities
-------------------------------------

Formula-unit mole amounts can change during reactions. Grid totals use the
original supplied bulk amount; ``molar_*`` properties use the current formula-unit
mole. Divide total quantities by total mass for a kilogram basis:

.. code-block:: python

   density_g_cm3 = bm.phase_diagram_property_grid(
       equilibria, phases, "density / 1000"
   )
   specific_entropy = bm.phase_diagram_property_grid(
       equilibria, phases, "entropy / mass"
   )
   vp_km_s = bm.phase_diagram_property_grid(
       equilibria, phases, "p_wave_velocity / 1000"
   )

Expressions do not perform dimensional checking. Scaling an expression also
scales its contour levels; see :doc:`contours/index`.

Frozen and relaxed responses
----------------------------

Grid nodes are equilibrated in either case. ``relaxed=False`` then holds their
amounts and compositions fixed during response evaluation; ``relaxed=True``
includes active mass-conserving reactions. Equilibrium density and energy do
not change, but heat capacity, expansivity, compressibility and derived
velocities can differ. Singular transition responses can remain undefined.

``phase_diagram_grid`` and ``evaluate_property_grid`` default to relaxed
responses; ``phase_diagram_property_grid`` defaults to frozen responses.
Choose explicitly when comparing them:

.. code-block:: python

   frozen = bm.phase_diagram_property_grid(
       equilibria, phases, "thermal_expansivity", relaxed=False
   )
   relaxed = bm.phase_diagram_property_grid(
       equilibria, phases, "thermal_expansivity", relaxed=True
   )

.. figure:: _static/figures/relaxed_heat_capacity.png
   :alt: Shared-scale maps compare unrelaxed and relaxed heat capacity in labelled phase fields.
   :width: 900px

   Specific heat capacity on one retained 201 × 161 grid over 12–14 GPa. Reaction
   contributions increase the relaxed response in the olivine–wadsleyite
   coexistence field. Both maps use the same colour limits.

:doc:`plotting/property_maps` shows the heat-capacity expressions and the
corresponding comparison for P-wave velocities.

Elastic averaging
-----------------

``averaging_scheme`` selects the frozen assemblage's effective seismic moduli.
Use ``bm.AveragingType`` enum values, such as ``VRH`` or ``SelfConsistent``.
This is a separate choice from chemical relaxation.

.. figure:: _static/figures/averaging.png
   :alt: Voigt, Reuss and self-consistent moduli of a prescribed mixture.
   :width: 680px

   A prescribed forsterite–stishovite mixture at 10 GPa and 1500 K illustrates
   the averaging choices. Its amounts are imposed, not equilibrium phase modes.

.. toctree::
   :maxdepth: 1

   averaging_schemes

Phase selection and normalization
---------------------------------

``phase=`` selects one phase or tracked composition branch. Bulk property
expressions can instead use ``include_phases`` and ``exclude_phases``:

.. code-block:: python

   solid_density = bm.phase_diagram_property_grid(
       equilibria, phases, "density / 1000", exclude_phases=("melt", "H2O")
   )

Names must exist in the original collection. All operands describe the same
retained selection. Relative amounts are preserved and renormalized within
that selection; filtering does not re-equilibrate another bulk. Empty
selections are masked. Phase proportions have their own denominator and
reference-state choices; see :doc:`contours/phase_proportions`.
