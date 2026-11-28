P, T, S, V and thermodynamic-property contours
==============================================

Choose a material property or arithmetic expression, then use the
:doc:`index` workflow. In a PT diagram, constant P and T lines are straight;
S and V contours depend on the equilibrium assemblage.

.. figure:: ../_static/figures/thermodynamic_contours.png
   :alt: Pressure, temperature, entropy and volume contours on the same PT section.
   :width: 900px

   Four quantities evaluated on the same retained grid. S and V are totals
   for the tutorial's Mg1.8Fe0.2SiO4 inventory, not specific quantities.

.. list-table:: Expressions and level units
   :header-rows: 1

   * - Quantity
     - Expression
     - Units of levels
   * - Pressure
     - ``pressure / 1e9``
     - GPa
   * - Temperature
     - ``temperature``
     - K
   * - Total entropy
     - ``entropy``
     - J/K
   * - Total volume
     - ``volume * 1e6``
     - cm³
   * - Specific entropy
     - ``entropy / mass``
     - J/(kg K)
   * - Density
     - ``density / 1000``
     - g/cm³
   * - Heat capacity at constant pressure
     - ``heat_capacity_p / mass``
     - J/(kg K)

For example, extract total-entropy lines with:

.. code-block:: python

   scalar = bm.phase_diagram_property_grid(equilibria, phases, "entropy")
   records = bm.phase_diagram_grid_contours(
       scalar, entropy_levels, diagram=diagram, phases=phases
   )

Select ``entropy_levels`` inside the finite scalar range. Inspect the array
with ``next(iter(scalar.values.values()))``. Heat capacity, expansivity and
compressibility additionally require a :doc:`../properties` response choice.
Their singular values can be masked even when the equilibrium is valid.

The same method works for properties not used as the section coordinates.
In a PS section, for example, ``temperature`` contours describe equilibrium
temperature rather than vertical coordinate lines.

Selecting phases
----------------

For a collection containing melt and a separate H₂O fluid, compare the retained
solids with the melt alone:

.. code-block:: python

   solid_density = bm.phase_diagram_property_grid(
       equilibria, phases, "density / 1000", exclude_phases=("H2O", "melt")
   )
   melt_density = bm.phase_diagram_property_grid(
       equilibria, phases, "density / 1000", include_phases=("melt",)
   )

Filters use original candidate names and select all their coexisting copies.
``include_phases`` starts the selection and ``exclude_phases`` removes from it.
All expression operands use the same retained selection. Relative amounts are
preserved; density is retained mass divided by retained volume. An empty
selection is masked. Filtering does not equilibrate a different bulk.

Alternatively, ``phase=phases[0].name`` selects one phase. A tracked branch
requires its label and ``diagram=labelled``; it cannot be combined with bulk
filters. Missing phases and undefined arithmetic produce masked values with
diagnostics. Expressions accept public scalar attributes and arithmetic, with
no automatic dimensional checking. See :doc:`../properties` for response and
averaging choices and :doc:`../secondary_phase_labels` for branch selection.
