Mode boxes along equilibrium paths
==================================

A mode box stacks phase proportions against a path coordinate. Calculate a
path, then choose the amount basis and display order.

.. figure:: ../_static/figures/mode_box.png
   :alt: Stacked olivine, wadsleyite and ringwoodite mass and volume fractions versus pressure.
   :width: 900px

   Mass and volume fractions along the same isotherm as the :doc:`xy_plots`
   example. Both panels reuse the same solved path.

.. code-block:: python

   path = bm.calculate_equilibrium_path(
       bulk, phases, {"P": 10.0e9, "T": 1500.0},
       {"P": 24.0e9, "T": 1500.0}, n_points=101,
   )
   fig, ax = bm.plot_mode_box(
       path, x=path.coordinates("P") / 1e9,
       xlabel="Pressure (GPa)", basis="volume",
   )
   ax.legend()

Choose the basis explicitly:

.. list-table:: Mode-box bases
   :header-rows: 1

   * - ``basis``
     - Weight assigned to each equilibrated phase
   * - ``"atomic"`` (default)
     - Formula-unit moles × atoms per formula unit.
   * - ``"molar"``
     - Formula-unit moles.
   * - ``"mass"``
     - Formula-unit moles × molar mass.
   * - ``"volume"``
     - Formula-unit moles × molar volume at the solved pressure and temperature.

Weights are summed over coexisting copies and normalized over the complete
assemblage at each point. Mass and volume use each copy's equilibrated
composition. Atomic fractions are independent of formula-unit conventions.
Volume fractions use the path's physical conditions, rather than a standard
reference state.

Switch bases on an existing path without another equilibrium calculation:

.. code-block:: python

   fig, ax = bm.plot_mode_box(path, basis="mass")
   mass_modes = path.fractions("mass")
   volume_modes = path.fractions("volume")

``order`` lists present candidate names from bottom to top. Set ``phase_aliases``
for display abbreviations and ``colors`` for a name-to-colour mapping.
Coexisting copies of a candidate share one band; ``path.states`` retains each
composition. Failed intervals remain blank. Use ``sample_equilibrium_path``
for nonuniform samples; see :doc:`../equilibrium_paths`.
