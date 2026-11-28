Gridded property maps
=====================

A colour map displays a scalar evaluated on retained equilibria. Calculate
the boundary network and :doc:`../gridding` first, then choose the property
and response conventions from :doc:`../properties`.

.. figure:: ../_static/figures/property_map.png
   :alt: Density raster samples and independently traced reaction boundaries.
   :width: 680px

   Density on a 201 × 161 grid, with assemblage labels. Interior values and
   boundary lines have independent sampling; refining one does not densify
   the other.

For a PT grid called ``equilibria``:

.. code-block:: python

   import matplotlib.pyplot as plt
   import numpy as np

   phase_aliases = {
       phase.name: name for phase, name in zip(phases, ("ol", "wa", "ri"))
   }
   scalar = bm.phase_diagram_property_grid(
       equilibria, phases, "density / 1000"
   )
   values = next(iter(scalar.values.values()))
   values = np.ma.masked_where(~scalar.success, values)
   fig, ax = plt.subplots()
   image = ax.pcolormesh(
       scalar.y, scalar.x / 1e9, values.T, shading="nearest"
   )
   bm.plot_phase_diagram(
       diagram, ax=ax, pressure_unit="GPa", fill_alpha=0,
       colorbar=False, phase_aliases=phase_aliases, label_key_path="assemblages.md",
   )
   fig.colorbar(image, ax=ax, label="Density (g/cm³)")

Native PT arrays are indexed ``(temperature, pressure)``. The transpose above
matches a display with T horizontal and P vertical. For other sections,
transform native axes explicitly. ``plot_phase_diagram`` transforms its own
network, not an independently drawn ``pcolormesh``.

Respect failed-node masks. Raster cells can straddle a boundary; for lines
explicitly clipped to phase fields, see :doc:`../contours/index`.
The assemblage key records names for fields too narrow to fit a full label.

Relaxed and unrelaxed properties
--------------------------------

Evaluate both responses on the same retained equilibria. Specify ``relaxed``
explicitly and give paired maps the same colour limits. In this example the
comparison grid has 201 × 161 nodes concentrated over 12–14 GPa and
1300–1700 K to resolve the olivine–wadsleyite coexistence field:

.. code-block:: python

   equilibria = bm.phase_diagram_grid(
       diagram, phases, "density", store_solutions=True,
       x=np.linspace(12e9, 14e9, 201), y=np.linspace(1300, 1700, 161),
   )
   frozen = bm.phase_diagram_property_grid(
       equilibria, phases, "heat_capacity_p / mass / 1000", relaxed=False
   )
   relaxed = bm.phase_diagram_property_grid(
       equilibria, phases, "heat_capacity_p / mass / 1000", relaxed=True
   )

.. figure:: ../_static/figures/relaxed_heat_capacity.png
   :alt: Unrelaxed and relaxed specific heat capacity on matching grids and colour scales.
   :width: 900px

   Specific heat capacity in kJ/(kg K). Allowing reaction amounts and
   compositions to respond increases heat capacity in the coexistence field.
   Both panels use the same colour scale without clipping its extremes.

.. figure:: ../_static/figures/relaxed_velocity.png
   :alt: Unrelaxed and relaxed P-wave velocity with a shared colour scale and assemblage labels.
   :width: 900px

   P-wave velocity in km/s on the same equilibria, using ``"p_wave_velocity / 1000"``
   and VRH averaging. The relaxed response softens the bulk modulus and lowers
   the velocity in the coexistence field. Grid density and phase boundaries
   are identical in the two panels.

Density itself is unchanged by this response choice. These maps use property
colours; phase-field diagrams use the default discrete number-of-phases
colouring. See :doc:`../properties` for the response conventions and defaults.

Natural pyrolite: relaxed expansivity
-------------------------------------

.. figure:: ../_static/figures/front_page_pt.png
   :alt: Relaxed thermal expansivity of natural pyrolite across 0–40 GPa and 1000–2500 K, overlaid with mineral reaction boundaries.
   :width: 760px

   A natural pyrolite bulk with Mg, Fe, Si, Al, Ca, Na, Cr and O, using the
   27-phase SLB2024 solid model set. The map evaluates relaxed thermal
   expansivity on a 201 × 161 grid over the saved P–T boundary network.

Use the complete model set and its original candidate order with a matching
saved pyrolite diagram:

.. code-block:: python

   from burnman_cpp.minerals import model_sets

   models = model_sets.slb2024()
   pyrolite = bm.load_phase_diagram("pyrolite_PT.json")
   alpha_grid = bm.phase_diagram_grid(
       pyrolite, models.phases, "thermal_expansivity", relaxed=True,
       x=np.linspace(0, 40e9, 201), y=np.linspace(1000, 2500, 161),
   )
   alpha = np.ma.masked_where(
       ~alpha_grid.success, alpha_grid.values["thermal_expansivity"] * 1e5
   )

The colour scale is in 10⁻⁵ K⁻¹. Reaction contributions are included in
``relaxed=True``. A symmetric logarithmic colour scale retains both positive
and negative expansivity; failed or undefined responses remain masked. This calculation
uses dry solid assemblages with closed oxygen. The pyrolite example listed in
:doc:`../examples` supplies the bulk composition and boundary calculation.
