X–Y property plots
==================================

Plot properties along prescribed P–T paths or paths defined by entropy and
volume constraints. Use a fixed mineral or assemblage, or calculate the stable
assemblage and its compositions at each point.

.. figure:: ../_static/figures/xy_plot.png
   :alt: Equilibrium density versus pressure across three silicate polymorphs.
   :width: 680px

   Density along a 1500 K isotherm for Mg1.8Fe0.2SiO4, restricted to the
   olivine, wadsleyite and ringwoodite solution models from the tutorial.

A prescribed mineral or assemblage
----------------------------------

An ordinary material's ``evaluate`` keeps its phases and compositions fixed:

.. code-block:: python

   import matplotlib.pyplot as plt
   import numpy as np
   from burnman_cpp.minerals import SLB_2024

   mineral = SLB_2024.forsterite()
   pressure = np.linspace(1.0e9, 20.0e9, 51)
   temperature = np.full_like(pressure, 1500.0)
   density, vp = mineral.evaluate(
       ["density", "p_wave_velocity"], pressure, temperature
   )
   fig, ax = plt.subplots()
   ax.plot(pressure / 1e9, density / 1000)
   ax.set(xlabel="Pressure (GPa)", ylabel="Density (g/cm³)")

Allowing phases and compositions to change
------------------------------------------

Use the ``bulk`` and ``phases`` from :doc:`../tutorial` to calculate an
equilibrium path:

.. code-block:: python

   import burnman_cpp as bm

   path = bm.calculate_equilibrium_path(
       bulk, phases, {"P": 10.0e9, "T": 1500.0},
       {"P": 24.0e9, "T": 1500.0}, n_points=101,
       properties=("density", "p_wave_velocity"), relaxed=False,
   )
   ax.plot(path.coordinates("P") / 1e9, path.values["density"] / 1000)

``path.values`` contains requested property arrays. Failed samples remain
gaps. ``EquilibratedComposite.evaluate`` is another option when the caller
expects a material that re-equilibrates at every sample.

``path.states`` retains individual solution compositions in their original
endmember bases. Select the candidate or branch before calculating a site
occupancy. Absent phases have no chemical composition, so leave gaps rather
than assigning zero. See :doc:`../contours/phase_compositions` for composition
expressions and :doc:`../equilibrium_paths` for sampled or isentropic paths.
