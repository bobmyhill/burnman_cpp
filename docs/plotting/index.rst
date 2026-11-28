Drawing diagrams
================

Choose the plot type according to your question. A line plot or mode box needs
samples along a path; a phase diagram needs a traced boundary network; a
property map also needs equilibrium grid samples.

.. list-table:: Which diagram?
   :header-rows: 1

   * - Plot type
     - Required calculation
   * - :doc:`xy_plots`
     - Material evaluations or an equilibrium path.
   * - :doc:`mode_boxes`
     - An equilibrium path retaining phase amounts.
   * - :doc:`thermodynamic_sections`
     - A boundary network in two thermodynamic coordinates.
   * - :doc:`composition_sections`
     - A P–X, T–X, S–X or V–X boundary network.
   * - :doc:`property_maps`
     - Retained equilibria and a scalar property evaluation.

Plotting uses calculated data. Improve boundaries with :doc:`../refinement`,
add interior samples with :doc:`../gridding`, and overlay lines using
:doc:`../contours/index`.

.. toctree::
   :maxdepth: 1

   xy_plots
   mode_boxes
   thermodynamic_sections
   composition_sections
   property_maps
