BurnMan C++ |version|
=====================

Build a thermodynamic model, equilibrate a bulk composition, and turn the
results into diagrams, grids and contours. This guide follows those tasks in
the order you are likely to need them. Start with :doc:`introduction` for
installation and units, or run the complete :doc:`tutorial`.

.. container:: front-page-diagrams

   .. figure:: _static/figures/front_page_px.png
      :alt: Olivine, wadsleyite and ringwoodite stability across the full Mg–Fe composition range at 1673 K.
      :target: plotting/composition_sections.html

      :doc:`P–X composition sections <plotting/composition_sections>`

   .. figure:: _static/figures/front_page_pt.png
      :alt: Relaxed thermal expansivity of natural pyrolite on a P–T phase diagram, showing its mineral reaction boundaries.
      :target: plotting/property_maps.html#natural-pyrolite-relaxed-expansivity

      :doc:`Natural pyrolite: relaxed expansivity <plotting/property_maps>`

.. toctree::
   :maxdepth: 1
   :caption: Getting started

   introduction
   tutorial

.. toctree::
   :maxdepth: 2
   :caption: Drawing equilibrium phase diagrams

   1. Choose model sets <model_sets>
   2. Choose properties and options <properties>
   3. Equilibrate a bulk composition <materials>
   4. Draw diagrams <plotting/index>
   5. Refine phase diagrams <refinement>
   6. Track solution branches <secondary_phase_labels>
   7. Grid phase diagrams <gridding>
   8. Add contours <contours/index>

.. toctree::
   :maxdepth: 1
   :caption: Further workflows

   potential_grids
   examples

.. toctree::
   :maxdepth: 1
   :caption: Reference

   api
   phase_diagrams
   saved_data
   contributing

Source and citation
-------------------

The source is at `bobmyhill/burnman_cpp
<https://github.com/bobmyhill/burnman_cpp>`_; the C++ project is licensed under
GPL-3.0-or-later. Acknowledge the BurnMan toolkit and cite the thermodynamic
datasets used in your calculation. The `upstream citation guide
<https://burnman.readthedocs.io/en/latest/introduction.html>`_ gives the BurnMan
references; dataset choices are part of a reproducible calculation.
