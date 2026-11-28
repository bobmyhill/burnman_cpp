Oxygen chemical potentials and fugacity
=======================================

Retained equilibria can supply component chemical potentials as well as scalar
material properties. :doc:`../saved_data` explains how to restore each saved
assemblage without solving it again:

.. code-block:: python

   grid = bm.load_property_grid("equilibria.json.gz", phases=phases)
   saved = grid.solution_at(0, 0)
   if saved is not None:
       assemblage = bm.reconstruct_assemblage(saved)
       mu_oxygen = assemblage.chemical_potential([{"O": 2.0}])[0]

The chemical potential is in J per mole of O₂. It must be defined by the
retained assemblage; mask undefined values and failed equilibria rather than
interpolating through them.

Comparing two compositions
--------------------------

At the same P and T, with a common thermodynamic oxygen reference:

.. math::

   \Delta\log_{10} f_{\mathrm{O}_2}
   = \log_{10}\!\left(\frac{f_{\mathrm{O}_2}^{B}}{f_{\mathrm{O}_2}^{A}}\right)
   = \frac{\mu_{\mathrm{O}_2}^{B}-\mu_{\mathrm{O}_2}^{A}}{RT\ln 10}.

The reference cancels in the difference. Chemical potentials per mole of O
atoms would require an additional factor of two. Use exactly matched P–T grid
axes and combine both validity masks. Plot the difference with Matplotlib's
masked-array contouring: it compares two diagrams, so it does not have one
field subdivision to supply to ``phase_diagram_grid_contours``.

The runnable example separates equilibrium calculation from replay:

.. code-block:: console

   python examples/example_pyrolite_fugacity_comparison.py
   python examples/example_pyrolite_fugacity_comparison_step2_contours.py

It compares SLB2024 pyrolites with identical cation inventories and initial
Fe³⁺/ΣFe fractions of 3% and 10%, on a shared 101 × 101 grid over 20–25 GPa
and 1500–2000 °C. Oxygen inventories are closed; equilibrium redox is calculated
rather than buffered. The second script restores the saved active solution
bases and compositions without equilibrium solves.

The outputs in ``examples/pyrolite_fugacity_comparison_output/fugacity_difference/``
include both phase diagrams, difference contours and an NPZ archive of the
axes, oxygen potentials, differences and masks.

An explicit buffer reference
----------------------------

The example also reports offsets from the fayalite–magnetite–quartz buffer:

.. math::

   \mu_{\mathrm{O}_2}^{\mathrm{FMQ}}
   = 2G_{\mathrm{magnetite}} + 3G_{\mathrm{quartz}} - 3G_{\mathrm{fayalite}},
   \qquad
   \Delta\mathrm{FMQ}
   = \frac{\mu_{\mathrm{O}_2}-\mu_{\mathrm{O}_2}^{\mathrm{FMQ}}}{RT\ln 10}.

All reference phases use SLB2024. FMQ here is an explicitly metastable
reference: the named phases are retained even where another polymorph is
stable. Its offsets and oxygen potential are saved alongside the comparison.
SLB2024 does not supply Ni and NiO for an equivalent NNO reference.
