Examples and further reading
============================

The repository's ``examples`` directory contains scripts with editable
scientific inputs. Use a source checkout to run them; the installed Python
wheel does not include all example scripts or their generated data.
The :doc:`tutorial` is the quickest starting calculation and is checked during
the documentation build.

.. list-table:: Native workflow examples
   :header-rows: 1
   :widths: 40 60

   * - Workflow
     - Source
   * - Phase fields, retained equilibria and secondary labels
     - `Metasediment diagram and grid <https://github.com/bobmyhill/burnman_cpp/blob/main/examples/example_metasediment_phase_diagram_grid.py>`_
   * - Site compositions, phase proportions and filtered property contours
     - `Metasediment contour processing <https://github.com/bobmyhill/burnman_cpp/blob/main/examples/example_metasediment_phase_diagram_grid_step2_contours.py>`_
   * - Oxygen chemical potentials at matched saved equilibria
     - `Pyrolite fugacity comparison <https://github.com/bobmyhill/burnman_cpp/blob/main/examples/example_pyrolite_fugacity_comparison_step2_contours.py>`_
   * - H(P,S) processing and ASPECT output
     - `Phase-diagram grid workflow <https://github.com/bobmyhill/burnman_cpp/blob/main/examples/example_phase_diagram_grid_for_ASPECT.py>`_
   * - Thermodynamic sections with grid-generated property contours
     - `Forsterite sections <https://github.com/bobmyhill/burnman_cpp/blob/main/examples/example_forsterite_thermodynamic_sections.py>`_
   * - Natural pyrolite P–T, P–S, V–T and V–S phase diagrams
     - `Pyrolite sections <https://github.com/bobmyhill/burnman_cpp/blob/main/examples/example_pyrolite_four_sections.py>`_

The :doc:`oxygen-fugacity guide <contours/oxygen_fugacity>` explains the redox
comparison and its explicit buffer reference. Preserve the stated candidate
and reference-phase choices when interpreting chemical potentials.

The `Python BurnMan tutorials
<https://burnman.readthedocs.io/en/latest/tutorial.html>`_ cover shared material,
composition, fitting and planetary-model concepts. Use the C++ API reference
here for exact native calling conventions rather than mechanically replacing
the import in an upstream example.
