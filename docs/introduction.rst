Introducing BurnMan C++
=======================

Overview
--------

The material classes retain the familiar BurnMan operations: construct a
mineral or solution, set its state, and read thermodynamic or elastic
properties. The C++ interface also supports workflows that start from a bulk
composition and candidate phases, discover their equilibria, construct a
phase-boundary network, and retain the equilibria for later analysis.

.. list-table:: Choose a starting point
   :header-rows: 1
   :widths: 40 60

   * - Task
     - Guide
   * - Choose a standard or user-defined model collection
     - :doc:`model_sets`
   * - Choose property, response and averaging conventions
     - :doc:`properties`
   * - Find stable phases without prescribing their amounts
     - :doc:`materials`
   * - Calculate thermodynamic or composition sections and repair local gaps
     - :doc:`plotting/index`
   * - Follow an isentrope or another path and plot mineral modes
     - :doc:`equilibrium_paths`
   * - Follow two compositions of the same solution across fields
     - :doc:`secondary_phase_labels`
   * - Retain equilibria for property maps and later evaluation
     - :doc:`gridding`
   * - Contour a site fraction, phase proportion or scalar property
     - :doc:`contours/index`
   * - Export a potential grid or an ASPECT entropy table
     - :doc:`potential_grids`
   * - Select effective elastic moduli independently of thermodynamics
     - :doc:`averaging_schemes`

Installation
------------

Use Python 3.10 or newer. Published wheels include the native libraries:

.. code-block:: console

   python -m pip install burnman_cpp
   python -m pip install 'burnman_cpp[examples]'
   python -c "import burnman_cpp; print(burnman_cpp.__version__)"

The ``examples`` extra installs Matplotlib and Shapely for plotting and
field-clipped contours. NumPy and SciPy are runtime dependencies. Optional
Python BurnMan adapters and reference comparisons have a separate
``reference`` extra; they are not required for native equilibrium calculations.

If pip cannot find a wheel for your platform and Python version, a source
build needs a C++17 compiler, CMake, Eigen, GSL, NLopt, cddlib, GMP and HDF5.
The `repository installation instructions
<https://github.com/bobmyhill/burnman_cpp#installation>`_ give Ubuntu and macOS
commands and describe the standalone C++ library build.

Conventions
-----------

Pressure is in Pa, temperature in K, and mass in kg. Elemental dictionaries
passed to native equilibrium functions contain mole amounts of atoms.
Entropy, volume and thermodynamic potentials in equilibrium records and grids
are **totals on that supplied bulk scale**: J/K, m³ and J. Material properties
named ``molar_*`` are per current formula-unit mole; density is kg/m³.

Multiplying the bulk amounts by two also doubles its total entropy and volume.
Use the same scale when specifying an entropy or volume constraint. The
number of formula-unit moles can change as reactions proceed.

Native diagram axes have a defined order, independent of display orientation.
Grid arrays are ``(len(y), len(x))`` and ``resolution`` is ``(nx, ny)``.
Plotting options such as ``pressure_unit="GPa"`` and ``temperature_unit="C"``
change the display, not the saved data.

Relationship to Python BurnMan
------------------------------

Imports use ``import burnman_cpp as bm``. Use ``bm.Assemblage`` for an ordinary
mixture and ``bm.EquilibratedComposite`` when its phases and compositions
should be rediscovered at each state. Native material setters and many common
property names resemble Python BurnMan, but the APIs are not interchangeable.
For example, elastic averaging uses ``bm.AveragingType`` enum values.

The `Python BurnMan material tutorials
<https://burnman.readthedocs.io/en/latest/tutorial.html>`_ explain shared
thermodynamic concepts. This documentation describes the native interfaces
and saved-data workflows implemented here. It does not claim that every
upstream feature has a C++ counterpart or that every workflow here is exclusive
to C++.
