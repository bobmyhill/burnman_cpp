Building and maintaining the documentation
==========================================

Local build
-----------

The site uses Sphinx, reStructuredText and the Furo theme used by Python BurnMan.
Building these docs needs Python 3.11 or newer; the
Read the Docs configuration selects 3.12. Install the package with its
documentation extra after installing the native build dependencies described
in the repository README:

.. code-block:: console

   CMAKE_BUILD_PARALLEL_LEVEL=2 python -m pip install -v '.[docs]' \
       -Ccmake.build-type=Release \
       -Ccmake.define.CMAKE_CXX_FLAGS_RELEASE="-O1 -DNDEBUG" \
       -Ccmake.define.CMAKE_INTERPROCEDURAL_OPTIMIZATION=OFF
   python -m sphinx -E -a -b html -W --keep-going docs build/docs/html
   python -m sphinx -b doctest -W --keep-going docs build/docs/doctest

Open ``build/docs/html/index.html`` to preview the site. The HTML build treats
warnings as failures, and the doctest build executes the small tutorial's
calculation and replay checks. It does not run the repository's large example
simulations. API documentation imports the real extension rather than mocking
native functions. Reinstall the package after changing its C++ bindings.

These documentation-only flags reduce compilation to ``-O1`` and disable
link-time optimization. They keep the real native API and executable examples
available without spending build time on production optimization. Published
wheels retain their usual Release settings. ``-v`` shows compiler progress
instead of leaving pip at a silent wheel-building step.

``-E -a`` reads all sources again and rewrites every page, including navigation
and previous/next links on pages whose own content has not changed. Use this
after changing page titles or the table of contents. Build into an empty output
directory when removing or excluding pages; Sphinx does not remove obsolete
HTML files left by earlier builds. Refresh open browser tabs after rebuilding.

Regenerating figures
--------------------

The scientific illustrations are static PNGs committed with the documentation.
To regenerate them from native SLB and HPx calculations:

.. code-block:: console

   python docs/make_figures.py

The script uses a retained 201 × 161 equilibrium grid for the property figures,
including matched relaxed and unrelaxed response maps. It is independent of
example outputs and runs only when requested. It also calculates the full
olivine-polymorph P–X diagram and the four forsterite boundary networks directly.
Its Na–K feldspar solvus compares ordinary phase names with tracked branch labels.
Read the Docs uses the saved figures, so an ordinary documentation build does
not rerun the plotting calculations. Check figures and captions together after
changing models, sampling or response conventions.

The front-page natural-pyrolite property map uses an existing completed diagram:

.. code-block:: console

   python docs/make_pyrolite_front_page.py --diagram path/to/pyrolite_PT.json

It calculates relaxed expansivity on a 201 × 161 grid and caches the scalar
values and plotting geometry under ``build/docs`` for quick layout changes.
The saved PNG is shipped with the documentation; the large source diagram and
local cache are not included. The default source is the repository's completed
``examples/pyrolite_four_sections_output/PT/refined.json`` calculation.
Use ``--recalculate`` after changing the models or response calculation.

Read the Docs
-------------

The root ``.readthedocs.yaml`` configures Ubuntu 24.04 and Python 3.12, installs
the native dependencies, then builds the checked-out package and its docs
extra with two parallel build jobs, ``-O1`` and link-time optimization disabled.
It runs the tutorial doctests before the
HTML build. Sphinx reads ``docs/conf.py`` and fails on warnings. This builds
the API for that checkout rather than importing a
possibly different published wheel.

For a larger speedup, install a wheel built in CI from the code being documented,
and reuse it for documentation-only changes. The wheel must match both the
native and Python sources; an older published release can expose a different
API. This requires an artifact-distribution workflow in addition to the
source-build configuration.

Connect the Git repository to a Read the Docs project to publish it. Project
creation, domain selection and activation of hosted versions are managed in
Read the Docs; a local build does not publish the documentation.
See the `Read the Docs configuration reference
<https://docs.readthedocs.com/platform/stable/config-file/v2.html>`_.

Writing guides
--------------

Keep the task sequence in the main navigation: model sets, property choices,
equilibrium, plot types, refinement, solution-branch labels, grids and contours.
Explain the scientific choice and physical units before its calling convention.
Concentrate new guides on the native calculation and replay workflows; link
to shared Python BurnMan concepts where appropriate.

Use small, self-contained calculations for executable documentation. Keep
long-running model comparisons in examples and state their dataset and
candidate restrictions. Distinguish equilibrium data from interpolation,
infilling and smoothing, and preserve the diagnostics needed to interpret
each result. Update ``api.rst`` and the narrative together when an API changes.
