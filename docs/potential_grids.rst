Natural potentials and ASPECT tables
====================================

Keep equilibrium and table processing separate
----------------------------------------------

``calculate_phase_diagram_grid`` can save a refined thermodynamic section
and its equilibrium batches. ``calculate_potential_grid`` then extracts a
natural potential and its derivatives without tracing another diagram or
solving new equilibria. The two drivers have separate output directories.

.. code-block:: python

   import burnman_cpp as bm

   run = bm.calculate_phase_diagram_grid(
       "SLB_2024", bm.Composition({"MgO": 2.0}, "molar"), "PS",
       {"P": 1.0e9, "T": 1000.0}, {"P": 2.0e9, "T": 1100.0},
       phase_names=["periclase"], seeds=(2, 2),
       boundary_resolution=(5, 5), grid_resolution=(5, 5),
       make_grid=True, output_dir="periclase_ps",
   )
   if run.grid_manifest is None:
       raise RuntimeError(run.diagnostics)
   processed = bm.calculate_potential_grid(
       run.grid_manifest, run.phases, output_dir="periclase_ps_potentials"
   )
   potential = bm.load_potential_grid(processed.raw_potential)

The corner temperatures are converted into equilibrium entropies for the
requested P–S section. The resulting rectangle is in P and S, not P and T.
The single-phase calculation makes this a small workflow demonstration; real
rocks require a suitable candidate collection and convergence checks.
Drivers reject nonempty output directories to protect earlier calculations.

Coordinates, derivatives and masks
----------------------------------

.. list-table:: Natural potentials
   :header-rows: 1

   * - Potential
     - Natural x, y axes
     - Coordinate-curvature signs
   * - Gibbs energy G
     - P, T
     - Concave in P and T
   * - Enthalpy H
     - P, S
     - Concave in P, convex in S
   * - Helmholtz energy F
     - V, T
     - Convex in V, concave in T
   * - Internal energy E (also called U)
     - V, S
     - Convex in V and S

Native TV and SV grids are transposed into V,T and V,S natural order.
``PotentialGrid.values`` has shape ``(len(y), len(x))``; the five derivative
arrays are ``d_dx``, ``d_dy``, ``d2_dx2``, ``d2_dxdy`` and ``d2_dy2``.
Potentials, S and V retain the supplied bulk amount scale. Values are total
joules, not joules per kilogram. P–V, T–S and changing-bulk sections do not
provide the natural-potential grids supported by this processor.

``load_potential_grid(equilibria, phases)`` evaluates the relaxed derivatives
on the retained equilibria. Loading a potential NPZ needs no candidate models.
The raw snapshot retains missing values and masks; no infilling or smoothing
happens automatically.

Optional infilling and smoothing
--------------------------------

.. code-block:: python

   processed = bm.calculate_potential_grid(
       run.grid_manifest, run.phases,
       output_dir="periclase_ps_smoothed",
       make_infilled_potential_grid=True,
       make_smoothed_potential_grid=True,
       smoothing_sigma=1.0,
   )

Infilling estimates missing values and derivatives while preserving observed
samples. Smoothing uses a two-dimensional Gaussian potential surface and
derivatives of that same surface. ``smoothing_sigma`` is a scalar or a
``(y, x)`` pair of widths in cells in natural coordinate order. Smoothing
requires infilling to be enabled; unresolved nonfinite entries can prevent it.

The report records interpolation and smoothing choices and curvature-sign
audits for the raw, infilled and smoothed stages. These estimated arrays are
not additional equilibrium observations. Inspect gaps, derivative signs and
sensitivity to the chosen widths before using a processed table.

ASPECT entropy–pressure export
------------------------------

.. code-block:: python

   exported = bm.write_aspect_entropy_pressure_table(
       processed.smoothed_potential, run.grid_manifest, run.phases,
       "periclase_entropy_table.txt",
       averaging_scheme=bm.AveragingType.SelfConsistent,
   )
   if exported.table is None:
       raise RuntimeError(exported.diagnostics)

The exporter requires H(P,S) and its first and second derivatives. It converts
the explicit bulk scale to a kilogram basis and writes nine columns: specific
entropy, pressure, temperature, density, expansivity, heat capacity, Vp, Vs
and specific enthalpy. Units are J/(kg K), bar, K, kg/m³, 1/K, J/(kg K), km/s,
km/s and J/kg; entropy varies fastest.

Thermodynamic quantities come from H and its derivatives. Elastic velocities
come from the saved unsmoothed equilibria with frozen amounts and compositions.
Missing velocities are interpolated, with counts reported in diagnostics.
Invalid thermodynamic curvatures or nonphysical values reject the export and
leave an existing table untouched. A generated potential file is therefore
not, by itself, evidence that an ASPECT table is acceptable.
