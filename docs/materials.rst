Equilibrating a bulk composition
================================

Defining the supplied bulk
--------------------------

A native elemental dictionary contains mole amounts of atoms. Use
``Composition`` to convert molar or mass inventories of formulae:

.. testcode:: bulk

   import burnman_cpp as bm

   composition = bm.Composition({"MgO": 1.8, "FeO": 0.2, "SiO2": 1.0}, "molar")
   bulk = composition.atomic_composition
   assert abs(bulk["O"] - 4.0) < 1e-12
   assert abs(bulk["Mg"] - 1.8) < 1e-12

For masses in kg, use ``unit_type="mass"``. The supplied amount scale is
retained; entropy and volume constraints must use that same scale. Choose a
suitable :doc:`model_sets` collection, then one of the calculation routes below.

Ordinary materials
------------------

``Mineral``, ``Solution`` and ``Assemblage`` provide material properties at a
specified state. ``Assemblage`` retains the phases, amounts and compositions
you supply. For the underlying thermodynamic concepts, see `Python BurnMan's
materials guide <https://burnman.readthedocs.io/en/latest/materials.html>`_.

.. code-block:: python

   import burnman_cpp as bm
   from burnman_cpp.minerals import SLB_2024

   mineral = SLB_2024.forsterite()
   mineral.set_state(10.0e9, 1500.0)
   density = mineral.density

Candidate discovery at one point
--------------------------------

``stable_equilibrium`` starts from a bulk composition and a list of
candidates. It searches phase assemblages and solution compositions, including
coexisting copies of one solution. Its result reports phase amounts,
compositions, mass-balance errors, affinities and any failure message.

Specify exactly two of P, T, total S and total V. Inverse calculations use
``pressure_range`` and ``temperature_range`` as search bounds, not as a
prescribed geotherm. All candidate selection and EOS-domain restrictions remain
part of the calculation's assumptions.

.. code-block:: python

   phases = [SLB_2024.qtz(), SLB_2024.coes(), SLB_2024.st()]
   bulk = {"Si": 1.0, "O": 2.0}
   reference = bm.stable_equilibrium(bulk, phases, 1.0e9, 1000.0)
   if not reference.success:
       raise RuntimeError(reference.message)

   isentropic = bm.stable_equilibrium(
       bulk, phases, pressure=5.0e9, entropy=reference.entropy,
       temperature_range=(500.0, 2500.0),
   )

A material that re-equilibrates
-------------------------------

``EquilibratedComposite`` exposes candidate discovery through the material
interface. Its phases can enter or leave when ``set_state`` changes P or T,
so it is useful when a caller expects a material but its mineralogy is unknown.

.. code-block:: python

   rock = bm.EquilibratedComposite({"SiO2": 1.0}, phases)
   rock.set_state(1.0e9, 1000.0)
   low_pressure_phases = [phase.name for phase in rock.phases]
   rock.set_state(20.0e9, 1000.0)
   high_pressure_phases = [phase.name for phase in rock.phases]
   frozen_snapshot = rock.snapshot()

Candidate models are privately copied. Warm starts reuse a previous accepted
equilibrium while still checking competitors and local stability. A failed
state change preserves the last accepted state and records the attempted
equilibrium. ``snapshot()`` returns an independent ordinary assemblage; changing
its state holds its saved phase amounts and compositions fixed.

Thermodynamic response and elastic averaging
--------------------------------------------

Equilibrium response derivatives allow isochemical reactions to change phase
amounts and compositions. ``relaxed=False`` freezes those coordinates during
response evaluation; it does not replace the equilibrium calculation with a
different bulk composition. Some relaxed responses are singular at transitions
and can be undefined.

Effective seismic moduli are a separate choice, described in
:doc:`averaging_schemes`. For example, choosing a self-consistent elastic
average does not change the phase equilibrium or the Gibbs energy.

Prescribed assemblages
----------------------

If the participating phases are already specified, ``bm.equilibrate`` solves
mass balance and reaction equilibrium with explicit constraints. It is distinct
from candidate discovery through ``stable_equilibrium``. For an initialized
``assemblage`` and its matching ``bulk``:

.. code-block:: python

   result = bm.equilibrate(
       bulk, assemblage,
       [bm.PressureConstraint(5.0e9), bm.TemperatureConstraint(1200.0)],
   )

Candidate selection and custom collections are described in :doc:`model_sets`.
To repeat discovery along a path, continue with:

.. toctree::
   :maxdepth: 1

   equilibrium_paths
