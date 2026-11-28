Elastic averaging and equilibrium response
==========================================

Select an effective medium
--------------------------

An assemblage's effective seismic moduli are ``K_eff`` and ``G_eff``. Select
an averaging scheme using ``bm.AveragingType``:

.. code-block:: python

   import burnman_cpp as bm
   from burnman_cpp.minerals import SLB_2024

   rock = bm.Assemblage(
       [SLB_2024.forsterite(), SLB_2024.periclase()], [0.7, 0.3]
   )
   rock.set_state(10.0e9, 1500.0)
   rock.set_averaging_scheme(bm.AveragingType.SelfConsistent)
   effective_bulk_modulus = rock.K_eff
   effective_shear_modulus = rock.G_eff
   vp, vs = rock.p_wave_velocity, rock.shear_wave_velocity

Input fractions in this example are molar. The scheme uses the phase volumes
at the current state to form volume weights. Other available choices include
Voigt, Reuss, VRH and Hashin–Shtrikman averages or bounds.

Spherical self-consistent averaging
-----------------------------------

``SelfConsistent`` solves the coupled scalar bulk/shear equations for spherical
grains embedded in the effective isotropic medium. All phases are treated
symmetrically. The implementation follows `Budiansky (1965)
<https://doi.org/10.1016/0022-5096(65)90011-6>`_. It supports nonnegative phase
moduli, including fluids and empty pores, and ignores zero-volume phases.
The spherical isotropic model does not describe arbitrary grain shape or
texture.

The wave speeds use the effective moduli and aggregate density:

.. math::

   V_P = \sqrt{\frac{K_{\mathrm{eff}} + 4G_{\mathrm{eff}}/3}{\rho}},
   \qquad V_S = \sqrt{\frac{G_{\mathrm{eff}}}{\rho}}.

This averaging choice leaves the common-pressure/common-temperature
thermodynamics intact. In particular, do not substitute ``K_eff`` for a
thermodynamic derivative such as ``isothermal_bulk_modulus_reuss``. A phase
transition or chemical relaxation is a different physical mechanism from
elastic averaging.

Use it with saved equilibria
----------------------------

Reconstruction, property-expression grids, equilibrium paths and ASPECT table
exports accept an ``averaging_scheme`` enum. For example:

.. code-block:: python

   vp = bm.phase_diagram_property_grid(
       equilibria, phases, "p_wave_velocity",
       averaging_scheme=bm.AveragingType.SelfConsistent,
   )

This restores the retained phases and amounts and evaluates their elastic
properties without rediscovering equilibrium. For ``EquilibratedComposite``,
the scheme is also a constructor option. Its ``relaxed`` option separately
controls the thermodynamic response to phase-amount and composition changes.
See :doc:`materials` and :doc:`potential_grids` for that distinction.
