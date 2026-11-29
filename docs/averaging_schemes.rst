Elastic averaging and equilibrium response
==========================================

Overview
--------

The isentropic bulk modulus :math:`K_S`, shear modulus :math:`G`, and
density :math:`\rho` of each phase are evaluated at the current pressure
and temperature. The volume fraction of phase :math:`i` is

.. math::

   \nu_i = n_i \frac{V_i}{V}, \qquad V = \sum_i n_i V_i.

Here :math:`n_i` and :math:`V_i` are the molar fraction and molar volume
of phase :math:`i`, and :math:`V` is the molar volume of the assemblage.
The density of the assemblage is the volume average

.. math::

   \rho = \sum_i \nu_i \rho_i.

The effective elastic moduli depend on how the phases are arranged.
For the bulk or shear modulus :math:`X_i` of each phase, the Voigt bound
assumes uniform strain and the Reuss bound assumes uniform stress.

.. math::

   X_V = \sum_i \nu_i X_i, \qquad
   X_R = \left(\sum_i \frac{\nu_i}{X_i}\right)^{-1}, \qquad
   X_{VRH} = \frac{X_V + X_R}{2}.

The Voigt-Reuss-Hill average :math:`X_{VRH}` is the default. The
Hashin-Shtrikman schemes give bounds and an average for statistically
isotropic mixtures. The spherical self-consistent scheme treats the
phases as spherical grains embedded in the effective isotropic medium.
`Budiansky (1965) <https://doi.org/10.1016/0022-5096(65)90011-6>`_ gives
an early treatment for isotropic constituents.

Implemented Scalar Averaging Schemes
------------------------------------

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

``SelfConsistent`` uses the scalar isentropic bulk modulus and shear
modulus of each phase. It treats each phase as isotropic. The resulting
effective assemblage is isotropic, with scalar moduli ``K_eff`` and
``G_eff`` used for its seismic velocities.

The C++ solver supports nonnegative phase moduli, including fluids and
empty pores. A phase without a scalar shear modulus, such as an anisotropic
mineral, raises ``NotImplementedError`` in the Python bindings when the
assemblage's effective moduli or wave speeds are requested. For tensor
averaging of anisotropic phases or mixtures of scalar and anisotropic phases,
Python BurnMan provides ``burnman.anisotropic_averaging_schemes.SelfConsistent()``.
See :ref:`ref-spherical-self-consistent-derivation` for the C++ equations.

.. automethod:: burnman_cpp.Assemblage.set_averaging_scheme

.. _ref-spherical-self-consistent-derivation:

Derivation of the spherical self-consistent estimate
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The aggregate is assumed to be a collection of spherical grains,
each with its own isotropic bulk and shear moduli. The grains are
embedded in a homogeneous reference medium.

Consider an ellipsoidal inhomogeneity (:math:`H`) of stiffness
:math:`c_H`, perfectly bonded to an infinite homogeneous
elastic matrix (the reference medium) of stiffness :math:`C^0`.
A homogeneous strain :math:`E` is applied at infinity. The stress
and strain fields :math:`\sigma_H` and :math:`\varepsilon_H` in
:math:`H` are uniform and given by Eq. (18) of `Zaoui (2002)`_.

.. math::

    \varepsilon_H &= [I+P_H^0:(c_H-C^0)]^{-1}:E, \qquad
    \sigma_H = c_H:\varepsilon_H, \\
    P^0_{Hijkl} &= -\left(
        \int_H G^0_{ik}(\mathbf{x}-\mathbf{x}')\,\mathrm{d}V'
    \right)_{lj(ij)(kl)}, \qquad \mathbf{x}\in H.

Here :math:`G^0` is the Green tensor of the reference medium,
:math:`lj` denotes differentiation with respect to the coordinates
:math:`x_l` and :math:`x_j`, and :math:`(ij)(kl)` indicates
symmetrization over both index pairs.

For a sphere in an isotropic reference medium, the Eshelby tensor
and its coefficients are given by Eq. (19).

.. math::

    S^{0\,\mathrm{Esh}}_{\mathrm{Sph}}
        &= \alpha^0 J+\beta^0\mathbf{K}, \qquad
    I=J+\mathbf{K}, \qquad J_{ijkl}=\frac{1}{3}\delta_{ij}\delta_{kl}, \\
    \alpha^0 &= \frac{3k^0}{3k^0+4\mu^0}, \qquad
    \beta^0 = \frac{6(k^0+2\mu^0)}{5(3k^0+4\mu^0)}.

The reference bulk and shear moduli are :math:`k^0` and :math:`\mu^0`.
The scalar equations below write these moduli as :math:`K` and :math:`G`.

Write :math:`D` for Zaoui's :math:`\mathbf{K}`. The tensors
:math:`I`, :math:`J`, and :math:`D` map a symmetric strain to
another symmetric strain. In Cartesian components they have shape
:math:`3\times3\times3\times3`.

The identity :math:`I=J+D` leaves the strain unchanged.
The spherical part :math:`J:\varepsilon` describes uniform
expansion or compression, and the deviatoric part
:math:`D:\varepsilon` describes a change in shape at constant
volume.

.. math::

    I:\varepsilon=\varepsilon, \qquad
    J:\varepsilon=\frac{\mathrm{tr}(\varepsilon)}{3}\mathbf{1}_3, \qquad
    D:\varepsilon=\varepsilon-J:\varepsilon.

Here :math:`\mathbf{1}_3` is the ordinary :math:`3\times3` identity
matrix. The :math:`6\times6` Kelvin matrices for :math:`I`,
:math:`J`, and :math:`D` have ranks six, one, and five, respectively.

The spherical calculation uses :math:`C^0=3KJ+2GD`. The relation
:math:`S^{0\,\mathrm{Esh}}_{\mathrm{Sph}}=P^0:C^0` gives the
polarization tensor shared by all spherical grains.

.. math::

    P^0 = \frac{J}{3K+4G} + \frac{3(K+2G)}{5G(3K+4G)}D.

The phase strains, average strain, and overall stiffness estimate
are given by Eq. (20).

.. math::

    \varepsilon_r &= [I+P_r^0:(c_r-C^0)]^{-1}:E^0, \\
    E=\langle\varepsilon\rangle
        &= \left\langle[I+P^0:(c-C^0)]^{-1}\right\rangle:E^0, \\
    C_0^{\mathrm{est}}
        &= \left\langle c:[I+P^0:(c-C^0)]^{-1}\right\rangle
            :\left\langle[I+P^0:(c-C^0)]^{-1}\right\rangle^{-1}.

In this expression, :math:`E^0` is the strain at infinity,
and :math:`E` is the macroscopic strain. The brackets denote the
average over phases, weighted by phase volume fraction. Within the
average, :math:`c` and :math:`P^0` take their values for the grain
being averaged.

In a polycrystal where no phase forms a
distinguished matrix, the reference medium is assigned the
unknown overall stiffness :math:`C^{\mathrm{SC}}`.

.. math::

    C^0=C^{\mathrm{SC}}=C_0^{\mathrm{est}}, \qquad
    P^0=P^{\mathrm{SC}}.

Since the polarization tensor :math:`P^{\mathrm{SC}}` depends on
this stiffness, the estimate is an implicit equation for
:math:`C^{\mathrm{SC}}`.

For phases with positive bulk and shear moduli, uniform stress
gives the Reuss bound on the effective compliance
:math:`S^{\mathrm{eff}}` (Eq. 25).

.. math::

    \Sigma:(\langle s\rangle-S^{\mathrm{eff}}):\Sigma
    \geq 0 \qquad \forall\,\Sigma.

Uniform strain gives the Voigt bound on the effective stiffness
:math:`C^{\mathrm{eff}}` (Eq. 26).

.. math::

    E:(\langle c\rangle-C^{\mathrm{eff}}):E
    \geq 0 \qquad \forall\,E.

Here :math:`\Sigma` denotes the macroscopic stress,
:math:`s=c^{-1}` is the local compliance, and
:math:`S^{\mathrm{eff}}=(C^{\mathrm{eff}})^{-1}`.
These inequalities give bounds on the effective moduli. The C++
solver uses the range of phase shear moduli to bracket its root.

For the spherical grains considered here, the polarization tensor
is the same for all phases and orientations. Write
:math:`A_r=[I+P^0:(c_r-C^0)]^{-1}` for the strain concentration
tensor of a grain of phase :math:`r`. Within an average, :math:`A`
denotes its value for the grain being averaged. Subtracting
:math:`C^0` from the stiffness estimate gives

.. math::

    C_0^{\mathrm{est}}-C^0
    = \langle(c-C^0):A\rangle:\langle A\rangle^{-1}, \qquad
    (c-C^0):A=(P^0)^{-1}:(I-A).

Since :math:`P^0` is common to all grains, the condition
:math:`C_0^{\mathrm{est}}=C^0` is equivalent to
:math:`\langle A\rangle=I`. The average strain equation then gives
:math:`E=E^0`.

For the scalar phases used by BurnMan C++, the stiffness of phase
:math:`r` is :math:`c_r=3K_rJ+2G_rD`. The strain concentration tensor
takes the same form for every grain of that phase. The average and
the two coefficients of :math:`A_r` are

.. math::

   \langle A\rangle &= \sum_r \nu_r A_r, \\
   A_r &= \frac{K+4G/3}{K_r+4G/3}J
         + \frac{G+\zeta}{G_r+\zeta}D, \\
   \zeta &= \frac{G(9K+8G)}{6(K+2G)}.

Since :math:`I=J+D`, both coefficients of :math:`\langle A\rangle`
must equal one. For :math:`G>0`, this gives the coupled equations

.. math::

   \sum_r \nu_r \frac{K_r-K}{K_r+4G/3} &= 0, \\
   \sum_r \nu_r \frac{G_r-G}{G_r+\zeta} &= 0.

Numerical solution
~~~~~~~~~~~~~~~~~~

For a trial shear modulus :math:`G`, the bulk equation gives
:math:`K(G)` explicitly.

.. math::

   K(G)=\frac{\sum_r \nu_r K_r/(K_r+4G/3)}
              {\sum_r \nu_r/(K_r+4G/3)}.

The solver substitutes :math:`K(G)` into the shear equation and uses
Brent's method between the smallest and largest shear moduli of the
occupied phases. It skips zero-volume entries and uses the limit
:math:`G\to0^+` to determine when fluids or empty pores remove the
mixture's shear rigidity.

.. _Zaoui (2002):
   https://doi.org/10.1061/%28ASCE%290733-9399%282002%29128%3A8%28808%29

Computing seismic velocities
----------------------------

The compressional, shear, and bulk sound speeds use the effective
moduli and the density of the assemblage.

.. math::

   V_P = \sqrt{\frac{K_{\mathrm{eff}}+4G_{\mathrm{eff}}/3}{\rho}}, \qquad
   V_S = \sqrt{\frac{G_{\mathrm{eff}}}{\rho}}, \qquad
   V_\Phi = \sqrt{\frac{K_{\mathrm{eff}}}{\rho}}.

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
