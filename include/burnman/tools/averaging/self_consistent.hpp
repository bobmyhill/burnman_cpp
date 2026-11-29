// ------------------------------------------------------
//
// SPDX-License-Identifier: GPL-3.0-or-later
//
// SPDX-FileCopyrightText: Copyright (C) 2026 by the BurnMan Team.
//
// This file is part of BurnMan.
// Detailed license information is in the LICENSE document.
//
// ------------------------------------------------------

#ifndef BURNMAN_TOOLS_AVERAGING_SELF_CONSISTENT_HPP_INCLUDED
#define BURNMAN_TOOLS_AVERAGING_SELF_CONSISTENT_HPP_INCLUDED

#include "burnman/tools/averaging/averaging_base.hpp"

namespace burnman::averaging {

/**
 * @class SelfConsistent
 * @brief Spherical self-consistent elastic moduli for scalar phases.
 *
 * Each phase enters through its scalar bulk and shear moduli. The grains
 * are spherical and isotropic, and the reference medium has the unknown
 * effective stiffness of the aggregate. See utils::self_consistent_fn()
 * for the scalar solver.
 *
 * Budiansky (1965), https://doi.org/10.1016/0022-5096(65)90011-6, gives
 * an early treatment for isotropic constituents with nearly spherical grains.
 * The scalar equations are the spherical, isotropic specialization of
 * Zaoui (2002), Eqs. (18)–(20),
 * https://doi.org/10.1061/(ASCE)0733-9399(2002)128:8(808).
 *
 * Nonnegative phase moduli are supported, including fluids and empty pores.
 * Zero-volume phases are ignored. Phase volumes need not sum to one.
 */
class SelfConsistent : public AveragingScheme {
public:
  double average_bulk_moduli(const Eigen::ArrayXd &volumes,
                             const Eigen::ArrayXd &bulk_moduli,
                             const Eigen::ArrayXd &shear_moduli) const override;

  double
  average_shear_moduli(const Eigen::ArrayXd &volumes,
                       const Eigen::ArrayXd &bulk_moduli,
                       const Eigen::ArrayXd &shear_moduli) const override;
};

} // namespace burnman::averaging

#endif // BURNMAN_TOOLS_AVERAGING_SELF_CONSISTENT_HPP_INCLUDED
