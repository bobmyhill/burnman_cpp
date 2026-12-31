// ------------------------------------------------------
//
// SPDX-License-Identifier: GPL-3.0-or-later
//
// SPDX-FileCopyrightText: Copyright (C) 2025-2026 by the BurnMan Team.
//
// This file is part of BurnMan.
//
// Detailed license information governing the source code
// and contributions can be found in the LICENSE document.
//
// ------------------------------------------------------

#ifndef BURNMAN_OPTIM_ROOTS_DAMPED_NEWTON_HPP_INCLUDED
#define BURNMAN_OPTIM_ROOTS_DAMPED_NEWTON_HPP_INCLUDED

#include "burnman/optim/roots/damped_newton_state.hpp"
#include "burnman/optim/roots/damped_newton_types.hpp"
#include <Eigen/Dense>
#include <functional>
#include <utility>

namespace burnman {
namespace optim {
namespace roots {

/**
 * @class DampedNewtonSolver
 * @brief Damped Newton solver with linear inequality constraints
 * TODO: Docs
 */
class DampedNewtonSolver {

public:
  /**
   * @brief Construct solver with optional settings
   * @param solver_settings Solve parameters (default-intialised)
   */
  explicit DampedNewtonSolver(DampedNewtonSettings solver_settings = {})
      : settings(std::move(solver_settings)) {}

  /**
   * @brief Solve F(x) = 0 with optional linear constraints
   *
   * @param x0 Initial guess
   * @param F Objective function to solve
   * @param J Jacobian of F
   * @param linear_constraints Optional linear inequality constraints (A·x + b
   * <= 0). Each nonconstant inequality is divided by the largest absolute
   * coefficient in its row before testing the initial point.
   *
   * @return DampedNewtonResult
   */
  [[nodiscard]] DampedNewtonResult
  solve(const Eigen::VectorXd &x0,
        const std::function<Eigen::VectorXd(const Eigen::VectorXd &)> &F,
        const std::function<Eigen::MatrixXd(const Eigen::VectorXd &)> &J,
        const LinearConstraints &linear_constraints = {
            Eigen::MatrixXd(0, 0), Eigen::VectorXd(0)}) const;

private:
  DampedNewtonSettings settings;

  void factorize(DampedNewtonSolverState &state) const;
  Eigen::VectorXd solve_linear(const Eigen::VectorXd &rhs,
                               const DampedNewtonSolverState &state) const;
  bool residual_converged(const Eigen::VectorXd &F,
                          const DampedNewtonSolverState &state) const;

  /**
   * @brief Evaluates the linear constraints (A·x + b)
   */
  Eigen::VectorXd
  evaluate_constraints(const Eigen::VectorXd &x,
                       const DampedNewtonSolverState &state) const;

  /**
   * @brief Updates the damping factor, λ.
   *
   * Updates the damping factor for the current x and dx given a
   * heuristic, h, and the bounds lambda_bounds.
   *
   * Modifies state.lambda
   */
  void update_lambda(DampedNewtonSolverState &state) const;

  /**
   * @brief Solve a constrained Newton correction step using the KKT system.
   *
   * Computes a correction \f$dx\f$ that minimises \f$dx^T H dx\f$
   * subject to linear equality constraints derived from the currently active
   * inequality constraints.
   *
   * The Karush-Kuhn-Tucker (KKT) system is
   * \f[
   *  \begin{bmatrix}
   *    H & A^T \\
   *    A & 0
   *  \end{bmatrix}
   *  \begin{bmatrix}
   *    dx \\
   *    \lambda
   *  \end{bmatrix}
   *  =
   *  - \begin{bmatrix}
   *      0 \\
   *      A x + b
   *    \end{bmatrix}
   * \f]
   *
   *  - \f$H\f$ is \f$J^T J + \alpha I\f$ divided by its Frobenius norm
   *    when that norm is nonzero.
   *  - \f$\alpha\f$ is the regularisation parameter \c settings.regularisation.
   *  - \f$\lambda\f$ contains the Lagrange multipliers.
   *
   * The KKT system is solved by LU decomposition if well conditioned
   * and by truncated SVD otherwise. If rounding leaves the projected point
   * off an active boundary, the same factorisation is used for one refinement.
   *
   * @param x Unconstrained full Newton trial point.
   * @param J Jacobian of F at the start of the Newton step.
   * @param A Normalised rows of the active linear constraints.
   * @param b Corresponding normalised constraint offsets.
   *
   * @return Projected trial point, x + dx.
   */
  Eigen::VectorXd solve_subject_to_constraints(const Eigen::VectorXd &x,
                                               const Eigen::MatrixXd &J,
                                               const Eigen::MatrixXd &A,
                                               const Eigen::VectorXd &b) const;

  /**
   * @brief Project a trial Newton step back into the feasible region
   *
   * The function checks if a trial point x_j = x + lambda·dx violates any
   * linear constraints (A·x + b <= 0). If so, it computes the maximum
   * allowable step scaling factor to remain feasible, reduces lambda
   * accordingly, and updates the trial iterate.
   *
   * The limiting step fraction for each violated constraint is
   *   lambda_i = lambda · c_x[i] / (c_x[i] - c_x_j[i])
   * where c_x and c_x_j are the constraint function values at x and x_j.
   * Multiplying by lambda expresses each fraction relative to the full
   * step dx. The smallest lambda_i sets the step to the first boundary.
   *
   * @param state Current solver state.
   *   - state.x Current solution vector
   *   - state.dx Current Newton step direction
   *   - state.lambda Current damping factor (updated in place)
   *   - state.x_j Current trial iterate, x + lambda·dx (updated in place)
   *   - state.c_x_j Constraint values at the original trial iterate
   *   - state.violated_constraints List of (index, lambda_i) pairs,
   *     sorted in ascending order of lambda_i
   */
  void constrain_step_to_feasible_region(DampedNewtonSolverState &state) const;

  /**
   * @brief Attempts to find a constrained Newton step
   *
   * This function attempts to find a constrained Newton step when a step
   * along the standard Newton direction would violate active linear
   * inequality constraints (A·x + b <= 0).
   * It uses Lagrange multipliers to project the full Newton trial point
   * onto the active boundaries. If the projected direction locally decreases
   * the simplified Newton step norm, the solver recomputes the damping
   * bounds and checks the new trial point against all constraints.
   *
   * @param state Current solver state.
   *   - state.x Current solution vector
   *   - state.J Current Jacobian matrix J(x)
   *   - state.violated_constraints List of (index, limiting step fraction)
   *     pairs. Fractions below settings.eps identify active constraints.
   *   - state.dx Newton step direction (replaced by the projected direction)
   *   - state.lambda_bounds Damping bounds for the projected direction
   *   - state.lambda Current damping factor (updated in place)
   *   - state.x_j Current trial iterate, x + lambda·dx (updated in place)
   *   - state.persistent_bound_violation Set if the solver cannot take
   *     a feasible step along a descent direction
   */
  void lagrangian_walk_along_constraints(DampedNewtonSolverState &state) const;

  /**
   * @brief Checks solve convergence
   *
   * Successful convergence requires meeting three criteria:
   *   - dx(simplified Newton step) < tol
   *   - dx(full Newton step) < sqrt(10*tol)
   *   - lambda = max (1 for full Newton step)
   */
  bool is_converged(const DampedNewtonSolverState &state) const;

  /// Step tolerances shared by convergence and stagnation checks.
  Eigen::ArrayXd step_tolerances(Eigen::Index size) const;

  /// Track negligible movement without a decreasing Newton correction.
  void check_stagnation(DampedNewtonSolverState &state) const;

  /**
   * @brief A posteriori step-size control loop
   *
   * Performs Deuflhard's a posteriori step-size control for the damped
   * Newton method.
   *
   * After computing a trial point x_j = x + lambda·dx, this loop checks
   * whether the norm of the simplified Newton step at x_j is at most
   * the norm of the original, unconstrained Newton step. If it is larger,
   * the damping factor lambda is reduced along the current direction
   * until the test passes or the minimum lambda bound is reached.
   */
  void posteriori_loop(DampedNewtonSolverState &state) const;

  /**
   * @brief Sets solver termination info codes and message.
   */
  void make_termination_info(DampedNewtonResult &sol,
                             const DampedNewtonSolverState &state) const;
};

} // namespace roots
} // namespace optim
} // namespace burnman

#endif // BURNMAN_OPTIM_ROOTS_DAMPED_NEWTON_HPP_INCLUDED
