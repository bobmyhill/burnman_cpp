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

#include "burnman/optim/roots/damped_newton_solver.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace burnman::optim::roots {

DampedNewtonResult DampedNewtonSolver::solve(
    const Eigen::VectorXd &x0,
    const std::function<Eigen::VectorXd(const Eigen::VectorXd &)> &F_func,
    const std::function<Eigen::MatrixXd(const Eigen::VectorXd &)> &J_func,
    const LinearConstraints &linear_constraints) const {

  if (settings.parameter_tolerances.size() &&
      (settings.parameter_tolerances.size() != x0.size() ||
       !settings.parameter_tolerances.allFinite() ||
       (settings.parameter_tolerances.array() <= 0.0).any())) {
    throw std::invalid_argument(
        "Parameter tolerances must match x and be positive and finite.");
  }
  if (settings.stagnation_iterations < 0)
    throw std::invalid_argument("stagnation_iterations must be nonnegative.");

  if (!x0.size() || !x0.allFinite())
    throw std::invalid_argument(
        "Initial parameters must be finite and nonempty.");
  if (settings.residual_tolerances.size() &&
      (settings.residual_tolerances.size() != x0.size() ||
       !settings.residual_tolerances.allFinite() ||
       (settings.residual_tolerances.array() <= 0.).any()))
    throw std::invalid_argument(
        "Residual tolerances must match F and be positive and finite.");

  // Use the same units for feasibility, rank and projection even when
  // individual inequalities are multiplied by very different factors.
  LinearConstraints normalized = linear_constraints;
  auto &[A, b] = normalized;
  if (A.rows() != b.size() || (A.rows() && A.cols() != x0.size()) ||
      !A.allFinite() || !b.allFinite())
    throw std::invalid_argument(
        "Invalid linear constraint dimensions or values.");
  for (Eigen::Index i = 0; i < A.rows(); ++i) {
    const double scale = A.row(i).cwiseAbs().maxCoeff();
    if (scale > 0.) {
      A.row(i) /= scale;
      b[i] /= scale;
    } else if (b[i] > 0.) {
      throw std::invalid_argument(
          "A constant linear inequality is infeasible.");
    }
  }
  if (A.rows() && ((A * x0 + b).array() >= settings.eps).any())
    throw std::invalid_argument(
        "Initial parameters violate the linear constraints.");

  DampedNewtonResult sol;
  DampedNewtonSolverState state{x0, F_func, normalized};
  if (settings.stagnation_iterations) {
    state.progress_x = state.x;
    state.progress_F = state.F;
  }

  if (this->settings.store_iterates) {
    // Initialise Iterates in-place
    sol.iteration_history.emplace();
    sol.iteration_history->x.push_back(state.x);
    sol.iteration_history->F.push_back(state.F);
    sol.iteration_history->lambda.push_back(state.lambda);
  }

  // Main loop
  while (state.n_iterations < this->settings.max_iterations &&
         !state.minimum_lambda && !state.persistent_bound_violation &&
         !state.converged && !state.stagnated && !state.singular_failure) {
    state.J = J_func(state.x);
    if (!state.J.allFinite() || !state.F.allFinite()) {
      state.singular_failure = true;
      break;
    }
    factorize(state);
    state.dx = solve_linear(-state.F, state);
    if (!state.dx.allFinite()) {
      state.singular_failure = true;
      break;
    }
    if (state.jacobian_rank < state.x.size() &&
        (state.dx.array().abs() < step_tolerances(state.x.size())).all() &&
        !residual_converged(state.F, state)) {
      state.singular_failure = true;
      break;
    }
    state.dx_norm = state.dx.norm();
    state.lambda_bounds = this->settings.lambda_bounds_func(state.dx, state.x);
    state.h = state.lambda * (state.dxbar - state.dx).norm() * state.dx_norm /
              (state.dx_prev.norm() * state.dxbar.norm());
    update_lambda(state);

    state.x_j = state.x + state.lambda * state.dx;
    state.c_x_j = evaluate_constraints(state.x_j, state);

    if ((state.c_x_j.array() >= this->settings.eps).any()) {
      // Updates lambda, x_j, violated_constraints in place
      constrain_step_to_feasible_region(state);
    }
    if (state.lambda < this->settings.eps) {
      // Updates dx, lambda, x_j, persistent_bound_violation
      lagrangian_walk_along_constraints(state);
    }

    if (state.persistent_bound_violation || !state.x_j.allFinite() ||
        (evaluate_constraints(state.x_j, state).array() >= settings.eps)
            .any()) {
      state.persistent_bound_violation = true;
      break;
    }
    state.F_j = F_func(state.x_j);
    state.dxbar_j = solve_linear(-state.F_j, state);
    state.dxbar_j_norm = state.dxbar_j.norm();
    state.converged = is_converged(state);
    state.require_posteriori_loop = !state.converged;
    posteriori_loop(state);
    if (state.converged) {
      state.x = state.x_j;
      state.F = state.F_j;
    }
    if (settings.stagnation_iterations && !state.converged &&
        !state.minimum_lambda && !state.persistent_bound_violation)
      check_stagnation(state);

    // Store history
    // TODO: factor out store_iteration?
    if (this->settings.store_iterates) {
      sol.iteration_history->x.push_back(state.x);
      sol.iteration_history->F.push_back(state.F);
      sol.iteration_history->lambda.push_back(state.lambda);
    }
    ++state.n_iterations;
  }

  // Final adjustments for constraints
  if (state.converged && !state.persistent_bound_violation) {
    state.x = state.x_j;
    const Eigen::VectorXd polished = state.x_j + state.dxbar_j;
    if (polished.allFinite() &&
        (evaluate_constraints(polished, state).array() <= 0.).all()) {
      const Eigen::VectorXd polished_F = F_func(polished);
      if (residual_converged(polished_F, state))
        state.x = polished;
    }
  }

  // Store result
  sol.x = state.x;
  sol.F = F_func(sol.x);
  sol.J = J_func(sol.x);
  sol.F_norm = sol.F.norm();
  state.J = sol.J;
  if (state.J.allFinite())
    factorize(state);
  sol.jacobian_rank = state.jacobian_rank;
  state.converged = state.converged && residual_converged(sol.F, state);
  sol.n_iterations = state.n_iterations;
  make_termination_info(sol, state);

  return sol;
}

// Equilibrate before testing rank: pressure, temperature and composition
// columns (or differently scaled equations) must not be discarded for their
// units.
void DampedNewtonSolver::factorize(DampedNewtonSolverState &state) const {
  state.row_weights = state.J.cwiseAbs().rowwise().maxCoeff().unaryExpr(
      [](double v) { return v > 0. ? 1. / v : 1.; });
  Eigen::MatrixXd balanced = state.row_weights.asDiagonal() * state.J;
  state.column_scales =
      balanced.cwiseAbs().colwise().maxCoeff().transpose().unaryExpr(
          [](double v) { return v > 0. ? 1. / v : 1.; });
  balanced *= state.column_scales.asDiagonal();
  state.luJ.compute(balanced);
  // LU's condition estimator can look benign even for duplicate columns.
  state.svdJ = Eigen::JacobiSVD<Eigen::MatrixXd>(
      balanced, Eigen::ComputeThinU | Eigen::ComputeThinV);
  state.svdJ.setThreshold(1. / settings.condition_threshold_lstsq);
  state.jacobian_rank = state.svdJ.rank();
  const auto &values = state.svdJ.singularValues();
  state.use_svd =
      state.jacobian_rank < state.J.cols() ||
      values[values.size() - 1] < values[0] / settings.condition_threshold_lu;
}

Eigen::VectorXd
DampedNewtonSolver::solve_linear(const Eigen::VectorXd &rhs,
                                 const DampedNewtonSolverState &state) const {
  const Eigen::VectorXd weighted = rhs.cwiseProduct(state.row_weights);
  const Eigen::VectorXd dx = state.use_svd ? state.svdJ.solve(weighted).eval()
                                           : state.luJ.solve(weighted).eval();
  return dx.cwiseProduct(state.column_scales);
}

bool DampedNewtonSolver::residual_converged(
    const Eigen::VectorXd &F, const DampedNewtonSolverState &state) const {
  if (!F.allFinite())
    return false;
  if (settings.residual_tolerances.size())
    return (F.cwiseAbs().array() <= settings.residual_tolerances.array()).all();
  // A pseudoinverse can return a zero correction for an inconsistent system.
  return state.jacobian_rank == state.x.size() ||
         F.cwiseProduct(state.row_weights).norm() <= settings.tol;
}

Eigen::VectorXd DampedNewtonSolver::evaluate_constraints(
    const Eigen::VectorXd &x, const DampedNewtonSolverState &state) const {
  const auto &[A, b] = state.linear_constraints;
  return A.rows() ? (A * x + b).eval() : Eigen::VectorXd(0);
}

void DampedNewtonSolver::update_lambda(DampedNewtonSolverState &state) const {
  // TODO: move assert of lambda bounds validity to function
  // at call of lambda_bounds_func
  // e.g. assert(lambda_bounds.second < 1.0 + eps);
  double lambda_j = std::min(1.0 / (state.h + this->settings.eps),
                             state.lambda_bounds.second);
  state.lambda = std::max(lambda_j, state.lambda_bounds.first);
}

Eigen::ArrayXd DampedNewtonSolver::step_tolerances(Eigen::Index size) const {
  return settings.parameter_tolerances.size()
             ? settings.parameter_tolerances.array().eval()
             : Eigen::ArrayXd::Constant(size, settings.tol);
}

bool DampedNewtonSolver::is_converged(
    const DampedNewtonSolverState &state) const {
  const auto tolerances = step_tolerances(state.x.size());
  bool simplified_step_below_tol =
      (state.dxbar_j.array().abs() < tolerances).all();
  bool full_step_below_tol =
      (state.dx.array().abs() < (10.0 * tolerances).sqrt()).all();
  bool lambda_is_max =
      std::abs(state.lambda - state.lambda_bounds.second) < this->settings.eps;
  return simplified_step_below_tol && full_step_below_tol && lambda_is_max &&
         residual_converged(state.F_j, state);
}

void DampedNewtonSolver::check_stagnation(
    DampedNewtonSolverState &state) const {
  const auto tolerances = step_tolerances(state.x.size());
  bool progress =
      ((state.x - state.progress_x).array().abs() > tolerances).any();
  if (!progress) {
    // Compare both residuals through the same Jacobian. Corrections have
    // parameter units, avoiding a norm that mixes e.g. Pa and J/mol.
    const double before =
        (solve_linear(state.progress_F, state).array() / tolerances)
            .abs()
            .maxCoeff();
    const double after =
        (solve_linear(state.F, state).array() / tolerances).abs().maxCoeff();
    progress = !std::isfinite(before) || !std::isfinite(after) ||
               after < before * (1. - settings.eps);
  }
  if (progress) {
    state.progress_x = state.x;
    state.progress_F = state.F;
    state.stagnant_iterations = 0;
  } else {
    state.stagnated =
        ++state.stagnant_iterations >= settings.stagnation_iterations;
  }
}

void DampedNewtonSolver::constrain_step_to_feasible_region(
    DampedNewtonSolverState &state) const {
  const Eigen::VectorXd c_x = evaluate_constraints(state.x, state);
  auto &crossings = state.violated_constraints;
  crossings.clear();
  for (Eigen::Index i = 0; i < state.n_constraints; ++i) {
    if (state.c_x_j[i] >= settings.eps) {
      // The ratio alone measures a fraction of the damped trial.
      const double fraction = c_x[i] / (c_x[i] - state.c_x_j[i]);
      crossings.emplace_back(i, state.lambda * fraction);
    }
  }
  std::sort(crossings.begin(), crossings.end(),
            [](const auto &a, const auto &b) { return a.second < b.second; });
  state.lambda = crossings.front().second;
  state.x_j = state.x + state.lambda * state.dx;
}

Eigen::VectorXd DampedNewtonSolver::solve_subject_to_constraints(
    const Eigen::VectorXd &x, const Eigen::MatrixXd &J,
    const Eigen::MatrixXd &A, const Eigen::VectorXd &b) const {
  const Eigen::Index n = x.size(), m = A.rows();
  if (m == 0)
    return x;

  // Scale the quadratic part of the KKT system to match the normalised
  // constraints. This only changes the units of the Lagrange multipliers.
  Eigen::MatrixXd H = J.transpose() * J;
  H.diagonal().array() += settings.regularisation;
  const double scale = H.norm();
  if (scale > 0.)
    H /= scale;
  Eigen::MatrixXd kkt = Eigen::MatrixXd::Zero(n + m, n + m);
  kkt.topLeftCorner(n, n) = H;
  kkt.topRightCorner(n, m) = A.transpose();
  kkt.bottomLeftCorner(m, n) = A;

  Eigen::JacobiSVD<Eigen::MatrixXd> svd(kkt, Eigen::ComputeFullU |
                                                 Eigen::ComputeFullV);
  const auto &values = svd.singularValues();
  const bool use_lu =
      values[n + m - 1] > values[0] / settings.condition_threshold_lu;
  Eigen::PartialPivLU<Eigen::MatrixXd> lu;
  if (use_lu)
    lu.compute(kkt);
  else
    svd.setThreshold(settings.eps * static_cast<double>(n + m));

  // Reuse the factorisation for one correction if subtracting a large
  // displacement loses the small offset of an active boundary.
  auto correction = [&](const Eigen::VectorXd &residual) -> Eigen::VectorXd {
    Eigen::VectorXd rhs = Eigen::VectorXd::Zero(n + m);
    rhs.tail(m) = -residual;
    if (use_lu)
      return lu.solve(rhs).head(n);
    return svd.solve(rhs).head(n);
  };
  const Eigen::VectorXd point = x + correction(A * x + b);
  const Eigen::VectorXd Ax = A * point;
  const Eigen::VectorXd residual = Ax + b;
  const Eigen::VectorXd terms = A.cwiseAbs() * point.cwiseAbs();
  const Eigen::ArrayXd tolerance =
      settings.eps * (terms + b.cwiseAbs()).array().min(1.);
  if (((residual.array() != 0.) && (residual.array().abs() >= tolerance))
          .any()) {
    // Allow for cancellation along oblique boundaries. A bound on a
    // single coordinate needs no inward shift.
    const Eigen::VectorXd margin = settings.eps * (terms - Ax.cwiseAbs());
    const Eigen::VectorXd refined = point + correction(residual + margin);
    const Eigen::VectorXd error = A * refined + b;
    // Parallel bounds need not have a common boundary. Reduce the largest
    // violation first, then improve accuracy without losing feasibility.
    const bool improved =
        residual.maxCoeff() >= settings.eps
            ? error.maxCoeff() < residual.maxCoeff()
            : error.maxCoeff() < settings.eps &&
                  error.cwiseAbs().maxCoeff() < residual.cwiseAbs().maxCoeff();
    if (improved)
      return refined;
  }
  return point;
}

void DampedNewtonSolver::lagrangian_walk_along_constraints(
    DampedNewtonSolverState &state) const {
  const auto &A = state.linear_constraints.first;
  const auto &b = state.linear_constraints.second;
  std::vector<Eigen::Index> active;
  for (const auto &[i, fraction] : state.violated_constraints)
    if (fraction < settings.eps)
      active.push_back(i);

  const Eigen::VectorXd trial = state.x + state.dx;
  auto project = [&](const auto &indices) {
    return solve_subject_to_constraints(
        trial, state.J, A(indices, Eigen::indexing::all), b(indices));
  };

  // At a corner, release a boundary only if moving along the others
  // takes us inside it. Otherwise keep all active constraints.
  Eigen::VectorXd point;
  if (static_cast<Eigen::Index>(active.size()) >= state.x.size() &&
      Eigen::FullPivLU<Eigen::MatrixXd>(A(active, Eigen::indexing::all))
              .rank() == state.x.size()) {
    for (auto it = active.begin(); it != active.end(); ++it) {
      auto remaining = active;
      remaining.erase(remaining.begin() + (it - active.begin()));
      const Eigen::VectorXd candidate = project(remaining);
      if (A.row(*it).dot(candidate) + b[*it] < 0.) {
        point = candidate;
        break;
      }
    }
  }
  if (!point.size())
    point = project(active);

  // For the fixed linear solve B, the derivative at t = 0 of
  // 0.5 ||B F(x + t v)||^2 is -dx dot (B J v). For a full-rank Jacobian
  // B J v = v. Test the slope directly to avoid differencing close norms.
  const Eigen::VectorXd v = point - state.x;
  const Eigen::VectorXd change =
      state.jacobian_rank == v.size() ? v : solve_linear(state.J * v, state);
  const double roundoff = static_cast<double>(v.size()) * settings.eps *
                          state.dx.cwiseAbs().dot(change.cwiseAbs());
  if (v.norm() < settings.eps || state.dx.dot(change) <= roundoff) {
    state.persistent_bound_violation = true;
    return;
  }

  // Backtracking uses the projected direction and its bounds, but still
  // compares the correction norm with the original Newton step norm.
  state.dx = v;
  state.lambda_bounds = settings.lambda_bounds_func(state.dx, state.x);
  state.lambda = state.lambda_bounds.second;
  state.x_j =
      state.lambda == 1. ? point : (state.x + state.lambda * state.dx).eval();

  // Projection can cross a boundary that the original trial satisfied.
  state.c_x_j = evaluate_constraints(state.x_j, state);
  if ((state.c_x_j.array() >= settings.eps).any()) {
    constrain_step_to_feasible_region(state);
    if (state.lambda <= 0.) {
      state.persistent_bound_violation = true;
      return;
    }
    // The shortened step can round just outside the new boundary.
    if ((evaluate_constraints(state.x_j, state).array() >= settings.eps)
            .any()) {
      state.lambda *= 0.5;
      state.x_j = state.x + state.lambda * state.dx;
    }
  }
}

void DampedNewtonSolver::posteriori_loop(DampedNewtonSolverState &state) const {
  // Make local variables
  Eigen::VectorXd x_j = state.x_j;
  Eigen::VectorXd dxbar_j = state.dxbar_j;
  double dxbar_j_norm = state.dxbar_j_norm;
  while (state.require_posteriori_loop && !state.minimum_lambda &&
         !state.persistent_bound_violation) {
    if (dxbar_j_norm <= state.dx_norm) {
      if (dxbar_j_norm <= this->settings.eps &&
          residual_converged(state.F_func(x_j), state)) {
        state.converged = true;
      }
      state.x_j = x_j;
      state.dxbar_j = dxbar_j;
      state.x = x_j;
      state.F = state.F_func(x_j);
      state.F_j = state.F;
      state.dxbar_j_norm = dxbar_j_norm;
      state.dxbar = dxbar_j;
      state.dx_prev = state.dx;
      state.require_posteriori_loop = false;
    } else {
      // A boundary can already have limited the step below the minimum.
      // Backtracking must never enlarge such a step.
      if (state.lambda - state.lambda_bounds.first < settings.eps) {
        state.minimum_lambda = true;
        break;
      }
      double h_j = (2.0 / state.lambda) *
                   (dxbar_j - (1.0 - state.lambda) * state.dx).norm() /
                   state.dx_norm;
      double lambda_j = std::min(state.lambda_bounds.second, 1.0 / h_j);
      state.lambda = std::min(lambda_j, state.lambda / 2.0);
      state.lambda = std::max(state.lambda, state.lambda_bounds.first);
      x_j = state.x + state.lambda * state.dx;
      if (!x_j.allFinite() ||
          (evaluate_constraints(x_j, state).array() >= settings.eps).any()) {
        state.persistent_bound_violation = true;
        break;
      }
      Eigen::VectorXd F_j = state.F_func(x_j);
      dxbar_j = solve_linear(-F_j, state);
      dxbar_j_norm = dxbar_j.norm();
    }
  }
}

void DampedNewtonSolver::make_termination_info(
    DampedNewtonResult &sol, const DampedNewtonSolverState &state) const {
  sol.success = state.converged;
  const bool singular = state.jacobian_rank < state.x.size();
  if (sol.success) {
    sol.code = singular ? 5 : 0;
    sol.message = "The solver successfully found a root after " +
                  std::to_string(state.n_iterations) + " iterations.";
  } else {
    if (state.singular_failure ||
        (singular && !state.persistent_bound_violation)) {
      sol.code = 6;
      sol.message = "The singular Jacobian could not produce a converged root.";
    } else if (state.minimum_lambda) {
      sol.code = 1;
      sol.message = "The function is too non-linear for lower lambda bound (" +
                    std::to_string(state.lambda_bounds.first) + ").";
    } else if (state.persistent_bound_violation) {
      sol.code = 2;
      std::string s = "[";
      for (std::size_t i = 0; i < state.violated_constraints.size(); ++i) {
        s += std::to_string(state.violated_constraints[i].first);
        if (i != state.violated_constraints.size() - 1) {
          s += ", ";
        }
      }
      s += "]";
      sol.message =
          std::string("The descent vector crosses the constraints with ") +
          "the following indices: " + s + ".";
    } else if (state.stagnated) {
      sol.code = 4;
      sol.message = "The solver stagnated without convergence for " +
                    std::to_string(settings.stagnation_iterations) +
                    " iterations.";
    } else if (state.n_iterations == this->settings.max_iterations) {
      sol.code = 3;
      sol.message = "The solver reached max_iterations (" +
                    std::to_string(this->settings.max_iterations) + ").";
    } else {
      // Silently might be better? Return code=-1
      sol.code = -1;
      sol.message = "Error: Unknown termination of solver.";
    }
  }
}

} // namespace burnman::optim::roots
