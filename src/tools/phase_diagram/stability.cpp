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

#include "burnman/tools/phase_diagram/stability.hpp"
#include "burnman/eos/slb.hpp"
#include "burnman/tools/equilibration/equality_constraint_variants.hpp"
#include "burnman/tools/phase_diagram/continuation.hpp"
#include "burnman/tools/phase_diagram/domain.hpp"
#include "burnman/tools/polytope.hpp"
#include "burnman/utils/constants.hpp"
#include "burnman/utils/index_utils.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <nlopt.hpp>
#include <set>
#include <sstream>
#include <stdexcept>
namespace burnman::phase_diagrams::detail {
namespace {
Eigen::MatrixXd composition_vertices(const Eigen::MatrixXd &bounds) {
  Eigen::MatrixXd equalities = Eigen::MatrixXd::Ones(1, bounds.rows() + 1);
  equalities(0, 0) = -1.;
  Eigen::MatrixXd inequalities =
      Eigen::MatrixXd::Zero(bounds.cols(), bounds.rows() + 1);
  inequalities.rightCols(bounds.rows()) = bounds.transpose();
  polytope::MaterialPolytope domain(equalities, inequalities);
  if (domain.is_empty() || !domain.is_bounded())
    throw std::invalid_argument("Solution endmember constraints must give a "
                                "nonempty bounded domain.");
  return domain.get_vertices();
}
enum class MixingTest { Lower, Flat, Barrier };
bool mixing_test(const Solution &solution, double pressure, double temperature,
                 const Eigen::VectorXd &left, const Eigen::VectorXd &right,
                 MixingTest test = MixingTest::Lower) {
  // Endmember energies are affine in composition. Only the excess term can
  // distinguish separate copies from their homogeneous mixture.
  const auto &model = solution.get_solution_model();
  auto excess = [&](const Eigen::VectorXd &composition) {
    return model->compute_excess_gibbs_free_energy(pressure, temperature,
                                                   composition.array());
  };
  const double gl = excess(left), gr = excess(right);
  if (!std::isfinite(gl) || !std::isfinite(gr))
    return test == MixingTest::Barrier;
  for (double fraction : {.25, .5, .75}) {
    double mixed = excess((1. - fraction) * left + fraction * right);
    double linear = (1. - fraction) * gl + fraction * gr;
    double tolerance =
        32. * std::numeric_limits<double>::epsilon() *
        std::max({1., std::abs(gl), std::abs(gr), std::abs(mixed)});
    if (!std::isfinite(mixed))
      return test == MixingTest::Barrier;
    if (test == MixingTest::Lower && mixed < linear - tolerance)
      return true;
    if (test == MixingTest::Barrier && mixed > linear + tolerance)
      return true;
    if (test == MixingTest::Flat && std::abs(mixed - linear) > tolerance)
      return false;
  }
  return test == MixingTest::Flat;
}
} // namespace
std::shared_ptr<Material> clone(const std::shared_ptr<Material> &phase) {
  if (auto s = std::dynamic_pointer_cast<Solution>(phase)) {
    std::shared_ptr<Solution> out;
    if (auto face = std::dynamic_pointer_cast<FaceSolution>(phase))
      out = std::make_shared<FaceSolution>(*s, face->original_basis);
    else
      out = std::make_shared<Solution>(*s);
    auto m = s->get_solution_model();
    if (auto r =
            dynamic_cast<const solution_models::SymmetricRegularSolution *>(
                m.get()))
      out->set_solution_model(
          std::make_shared<solution_models::SymmetricRegularSolution>(*r));
    else if (auto asymmetric = dynamic_cast<
                 const solution_models::AsymmetricRegularSolution *>(m.get()))
      out->set_solution_model(
          std::make_shared<solution_models::AsymmetricRegularSolution>(
              *asymmetric));
    else if (const auto *model = m.get();
             typeid(*model) == typeid(solution_models::IdealSolution))
      out->set_solution_model(std::make_shared<solution_models::IdealSolution>(
          *static_cast<const solution_models::IdealSolution *>(model)));
    else
      throw std::invalid_argument("Phase diagrams support ideal and "
                                  "symmetric/asymmetric regular solutions.");
    out->reset_cache();
    return out;
  }
  if (auto face = std::dynamic_pointer_cast<FaceMineral>(phase))
    return std::make_shared<FaceMineral>(*face, face->original_basis);
  if (auto m = std::dynamic_pointer_cast<Mineral>(phase))
    return std::make_shared<Mineral>(*m);
  throw std::invalid_argument(
      "Phase diagram candidates must be minerals or solutions.");
}
ConstraintList constraints(std::unique_ptr<EqualityConstraint> a,
                           std::unique_ptr<EqualityConstraint> b) {
  ConstraintList c(2);
  c[0].push_back(std::move(a));
  c[1].push_back(std::move(b));
  return c;
}
Engine::Engine(const types::FormulaMap &composition,
               const std::vector<std::shared_ptr<Material>> &candidates,
               const Settings &opts, const CompositionSection &path)
    : bulk(composition), section(path), bulk_start(composition),
      settings(opts) {
  if (!has_composition_axis(section.type) && !section.composition_end.empty())
    throw std::invalid_argument(
        "A composition endpoint requires an X diagram.");
  if (has_composition_axis(section.type)) {
    if (section.composition_end.empty())
      throw std::invalid_argument("X diagrams require a composition endpoint.");
    double end_total = 0.;
    for (const auto &entry : bulk_start)
      section.composition_end.try_emplace(entry.first, 0.);
    for (const auto &[element, amount] : section.composition_end) {
      if (!std::isfinite(amount) || amount < 0.)
        throw std::invalid_argument(
            "Composition endpoints must be finite and nonnegative.");
      end_total += amount;
      bulk.try_emplace(element, 0.);
      bulk_start.try_emplace(element, 0.);
    }
    if (end_total <= 0.)
      throw std::invalid_argument(
          "Composition endpoints must have positive amounts.");
  }
  if (candidates.empty() || bulk.empty())
    throw std::invalid_argument(
        "Supply a nonempty elemental bulk and candidate phases.");
  if (settings.pressure_seeds < 2 || settings.temperature_seeds < 2 ||
      settings.composition_seeds < 2 || settings.entropy_seeds < 2 ||
      settings.volume_seeds < 2 || settings.max_refinement_iterations < 1 ||
      settings.minimization_starts < 1 || settings.max_phase_instances < 1 ||
      settings.max_trace_steps < 2 || settings.max_lines < 1 ||
      settings.max_recovery_passes < 0 || settings.max_recovery_passes > 5 ||
      !(std::isfinite(settings.step) && settings.step > 0 &&
        settings.step <= .2 && std::isfinite(settings.min_step) &&
        settings.min_step > 0 && settings.min_step < settings.step) ||
      !(std::isfinite(settings.affinity_tolerance) &&
        settings.affinity_tolerance > 0) ||
      !(std::isfinite(settings.mass_balance_tolerance) &&
        settings.mass_balance_tolerance > 0) ||
      !(std::isfinite(settings.amount_tolerance) &&
        settings.amount_tolerance > 0 && settings.amount_tolerance < .01) ||
      !(std::isfinite(settings.composition_tolerance) &&
        settings.composition_tolerance > 0) ||
      !(std::isfinite(settings.node_tolerance) && settings.node_tolerance > 0 &&
        settings.node_tolerance < .1))
    throw std::invalid_argument("Invalid phase diagram settings.");
  std::set<std::string> names, els;
  double sum = 0;
  for (auto &[el, n] : bulk) {
    if (!std::isfinite(n) || n < 0)
      throw std::invalid_argument(
          "Bulk amounts must be finite and nonnegative.");
    els.insert(el);
    sum += n;
  }
  if (sum <= 0)
    throw std::invalid_argument("Bulk must have positive total amount.");
  for (auto &input : candidates) {
    if (!input)
      throw std::invalid_argument("Null phase candidate.");
    if (!names.insert(input->get_name()).second)
      throw std::invalid_argument("Candidate phase names must be unique; "
                                  "solution copies are generated internally.");
    Phase phase;
    phase.material = clone(input);
    phase.solution = std::dynamic_pointer_cast<Solution>(phase.material);
    std::vector<types::FormulaMap> formulae;
    if (phase.solution) {
      auto m = phase.solution->get_solution_model();
      for (auto &em : m->endmembers)
        formulae.push_back(em.get_formula());
      phase.occupancies = phase.solution->get_composition_bounds();
      phase.vertices = composition_vertices(phase.occupancies);
    } else {
      formulae.push_back(phase.material->get_formula());
      phase.vertices = Eigen::MatrixXd::Ones(1, 1);
      phase.occupancies = phase.vertices;
    }
    for (auto &f : formulae)
      for (auto &[el, n] : f)
        els.insert(el);
    phases.push_back(std::move(phase));
  }
  elements.assign(els.begin(), els.end());
  full_bulk = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(elements.size()));
  for (const auto *required :
       {&settings.required_eos_phases, &settings.required_thermal_phases})
    for (const auto &name : *required)
      if (!names.count(name))
        throw std::invalid_argument("Required model is not a candidate: " +
                                    name);
  if ((!settings.required_eos_phases.empty() ||
       !settings.required_thermal_phases.empty()) &&
      !settings.exclude_invalid_eos)
    throw std::invalid_argument(
        "Required model domains need exclude_invalid_eos.");
  for (std::size_t k = 0; k < elements.size(); ++k)
    if (bulk.count(elements[k]))
      full_bulk[static_cast<Eigen::Index>(k)] = bulk.at(elements[k]);
  Eigen::Index rows = 0;
  for (auto &phase : phases)
    rows += phase.vertices.cols();
  Eigen::MatrixXd full(rows, elements.size());
  Eigen::Index offset = 0;
  for (auto &phase : phases) {
    phase.a = Eigen::MatrixXd::Zero(phase.vertices.cols(),
                                    static_cast<Eigen::Index>(elements.size()));
    for (int i = 0; i < phase.a.rows(); ++i) {
      auto f = phase.solution ? phase.solution->get_solution_model()
                                    ->endmembers[static_cast<std::size_t>(i)]
                                    .get_formula()
                              : phase.material->get_formula();
      for (std::size_t k = 0; k < elements.size(); ++k)
        if (f.count(elements[k]))
          phase.a(i, static_cast<Eigen::Index>(k)) = f.at(elements[k]);
    }
    full.middleRows(offset, phase.a.rows()) = phase.a;
    offset += phase.a.rows();
  }
  Eigen::ColPivHouseholderQR<Eigen::MatrixXd> qr(full);
  qr.setThreshold(1.e-10);
  for (int k = 0; k < qr.rank(); ++k)
    components.push_back(qr.colsPermutation().indices()[k]);
  // The bulk must lie in the linear span before any expensive minimisation.
  auto coefficients = full.transpose()
                          .completeOrthogonalDecomposition()
                          .solve(full_bulk)
                          .eval();
  if ((full.transpose() * coefficients - full_bulk).norm() >
      settings.mass_balance_tolerance * full_bulk.norm())
    throw std::invalid_argument("Bulk is outside the candidate chemical span.");
  b.resize(static_cast<Eigen::Index>(components.size()));
  for (std::size_t k = 0; k < components.size(); ++k)
    b[static_cast<Eigen::Index>(k)] = full_bulk[components[k]];
  full_start = full_bulk;
  bulk_direction = Eigen::VectorXd::Zero(full_bulk.size());
  FreeVectorMap direction;
  for (std::size_t k = 0; k < elements.size(); ++k) {
    const auto &element = elements[k];
    bulk.try_emplace(element, 0.);
    bulk_start.try_emplace(element, 0.);
    if (has_composition_axis(section.type)) {
      section.composition_end.try_emplace(element, 0.);
      double delta =
          section.composition_end.at(element) - bulk_start.at(element);
      bulk_direction[static_cast<Eigen::Index>(k)] = delta;
      direction[element] = delta;
    }
  }
  if (has_composition_axis(section.type)) {
    if (bulk_direction.squaredNorm() == 0.)
      throw std::invalid_argument("Composition endpoints must differ.");
    auto end = (full_start + bulk_direction).eval();
    auto end_coefficients =
        full.transpose().completeOrthogonalDecomposition().solve(end).eval();
    if ((full.transpose() * end_coefficients - end).norm() >
        settings.mass_balance_tolerance * end.norm())
      throw std::invalid_argument(
          "Composition endpoint is outside the candidate chemical span.");
    free_vectors.push_back(std::move(direction));
  }
}

types::FormulaMap Engine::composition_at(double x) const {
  auto composition = bulk_start;
  if (!free_vectors.empty())
    for (const auto &[element, delta] : free_vectors.front())
      composition[element] += x * delta;
  return composition;
}
void Engine::set_bulk(double x) {
  bulk = composition_at(x);
  const Eigen::VectorXd next = full_start + x * bulk_direction;
  if (next != full_bulk)
    bulk_face_normal.resize(0);
  full_bulk = next;
  for (std::size_t k = 0; k < components.size(); ++k)
    b[static_cast<Eigen::Index>(k)] = full_bulk[components[k]];
}
double Engine::composition_coordinate(const Assemblage &a) const {
  if (free_vectors.empty())
    return 0.;
  if (const auto *section_assemblage =
          dynamic_cast<const SectionAssemblage *>(&a);
      section_assemblage && section_assemblage->has_coordinate)
    return section_assemblage->coordinate;
  const auto formula = a.get_formula();
  Eigen::VectorXd amount = Eigen::VectorXd::Zero(full_start.size());
  for (std::size_t k = 0; k < elements.size(); ++k)
    if (formula.count(elements[k]))
      amount[static_cast<Eigen::Index>(k)] =
          formula.at(elements[k]) * a.get_n_moles();
  return bulk_direction.dot(amount - full_start) / bulk_direction.squaredNorm();
}
void Engine::set_coordinate(Assemblage &a, double x) const {
  if (auto *section_assemblage = dynamic_cast<SectionAssemblage *>(&a)) {
    section_assemblage->coordinate = x;
    section_assemblage->has_coordinate = true;
  }
}
Eigen::Vector2d Engine::coordinates(const Assemblage &a) const {
  State state;
  record_coordinates(state, a);
  return diagram_coordinates(state, section.type);
}
bool Engine::direct_coordinates() const {
  const auto axes = diagram_axes(section.type);
  auto direct = [](Coordinate c) {
    return c == Coordinate::P || c == Coordinate::T;
  };
  return direct(axes[0]) &&
         (direct(axes[1]) ||
          (axes[1] == Coordinate::X && section.fixed_coordinate &&
           direct(*section.fixed_coordinate)));
}
Eigen::Vector2d
Engine::physical_coordinates(const Eigen::Vector2d &q,
                             const std::optional<Eigen::Vector2d> &warm) const {
  auto physical = warm.value_or(physical_seed);
  const auto axes = diagram_axes(section.type);
  auto set = [&](Coordinate axis, double value) {
    if (axis == Coordinate::P)
      physical[0] = value;
    if (axis == Coordinate::T)
      physical[1] = value;
  };
  for (int k = 0; k < 2; ++k)
    set(axes[static_cast<std::size_t>(k)], q[k]);
  if (section.fixed_coordinate)
    set(*section.fixed_coordinate, section.fixed_value);
  return physical;
}
std::unique_ptr<EqualityConstraint>
Engine::coordinate_constraint(Coordinate axis, double value, Eigen::Index n,
                              double base_x, bool normalized) const {
  if (normalized && (axis == Coordinate::S || axis == Coordinate::V))
    return std::make_unique<SectionConstraint>(
        coordinate_constraint(axis, value, n, base_x),
        std::make_unique<PressureConstraint>(0.),
        Eigen::Vector2d(1. / std::max(1.e-12, std::abs(value)), 0.));
  switch (axis) {
  case Coordinate::P:
    return std::make_unique<PressureConstraint>(value);
  case Coordinate::T:
    return std::make_unique<TemperatureConstraint>(value);
  case Coordinate::S:
    return std::make_unique<EntropyConstraint>(value);
  case Coordinate::V:
    return std::make_unique<VolumeConstraint>(value);
  case Coordinate::X: {
    auto row = Eigen::VectorXd::Zero(n).eval();
    row[n - 1] = 1.;
    return std::make_unique<LinearXConstraint>(row, value - base_x);
  }
  }
  throw std::invalid_argument("Unknown diagram coordinate.");
}
ConstraintList Engine::state_constraints(const Eigen::Vector2d &q) const {
  auto axes = diagram_axes(section.type);
  return constraints(
      coordinate_constraint(axes[0], q[0], 0, 0., true),
      coordinate_constraint(
          axes[1] == Coordinate::X ? *section.fixed_coordinate : axes[1],
          axes[1] == Coordinate::X ? section.fixed_value : q[1], 0, 0., true));
}
Eigen::MatrixXd Engine::coordinate_jacobian(const Assemblage &a,
                                            Eigen::Index n) const {
  const auto axes = diagram_axes(section.type);
  Eigen::MatrixXd j(2, n);
  auto x = get_parameter_vector(a, free_vectors.empty() ? 0 : 1);
  for (int k = 0; k < 2; ++k)
    j.row(k) = coordinate_constraint(axes[static_cast<std::size_t>(k)], 0., n)
                   ->derivative(x, a, n)
                   .transpose();
  return j;
}
Eigen::VectorXd Engine::parameter_scales(const Assemblage &a, Eigen::Index n,
                                         const Eigen::Vector2d &range) const {
  auto scales = Eigen::VectorXd::Ones(n).eval();
  scales[0] = 1.e9;
  scales[1] = 1000.;
  const auto axes = diagram_axes(section.type);
  for (int k = 0; k < 2; ++k) {
    auto axis = axes[static_cast<std::size_t>(k)];
    if (axis == Coordinate::P)
      scales[0] = range[k];
    if (axis == Coordinate::T)
      scales[1] = range[k];
    if (axis == Coordinate::X)
      scales[n - 1] = range[k];
  }
  auto prm = parameters(a);
  for (int k = 0; k < prm.phase_amount_indices.size(); ++k)
    scales[prm.phase_amount_indices[k]] = std::max(1.e-3, a.get_n_moles());
  return scales;
}
Eigen::Vector2d Engine::project_direction(const Eigen::VectorXd &x,
                                          const Assemblage &a) const {
  return coordinate_jacobian(a, x.size()) * x;
}
EquilibrationParameters Engine::parameters(const Assemblage &a) const {
  // Rebase X on the accepted physical assemblage. Its free parameter starts
  // at zero, preserving the same warm start used by P-T continuation.
  return get_equilibration_parameters(
      a,
      free_vectors.empty() ? bulk : composition_at(composition_coordinate(a)),
      free_vectors);
}
// Reuse neighbouring equilibria before phase discovery. Natural P-S, T-V and
// S-V sections start their constrained problem directly, with physical-
// coordinate phase discovery reserved for fallback.
WorkState Engine::stable_at(const Eigen::Vector2d &q, const WorkState *warm,
                            const WorkState *alternative_warm) {
  if (!free_vectors.empty())
    set_bulk(q[1]);
  if ((!warm || !warm->state.success) && alternative_warm &&
      alternative_warm->state.success)
    std::swap(warm, alternative_warm);
  const std::array<const WorkState *, 2> neighbours = {warm, alternative_warm};
  auto neighbour_physical = [](const WorkState &state) {
    return Eigen::Vector2d(state.state.pressure, state.state.temperature);
  };
  const auto physical = physical_coordinates(
      q, warm && warm->state.success
             ? std::optional<Eigen::Vector2d>(neighbour_physical(*warm))
             : std::nullopt);
  if (direct_coordinates()) {
    if (section.type == DiagramType::PT) {
      WorkState best;
      for (const auto *neighbour : neighbours)
        if (neighbour && neighbour->state.success) {
          auto continued = fixed_at(neighbour->ids, neighbour->state.phases, q,
                                    neighbour_physical(*neighbour));
          // Affinities alone can miss a weak solvus within the discovery
          // tolerance. Reject saddles and compare both limiting assemblages:
          // their order as warm starts has no thermodynamic significance.
          if (continued.state.success &&
              locally_stable(*continued.assemblage) &&
              distinct(*continued.assemblage, continued.ids) &&
              (!best.state.success || continued.state.gibbs < best.state.gibbs))
            best = std::move(continued);
        }
      if (best.state.success) {
        // An absent phase can have a weakly negative affinity at a warm root.
        // Check for a lower Gibbs state before using that root as field
        // evidence.
        if (best.state.minimum_affinity <
            -std::min(settings.affinity_tolerance, 1.e-5)) {
          auto discovered = stable(physical[0], physical[1]);
          if (discovered.state.success &&
              discovered.state.gibbs < best.state.gibbs)
            return discovered;
        }
        return best;
      }
    }
    return stable(physical[0], physical[1]);
  }
  const auto selected = diagram_axes(section.type);
  const auto second = selected[1] == Coordinate::X
  ? *section.fixed_coordinate : selected[1];
  const bool pressure_entropy =
      (selected[0] == Coordinate::P && second == Coordinate::S) ||
      (selected[0] == Coordinate::S && second == Coordinate::P);
  const bool temperature_volume =
      (selected[0] == Coordinate::T && second == Coordinate::V) ||
      (selected[0] == Coordinate::V && second == Coordinate::T);
  const bool entropy_volume =
      (selected[0] == Coordinate::S && second == Coordinate::V) ||
      (selected[0] == Coordinate::V && second == Coordinate::S);
  const bool natural = pressure_entropy || temperature_volume || entropy_volume;
  auto accept = [&](WorkState &state) {
    if (!state.state.success)
      return false;
    physical_seed << state.state.pressure, state.state.temperature;
    return true;
  };
  std::array<WorkState, 2> continued;
  for (std::size_t k = 0; k < neighbours.size(); ++k)
    if (const auto *neighbour = neighbours[k];
        neighbour && neighbour->state.success) {
      continued[k] = fixed_at(neighbour->ids, neighbour->state.phases, q,
                              neighbour_physical(*neighbour));
      if (continued[k].state.success &&
          locally_stable(*continued[k].assemblage) &&
          distinct(*continued[k].assemblage, continued[k].ids) &&
          accept(continued[k]))
        return continued[k];
    }
  // The other endpoint may already contain an entering phase. Try both
  // ordinary constrained equilibrations before expanding either assemblage
  // with a more expensive potential minimisation.
  if (natural)
    for (const auto &trial : continued)
      if (trial.assemblage) {
        auto minimum = minimize_potential(trial, q);
        if (accept(minimum))
          return minimum;
      }
  if (natural) {
    // Start the selected thermodynamic problem directly. The one-shot linear
    // balance only supplies feasible phase amounts, without converging G(P,T).
    auto initial = feasible_start(physical[0], physical[1]);
    if (initial.assemblage) {
      auto constrained = equilibrate_phase_set(
          initial.ids, initial.state.phases, physical[0], physical[1], q);
      if (accept(constrained))
        return constrained;
      auto minimum = minimize_potential(
          constrained.assemblage && !constrained.state.phases.empty()
              ? constrained
              : initial,
          q);
      if (accept(minimum))
        return minimum;
    }
  }
  // Retain physical-coordinate discovery as a fallback for difficult seeds
  // and for non-natural P-V/T-S sections.
  auto seed = stable(physical[0], physical[1]);
  auto best = seed;
  auto attempt = [&](const WorkState &first, const WorkState &additional,
                     const Eigen::Vector2d &guess) {
    auto states = first.state.phases;
    for (auto phase : additional.state.phases) {
      auto old = find_phase(states, phase.id);
      if (old == states.end())
        states.push_back(phase);
      else {
        const double amount = old->amount + phase.amount;
        if (amount > 0.)
          old->composition = (old->amount * old->composition +
                              phase.amount * phase.composition) /
                             amount;
        old->amount = amount;
      }
    }
    auto ids = phase_ids(states);
    if (!ids.empty())
      best = equilibrate_phase_set(ids, states, guess[0], guess[1], q);
    if (best.state.success)
      physical_seed << best.state.pressure, best.state.temperature;
    return best.state.success;
  };
  if (attempt(seed, WorkState{}, physical))
    return best;
  auto minimize_selected = [&]() {
    if (pressure_entropy || temperature_volume || entropy_volume)
      best = minimize_potential(best, q);
    if (best.state.success)
      physical_seed << best.state.pressure, best.state.temperature;
    return best.state.success;
  };
  if (minimize_selected())
    return best;
  const auto axes = diagram_axes(section.type);
  const bool unknown_p = axes[0] != Coordinate::P && axes[1] != Coordinate::P &&
                         section.fixed_coordinate != Coordinate::P;
  const bool unknown_t = axes[0] != Coordinate::T && axes[1] != Coordinate::T &&
                         section.fixed_coordinate != Coordinate::T;
  if (unknown_p != unknown_t) {
    // Bracket the inverse coordinate with stable Gibbs assemblages. At a
    // first-order jump, their union solves the latent S/V by the lever rule.
    // Distant phases are discarded as the bracket narrows.
    const int index = unknown_p ? 0 : 1;
    auto bounds = unknown_p ? pressure_bounds : temperature_bounds;
    Coordinate target_axis = axes[0];
    double target = q[0];
    if (target_axis == Coordinate::P || target_axis == Coordinate::T) {
      target_axis = axes[1] == Coordinate::X
      ? *section.fixed_coordinate : axes[1];
      target = axes[1] == Coordinate::X
      ? section.fixed_value : q[1];
    }
    auto at = [&](double value) {
      auto pt = physical;
      pt[index] = value;
      return stable(pt[0], pt[1]);
    };
    auto low = at(bounds[0]), high = at(bounds[1]);
    // A failed high-temperature EOS must not suppress a valid entropy solve
    // from a lower-temperature assemblage (and conversely for pressure).
    for (const auto *endpoint : {&low, &high})
      if (endpoint->state.success) {
        const Eigen::Vector2d guess(endpoint->state.pressure,
                                    endpoint->state.temperature);
        if (attempt(*endpoint, WorkState{}, guess) || minimize_selected())
          return best;
      }
    auto residual = [&](const WorkState &w) {
      return coordinate_value(w.state, target_axis) - target;
    };
    if (low.state.success != high.state.success) {
      // A search endpoint can lie beyond a required model's EOS domain even
      // when the requested S/V has a valid interior equilibrium. Move in from
      // that endpoint, trying the newly available assemblages before giving
      // up on the inverse bracket. The requested search bounds stay fixed.
      const bool missing_low = !low.state.success;
      double invalid = bounds[missing_low ? 0 : 1];
      double valid = bounds[missing_low ? 1 : 0];
      const auto &reference = missing_low ? high : low;
      for (int iteration = 0; iteration < 40; ++iteration) {
        const double value = .5 * (invalid + valid);
        auto middle = at(value);
        if (!middle.state.success) {
          invalid = value;
          continue;
        }
        const Eigen::Vector2d guess(middle.state.pressure,
                                    middle.state.temperature);
        if (attempt(middle, WorkState{}, guess) || minimize_selected())
          return best;
        if (residual(middle) * residual(reference) <= 0.) {
          if (missing_low) {
            low = std::move(middle);
            bounds[0] = value;
          } else {
            high = std::move(middle);
            bounds[1] = value;
          }
          break;
        }
        valid = value;
      }
    }
    if (low.state.success && high.state.success &&
        residual(low) * residual(high) <= 0.) {
      for (int iteration = 0; iteration < 40; ++iteration) {
        auto guess = physical;
        guess[index] = .5 * (bounds[0] + bounds[1]);
        auto middle = at(guess[index]);
        if (!middle.state.success)
          break;
        if (attempt(middle, WorkState{}, guess) || attempt(low, high, guess) ||
            minimize_selected())
          return best;
        if (residual(low) * residual(middle) <= 0.) {
          high = middle;
          bounds[1] = guess[index];
        } else {
          low = middle;
          bounds[0] = guess[index];
        }
      }
    }
  } else {
    // S-V and X sections with a fixed S/V solve both physical coordinates.
    // Alternate constrained equilibration with the existing phase stability
    // search, retaining only the latest two assemblages at each iteration.
    const std::array<double, 3> pressures = {
        .5 * (pressure_bounds[0] + pressure_bounds[1]), pressure_bounds[0],
        pressure_bounds[1]};
    const std::array<double, 3> temperatures = {
        temperature_bounds[0], temperature_bounds[1],
        .5 * (temperature_bounds[0] + temperature_bounds[1])};
    Eigen::Vector2d last_guess = Eigen::Vector2d::Constant(-1.);
    std::size_t alternative = 0;
    for (int iteration = 0; iteration < 20; ++iteration) {
      auto guess = physical;
      if (best.assemblage)
        guess << best.assemblage->get_pressure(),
            best.assemblage->get_temperature();
      if (!guess.allFinite() || guess[0] < 0. || guess[1] <= 0.)
        guess = physical;
      if (iteration > 0 && (guess - last_guess).cwiseAbs().maxCoeff() < 1.e-7) {
        if (alternative == pressures.size() * temperatures.size())
          break;
        guess << pressures[alternative / temperatures.size()],
            temperatures[alternative % temperatures.size()];
        ++alternative;
      }
      last_guess = guess;
      auto previous = best;
      auto next = stable(guess[0], guess[1]);
      if (!next.state.success)
        continue;
      if (attempt(next, previous, guess) || minimize_selected())
        return best;
    }
  }
  best.state.success = false;
  best.state.message =
      "No stable equilibrium in the requested thermodynamic section: " +
      best.state.message;
  // A failed inverse solve still represents the requested location. In
  // particular S/V may otherwise remain zero when no assemblage was built,
  // sending later recovery to an unrelated point outside the diagram.
  auto retain_coordinate = [&](Coordinate axis, double value) {
    switch (axis) {
    case Coordinate::P:
      best.state.pressure = value;
      break;
    case Coordinate::T:
      best.state.temperature = value;
      break;
    case Coordinate::S:
      best.state.entropy = value;
      break;
    case Coordinate::V:
      best.state.volume = value;
      break;
    case Coordinate::X:
      best.state.composition_coordinate = value;
      break;
    }
  };
  for (std::size_t i = 0; i < axes.size(); ++i)
    retain_coordinate(axes[i], q[static_cast<Eigen::Index>(i)]);
  if (section.fixed_coordinate)
    retain_coordinate(*section.fixed_coordinate, section.fixed_value);
  return best;
}

WorkState Engine::fixed_at(const std::vector<int> &ids,
                           const PhaseStates &states, const Eigen::Vector2d &q,
                           const std::optional<Eigen::Vector2d> &warm) {
  if (!free_vectors.empty())
    set_bulk(q[1]);
  const auto physical = physical_coordinates(q, warm);
  auto out = equilibrate_phase_set(
      ids, states, physical[0], physical[1],
      direct_coordinates() ? std::nullopt : std::optional<Eigen::Vector2d>(q),
      true);
  if (out.state.success)
    physical_seed << out.state.pressure, out.state.temperature;
  return out;
}
bool Engine::eos_bulk_feasible_at(const Eigen::Vector2d &q) {
  // An inverse solve failure is not evidence of an invalid EOS domain.
  if (!direct_coordinates())
    return true;
  if (!free_vectors.empty())
    set_bulk(q[1]);
  const auto physical = physical_coordinates(q);
  return eos_bulk_feasible(physical[0], physical[1]);
}
std::shared_ptr<Assemblage>
Engine::make_at(const std::vector<int> &ids, const PhaseStates &states,
                const Eigen::Vector2d &q,
                const std::optional<Eigen::Vector2d> &warm) {
  const auto physical = physical_coordinates(q, warm);
  auto initial = states;
  if (!free_vectors.empty() && settings.active_solution_faces) {
    set_bulk(q[1]);
    for (auto &state : initial) {
      const auto &phase =
          phases.at(static_cast<std::size_t>(state.candidate_index));
      const auto vertices = feasible_vertices(phase);
      if (!phase.solution || !vertices.rows() ||
          vertices.rows() == phase.vertices.rows())
        continue;
      // Even a zero-amount phase must approach the feasible chemical face at
      // an endmember edge. Its unconstrained trace composition can otherwise
      // move the apparent coexistence pressure away from the pure transition.
      auto weights = vertices.transpose()
                         .completeOrthogonalDecomposition()
                         .solve(state.composition)
                         .eval();
      auto projected = (vertices.transpose() * weights).eval();
      if (std::abs(projected.sum()) > 1.e-12)
        projected /= projected.sum();
      if (!projected.allFinite() || std::abs(projected.sum() - 1.) > 1.e-10 ||
          (phase.occupancies.transpose() * projected).minCoeff() < -1.e-10)
        projected = vertices.colwise().mean().transpose();
      state.composition = projected;
    }
  }
  auto a = make_assemblage(ids, initial, physical[0], physical[1], 1.e-7, true);
  if (!free_vectors.empty())
    set_coordinate(*a, q[1]);
  return a;
}
bool Engine::required_model(const Phase &phase) const {
  for (const auto *required :
       {&settings.required_eos_phases, &settings.required_thermal_phases})
    if (std::find(required->begin(), required->end(),
                  phase.material->get_name()) != required->end())
      return true;
  return false;
}
void Engine::set_pt(double p, double t) {
  for (auto &phase : phases) {
    // Composition searches reuse one P,T many times. Candidate endmember
    // energies and domain checks do not change with their trial composition.
    if (phase.available && phase.domain_error.empty() &&
        phase.g.size() == phase.vertices.cols() &&
        phase.material->get_pressure() == p &&
        phase.material->get_temperature() == t)
      continue;
    const bool was_available = phase.available;
    phase.available = true;
    phase.domain_error.clear();
    try {
      phase.material->set_state(p, t);
      phase.g.resize(phase.vertices.cols());
      if (phase.solution) {
        for (int i = 0; i < phase.g.size(); ++i) {
          auto m = phase.solution->get_solution_model()
                       ->endmembers[static_cast<std::size_t>(i)];
          m.set_state(p, t);
          phase.g[i] = m.get_molar_gibbs();
        }
      } else
        phase.g[0] = phase.material->get_molar_gibbs();
      if (std::find(settings.required_thermal_phases.begin(),
                    settings.required_thermal_phases.end(),
                    phase.material->get_name()) !=
          settings.required_thermal_phases.end()) {
        // Cp is affine in composition for the supported solution models, so
        // its minimum occurs at a permitted polytope vertex. At zero kelvin
        // test the one-sided limit, where Cp itself can vanish identically.
        const double temperature =
            t == 0. ? std::sqrt(std::numeric_limits<double>::epsilon()) : t;
        Eigen::VectorXd cp(phase.g.size());
        for (Eigen::Index i = 0; i < cp.size(); ++i) {
          auto model = phase.solution
                           ? std::make_shared<Mineral>(
                                 phase.solution->get_solution_model()
                                     ->endmembers[static_cast<std::size_t>(i)])
                           : clone(phase.material);
          model->set_state(p, temperature);
          cp[i] = model->get_molar_heat_capacity_p();
        }
        for (Eigen::Index i = 0; i < phase.vertices.rows(); ++i) {
          const auto vertex = phase.vertices.row(i);
          const double roundoff = 64. * std::numeric_limits<double>::epsilon() *
                                  vertex.cwiseAbs().dot(cp.cwiseAbs());
          if (!cp.allFinite() || vertex.dot(cp) < -roundoff) {
            phase.available = false;
            phase.domain_error = phase.material->get_name() +
                                 ": negative or nonfinite heat capacity in an "
                                 "allowed composition at T=" +
                                 std::to_string(temperature) + " K";
            break;
          }
        }
      }
    } catch (const eos::SLBDomainError &error) {
      if (!settings.exclude_invalid_eos)
        throw;
      phase.available = false;
      phase.domain_error = phase.material->get_name() + ": " + error.what();
    }
    if (!was_available && phase.available)
      bulk_face_normal.resize(0);
  }
}
bool Engine::eos_bulk_feasible(double p, double t) {
  set_pt(p, t);
  Eigen::Index count = 0;
  for (auto &ph : phases)
    if (ph.available)
      count += ph.vertices.rows();
  for (auto &ph : phases)
    if (!ph.available && required_model(ph))
      return false;
  if (!count)
    return false;
  Eigen::MatrixXd a(count, components.size());
  Eigen::Index row = 0;
  for (auto &ph : phases)
    if (ph.available)
      for (int i = 0; i < ph.vertices.rows(); ++i) {
        Eigen::VectorXd formula =
            ph.a.transpose() * ph.vertices.row(i).transpose();
        for (std::size_t j = 0; j < components.size(); ++j)
          a(row, static_cast<Eigen::Index>(j)) = formula[components[j]];
        ++row;
      }
  try {
    polytope::gibbs_linear_program(a, Eigen::VectorXd::Zero(count), b);
    return true;
  } catch (const polytope::InfeasibleBulk &) {
    return false;
  }
}
double Engine::energy(int index, const Eigen::VectorXd &p) const {
  auto &ph = phases[static_cast<std::size_t>(index)];
  double g = ph.g.dot(p);
  if (ph.solution)
    g += ph.solution->get_solution_model()->compute_excess_gibbs_free_energy(
        ph.material->get_pressure(), ph.material->get_temperature(), p.array());
  return g;
}
namespace {
struct Objective {
  const Phase *phase;
  Eigen::VectorXd adjusted;
  double scale;
};
Eigen::VectorXd unpack(unsigned n, const double *x) {
  Eigen::VectorXd p(n + 1);
  p.tail(n) = Eigen::Map<const Eigen::VectorXd>(x, n);
  p[0] = 1. - p.tail(n).sum();
  return p;
}
double objective(const std::vector<double> &x, std::vector<double> &grad,
                 void *ptr) {
  auto &d = *static_cast<Objective *>(ptr);
  auto p =
      unpack(static_cast<unsigned int>(burnman::utils::checked_int(x.size())),
             x.data());
  auto &ph = *d.phase;
  double v = d.adjusted.dot(p);
  if (ph.solution) {
    auto m = ph.solution->get_solution_model();
    double P = ph.material->get_pressure(), T = ph.material->get_temperature();
    const auto partial_excess_gibbs =
        m->compute_excess_partial_gibbs_free_energies(P, T, p.array());
    // The composition-weighted partial Gibbs energies give molar excess Gibbs
    // energy. Since p_0 = 1 - sum(p_i), each derivative is mu_i - mu_0.
    v += (p.array() * partial_excess_gibbs).sum();
    if (!grad.empty()) {
      auto mu = (d.adjusted.array() + partial_excess_gibbs).eval();
      for (std::size_t i = 0; i < x.size(); ++i)
        grad[i] = (mu[static_cast<Eigen::Index>(i + 1)] - mu[0]) / d.scale;
    }
  }
  return v / d.scale;
}
void site_constraints(unsigned m, double *result, unsigned n, const double *x,
                      double *grad, void *ptr) {
  auto &o = *static_cast<const Eigen::MatrixXd *>(ptr);
  auto p = unpack(n, x);
  for (unsigned k = 0; k < m; ++k) {
    result[k] = -o.col(k).dot(p);
    if (grad)
      for (unsigned i = 0; i < n; ++i)
        grad[k * n + i] = -(o(i + 1, k) - o(0, k));
  }
}
} // namespace
Eigen::MatrixXd Engine::feasible_vertices(const Phase &ph) const {
  // Nonnegative elemental inventories force absent elements to be absent in
  // every phase. Restrict tangent-plane searches to that chemical face; the
  // chemical potentials of absent elements are otherwise undetermined.
  const double tolerance = 1.e-12 * full_bulk.norm();
  const bool all_present = (full_bulk.array().abs() > tolerance).all();
  if (all_present && !bulk_face_normal.size())
    return ph.vertices;
  Eigen::VectorXd face;
  if (bulk_face_normal.size()) {
    face = Eigen::VectorXd::Zero(ph.a.rows());
    for (std::size_t k = 0; k < components.size(); ++k)
      face += ph.a.col(components[k]) *
              bulk_face_normal[static_cast<Eigen::Index>(k)];
  }
  std::vector<Eigen::Index> rows;
  for (Eigen::Index i = 0; i < ph.vertices.rows(); ++i) {
    if (face.size() && std::abs(ph.vertices.row(i).dot(face)) > 1.e-10)
      continue;
    bool feasible = true;
    if (!all_present)
      for (Eigen::Index k = 0; k < full_bulk.size(); ++k)
        if (std::abs(full_bulk[k]) <= tolerance &&
            std::abs(ph.vertices.row(i).dot(ph.a.col(k))) > 1.e-10)
          feasible = false;
    if (feasible)
      rows.push_back(i);
  }
  Eigen::MatrixXd vertices(rows.size(), ph.vertices.cols());
  for (std::size_t i = 0; i < rows.size(); ++i)
    vertices.row(static_cast<Eigen::Index>(i)) = ph.vertices.row(rows[i]);
  return vertices;
}
Minimum Engine::minimize(int index, const Eigen::VectorXd &mu,
                         const Eigen::VectorXd &start) {
  return minimize(index, mu, start, false);
}
Minimum Engine::minimize(int index, const Eigen::VectorXd &mu,
                         const Eigen::VectorXd &start, bool derivative_free) {
  const auto &ph = phases[static_cast<std::size_t>(index)];
  auto vertices = feasible_vertices(ph);
  if (!vertices.rows())
    return {ph.vertices.colwise().mean().transpose(),
            std::numeric_limits<double>::infinity()};
  if (vertices.rows() == ph.vertices.rows())
    return minimize_phase(ph, mu, start, derivative_free);
  Eigen::ColPivHouseholderQR<Eigen::MatrixXd> qr(vertices.transpose());
  qr.setThreshold(1.e-10);
  Eigen::MatrixXd basis(qr.rank(), vertices.cols());
  for (Eigen::Index i = 0; i < qr.rank(); ++i)
    basis.row(i) = vertices.row(qr.colsPermutation().indices()[i]);
  auto composition = vertices.colwise().mean().transpose().eval();
  Eigen::VectorXd reduced =
      basis.transpose().completeOrthogonalDecomposition().solve(composition);
  reduced /= reduced.sum();
  Phase face;
  face.material = polytope::transform_solution_to_new_basis(
      *ph.solution, basis, reduced.array(), ph.material->get_name());
  face.material->set_state(ph.material->get_pressure(),
                           ph.material->get_temperature());
  face.solution = std::dynamic_pointer_cast<Solution>(face.material);
  face.a = basis * ph.a;
  face.g.resize(basis.rows());
  if (face.solution) {
    for (Eigen::Index i = 0; i < face.g.size(); ++i) {
      auto member = face.solution->get_solution_model()
                        ->endmembers[static_cast<std::size_t>(i)];
      member.set_state(ph.material->get_pressure(),
                       ph.material->get_temperature());
      face.g[i] = member.get_molar_gibbs();
    }
  } else
    face.g[0] = face.material->get_molar_gibbs();
  face.occupancies = face.solution ? face.solution->get_composition_bounds()
                                   : Eigen::MatrixXd::Ones(1, 1);
  face.vertices = face.solution ? composition_vertices(face.occupancies)
                                : Eigen::MatrixXd::Ones(1, 1);
  if (start.size()) {
    auto guess =
        basis.transpose().completeOrthogonalDecomposition().solve(start).eval();
    if ((basis.transpose() * guess - start).norm() < 1.e-10)
      reduced = guess;
  }
  auto result = minimize_phase(face, mu, reduced, derivative_free);
  result.p = basis.transpose() * result.p;
  return result;
}
Minimum Engine::minimize_phase(const Phase &ph, const Eigen::VectorXd &mu,
                               const Eigen::VectorXd &start,
                               bool derivative_free) {
  Eigen::VectorXd adj = ph.g;
  for (int j = 0; j < adj.size(); ++j)
    for (std::size_t k = 0; k < components.size(); ++k)
      adj[j] -= ph.a(j, components[k]) * mu[static_cast<Eigen::Index>(k)];
  if (!ph.solution || ph.g.size() == 1)
    return {Eigen::VectorXd::Ones(1), adj[0]};
  ++minimization_calls;
  Eigen::VectorXd p =
      start.size() ? start : ph.vertices.colwise().mean().transpose();
  Objective data{&ph, adj,
                 std::max(1000., 8.314 * ph.material->get_temperature())};
  std::vector<double> low, high, x;
  for (int i = 1; i < ph.g.size(); ++i) {
    low.push_back(ph.vertices.col(i).minCoeff());
    high.push_back(ph.vertices.col(i).maxCoeff());
    // Face-basis projections can put a valid seed a few ulps outside its box.
    // NLopt rejects these before applying the site-fraction constraints.
    x.push_back(std::clamp(p[i], low.back(), high.back()));
  }
  auto occupancies = ph.occupancies;
  if (derivative_free) {
    // Bounds already enforce constant sites and many binary site constraints.
    // Dropping these inequalities avoids duplicate active constraints.
    Eigen::Index kept = 0;
    for (Eigen::Index k = 0; k < occupancies.cols(); ++k) {
      double minimum = occupancies(0, k);
      for (std::size_t i = 0; i < low.size(); ++i) {
        const double slope = occupancies(static_cast<Eigen::Index>(i + 1), k) -
                             occupancies(0, k);
        minimum += slope * (slope > 0. ? low[i] : high[i]);
      }
      if (minimum < -1.e-12)
        occupancies.col(kept++) = occupancies.col(k);
    }
    occupancies.conservativeResize(Eigen::NoChange, kept);
  }
  auto algorithm = nlopt::LD_SLSQP;
  if (derivative_free)
    algorithm = occupancies.cols() ? nlopt::LN_COBYLA : nlopt::LN_SBPLX;
  nlopt::opt opt(algorithm, static_cast<unsigned int>(
                                burnman::utils::checked_int(x.size())));
  opt.set_min_objective(objective, &data);
  opt.set_lower_bounds(low);
  opt.set_upper_bounds(high);
  if (occupancies.cols())
    opt.add_inequality_mconstraint(
        site_constraints, &occupancies,
        std::vector<double>(static_cast<std::size_t>(occupancies.cols()),
                            1.e-10));
  opt.set_xtol_abs(settings.composition_tolerance * .01);
  opt.set_ftol_abs(derivative_free ? 1.e-5 / data.scale : 1.e-11);
  opt.set_maxeval(derivative_free ? 5000 : 250);
  double value = 0.;
  bool exhausted = false;
  try {
    exhausted = opt.optimize(x, value) == nlopt::MAXEVAL_REACHED;
  } catch (const nlopt::roundoff_limited &) {
  } // validate below
  p = unpack(static_cast<unsigned int>(burnman::utils::checked_int(x.size())),
             x.data());
  if (!p.allFinite() || (ph.occupancies.transpose() * p).minCoeff() < -1.e-7)
    throw std::runtime_error(
        "Solution minimisation returned an infeasible composition.");
  // A stopped derivative-free search still supplies a new feasible seed.
  if (exhausted && derivative_free)
    return minimize_phase(ph, mu, p, false);
  std::vector<double> empty;
  value = objective(x, empty, &data) * data.scale;
  if (!std::isfinite(value))
    throw std::runtime_error(
        "Solution minimisation returned a nonfinite energy.");
  return {p, value};
}
// Keep distinct local energy minima as possible coexisting compositions.
// Try the previous composition as well as other allowed starting compositions.
std::vector<Minimum> Engine::minima(int index, const Eigen::VectorXd &mu,
                                    const Eigen::VectorXd &start) {
  auto &ph = phases[static_cast<std::size_t>(index)];
  if (!ph.available)
    return {{ph.vertices.colwise().mean().transpose(),
             std::numeric_limits<double>::infinity()}};
  if (!ph.solution || ph.g.size() == 1)
    return {minimize(index, mu, start)};
  auto vertices = feasible_vertices(ph);
  if (!vertices.rows())
    return {{ph.vertices.colwise().mean().transpose(),
             std::numeric_limits<double>::infinity()}};
  auto mean = vertices.colwise().mean().transpose().eval();
  std::vector<std::pair<double, Eigen::VectorXd>> seeds;
  if (start.size())
    seeds.push_back({-std::numeric_limits<double>::infinity(), start});
  seeds.push_back({-std::numeric_limits<double>::max(), mean});
  Eigen::VectorXd adjusted = ph.g;
  for (int i = 0; i < adjusted.size(); ++i)
    for (std::size_t k = 0; k < components.size(); ++k)
      adjusted[i] -= ph.a(i, components[k]) * mu[static_cast<Eigen::Index>(k)];
  for (int i = 0; i < vertices.rows(); ++i) {
    Eigen::VectorXd p = .995 * vertices.row(i).transpose() + .005 * mean;
    double value =
        adjusted.dot(p) +
        ph.solution->get_solution_model()->compute_excess_gibbs_free_energy(
            ph.material->get_pressure(), ph.material->get_temperature(),
            p.array());
    seeds.push_back({value, p});
  }
  std::stable_sort(seeds.begin(), seeds.end(), [](auto &left, auto &right) {
    return left.first < right.first;
  });
  std::vector<Minimum> out;
  auto keep_minimum = [&](Minimum m) {
    for (auto &old : out)
      if ((old.p - m.p).norm() < settings.composition_tolerance * 10) {
        if (m.affinity < old.affinity)
          old = std::move(m);
        return;
      }
    out.push_back(std::move(m));
  };
  // Ranking the starting energies cannot rank their relaxed minima. Once
  // competing basins have been found, finish the vertex starts: an omitted
  // basin can be lower than both existing solvus compositions and terminate
  // their reaction at a third-copy junction.
  for (int i = 0; i < burnman::utils::checked_int(seeds.size()) &&
                  (i < settings.minimization_starts || out.size() != 1);
       ++i) {
    Minimum m;
    try {
      m = minimize(index, mu, seeds[static_cast<std::size_t>(i)].second);
    } catch (const std::runtime_error &error) {
      // NLopt can exhaust its internal SQP loop at a vertex, especially at
      // zero kelvin. Retry away from that singular starting point. A failed
      // minimisation is never treated as an infinite (stable) phase affinity.
      try {
        m = minimize(index, mu,
                     .5 * seeds[static_cast<std::size_t>(i)].second +
                         .5 * mean);
      } catch (const std::runtime_error &) {
        if (settings.verbose)
          std::cerr << "Minimum start failed for " << ph.material->get_name()
                    << ": " << error.what() << '\n';
        continue;
      }
    }
    keep_minimum(std::move(m));
  }
  if (out.empty()) {
    // A singular SQP step can stall every start on a composition face.
    // Search the same feasible region without derivatives in that case.
    for (const auto &seed : seeds) {
      try {
        keep_minimum(minimize(index, mu, seed.second, true));
      } catch (const std::runtime_error &error) {
        if (settings.verbose)
          std::cerr << "Derivative-free minimum failed for "
                    << ph.material->get_name() << ": " << error.what() << '\n';
      }
    }
    if (out.empty())
      throw std::runtime_error(
          "All composition minimisation starts failed for " +
          ph.material->get_name() + ".");
  }
  std::sort(out.begin(), out.end(), [](auto &left, auto &right) {
    return left.affinity < right.affinity;
  });
  return out;
}
std::shared_ptr<Assemblage> Engine::make_assemblage(const std::vector<int> &ids,
                                                    const PhaseStates &states,
                                                    double p, double t,
                                                    double face_tolerance,
                                                    bool preserve_composition) {
  std::shared_ptr<Assemblage> a = free_vectors.empty()
                                      ? std::make_shared<Assemblage>()
                                      : std::make_shared<SectionAssemblage>();
  Eigen::ArrayXd amounts(ids.size());
  for (std::size_t k = 0; k < ids.size(); ++k) {
    int base = ids[k] / settings.max_phase_instances;
    auto m = clone(phases.at(static_cast<std::size_t>(base)).material);
    auto s = std::dynamic_pointer_cast<Solution>(m);
    const PhaseState *init = nullptr;
    for (auto &old : states)
      if (old.id == ids[k]) {
        init = &old;
        break;
      }
    if (s) {
      Eigen::VectorXd x = init ? init->composition
                               : phases[static_cast<std::size_t>(base)]
                                     .vertices.colwise()
                                     .mean()
                                     .transpose()
                                     .eval();
      s->set_composition(x.array());
      bool restored_face = false;
      if (settings.active_solution_faces && preserve_composition && init &&
          init->composition_basis) {
        const auto &basis = *init->composition_basis;
        if (basis.rows() > 0 && basis.rows() < x.size() &&
            basis.cols() == x.size() && basis.allFinite()) {
          Eigen::VectorXd q =
              basis.transpose().completeOrthogonalDecomposition().solve(x);
          if (std::abs(q.sum()) > 1.e-12) {
            q /= q.sum();
            if ((basis.transpose() * q - x).norm() < 1.e-10) {
              auto reduced = polytope::transform_solution_to_new_basis(
                  *s, basis, q.array(), m->get_name());
              if (auto rs = std::dynamic_pointer_cast<Solution>(reduced))
                m = std::make_shared<FaceSolution>(*rs, basis);
              else
                m = std::make_shared<FaceMineral>(
                    *std::dynamic_pointer_cast<Mineral>(reduced), basis);
              restored_face = true;
            }
          }
        }
      }
      if (settings.active_solution_faces && init && !restored_face) {
        auto &ph = phases[static_cast<std::size_t>(base)];
        auto sites = (ph.occupancies.transpose() * x).eval();
        // If the proposed face removes a resolved trace population, relax
        // its site constraints until the composition reconstructs. Keeping
        // the full basis can leave numerically empty, stiff directions free.
        std::vector<double> cutoffs{face_tolerance};
        if (preserve_composition) {
          for (double population : sites)
            if (std::abs(population) > 0. &&
                std::abs(population) < face_tolerance)
              cutoffs.push_back(std::abs(population));
          std::sort(cutoffs.begin(), cutoffs.end(),
                    [](double left, double right) { return left > right; });
          cutoffs.erase(std::unique(cutoffs.begin(), cutoffs.end()),
                        cutoffs.end());
        }
        for (double cutoff : cutoffs) {
          std::vector<int> vertices;
          for (int row = 0; row < ph.vertices.rows(); ++row) {
            bool inside = true;
            for (int col = 0; col < sites.size(); ++col)
              if (std::abs(sites[col]) < cutoff &&
                  std::abs(ph.vertices.row(row).dot(ph.occupancies.col(col))) >
                      1.e-10)
                inside = false;
            if (inside)
              vertices.push_back(row);
          }
          if (!vertices.empty()) {
            Eigen::MatrixXd face(vertices.size(), x.size());
            for (std::size_t i = 0; i < vertices.size(); ++i)
              face.row(static_cast<Eigen::Index>(i)) =
                  ph.vertices.row(vertices[i]);
            Eigen::ColPivHouseholderQR<Eigen::MatrixXd> qr(face.transpose());
            qr.setThreshold(1.e-10);
            if (qr.rank() == x.size())
              break;
            if (qr.rank() < x.size()) {
              Eigen::MatrixXd basis(qr.rank(), x.size());
              for (int i = 0; i < qr.rank(); ++i)
                basis.row(i) = face.row(qr.colsPermutation().indices()[i]);
              Eigen::VectorXd q =
                  basis.transpose().completeOrthogonalDecomposition().solve(x);
              q /= q.sum();
              // A restart must retain positive trace sites.
              // A small bulk error can still change their chemical potentials
              // enough to destroy a saved reaction equilibrium.
              const double reconstruction_tolerance =
                  preserve_composition ? 1.e-10 : 1.e-6;
              if ((basis.transpose() * q - x).norm() <
                  reconstruction_tolerance) {
                auto reduced = polytope::transform_solution_to_new_basis(
                    *s, basis, q.array(), m->get_name());
                if (auto rs = std::dynamic_pointer_cast<Solution>(reduced))
                  m = std::make_shared<FaceSolution>(*rs, basis);
                else
                  m = std::make_shared<FaceMineral>(
                      *std::dynamic_pointer_cast<Mineral>(reduced), basis);
                break;
              }
            }
          }
        }
      }
    }
    if (ids[k] % settings.max_phase_instances)
      m->set_name(m->get_name() + " #" +
                  std::to_string(ids[k] % settings.max_phase_instances + 1));
    a->add_phases({m});
    amounts[static_cast<Eigen::Index>(k)] =
        init ? std::max(0., init->amount) : 0.;
  }
  if (amounts.sum() == 0)
    amounts.setOnes();
  a->set_fractions(amounts / amounts.sum());
  a->set_n_moles(amounts.sum());
  a->set_state(p, t);
  return a;
}
std::shared_ptr<Assemblage>
Engine::copy_assemblage(const Assemblage &input) const {
  std::shared_ptr<Assemblage> out = free_vectors.empty()
                                        ? std::make_shared<Assemblage>()
                                        : std::make_shared<SectionAssemblage>();
  for (int i = 0; i < input.get_n_phases(); ++i)
    out->add_phases({clone(input.get_phase(static_cast<std::size_t>(i)))});
  out->set_fractions(input.get_molar_fractions());
  out->set_n_moles(input.get_n_moles());
  out->set_state(input.get_pressure(), input.get_temperature());
  if (!free_vectors.empty())
    set_coordinate(*out, composition_coordinate(input));
  return out;
}
EquilibriumSolve Engine::solve(Assemblage &a, ConstraintList &c,
                               bool vary_composition, double tolerance_scale) {
  const bool varying = vary_composition && !free_vectors.empty();
  const double base_x = composition_coordinate(a);
  const auto composition =
      varying ? composition_at(composition_coordinate(a)) : bulk;
  const auto vectors = varying ? free_vectors : std::vector<FreeVectorMap>{};
  auto prm = get_equilibration_parameters(a, composition, vectors);
  auto initial = get_parameter_vector(a, varying ? 1 : 0);
  ConstraintList fixed;
  for (const auto &group : c) {
    ConstraintGroup copy;
    for (const auto &constraint : group)
      copy.push_back(constraint->clone());
    fixed.push_back(std::move(copy));
  }
  if (varying) {
    ConstraintGroup group;
    group.push_back(coordinate_constraint(*section.fixed_coordinate,
                                          section.fixed_value, prm.n_parameters,
                                          0., true));
    fixed.push_back(std::move(group));
  }
  // Trace site fractions can be orders of magnitude smaller than 1e-9.
  // Tight composition steps are needed to resolve their chemical potentials.
  Eigen::VectorXd tol = Eigen::VectorXd::Constant(prm.n_parameters, 1.e-12);
  for (int k = 0; k < prm.phase_amount_indices.size(); ++k)
    tol[prm.phase_amount_indices[k]] = 1.e-9;
  tol.head<2>() = equilibrium_pt_tolerance();
  // Stricter reaction verification must not push Newton step tolerances
  // below the precision of the thermodynamic derivatives. In particular,
  // scaling 1e-12 composition steps to 1e-16 makes accepted equilibria
  // backtrack on roundoff until the iteration limit.
  Eigen::VectorXd scales = Eigen::VectorXd::Ones(prm.n_parameters);
  scales[0] = 1.e9;
  scales[1] = 1000.;
  for (int k = 0; k < prm.phase_amount_indices.size(); ++k)
    scales[prm.phase_amount_indices[k]] = std::max(1.e-3, a.get_n_moles());
  auto verify = [&](EquilibriumSolve &s) {
    if (s.x.allFinite()) {
      set_composition_and_state_from_parameters(a, s.x);
      if (!free_vectors.empty())
        set_coordinate(a, varying ? base_x + s.x[s.x.size() - 1]
                                  : bulk_direction.dot(full_bulk - full_start) /
                                        bulk_direction.squaredNorm());
      double reactions = reaction_residual(a);
      bool verified =
          reactions <= settings.affinity_tolerance * .1 * tolerance_scale &&
          mass_error(a, varying) <= settings.mass_balance_tolerance;
      auto inequalities = calculate_constraints(a, varying ? 1 : 0);
      verified =
          verified &&
          (inequalities.first * s.x + inequalities.second).maxCoeff() <= 1.e-9;
      for (auto &group : fixed) {
        auto &constraint = group[0];
        auto derivative = constraint->derivative(s.x, a, s.x.size());
        double allowance = std::max(1.e-10, derivative.cwiseAbs().dot(tol) *
                                                2. * tolerance_scale);
        verified =
            verified && std::abs(constraint->evaluate(s.x, a)) <= allowance;
      }
      if (verified && !s.success) {
        s.success = true;
        s.code = 0;
        s.message = "Equilibrium verified from reaction, mass, equality and "
                    "site-bound residuals.";
      } else if (!verified) {
        if (s.success)
          s.message = "Equilibrium verification failed: reaction, mass, "
                      "equality or site-bound residual exceeds tolerance.";
        s.success = false;
      }
    }
    return s.success;
  };
  // Preserve the established continuation path when it verifies. Retry from
  // the original accepted state if an ill-conditioned constraint walk fails.
  // Stop repeated negligible steps so failed branches can reach that retry.
  constexpr int stagnation_iterations = 5;
  auto refine = [&](const Eigen::VectorXd &parameter_scales) {
    ++equilibrium_solves;
    auto result =
        equilibrate(composition, a, fixed, vectors, 1.e-9, false, false, 150,
                    false, tol, parameter_scales, stagnation_iterations);
    auto s = result.sol_array(0);
    // Small parameter steps can leave trace-site chemical potentials above
    // the stricter reaction tolerance. Continue from this independent root
    // before discarding it; rebuilding its face can lose trace populations.
    // Each correction retains the same constraints and residual checks.
    for (int correction = 0; correction < 3; ++correction) {
      const bool converged = s.success;
      if (verify(s) || !converged || tolerance_scale == 1.)
        return s;
      ++equilibrium_solves;
      result =
          equilibrate(composition, a, fixed, vectors, 1.e-9, false, false, 5,
                      false, tol, parameter_scales, stagnation_iterations);
      s = result.sol_array(0);
    }
    verify(s);
    return s;
  };
  try {
    auto s = refine({});
    if (s.success)
      return s;
  } catch (const std::exception &) {
  }
  set_composition_and_state_from_parameters(a, initial);
  if (varying)
    set_coordinate(a, base_x);
  return refine(scales);
}
Eigen::VectorXd Engine::potentials(const Assemblage &a) const {
  auto stoich = a.get_stoichiometric_matrix();
  auto elems = a.get_elements();
  Eigen::MatrixXd reduced(stoich.rows(), components.size());
  for (std::size_t k = 0; k < components.size(); ++k) {
    auto it = std::find(elems.begin(), elems.end(),
                        elements[static_cast<std::size_t>(components[k])]);
    if (it == elems.end())
      reduced.col(static_cast<Eigen::Index>(k)).setZero();
    else
      reduced.col(static_cast<Eigen::Index>(k)) =
          stoich.col(it - elems.begin());
  }
  Eigen::VectorXd prior =
      potential_seed.size() == static_cast<Eigen::Index>(components.size())
          ? potential_seed
          : Eigen::VectorXd::Zero(static_cast<Eigen::Index>(components.size()));
  // The current phases may not determine every elemental chemical potential.
  // Keep the previous estimate for combinations the equations cannot determine.
  return prior + reduced.completeOrthogonalDecomposition().solve(
                     a.get_partial_gibbs().matrix() - reduced * prior);
}
// The current assemblage defines elemental chemical potentials (a tangent plane
// to Gibbs energy). A candidate composition below that plane has negative
// affinity and can lower the energy by entering the assemblage. Test solutions
// over their allowed compositions, including alternatives to occupied site
// faces.
double Engine::stability(const Assemblage &a, std::vector<Minimum> *output) {
  if (!free_vectors.empty())
    set_bulk(composition_coordinate(a));
  set_pt(a.get_pressure(), a.get_temperature());
  auto mu = potentials(a);
  double worst = 0.;
  for (auto &ph : phases)
    if (!ph.available && required_model(ph))
      throw eos::SLBDomainError("Required model outside EOS domain: " +
                                ph.domain_error);
  if (output)
    output->clear();
  // Also test compositions that fill currently empty sites. An equilibrium
  // solved with those sites held empty may miss a lower-energy composition.
  for (std::size_t i = 0; i < phases.size(); ++i) {
    auto ms = minima(burnman::utils::checked_int(i), mu);
    worst = std::min(worst, ms[0].affinity);
    if (output)
      output->push_back(ms[0]);
  }
  return worst;
}
double Engine::mass_error(const Assemblage &a, bool vary_composition) const {
  Eigen::VectorXd amount =
      Eigen::VectorXd::Zero(static_cast<Eigen::Index>(elements.size()));
  auto formula = a.get_formula();
  for (std::size_t k = 0; k < elements.size(); ++k)
    if (formula.count(elements[k]))
      amount[static_cast<Eigen::Index>(k)] =
          formula.at(elements[k]) * a.get_n_moles();
  const Eigen::VectorXd target =
      vary_composition && !free_vectors.empty()
          ? (full_start + composition_coordinate(a) * bulk_direction).eval()
          : full_bulk;
  return (amount - target).norm() / target.norm();
}
PhaseStates Engine::snapshot(const Assemblage &a,
                             const std::vector<int> &ids) const {
  PhaseStates out;
  for (std::size_t k = 0; k < ids.size(); ++k) {
    PhaseState state;
    state.id = ids[k];
    state.candidate_index = ids[k] / settings.max_phase_instances;
    auto m = a.get_phase(k);
    state.name = m->get_name();
    state.amount =
        a.get_molar_fractions()[static_cast<Eigen::Index>(k)] * a.get_n_moles();
    if (auto s = std::dynamic_pointer_cast<Solution>(m))
      state.composition = s->get_molar_fractions().matrix();
    else
      state.composition = Eigen::VectorXd::Ones(1);
    const auto basis = composition_basis(*m, state.candidate_index);
    state.composition = basis.transpose() * state.composition;
    if (basis.rows() < basis.cols())
      state.composition_basis = basis;
    out.push_back(state);
  }
  return out;
}
Eigen::MatrixXd Engine::composition_basis(const Material &m, int index) const {
  if (auto face = dynamic_cast<const FaceSolution *>(&m))
    return face->original_basis;
  if (auto face = dynamic_cast<const FaceMineral *>(&m))
    return face->original_basis;
  return Eigen::MatrixXd::Identity(
      phases[static_cast<std::size_t>(index)].vertices.cols(),
      phases[static_cast<std::size_t>(index)].vertices.cols());
}
WorkState Engine::equilibrate_phase_set(
    const std::vector<int> &ids, const PhaseStates &states, double p, double t,
    std::optional<Eigen::Vector2d> requested, bool preserve_composition) {
  const double fixed_pressure = p, fixed_temperature = t;
  WorkState out;
  out.ids = ids;
  out.state.pressure = p;
  out.state.temperature = t;
  try {
    out.assemblage =
        make_assemblage(ids, states, p, t, 1.e-7, preserve_composition);
    EquilibriumSolve sol;
    for (std::size_t pass = 0; pass < ids.size(); ++pass) {
      auto c =
          requested
              ? state_constraints(*requested)
              : constraints(
                    std::make_unique<PressureConstraint>(fixed_pressure),
                    std::make_unique<TemperatureConstraint>(fixed_temperature));
      sol = solve(*out.assemblage, c, false);
      record_coordinates(out.state, *out.assemblage);
      p = out.state.pressure;
      t = out.state.temperature;
      out.state.phases = snapshot(*out.assemblage, out.ids);
      bool merged = false;
      for (std::size_t i = 0; i < out.state.phases.size(); ++i)
        for (std::size_t j = i + 1; j < out.state.phases.size();) {
          auto &first = out.state.phases[i];
          const auto &second = out.state.phases[j];
          double amount = first.amount + second.amount;
          if (first.candidate_index == second.candidate_index && amount > 0. &&
              ((first.composition - second.composition).norm() <
                   settings.composition_tolerance ||
               (settings.active_solution_faces &&
                phases[static_cast<std::size_t>(first.candidate_index)]
                    .solution &&
                mixing_test(
                    *phases[static_cast<std::size_t>(first.candidate_index)]
                         .solution,
                    p, t, first.composition, second.composition,
                    MixingTest::Flat)))) {
            first.composition = (first.amount * first.composition +
                                 second.amount * second.composition) /
                                amount;
            first.amount = amount;
            out.state.phases.erase(out.state.phases.begin() +
                                   static_cast<std::ptrdiff_t>(j));
            out.ids.erase(out.ids.begin() + static_cast<std::ptrdiff_t>(j));
            merged = true;
          } else
            ++j;
        }
      if (merged) {
        // Coincident copies and compositions on one flat mixing face describe
        // one field phase. At zero kelvin an LP can select separate vertices
        // of an ideal mixing face. Their weighted mean preserves both the
        // bulk and Gibbs energy; a genuine miscibility gap has a mixing
        // barrier.
        out.assemblage = make_assemblage(out.ids, out.state.phases, p, t, 1.e-7,
                                         preserve_composition);
        continue;
      }
      out.state.mass_balance_error = mass_error(*out.assemblage, false);
      out.state.minimum_affinity = stability(*out.assemblage);
      out.state.excluded_phases.clear();
      for (auto &ph : phases)
        if (!ph.available)
          out.state.excluded_phases.push_back(ph.domain_error);
      out.state.gibbs =
          out.assemblage->get_molar_gibbs() * out.assemblage->get_n_moles();
      out.state.equilibrium_error = reaction_residual(*out.assemblage);
      out.state.success =
          sol.success &&
          out.state.equilibrium_error <= settings.affinity_tolerance * .1 &&
          out.state.mass_balance_error <= settings.mass_balance_tolerance &&
          out.state.minimum_affinity >= -settings.affinity_tolerance;
      if (out.state.success) {
        std::vector<int> copies(phases.size(), 0);
        for (std::size_t i = 0; i < out.state.phases.size(); ++i) {
          auto &phase = out.state.phases[i];
          int copy = copies[static_cast<std::size_t>(phase.candidate_index)]++;
          phase.id =
              phase.candidate_index * settings.max_phase_instances + copy;
          phase.name = phases[static_cast<std::size_t>(phase.candidate_index)]
                           .material->get_name() +
                       (copy ? " #" + std::to_string(copy + 1) : "");
          out.ids[i] = phase.id;
          out.assemblage->get_phase(i)->set_name(phase.name);
        }
        out.state.message = "Stable equilibrium";
        return out;
      }
      // A phase blocked at zero amount cannot be required to coexist. Drop its
      // chemical equations and retry from the last compositions of the
      // surviving phases. This applies to fixed-P,T fields, never zero-amount
      // phase lines.
      auto surviving =
          present_phase_ids(out.state.phases, settings.amount_tolerance);
      if (surviving.empty() || surviving.size() == out.ids.size())
        break;
      out.ids = std::move(surviving);
      out.assemblage = make_assemblage(out.ids, out.state.phases, p, t, 1.e-7,
                                       preserve_composition);
    }
    std::ostringstream message;
    message << "Equilibrium validation failed: reaction residual="
            << out.state.equilibrium_error
            << " J/mol, minimum candidate affinity="
            << out.state.minimum_affinity
            << " J/mol, relative mass error=" << out.state.mass_balance_error
            << ". " << sol.message;
    out.state.message = message.str();
  } catch (const std::exception &error) {
    out.state.message = error.what();
    out.state.success = false;
  }
  for (auto &ph : phases)
    if (!ph.available) {
      if (std::find(out.state.excluded_phases.begin(),
                    out.state.excluded_phases.end(),
                    ph.domain_error) == out.state.excluded_phases.end())
        out.state.excluded_phases.push_back(ph.domain_error);
      if (required_model(ph))
        out.state.outside_model_domain = true;
    }
  return out;
}
// Phase discovery at physical P,T. Linear programming first represents the bulk
// with a finite set of candidate compositions; solution minimisation adds
// lower- energy compositions, and equilibrium refinement adjusts phase amounts
// and compositions continuously. Candidate affinities test the resulting
// assemblage.
WorkState Engine::resolve_weak_phases(WorkState state) {
  if (!state.state.success || !state.assemblage)
    return state;
  for (std::size_t pass = 0; pass < phases.size(); ++pass) {
    set_pt(state.state.pressure, state.state.temperature);
    const auto mu = potentials(*state.assemblage);
    const bool stable = locally_stable(*state.assemblage);
    bool improved = false;
    for (std::size_t candidate = 0; candidate < phases.size(); ++candidate) {
      // A rejected constrained solve may have stopped away from its requested
      // P,T. Restore candidate properties before testing the next entry.
      set_pt(state.state.pressure, state.state.temperature);
      if (!phases[candidate].available)
        continue;
      const int base = burnman::utils::checked_int(candidate);
      const auto count = std::count_if(
          state.state.phases.begin(), state.state.phases.end(),
          [&](const auto &p) { return p.candidate_index == base; });
      if (count >= settings.max_phase_instances)
        continue;
      const auto alternatives = minima(base, mu);
      for (const auto &minimum : alternatives) {
        if (minimum.affinity >= -std::min(settings.affinity_tolerance, 1.e-5) ||
            (stable &&
             std::any_of(state.state.phases.begin(), state.state.phases.end(),
                         [&](const auto &p) {
                           return p.candidate_index == base &&
                                  !distinct_compositions(
                                      base, p.composition, minimum.p,
                                      state.state.pressure,
                                      state.state.temperature);
                         })))
          continue;
        enum class SeedMode { zero_amount, trace_amount, separated_basins };
        for (const auto mode : {SeedMode::zero_amount, SeedMode::trace_amount,
                                SeedMode::separated_basins}) {
          auto seeds = state.state.phases;
          auto ids = state.ids;
          PhaseState entering;
          entering.candidate_index = base;
          entering.id = base * settings.max_phase_instances;
          while (std::find(ids.begin(), ids.end(), entering.id) != ids.end())
            ++entering.id;
          entering.composition = minimum.p;
          entering.amount = mode == SeedMode::trace_amount
                                ? 1.e-6 * state.assemblage->get_n_moles()
                                : 0.;
          if (mode == SeedMode::separated_basins) {
            // A homogeneous saddle can converge back to the coincident-copy
            // root. Seed both separated basins when the original state is
            // locally unstable; the constrained solve still fixes the bulk.
            if (count != 1 || stable)
              continue;
            auto other = std::find_if(
                alternatives.begin(), alternatives.end(),
                [&](const auto &alternative) {
                  return alternative.affinity < 0. &&
                         distinct_compositions(base, alternative.p, minimum.p,
                                               state.state.pressure,
                                               state.state.temperature);
                });
            if (other == alternatives.end())
              continue;
            auto old =
                std::find_if(seeds.begin(), seeds.end(), [&](const auto &p) {
                  return p.candidate_index == base;
                });
            entering.amount = old->amount * .5;
            old->amount *= .5;
            old->composition = other->p;
            old->composition_basis.reset();
          }
          ids.push_back(entering.id);
          seeds.push_back(entering);
          auto trial = equilibrate_phase_set(ids, seeds, state.state.pressure,
                                             state.state.temperature);
          const double energy_accuracy =
              128. * std::numeric_limits<double>::epsilon() *
              std::max(1., std::abs(state.state.gibbs));
          const auto active = active_phases(trial.state);
          const auto split_count =
              std::count_if(active.begin(), active.end(), [&](int id) {
                return id / settings.max_phase_instances == base;
              });
          if (trial.state.success && trial.assemblage && split_count > count &&
              trial.state.equilibrium_error <=
                  std::min(settings.affinity_tolerance * .1, 1.e-5) &&
              locally_stable(*trial.assemblage) &&
              trial.state.gibbs < state.state.gibbs - energy_accuracy) {
            state = std::move(trial);
            improved = true;
            break;
          }
        }
        if (improved)
          break;
      }
      if (improved)
        break;
    }
    if (!improved)
      break;
  }
  set_pt(state.state.pressure, state.state.temperature);
  return state;
}

WorkState Engine::stable(double p, double t) {
  WorkState out;
  out.state.pressure = p;
  out.state.temperature = t;
  try {
    if (t == 0. && settings.active_solution_faces) {
      // Resolve flat zero-temperature solution faces with a warm seed, then
      // validate the equilibrium at exactly zero kelvin.
      auto warm = stable(p, .05);
      if (warm.state.success) {
        auto cold = equilibrate_phase_set(warm.ids, warm.state.phases, p, t);
        if (cold.state.success)
          return cold;
      }
    }
    set_pt(p, t);
    for (auto &ph : phases)
      if (!ph.available && required_model(ph))
        throw polytope::InfeasibleBulk("Required model outside EOS domain: " +
                                       ph.domain_error);
    struct Compound {
      int phase;
      Eigen::VectorXd p;
    };
    std::vector<Compound> compounds;
    auto seed_compounds = [&] {
      compounds.clear();
      for (std::size_t i = 0; i < phases.size(); ++i) {
        if (!phases[i].available)
          continue;
        const auto vertices = bulk_face_normal.size()
                                  ? feasible_vertices(phases[i])
                                  : phases[i].vertices;
        for (Eigen::Index j = 0; j < vertices.rows(); ++j)
          compounds.push_back(
              {static_cast<int>(i), vertices.row(j).transpose()});
        if (phases[i].solution && vertices.rows())
          compounds.push_back(
              {static_cast<int>(i), vertices.colwise().mean().transpose()});
      }
    };
    bulk_face_normal.resize(0);
    seed_compounds();
    Eigen::Index dependent_component = b.size();
    auto solve_mesh = [&] {
      const bool on_face = dependent_component < b.size();
      Eigen::VectorXd target(b.size() - on_face);
      target.head(dependent_component) = b.head(dependent_component);
      if (on_face)
        target.tail(b.size() - dependent_component - 1) =
            b.tail(b.size() - dependent_component - 1);
      Eigen::MatrixXd a(compounds.size(), target.size());
      Eigen::VectorXd g(compounds.size());
      for (std::size_t i = 0; i < compounds.size(); ++i) {
        const auto &c = compounds[i];
        g[static_cast<Eigen::Index>(i)] = energy(c.phase, c.p);
        const Eigen::VectorXd formula =
            phases[static_cast<std::size_t>(c.phase)].a.transpose() * c.p;
        Eigen::Index column = 0;
        for (Eigen::Index k = 0; k < b.size(); ++k)
          if (k != dependent_component)
            a(static_cast<Eigen::Index>(i), column++) =
                formula[components[static_cast<std::size_t>(k)]];
      }
      auto result = polytope::gibbs_linear_program(a, g, target);
      if (on_face) {
        Eigen::VectorXd potentials = Eigen::VectorXd::Zero(b.size());
        potentials.head(dependent_component) =
            result.chemical_potentials.head(dependent_component);
        potentials.tail(b.size() - dependent_component - 1) =
            result.chemical_potentials.tail(b.size() - dependent_component - 1);
        result.chemical_potentials = std::move(potentials);
      }
      return result;
    };
    polytope::GibbsLPResult lp;
    auto equilibrate_lp = [&](double amount_tolerance) {
      PhaseStates seeds;
      std::vector<int> ids;
      for (std::size_t i = 0; i < phases.size(); ++i) {
        PhaseStates clusters;
        for (int j = 0; j < lp.amounts.size(); ++j)
          if (compounds[static_cast<std::size_t>(j)].phase ==
                  static_cast<int>(i) &&
              lp.amounts[j] > amount_tolerance * lp.amounts.sum()) {
            auto &c = compounds[static_cast<std::size_t>(j)];
            auto it =
                std::find_if(clusters.begin(), clusters.end(), [&](auto &old) {
                  // Nearby LP mesh points can approximate one homogeneous
                  // composition, but a narrow solvus can also fit within this
                  // distance. Preserve copies separated by a mixing barrier;
                  // averaging them would seed an unstable homogeneous state.
                  return (old.composition - c.p).norm() < .05 &&
                         same_composition_basin(burnman::utils::checked_int(i),
                                                old.composition, c.p, p, t);
                });
            if (it == clusters.end()) {
              PhaseState s;
              s.candidate_index = burnman::utils::checked_int(i);
              s.amount = lp.amounts[j];
              s.composition = c.p;
              clusters.push_back(s);
            } else {
              it->composition =
                  (it->amount * it->composition + lp.amounts[j] * c.p) /
                  (it->amount + lp.amounts[j]);
              it->amount += lp.amounts[j];
            }
          }
        while (clusters.size() >
               static_cast<std::size_t>(settings.max_phase_instances)) {
          // Distant LP vertices can seed the same Gibbs basin. Combine those
          // seeds at fixed bulk composition before enforcing the copy limit.
          const auto &solution = phases[i].solution;
          auto first = clusters.end(), second = clusters.end();
          for (auto left = clusters.begin();
               left != clusters.end() && second == clusters.end(); ++left)
            for (auto right = left + 1; solution && right != clusters.end();
                 ++right)
              if (same_composition_basin(burnman::utils::checked_int(i),
                                         left->composition, right->composition,
                                         p, t)) {
                first = left;
                second = right;
                break;
              }
          if (second == clusters.end())
            throw std::runtime_error(
                "More coexisting solution instances required; "
                "increase max_phase_instances.");
          const double amount = first->amount + second->amount;
          first->composition = (first->amount * first->composition +
                                second->amount * second->composition) /
                               amount;
          first->amount = amount;
          clusters.erase(second);
        }
        std::sort(
            clusters.begin(), clusters.end(), [](auto &first, auto &second) {
              for (Eigen::Index j = 0; j < first.composition.size(); ++j) {
                auto left = std::llround(first.composition[j] * 1.e7),
                     right = std::llround(second.composition[j] * 1.e7);
                if (left != right)
                  return left < right;
              }
              return false;
            });
        for (std::size_t j = 0; j < clusters.size(); ++j) {
          clusters[j].id = burnman::utils::checked_int(
              i * static_cast<std::size_t>(settings.max_phase_instances) + j);
          seeds.push_back(clusters[j]);
          ids.push_back(clusters[j].id);
        }
      }
      potential_seed = lp.chemical_potentials;
      return equilibrate_phase_set(ids, seeds, p, t);
    };
    auto add_compound = [&](int phase, const Eigen::VectorXd &composition) {
      for (const auto &old : compounds)
        if (old.phase == phase && (old.p - composition).norm() < 1.e-9)
          return false;
      compounds.push_back({phase, composition});
      return true;
    };
    // Add solution compositions that could lower total Gibbs energy, then
    // repeat the linear-programming calculation. Its discrete compositions
    // still need refinement and equilibrium checks before accepting the result.
    for (int iteration = 0; iteration < settings.max_refinement_iterations;
         ++iteration) {
      lp = solve_mesh();
      if (!iteration && lp.bulk_face_normal.size() && b.size() > 1) {
        // The initial mesh spans all available vertices. On its supporting
        // face, one mass balance follows from the others. Dropping that
        // balance keeps roundoff in new mesh points out of the normal
        // direction.
        bulk_face_normal = std::move(lp.bulk_face_normal);
        (b.array() != 0.)
            .select(bulk_face_normal.cwiseAbs().array(), 0.)
            .maxCoeff(&dependent_component);
        seed_compounds();
        lp = solve_mesh();
      }
      double worst = 0.;
      int added = 0;
      for (std::size_t i = 0; i < phases.size(); ++i) {
        Eigen::VectorXd seed;
        double maxamount = 0;
        for (std::size_t j = 0; j < static_cast<std::size_t>(lp.amounts.size());
             ++j)
          if (compounds[j].phase == static_cast<int>(i) &&
              lp.amounts[static_cast<Eigen::Index>(j)] > maxamount) {
            maxamount = lp.amounts[static_cast<Eigen::Index>(j)];
            seed = compounds[j].p;
          }
        for (auto &m : minima(burnman::utils::checked_int(i),
                              lp.chemical_potentials, seed))
          if (m.affinity < -settings.affinity_tolerance * .1) {
            worst = std::min(worst, m.affinity);
            bool exists = false;
            for (auto &old : compounds)
              if (old.phase == static_cast<int>(i) &&
                  (old.p - m.p).norm() < 1.e-9) {
                exists = true;
                break;
              }
            if (!exists) {
              compounds.push_back({static_cast<int>(i), m.p});
              ++added;
            }
          }
      }
      if (settings.verbose &&
          (iteration % 10 == 0 || worst >= -settings.affinity_tolerance * .1))
        std::cerr << "LP " << iteration << " P=" << p << " T=" << t
                  << " affinity=" << worst << " compounds=" << compounds.size()
                  << '\n';
      // Polish periodically and when the mesh cannot add a distinct minimum.
      // Accept only a solution that passes the full equilibrium checks.
      if ((iteration % 10 == 9 || !added) &&
          worst < -settings.affinity_tolerance * .1) {
        try {
          auto equilibrium = equilibrate_lp(settings.amount_tolerance);
          if (equilibrium.state.success)
            return resolve_weak_phases(std::move(equilibrium));
        } catch (const std::runtime_error &) {
          // A coarse LP mesh can temporarily require too many phase instances.
        }
      }
      if (worst >= -settings.affinity_tolerance * .1) {
        auto equilibrium = equilibrate_lp(settings.amount_tolerance);
        if (equilibrium.state.success || !equilibrium.assemblage ||
            equilibrium.state.minimum_affinity >= -settings.affinity_tolerance)
          return resolve_weak_phases(std::move(equilibrium));
        // A phase can occupy a negligible amount in the coarse LP mesh but
        // grow during Newton refinement. Retry those seeds when the ordinary
        // assemblage fails stability; final field counts keep amount_tolerance.
        try {
          auto trace_equilibrium =
              equilibrate_lp(std::min(settings.amount_tolerance, 1.e-10));
          if (trace_equilibrium.state.success)
            return resolve_weak_phases(std::move(trace_equilibrium));
        } catch (const std::runtime_error &) {
        }
        // The refined compositions must enter the LP too: frozen mesh points
        // can otherwise hide a feasible direction towards a lower-energy phase.
        for (const auto &state : equilibrium.state.phases) {
          added += add_compound(state.candidate_index, state.composition);
          const auto vertices = feasible_vertices(
              phases[static_cast<std::size_t>(state.candidate_index)]);
          // Neighbouring feasible compositions constrain chemical-potential
          // slopes that a discrete LP otherwise leaves underdetermined.
          for (int vertex = 0; vertex < vertices.rows(); ++vertex)
            added += add_compound(
                state.candidate_index,
                state.composition + 1.e-7 * (vertices.row(vertex).transpose() -
                                             state.composition));
        }
        std::vector<Minimum> missing;
        stability(*equilibrium.assemblage, &missing);
        for (std::size_t i = 0; i < missing.size(); ++i)
          if (missing[i].affinity < -settings.affinity_tolerance)
            added += add_compound(static_cast<int>(i), missing[i].p);
        if (!added)
          return equilibrium;
      }
      if (!added)
        break;
    }
    throw std::runtime_error(
        "Tangent-plane refinement did not converge; increase "
        "max_refinement_iterations or minimization_starts.");
  } catch (const polytope::InfeasibleBulk &e) {
    out.state.outside_model_domain = std::any_of(
        phases.begin(), phases.end(), [](auto &ph) { return !ph.available; });
    out.state.message = e.what();
    out.state.success = false;
  } catch (const std::exception &e) {
    out.state.message = e.what();
    out.state.success = false;
  }
  for (auto &ph : phases)
    if (!ph.available)
      out.state.excluded_phases.push_back(ph.domain_error);
  return out;
}
Eigen::MatrixXd Engine::phase_formulae(const std::vector<int> &ids,
                                       const PhaseStates &states) const {
  Eigen::MatrixXd formulae =
      Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(ids.size()),
                            static_cast<Eigen::Index>(elements.size()));
  for (const auto &phase : states) {
    auto it = std::find(ids.begin(), ids.end(), phase.id);
    if (it != ids.end())
      formulae.row(it - ids.begin()) =
          phase.composition.transpose() *
          phases[static_cast<std::size_t>(phase.candidate_index)].a;
  }
  return formulae;
}
std::vector<int> Engine::active_phases(const State &s) const {
  return canonical_ids(present_phase_ids(s.phases, settings.amount_tolerance));
}
std::vector<int> Engine::canonical_ids(const std::vector<int> &ids) const {
  return canonical_phase_ids(ids, settings.max_phase_instances);
}
bool Engine::distinct_compositions(int candidate, const Eigen::VectorXd &first,
                                   const Eigen::VectorXd &second,
                                   double pressure, double temperature) const {
  const auto solution = phases[static_cast<std::size_t>(candidate)].solution;
  return solution &&
         (first - second).norm() > settings.composition_tolerance * 10. &&
         !mixing_test(*solution, pressure, temperature, first, second);
}
bool Engine::same_composition_basin(int candidate, const Eigen::VectorXd &first,
                                    const Eigen::VectorXd &second,
                                    double pressure, double temperature) const {
  const auto solution = phases[static_cast<std::size_t>(candidate)].solution;
  return !solution ||
         (first - second).norm() <= settings.composition_tolerance ||
         !mixing_test(*solution, pressure, temperature, first, second,
                      MixingTest::Barrier);
}
bool Engine::distinct(const Assemblage &a, const std::vector<int> &ids) const {
  const auto states = snapshot(a, ids);
  for (std::size_t i = 0; i < states.size(); ++i)
    for (std::size_t j = i + 1; j < states.size(); ++j)
      if (states[i].candidate_index == states[j].candidate_index &&
          !distinct_compositions(states[i].candidate_index,
                                 states[i].composition, states[j].composition,
                                 a.get_pressure(), a.get_temperature()))
        return false;
  return true;
}

bool Engine::locally_stable(const Assemblage &a) const {
  for (Eigen::Index k = 0; k < a.get_n_phases(); ++k) {
    auto solution = std::dynamic_pointer_cast<Solution>(
        a.get_phase(static_cast<std::size_t>(k)));
    if (!solution || solution->get_n_endmembers() < 2)
      continue;
    const Eigen::VectorXd p = solution->get_molar_fractions().matrix();
    const Eigen::MatrixXd occupancies = solution->get_composition_bounds();
    const Eigen::VectorXd sites = occupancies.transpose() * p;
    Eigen::MatrixXd faces(1 + sites.size(), p.size());
    faces.row(0).setOnes();
    Eigen::Index rows = 1;
    for (Eigen::Index i = 0; i < sites.size(); ++i)
      if (std::abs(sites[i]) < 1.e-9)
        faces.row(rows++) = occupancies.col(i).transpose();
    faces.conservativeResize(rows, p.size());
    Eigen::FullPivLU<Eigen::MatrixXd> lu(faces);
    lu.setThreshold(1.e-10);
    const Eigen::MatrixXd kernel = lu.kernel();
    if (kernel.isZero())
      continue;
    Eigen::HouseholderQR<Eigen::MatrixXd> qr(kernel);
    const Eigen::MatrixXd basis =
        qr.householderQ() * Eigen::MatrixXd::Identity(p.size(), kernel.cols());
    const Eigen::MatrixXd h =
        basis.transpose() * solution->get_gibbs_hessian().matrix() * basis;
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig((h + h.transpose()) *
                                                       .5);
    const double tolerance = std::max(
        1.e-5, 64. * std::numeric_limits<double>::epsilon() * h.norm());
    if (eig.info() != Eigen::Success ||
        eig.eigenvalues().minCoeff() < -tolerance)
      return false;
  }
  return true;
}
} // namespace burnman::phase_diagrams::detail
