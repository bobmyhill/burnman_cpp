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

#include "burnman/tools/phase_diagram/polygons.hpp"
#include "burnman/tools/phase_diagram/boundary_repair.hpp"
#include "burnman/tools/phase_diagram/common.hpp"
#include "burnman/tools/phase_diagram/continuation.hpp"
#include "burnman/tools/phase_diagram/domain.hpp"
#include "burnman/tools/phase_diagram/field_verification.hpp"
#include "burnman/utils/index_utils.hpp"
#include "burnman/utils/polygon_utils.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace burnman::phase_diagrams {
namespace {
using Point = Eigen::Vector2d;
using Index = std::size_t;
constexpr Index no_index = std::numeric_limits<Index>::max();
// Geometry vocabulary used below:
// - A polyline joins saved points by straight drawing segments (chords).
// - An arc is a boundary path between graph endpoints, stored in both
// directions.
// - A loop follows connected arcs back to its start; its coordinates form a
// ring.
// - A field has an outer ring and may have holes excluding enclosed areas.
// Rescale each diagram axis to 0..1 internally; rings repeat their first index.
using Ring = std::vector<Index>;
using Phases = std::vector<int>;
using detail::cross;
using detail::segment_distance;

using Assemblages = std::set<Phases>;
using detail::canonical_phase_ids;

using detail::boundary_assemblages;

// Every physical arc constrains the same field. No edge gets extra authority
// because it is longer or has more stored corrector points.
void intersect_assemblages(Assemblages &common, const Assemblages &choices,
                           bool &initialized) {
  // A reaction spur with no finite limiting assemblage adds no field evidence.
  if (choices.empty())
    return;
  if (!initialized) {
    common = choices;
    initialized = true;
  } else {
    Assemblages intersection;
    std::set_intersection(common.begin(), common.end(), choices.begin(),
                          choices.end(),
                          std::inserter(intersection, intersection.end()));
    common = std::move(intersection);
  }
}

struct Edge {
  // Directed arc: store both directions consecutively, so index ^ 1 reverses
  // it. Labels describe the field on the left while following this direction.
  Index from, to, next = no_index;
  Ring path;
  std::set<Phases> labels{};
  bool solution_replacement = false;
  bool phase_boundary = false;
  bool latent_invariant = false;
  bool domain_boundary = false;
  // Eligible mineral domain lies left (+1) or right (-1) of a domain arc.
  int domain_side = 0;
  // One retained polyline, with all reaction records merged into it.
  const Boundary *source = nullptr;
  std::map<const Boundary *, bool> observations{}; // follows record direction
};

// Infer one cyclic fan from stable side assemblages. Coarse endpoint chords
// can reverse the apparent angular order of neighbouring branches.
void link_junction(const std::vector<Index> &list, std::vector<Edge> &edges,
                   bool domain, int copies) {
  if (list.empty())
    return;
  std::vector<Index> order(list.size());
  std::iota(order.begin(), order.end(), 0);
  auto score = [&](const auto &fan) {
    std::pair<int, Index> value{0, 0};
    for (Index i = 0; i < fan.size(); ++i) {
      Index reverse = fan[i], next = fan[(i + fan.size() - 1) % fan.size()];
      const auto &a = edges[list[reverse] ^ 1].labels,
                 &b = edges[list[next]].labels;
      if (!a.empty() && !b.empty() &&
          std::none_of(a.begin(), a.end(),
                       [&](const auto &phases) { return b.count(phases); }))
        ++value.first;
      value.second += (reverse + fan.size() - next - 1) % fan.size();
    }
    return value;
  };
  auto best = order;
  auto best_score = score(best);
  // Old files may contain stale side labels. They cannot reorder stable arcs
  // when they name phases outside the boundary's own equilibrium assemblage.
  const bool reliable = std::all_of(list.begin(), list.end(), [&](Index index) {
    const auto *line = edges[index].source;
    if (!line)
      return true;
    const auto source = canonical_phase_ids(line->assemblage, copies);
    for (Index direction : {index, index ^ 1})
      for (const auto &phases : edges[direction].labels)
        if (!std::includes(source.begin(), source.end(), phases.begin(),
                           phases.end()))
          return false;
    return true;
  });
  // Parallel arcs can bound distinct thin fields. Their side assemblages,
  // rather than coarse endpoint chords, constrain the same cyclic fan. Pin
  // domain arcs so the exterior stays connected; elsewhere pin one arc to
  // avoid checking cyclic rotations of the same ordering.
  std::vector<Index> slots;
  for (Index i = 0; i < order.size(); ++i)
    if (domain ? !edges[list[i]].domain_boundary : i != 0)
      slots.push_back(i);
  auto choices = slots;
  if (reliable && order.size() <= 8)
    while (std::next_permutation(choices.begin(), choices.end())) {
      for (Index i = 0; i < slots.size(); ++i)
        order[slots[i]] = choices[i];
      auto candidate = score(order);
      if (candidate < best_score) {
        best = order;
        best_score = candidate;
      }
    }
  // A latent S/V edge can change limiting assemblage at its endpoints. Other
  // conflicting side evidence cannot justify a new cyclic ordering.
  const bool latent = std::any_of(list.begin(), list.end(), [&](Index edge) {
    return edges[edge].latent_invariant;
  });
  const bool sampled_frame =
      domain && std::any_of(list.begin(), list.end(), [&](Index edge) {
        return edges[edge].domain_boundary &&
               (!edges[edge].labels.empty() || !edges[edge ^ 1].labels.empty());
      });
  // A frame sample identifies its adjacent field directly. Keep the fan with
  // the fewest conflicting phase sides even if another, nearly coincident
  // reaction still disagrees; the purely angular fan can join separate fields.
  if (best_score.first != 0 && !latent && !sampled_frame)
    std::iota(best.begin(), best.end(), 0);
  for (Index i = 0; i < best.size(); ++i)
    edges[list[best[i]] ^ 1].next =
        list[best[(i + best.size() - 1) % best.size()]];
}

// A traversal can touch a vertex repeatedly or go out and back along a dangling
// line. Split such walks into individual rings before assigning field
// interiors.
struct Walk {
  std::vector<Ring> rings;
  bool dangling = false;
};

// A candidate finite-area field before its mineral assemblage is identified.
struct Face {
  Ring exterior;
  std::vector<Ring> holes;
  double area;
  bool dangling;
  bool inverted = false;
};

struct Hole {
  Ring ring;
  bool dangling;
};

// Coalesce coordinates identical within numerical tolerance. This does not give
// permission to connect nearby unfinished reactions into a physical junction.
class Vertices {
  double tolerance;
  std::map<std::pair<long long, long long>, std::vector<Index>> bins;

public:
  std::vector<Point> points;
  explicit Vertices(double tol) : tolerance(tol) {}
  Index find(const Point &p) const {
    long long x = static_cast<long long>(std::floor(p.x() / tolerance)),
              y = static_cast<long long>(std::floor(p.y() / tolerance));
    for (int dx = -1; dx <= 1; ++dx)
      for (int dy = -1; dy <= 1; ++dy) {
        auto it = bins.find({x + dx, y + dy});
        if (it != bins.end())
          for (Index index : it->second)
            if ((points[index] - p).norm() <= tolerance)
              return index;
      }
    return no_index;
  }
  Index append(const Point &p) {
    points.push_back(p);
    return points.size() - 1;
  }
  Index endpoint(const Point &p) {
    long long x = static_cast<long long>(std::floor(p.x() / tolerance)),
              y = static_cast<long long>(std::floor(p.y() / tolerance));
    Index index = append(p);
    bins[{x, y}].push_back(index);
    return index;
  }
  Index insert(const Point &p) {
    Index existing = find(p);
    return existing == no_index ? endpoint(p) : existing;
  }
};

// Signed ring area in rescaled diagram units: counterclockwise is positive.
double area(const Ring &ring, const std::vector<Point> &points) {
  double total = 0.;
  const Point origin = points[ring.front()];
  for (std::size_t i = 1; i < ring.size(); ++i)
    total += cross(Point(points[ring[i - 1]] - origin),
                   Point(points[ring[i]] - origin));
  return .5 * total;
}

// Return outside/edge/inside as -1/0/+1. Edge points cannot unambiguously
// identify a finite-area field: a zero-amount equilibrium is shared by both
// neighbours, and a curved reaction need not coincide with its straight drawing
// chord.
int contains(const Ring &ring, const std::vector<Point> &points, const Point &p,
             double tolerance) {
  return detail::ring_location(
      ring.size(), [&](std::size_t i) { return points[ring[i]]; }, p,
      tolerance);
}

// Strict field-interior test: inside the exterior and outside every hole.
bool contains(const Face &face, const std::vector<Point> &points,
              const Point &p, double tolerance) {
  if (contains(face.exterior, points, p, tolerance) != 1)
    return false;
  for (auto &hole : face.holes)
    if (contains(hole, points, p, tolerance) != -1)
      return false;
  return true;
}

// Extract closed rings from a walk, removing retraced excursions of zero area.
std::vector<Ring> rings(const Ring &walk) {
  // A dangling branch is traversed twice. Remove its zero-area excursion,
  // retaining any actual exterior/hole cycles in the same face walk.
  std::vector<Ring> result;
  Ring stack;
  std::map<Index, Index> positions;
  for (Index vertex : walk) {
    auto it = positions.find(vertex);
    if (it == positions.end()) {
      positions[vertex] = stack.size();
      stack.push_back(vertex);
    } else {
      Index start = it->second;
      Ring ring(stack.begin() + static_cast<Ring::difference_type>(start),
                stack.end());
      ring.push_back(vertex);
      if (ring.size() >= 4)
        result.push_back(std::move(ring));
      for (std::size_t i = start + 1; i < stack.size(); ++i)
        positions.erase(stack[i]);
      stack.resize(start + 1);
    }
  }
  return result;
}

// Convert a ring's graph indices back to native diagram coordinates for export.
Eigen::MatrixXd coordinates(const Ring &ring, const std::vector<Point> &points,
                            const Point &origin, const Point &scale) {
  Eigen::MatrixXd output(ring.size(), 2);
  for (std::size_t i = 0; i < ring.size(); ++i)
    output.row(static_cast<Eigen::Index>(i)) =
        (origin + points[ring[i]].cwiseProduct(scale)).transpose();
  return output;
}

// Find an interior label point far from the edges. A centroid can lie outside
// a concave region or in a hole, so use the pole of inaccessibility: the
// interior point with greatest clearance from the surrounding rings.
std::pair<Point, double> label_point(const Face &face,
                                     const std::vector<Point> &points,
                                     const Point *sample = nullptr) {
  auto matrix = [&](const Ring &ring) {
    // Rings repeat their first index; the utility closes them itself.
    Eigen::MatrixXd output(static_cast<Eigen::Index>(ring.size()) - 1, 2);
    for (std::size_t i = 0; i + 1 < ring.size(); ++i)
      output.row(static_cast<Eigen::Index>(i)) = points[ring[i]].transpose();
    return output;
  };
  std::vector<Eigen::MatrixXd> rings{matrix(face.exterior)};
  for (const auto &hole : face.holes)
    rings.push_back(matrix(hole));
  std::vector<Point> seeds;
  if (sample)
    seeds.push_back(*sample);
  const auto centre = utils::visual_center_of_polygon(rings, 0., seeds);
  return {centre.point, centre.distance};
}
} // namespace

bool FieldPolygon::contains_rectangle(const Point &centre,
                                      const Point &half_size) const {
  if (!centre.allFinite() || !half_size.allFinite() ||
      (half_size.array() <= 0.).any())
    throw std::invalid_argument("Label rectangle must have finite coordinates "
                                "and positive half-sizes.");
  // Work in rectangle units: diagram coordinates can differ by many
  // orders of magnitude. Corner inclusion alone misses concave edges/holes.
  auto ring_points = [&](const Eigen::MatrixXd &ring) {
    std::vector<Point> points;
    for (int i = 0; i < ring.rows(); ++i)
      points.push_back(
          (ring.row(i).transpose() - centre).cwiseQuotient(half_size));
    return points;
  };
  auto exterior = ring_points(vertices);
  Ring indices;
  for (std::size_t i = 0; i < exterior.size(); ++i)
    indices.push_back(i);
  for (double p : {-1., 1.})
    for (double t : {-1., 1.})
      if (contains(indices, exterior, Point(p, t), 1.e-10) != 1)
        return false;
  auto crosses = [&](const std::vector<Point> &ring) {
    const std::array<std::array<double, 2>, 2> box{{{-1., 1.}, {-1., 1.}}};
    for (std::size_t i = 1; i < ring.size(); ++i)
      if (detail::intersects_region(ring[i - 1], ring[i], box, 1.e-15))
        return true;
    return false;
  };
  if (crosses(exterior))
    return false;
  for (auto &hole : holes) {
    auto points = ring_points(hole);
    indices.clear();
    for (std::size_t i = 0; i < points.size(); ++i)
      indices.push_back(i);
    if (contains(indices, points, Point::Zero(), 1.e-10) >= 0 ||
        crosses(points))
      return false;
  }
  return true;
}

namespace {
// Reconstruct drawable phase fields from the saved reaction network. build()
// lists the stages. Stable vertices and directed arcs determine closed loops;
// perimeter evidence labels the fields without new thermodynamic calculations.
class PolygonBuilder {
  const Result &result;
  double tolerance;
  Point origin, scale;
  Vertices vertices;
  std::map<int, Index> nodes;
  std::set<int> active;
  std::set<Index> complete_critical, endpoints, stable_endpoints;
  std::map<Index, const Node *> phase_endpoints;
  std::vector<Edge> edges;
  std::map<std::pair<Index, Index>, Index> edge_index;
  std::set<std::pair<Index, Index>> frame_arcs;
  std::vector<std::vector<Point>> excluded;
  std::vector<std::vector<Index>> outgoing;
  std::vector<Face> faces;
  std::set<Ring> promoted_holes;
  std::set<const Boundary *> plotted_lines;
  std::vector<Phases> sample_labels;
  bool uniform = false;
  FieldPolygons output;
  std::string verification_signature;
  Point normalise(double p, double t) const {
    Point value = (Point(p, t) - origin).cwiseQuotient(scale);
    if (!value.allFinite())
      throw std::invalid_argument("Polygon coordinates must be finite.");
    // Corrector roundoff at an exact frame constraint must not form slivers
    // between T=0 and a temperature a few machine epsilons above it.
    constexpr double roundoff = 64. * std::numeric_limits<double>::epsilon();
    for (int k = 0; k < 2; ++k) {
      if (std::abs(value[k]) < roundoff)
        value[k] = 0.;
      if (std::abs(value[k] - 1.) < roundoff)
        value[k] = 1.;
    }
    return value;
  }
  template <typename Vertex> Point coordinate(const Vertex &point) const {
    const auto q = diagram_coordinates(point, result.section.type);
    return normalise(q[0], q[1]);
  }
  static Phases canonical(Phases values) {
    std::sort(values.begin(), values.end());
    values.erase(std::unique(values.begin(), values.end()), values.end());
    return values;
  }
  // Reaction identity depends on phase multiplicity, not local instance IDs.
  Phases canonical_assemblage(const Phases &values) const {
    return canonical_phase_ids(values, result.settings.max_phase_instances);
  }
  // Cache present-phase assemblages from successful saved equilibria. A uniform
  // sampled assemblage can identify the domain when no reactions were found.
  void read_sample_labels() {
    // Calculate saved labels once; polygon reconstruction never changes
    // samples.
    std::set<Phases> sampled_assemblages;
    bool has_domain_sample = false;
    for (const auto &state : result.samples) {
      Phases phases;
      if (state.success && !state.outside_model_domain)
        phases = detail::present_phase_ids(state.phases,
                                           result.settings.amount_tolerance);
      sample_labels.push_back(canonical(phases));
      if (!phases.empty()) {
        sampled_assemblages.insert(sample_labels.back());
        const auto q = coordinate(state);
        // Inverse S/V solves can place frame seeds just outside by roundoff.
        has_domain_sample =
            has_domain_sample || ((q.array() >= -tolerance).all() &&
                                  (q.array() <= 1. + tolerance).all());
      }
    }
    uniform = has_domain_sample && sampled_assemblages.size() == 1;
  }
  void add_stable_vertices() {
    // Only saved junctions and trace endpoints connect boundaries. Interior
    // chords may cross without creating a thermodynamic vertex or another
    // field.
    active = detail::active_boundary_nodes(result);
    for (const auto &node : result.nodes)
      if (active.count(node.id)) {
        const bool phase_endpoint =
            result.section.type == DiagramType::PT &&
            !node.assemblage.empty() && !node.zero_phases.empty() &&
            (node.kind == "junction" || node.kind == "domain_edge");
        // The tracer has already identified these reaction endpoints.
        // Preserve distinct node IDs when their drawing coordinates are close.
        Index vertex = phase_endpoint ? vertices.endpoint(coordinate(node))
                                      : vertices.insert(coordinate(node));
        nodes.emplace(node.id, vertex);
        if (phase_endpoint)
          phase_endpoints.emplace(vertex, &node);
        if (node.is_verified_critical_endpoint &&
            node.kind == "critical_point" &&
            result.section.type == DiagramType::PT)
          complete_critical.insert(vertex);
      }
  }
  // Add an arc in both directions, keeping its left/right assemblage evidence.
  // Multiple records of one reaction can share an arc without merging distinct
  // fields bounded by different reactions between the same endpoints.
  void add_edge(Ring path, const Phases &left, const Phases &right,
                bool phase_boundary, bool replacement = false,
                bool latent_invariant = false, const Boundary *source = nullptr,
                int domain_side = 0) {
    if (path.size() < 2)
      return;
    double length = 0.;
    for (Index i = 1; i < path.size(); ++i)
      length +=
          (vertices.points[path[i]] - vertices.points[path[i - 1]]).norm();
    const bool connects_endpoints = path.front() != path.back() &&
                                    phase_endpoints.count(path.front()) &&
                                    phase_endpoints.count(path.back());
    if (length == 0. || (length <= tolerance && !connects_endpoints))
      return;
    const bool frame = domain_side != 0;
    // Repeated records of the same complete arc are one graph edge. This
    // does not dissolve fields or compare unrelated, crossing chords.
    for (Index i = 0; i < edges.size(); i += 2) {
      Index candidate =
          edges[i].from == path.front() && edges[i].to == path.back() ? i
                                                                      : i ^ 1;
      if (path.front() == path.back() &&
          area(path, vertices.points) *
                  area(edges[candidate].path, vertices.points) <
              0.)
        candidate ^= 1;
      auto &old = edges[candidate];
      if (old.from != path.front() || old.to != path.back() ||
          old.solution_replacement != replacement)
        continue;
      // Two records of the same reaction, stable endpoints and directed
      // neighbours are one branch even when their coarse chords differ.
      const bool same_reaction =
          source && old.source &&
          canonical_assemblage(source->assemblage) ==
              canonical_assemblage(old.source->assemblage);
      const bool univariant = same_reaction &&
                              detail::univariant_reaction(*source, result) &&
                              detail::univariant_reaction(*old.source, result);
      const auto &opposite_labels = edges[candidate ^ 1].labels;
      const bool same_neighbours =
          old.labels.size() == 1 && old.labels.count(left) &&
          opposite_labels.size() == 1 && opposite_labels.count(right);
      const bool same_branch =
          same_reaction &&
          (source->zero_phase >= 0 &&
           source->zero_phase == old.source->zero_phase && same_neighbours);
      // Distinct regular phase-out conditions can enclose a finite field
      // below drawing accuracy. Their thermodynamic variance distinguishes
      // them from alternate limiting records of one univariant reaction.
      const bool separate_phase_outs =
          result.section.type == DiagramType::PT && same_reaction &&
          source->zero_phase != old.source->zero_phase &&
          (((source->reaction_kind == ReactionKind::phase_out) ||
            (old.source->reaction_kind == ReactionKind::phase_out)) ||
           (detail::boundary_variance(*source, result) > 1 &&
            detail::boundary_variance(*old.source, result) > 1 &&
            (canonical_assemblage(source->assemblage) == left ||
             canonical_assemblage(source->assemblage) == right) &&
            (old.labels.count(canonical_assemblage(old.source->assemblage)) ||
             opposite_labels.count(
                 canonical_assemblage(old.source->assemblage)))));
      // Coincident chords can bound a field whose width is below drawing
      // accuracy. Keep independently labelled reactions on either side.
      const bool different_neighbours =
          result.section.type == DiagramType::PT && !same_reaction && source &&
          old.source && source->reaction_kind != ReactionKind::unknown &&
          old.source->reaction_kind != ReactionKind::unknown && !left.empty() &&
          !right.empty() && !old.labels.empty() && !opposite_labels.empty() &&
          !same_neighbours;
      auto follows = [&](const Ring &a, const Ring &b, double allowance) {
        return detail::follows_polyline(
            a, b, [&](Index vertex) { return vertices.points[vertex]; },
            allowance);
      };
      if (same_branch ||
          (univariant &&
           follows(path, old.path, result.settings.node_tolerance) &&
           follows(old.path, path, result.settings.node_tolerance)) ||
          (!separate_phase_outs && !different_neighbours &&
           follows(path, old.path, tolerance) &&
           follows(old.path, path, tolerance))) {
        if (!left.empty())
          old.labels.insert(left);
        if (!right.empty())
          edges[candidate ^ 1].labels.insert(right);
        old.phase_boundary = edges[candidate ^ 1].phase_boundary =
            old.phase_boundary || phase_boundary;
        old.domain_boundary = edges[candidate ^ 1].domain_boundary =
            old.domain_boundary || frame;
        if (domain_side) {
          old.domain_side = domain_side;
          edges[candidate ^ 1].domain_side = -domain_side;
        }
        if (source) {
          old.observations[source] = true;
          edges[candidate ^ 1].observations[source] = false;
        }
        return;
      }
    }
    Index index = edges.size();
    Edge forward{path.front(), path.back(), no_index, path};
    std::reverse(path.begin(), path.end());
    Edge backward{path.front(), path.back(), no_index, std::move(path)};
    if (!left.empty())
      forward.labels.insert(left);
    if (!right.empty())
      backward.labels.insert(right);
    forward.phase_boundary = backward.phase_boundary = phase_boundary;
    forward.solution_replacement = backward.solution_replacement = replacement;
    forward.latent_invariant = backward.latent_invariant = latent_invariant;
    forward.source = backward.source = source;
    if (source) {
      forward.observations[source] = true;
      backward.observations[source] = false;
    }
    forward.domain_boundary = backward.domain_boundary = frame;
    forward.domain_side = domain_side;
    backward.domain_side = -domain_side;
    endpoints.insert(forward.from);
    endpoints.insert(forward.to);
    edges.push_back(std::move(forward));
    edges.push_back(std::move(backward));
    for (Index j = 1; j < edges[index].path.size(); ++j) {
      Index a = edges[index].path[j - 1], b = edges[index].path[j];
      edge_index.emplace(std::make_pair(a, b), index);
      edge_index.emplace(std::make_pair(b, a), index ^ 1);
    }
  }
  // Sampling detail chooses duplicate geometry only; every record still
  // contributes perimeter evidence. Canonical geometry/reaction order also
  // fixes endpoint snapping, tied fans and face numbering without using IDs.
  auto line_key(const Boundary *line) const {
    std::vector<std::array<double, 2>> path;
    for (const auto &point : line->points) {
      const auto p = coordinate(point);
      path.push_back({p.x(), p.y()});
    }
    for (int end : {0, 1}) {
      const auto it = nodes.find(end ? line->end_node : line->start_node);
      if (it != nodes.end() && !path.empty()) {
        const auto &p = vertices.points[it->second];
        path[end ? path.size() - 1 : 0] = {p.x(), p.y()};
      }
    }
    auto reverse = path;
    std::reverse(reverse.begin(), reverse.end());
    auto left = canonical(line->side_b), right = canonical(line->side_a);
    const bool reversed = reverse < path;
    if (reversed) {
      path = std::move(reverse);
      std::swap(left, right);
    }
    return std::tuple{std::move(path),
                      canonical_assemblage(line->assemblage),
                      line->zero_phase,
                      std::move(left),
                      std::move(right),
                      line->is_solution_replacement,
                      line->reaction_kind,
                      detail::boundary_variance(*line, result),
                      reversed};
  }
  // Convert saved reaction curves to graph arcs. Stable endpoints establish
  // connectivity; incidental crossings of interior drawing chords do not.
  void add_phase_boundaries() {
    const auto overtraces = detail::reaction_overtraces(result);
    std::vector<const Boundary *> lines;
    for (const auto &line : result.boundaries)
      if (!overtraces.count(line.id))
        lines.push_back(&line);
    std::sort(lines.begin(), lines.end(), [&](auto a, auto b) {
      return a->points.size() != b->points.size()
                 ? a->points.size() > b->points.size()
                 : line_key(a) < line_key(b);
    });
    for (const auto *record : lines) {
      const auto &line = *record;
      if (line.points.size() < 2)
        continue;
      plotted_lines.insert(record);
      std::vector<Point> points;
      for (const auto &point : line.points) {
        auto value = coordinate(point);
        if ((value.array() < -tolerance * 10).any() ||
            (value.array() > 1. + tolerance * 10).any())
          throw std::invalid_argument(
              "Phase-line coordinates lie outside the calculation domain.");
        points.push_back(value.cwiseMax(Point::Zero()).cwiseMin(Point::Ones()));
      }
      auto endpoint = [&](int id, const Point &p) {
        auto it = nodes.find(id);
        Index vertex = it == nodes.end() ? vertices.insert(p) : it->second;
        if (it != nodes.end())
          stable_endpoints.insert(vertex);
        return vertex;
      };
      Ring path{endpoint(line.start_node, points.front())};
      for (Index i = 1; i + 1 < points.size(); ++i)
        path.push_back(vertices.append(points[i]));
      path.push_back(endpoint(line.end_node, points.back()));
      auto invariant_node = [&](int id) -> const Node * {
        for (const auto &node : result.nodes)
          if (node.id == id && node.kind == "junction" &&
              node.gibbs_variance == 0 && node.pt_nullity == 0)
            return &node;
        return nullptr;
      };
      const auto *start = invariant_node(line.start_node),
                 *end = invariant_node(line.end_node);
      const bool latent =
          (result.section.type == DiagramType::PS ||
           result.section.type == DiagramType::TV) &&
          start && end &&
          canonical_assemblage(start->assemblage) ==
              canonical_assemblage(end->assemblage) &&
          std::abs(start->pressure - end->pressure) <= .2 &&
          std::abs(start->temperature - end->temperature) <= 1.e-6;
      // In native axis order, side_b is left and side_a is right.
      // Some saved traces pass through another stable vertex without ending
      // there (notably invariant lines in T-X). Split only at saved vertices,
      // never at intersections discovered between arbitrary phase chords.
      Ring arc{path.front()};
      for (Index i = 1; i < path.size(); ++i) {
        const Point a = vertices.points[path[i - 1]],
                    b = vertices.points[path[i]];
        const Point delta = b - a;
        std::vector<std::pair<double, Index>> cuts;
        if (delta.squaredNorm() > 0.)
          for (const auto &node : result.nodes) {
            if (!active.count(node.id))
              continue;
            Index vertex = nodes.at(node.id);
            if (vertex == path.front() || vertex == path.back())
              continue;
            const auto event = canonical_assemblage(node.assemblage);
            const auto assemblage = canonical_assemblage(line.assemblage);
            // Solution-copy IDs can be exchanged between accepted states on a
            // univariant reaction. Match their physical phase at a saved node.
            const bool zero_at_node = std::any_of(
                node.zero_phases.begin(), node.zero_phases.end(),
                [&](int zero) {
                  return zero == line.zero_phase ||
                         (node.gibbs_variance == 1 && node.pt_nullity == 0 &&
                          event == assemblage &&
                          zero / result.settings.max_phase_instances ==
                              line.zero_phase /
                                  result.settings.max_phase_instances);
                });
            if (!std::includes(event.begin(), event.end(), assemblage.begin(),
                               assemblage.end()) ||
                (line.zero_phase >= 0 && !zero_at_node))
              continue;
            const Point p = vertices.points[vertex];
            double along = (p - a).dot(delta) / delta.squaredNorm();
            if (along <= 0. || along > 1.)
              continue;
            const Point offset = p - a - along * delta;
            // The drawing tolerance can span distinct P-T reactions. Native
            // traces have already been split at thermodynamically solved
            // junctions, so only match a saved chord within the solve accuracy.
            const bool solved_pt =
                result.section.type == DiagramType::PT && !node.kind.empty() &&
                node.gibbs_variance >= 0 && node.pt_nullity >= 0;
            if (solved_pt ? (offset.cwiseAbs().cwiseProduct(scale).array() <=
                             detail::equilibrium_pt_tolerance().array())
                                .all()
                          : offset.norm() <= tolerance)
              cuts.emplace_back(along, vertex);
          }
        std::sort(cuts.begin(), cuts.end());
        for (const auto &[along, vertex] : cuts) {
          arc.push_back(vertex);
          stable_endpoints.insert(vertex);
          add_edge(arc, canonical(line.side_b), canonical(line.side_a), true,
                   line.is_solution_replacement, latent, &line);
          arc = {vertex};
        }
        // Repeated endpoint coordinates still need the saved vertex ID.
        if (arc.back() != path[i])
          arc.push_back(path[i]);
      }
      add_edge(std::move(arc), canonical(line.side_b), canonical(line.side_a),
               true, line.is_solution_replacement, latent, &line);
    }
  }
  // Add the EOS validity envelope as an unlabelled geometric boundary so
  // excluded regions can be hatched without assigning them a mineral
  // assemblage.
  void add_model_boundaries(bool close_domain) {
    auto on_frame = [&](const Point &a, const Point &b) {
      for (int k = 0; k < 2; ++k)
        for (double value : {0., 1.})
          if (std::abs(a[k] - value) <= tolerance &&
              std::abs(b[k] - value) <= tolerance)
            return true;
      return false;
    };
    for (const auto &region : result.excluded_regions) {
      std::vector<Point> points;
      Ring path;
      for (int i = 0; i < region.rows(); ++i) {
        points.push_back(normalise(region(i, 0), region(i, 1)));
        path.push_back(vertices.insert(points.back()));
      }
      const int valid_side = area(path, vertices.points) > 0. ? -1 : 1;
      for (Index i = 1; i < path.size(); ++i) {
        endpoints.insert(path[i - 1]);
        endpoints.insert(path[i]);
        if (!close_domain || !on_frame(points[i - 1], points[i]))
          add_edge({path[i - 1], path[i]}, {}, {}, false, false, false, nullptr,
                   valid_side);
      }
      excluded.push_back(std::move(points));
    }
  }
  void close_frame() {
    // Frame arcs close edge fields at their existing endpoints. They never
    // cut a phase line or join an unfinished interior trace to the frame.
    for (const Point &corner :
         {Point(0., 0.), Point(1., 0.), Point(1., 1.), Point(0., 1.)})
      endpoints.insert(vertices.insert(corner));
    for (int side = 0; side < 4; ++side) {
      const int fixed = side % 2 ? 0 : 1;
      const double value = side == 1 || side == 2 ? 1. : 0.;
      std::vector<Index> ordered;
      for (Index vertex : endpoints)
        if (std::abs(vertices.points[vertex][fixed] - value) <= tolerance)
          ordered.push_back(vertex);
      std::sort(ordered.begin(), ordered.end(), [&](Index a, Index b) {
        return side < 2 ? vertices.points[a][1 - fixed] <
                              vertices.points[b][1 - fixed]
                        : vertices.points[a][1 - fixed] >
                              vertices.points[b][1 - fixed];
      });
      for (Index i = 1; i < ordered.size(); ++i) {
        const double a = vertices.points[ordered[i - 1]][1 - fixed],
                     b = vertices.points[ordered[i]][1 - fixed];
        Assemblages labels;
        // Use only unanimous, strictly interior samples on this frame arc.
        // A missing or disputed sample leaves the arc unlabelled.
        for (std::size_t j = 0; j < result.samples.size(); ++j) {
          if (sample_labels[j].empty())
            continue;
          const Point p = coordinate(result.samples[j]);
          if (std::abs(p[fixed] - value) <= tolerance &&
              p[1 - fixed] > std::min(a, b) + tolerance &&
              p[1 - fixed] < std::max(a, b) - tolerance)
            labels.insert(sample_labels[j]);
        }
        frame_arcs.emplace(ordered[i - 1], ordered[i]);
        add_edge({ordered[i - 1], ordered[i]},
                 labels.size() == 1 ? *labels.begin() : Phases{}, {}, false,
                 false, false, nullptr, 1);
      }
    }
  }
  // Order outgoing arcs at each vertex and set the next arc around each field.
  // Junction assemblages can resolve angular ambiguity from coarse curved
  // lines.
  void link_edges() {
    outgoing.resize(vertices.points.size());
    for (std::size_t i = 0; i < edges.size(); ++i)
      outgoing[edges[i].from].push_back(i);
    for (auto &list : outgoing) {
      std::map<Index, double> angles;
      std::vector<double> left, right;
      for (Index edge : list) {
        const auto &path = edges[edge].path;
        Point delta = Point::Zero();
        for (Index i = 1; i < path.size(); ++i) {
          delta = vertices.points[path[i]] - vertices.points[path[0]];
          if (delta.norm() > tolerance)
            break;
        }
        const double angle = std::atan2(delta.y(), delta.x());
        angles[edge] = angle;
        if (edges[edge].domain_side > 0)
          left.push_back(angle);
        if (edges[edge].domain_side < 0)
          right.push_back(angle);
      }
      // Frame and model-envelope arcs delimit the eligible angular sector.
      // A tangent phase chord can stray across an approximated envelope;
      // order it just inside that sector without moving equilibrium points.
      if (left.size() == 1 && right.size() == 1) {
        const double turn = 2. * std::acos(-1.);
        auto relative = [&](double angle) {
          return std::fmod(angle - left[0] + turn, turn);
        };
        const double width = relative(right[0]);
        for (auto &[edge, angle] : angles) {
          angle = relative(angle);
          if (!edges[edge].domain_side && width > 0.) {
            const double margin = std::min(1.e-12, width * .25);
            angle =
                angle > width
                    ? (turn - angle < angle - width ? margin : width - margin)
                    : std::clamp(angle, margin, width - margin);
          }
        }
      }
      std::sort(list.begin(), list.end(),
                [&](Index a, Index b) { return angles[a] < angles[b]; });
      if (!list.empty()) {
        bool frame = !left.empty() || !right.empty();
        link_junction(list, edges, frame, result.settings.max_phase_instances);
      }
    }
  }
  // Walk directed arcs, split repeated-vertex walks into rings, and associate
  // clockwise hole rings with their enclosing counterclockwise outer rings.
  // Finite-area loops become candidate fields; zero-area excursions do not.
  void find_closed_loops() {
    std::vector<Walk> walks;
    std::vector<bool> visited(edges.size(), false);
    for (std::size_t start = 0; start < edges.size(); ++start)
      if (!visited[start]) {
        Walk walk;
        Ring path;
        Index current = start;
        do {
          visited[current] = true;
          for (Index vertex : {edges[current].from, edges[current].to}) {
            const auto p = vertices.points[vertex];
            const bool frame = (p.array().abs() <= tolerance).any() ||
                               ((p.array() - 1.).abs() <= tolerance).any();
            walk.dangling =
                walk.dangling || (outgoing[vertex].size() == 1 && !frame &&
                                  !complete_critical.count(vertex));
          }
          const auto &arc = edges[current].path;
          path.insert(path.end(), arc.begin(), arc.end() - 1);
          current = edges[current].next;
        } while (current != start);
        path.push_back(edges[start].from);
        walk.rings = rings(path);
        walks.push_back(std::move(walk));
      }
    std::vector<Hole> holes;
    const double area_tolerance = tolerance * tolerance * 4.;
    for (auto &walk : walks)
      for (auto &ring : walk.rings) {
        bool latent = true;
        for (Index i = 1; i < ring.size(); ++i)
          latent =
              latent &&
              edges[edge_index.at({ring[i - 1], ring[i]})].latent_invariant;
        // A zero-variance P-S/T-V invariant has no two-dimensional interior.
        // Classify its loop without aligning or moving any saved curve.
        if (latent)
          continue;
        double value = area(ring, vertices.points);
        // Ignore zero-area excursions using roundoff scaled by ring length.
        double perimeter = 0.;
        for (std::size_t i = 1; i < ring.size(); ++i)
          perimeter +=
              (vertices.points[ring[i]] - vertices.points[ring[i - 1]]).norm();
        // Intersections inherit absolute coordinate error on the normalised
        // 0..1 axes, even near the origin. Use the same roundoff band as frame
        // and verified-interior classification, rather than scaling it down
        // again by the coordinates of a tiny ring.
        const double allowance =
            std::max(area_tolerance,
                     64. * std::numeric_limits<double>::epsilon() * perimeter);
        if (value > allowance)
          faces.push_back({ring, {}, value, walk.dangling});
        else if (value < -allowance)
          holes.push_back({ring, walk.dangling});
      }
    // Clockwise cycles belong to the smallest containing exterior, excluding
    // their own equal-area counterpart. This handles islands and nested holes.
    // Testing only the first vertex can assign a hole to a neighbouring face
    // touching that vertex. Check the whole split ring and require an interior
    // point; a shared corner alone is not containment.
    auto encloses = [&](const Ring &exterior, const Ring &ring) {
      bool interior = false;
      for (std::size_t i = 1; i < ring.size(); ++i) {
        for (Point point : {vertices.points[ring[i - 1]],
                            Point(.5 * (vertices.points[ring[i - 1]] +
                                        vertices.points[ring[i]]))}) {
          int location = contains(exterior, vertices.points, point, tolerance);
          if (location < 0)
            return false;
          interior = interior || location == 1;
        }
      }
      return interior;
    };
    for (auto &[ring, dangling] : holes) {
      double hole_area = -area(ring, vertices.points);
      Index parent = no_index;
      for (std::size_t i = 0; i < faces.size(); ++i)
        if (faces[i].area > hole_area + area_tolerance &&
            encloses(faces[i].exterior, ring) &&
            (parent == no_index || faces[i].area < faces[parent].area))
          parent = i;
      if (parent != no_index) {
        faces[parent].holes.push_back(ring);
        faces[parent].dangling = faces[parent].dangling || dangling;
      }
    }
    // Unsynchronised chords can reverse a real, extremely narrow field's
    // signed area. Its directed reaction walk still identifies the same
    // assemblage throughout. Keep that field instead of misclassifying its
    // walk as a hole in a neighbouring thermodynamic field.
    auto left_label = [&](const std::vector<Ring> &rings) {
      Assemblages common;
      bool initialized = false;
      for (const auto &ring : rings)
        ring_edges(ring, [&](Index edge) {
          if (!edges[edge].labels.empty())
            intersect_assemblages(common, edges[edge].labels, initialized);
        });
      return common.size() == 1 ? *common.begin() : Phases{};
    };
    std::set<Phases> represented;
    for (const auto &face : faces) {
      auto rings = face.holes;
      rings.push_back(face.exterior);
      const auto phases = left_label(rings);
      if (!phases.empty())
        represented.insert(phases);
    }
    for (const auto &[ring, dangling] : holes) {
      if (result.section.type != DiagramType::PT)
        continue;
      const auto phases = left_label({ring});
      if (dangling || phases.empty() || represented.count(phases))
        continue;
      bool compatible = true;
      std::set<int> zeros;
      std::set<const Boundary *> reactions;
      ring_edges(ring, [&](Index edge) {
        if (edges[edge].domain_boundary || edges[edge].labels.empty() ||
            edges[edge].observations.empty())
          compatible = false;
        for (const auto &[line, follows] : edges[edge].observations) {
          (void)follows;
          reactions.insert(line);
          const auto allowed = boundary_assemblages(*line, result);
          if (!allowed.count(phases) || line->start_node < 0 ||
              line->end_node < 0)
            compatible = false;
          if (line->reaction_kind == ReactionKind::phase_out &&
              canonical_assemblage(line->assemblage) == phases)
            zeros.insert(line->zero_phase);
        }
      });
      // Distinct regular phase-out conditions establish a full assemblage
      // between them. The clockwise exterior of an ordinary island does not.
      bool sampled = false;
      const auto accuracy = detail::equilibrium_pt_tolerance();
      for (std::size_t index = 0; index < sample_labels.size(); ++index) {
        if (sample_labels[index] != phases)
          continue;
        const auto &state = result.samples[index];
        const auto location = diagram_coordinates(state, result.section.type);
        const bool at_vertex = std::any_of(
            result.nodes.begin(), result.nodes.end(), [&](const auto &node) {
              return ((diagram_coordinates(node, result.section.type) -
                       location)
                          .cwiseAbs()
                          .array() <= accuracy.array())
                  .all();
            });
        const bool on_reaction = std::any_of(
            reactions.begin(), reactions.end(), [&](const auto *line) {
              return std::any_of(
                  line->points.begin(), line->points.end(),
                  [&](const auto &point) {
                    return ((diagram_coordinates(point, result.section.type) -
                             location)
                                .cwiseAbs()
                                .array() <= accuracy.array())
                        .all();
                  });
            });
        // A finite amount in a replacement curve's limiting state is not an
        // independently verified interior of the full P-T field.
        sampled = sampled ||
                  (state.is_field_verification || (!at_vertex && !on_reaction));
      }
      const bool paired_phase_outs =
          reactions.size() == 2 &&
          std::all_of(reactions.begin(), reactions.end(),
                      [&](const auto *line) {
                        return line->reaction_kind == ReactionKind::phase_out &&
                               canonical_assemblage(line->assemblage) == phases;
                      }) &&
          detail::same_boundary_nodes(**reactions.begin(),
                                      **reactions.rbegin());
      // A larger unsampled clockwise walk could be an external face. Require
      // an independent equilibrium witness before promoting that inventory.
      if (compatible && zeros.size() >= 2 && (sampled || paired_phase_outs)) {
        faces.push_back({ring, {}, -area(ring, vertices.points), false, true});
        promoted_holes.insert(ring);
        represented.insert(phases);
      }
    }
  }
  // Visit the directed graph arc underlying every consecutive ring segment.
  template <typename Action>
  void ring_edges(const Ring &ring, Action action) const {
    for (std::size_t j = 1; j < ring.size(); ++j)
      action(edge_index.at({ring[j - 1], ring[j]}));
  }
  bool closed_reaction_ring(const Face &face, const Phases &phases,
                            const std::set<const Boundary *> &observations,
                            const std::set<Index> &perimeter_edges) const {
    if (face.dangling || !face.holes.empty() || phases.empty() ||
        observations.empty())
      return false;
    std::vector<std::pair<int, int>> frame_connections;
    for (Index index : perimeter_edges) {
      const auto &edge = edges[index];
      if (perimeter_edges.count(index ^ 1))
        return false;
      if (edge.phase_boundary && !edge.observations.empty())
        continue;
      // A frame segment can connect distinct reaction endpoints. Its position
      // and both phase relations are already fixed by the traced perimeter.
      auto first = phase_endpoints.find(edge.from),
           second = phase_endpoints.find(edge.to);
      if (!frame_arcs.count({edge.from, edge.to}) ||
          first == phase_endpoints.end() || second == phase_endpoints.end() ||
          first->second->kind != "domain_edge" ||
          second->second->kind != "domain_edge")
        return false;
      frame_connections.emplace_back(first->second->id, second->second->id);
    }
    if (observations.size() == 1) {
      const auto *line = *observations.begin();
      if (line->points.size() >= 3 &&
          line->termination.find("closed loop") != std::string::npos &&
          (coordinate(line->points.front()) - coordinate(line->points.back()))
                  .norm() <= tolerance)
        return boundary_assemblages(*line, result).count(phases) != 0;
    }
    for (const auto *line : observations)
      if (!nodes.count(line->start_node) || !nodes.count(line->end_node))
        return false;
    return detail::reaction_perimeter(result, observations, phases,
                                      frame_connections)
        .error.empty();
  }
  bool ring_crosses_other_lines(const std::set<const Boundary *> &observations,
                                const Point &low, const Point &high) const {
    const Point accuracy =
        detail::equilibrium_coordinate_tolerance(result.section.type, scale)
            .cwiseQuotient(scale) *
        4.;
    for (const auto *other : plotted_lines) {
      if (observations.count(other))
        continue;
      Point other_low = coordinate(other->points.front()),
            other_high = other_low;
      for (const auto &point : other->points) {
        other_low = other_low.cwiseMin(coordinate(point));
        other_high = other_high.cwiseMax(coordinate(point));
      }
      if ((other_high.array() < low.array()).any() ||
          (other_low.array() > high.array()).any())
        continue;
      for (const auto *source : observations)
        for (Index i = 1; i < source->points.size(); ++i)
          for (Index j = 1; j < other->points.size(); ++j) {
            const Point a = coordinate(source->points[i - 1]),
                        b = coordinate(source->points[i]),
                        c = coordinate(other->points[j - 1]),
                        d = coordinate(other->points[j]);
            if ((a.cwiseMax(b).array() < c.cwiseMin(d).array()).any() ||
                (c.cwiseMax(d).array() < a.cwiseMin(b).array()).any())
              continue;
            const Point u = b - a, v = d - c, offset = c - a;
            const auto intersection =
                detail::segment_intersection(u, v, offset);
            if (!intersection)
              continue;
            if (intersection->first != intersection->last)
              return true;
            const Point crossing = a + intersection->first * u;
            bool common_vertex = false;
            if (other->reaction_kind != ReactionKind::unknown)
              for (int id : {source->start_node, source->end_node})
                if (id >= 0 &&
                    (id == other->start_node || id == other->end_node))
                  for (const auto *line : {source, other}) {
                    const auto &end = id == line->start_node
                                          ? line->points.front()
                                          : line->points.back();
                    common_vertex =
                        common_vertex ||
                        ((crossing - coordinate(end)).cwiseAbs().array() <=
                         accuracy.array())
                            .all();
                  }
            if (!common_vertex)
              return true;
          }
    }
    return false;
  }
  // Assign mineral assemblages from perimeter reactions and saved interior
  // equilibria. Missing/conflicting evidence remains provisional or unknown;
  // geometrically narrow fields receive the same evidence tests as wider ones.
  void label_fields() {
    std::map<Phases, int> field_ids;
    for (auto &field : result.fields)
      field_ids.emplace(canonical(field.phases), field.id);
    for (auto &face : faces) {
      FieldPolygon polygon;
      polygon.field_number =
          burnman::utils::checked_int(output.polygons.size() + 1);
      polygon.has_open_boundary = face.dangling;
      polygon.area = face.area;
      polygon.vertices =
          coordinates(face.exterior, vertices.points, origin, scale);
      if (face.inverted)
        polygon.vertices = polygon.vertices.colwise().reverse().eval();
      for (auto &ring : face.holes) {
        polygon.holes.push_back(
            coordinates(ring, vertices.points, origin, scale));
        polygon.area += area(ring, vertices.points);
      }
      // An interior point identifies regions excluded by the equation of state.
      if (!excluded.empty()) {
        auto pole = label_point(face, vertices.points);
        for (auto &region : excluded) {
          Ring ring;
          for (std::size_t i = 0; i < region.size(); ++i)
            ring.push_back(i);
          if (contains(ring, region, pole.first, 0.) == 1)
            polygon.outside_model_domain = true;
        }
        if (polygon.outside_model_domain) {
          polygon.label_position = origin + pole.first.cwiseProduct(scale);
          polygon.label_clearance = pole.second;
          output.polygons.push_back(std::move(polygon));
          continue;
        }
      }
      Point low = vertices.points[face.exterior[0]], high = low;
      for (Index vertex : face.exterior) {
        low = low.cwiseMin(vertices.points[vertex]);
        high = high.cwiseMax(vertices.points[vertex]);
      }
      Phases sample_phases;
      double clearance = -1.;
      bool verified_sample = false, failed_verification = false;
      for (std::size_t index = 0; index < result.samples.size(); ++index) {
        const auto &state = result.samples[index];
        Point location = coordinate(state);
        if ((location.array() < low.array()).any() ||
            (location.array() > high.array()).any())
          continue;
        // The snapping tolerance is inappropriate as an exclusion band around
        // a tiny face. Its explicitly verified interior solve can be classified
        // using floating-point precision, while general samples keep the band.
        double sample_tolerance =
            state.is_field_verification
                ? std::min(tolerance * 2.,
                           64. * std::numeric_limits<double>::epsilon())
                : tolerance * 2.;
        if (!contains(face, vertices.points, location, sample_tolerance)) {
          continue;
        }
        if (!state.success) {
          failed_verification =
              failed_verification || state.is_field_verification;
          if (state.is_field_verification)
            polygon.interior_failure_indices.push_back(
                burnman::utils::checked_int(index));
          continue;
        }
        const auto &phases = sample_labels[index];
        if (phases.empty())
          continue;
        double margin = std::numeric_limits<double>::infinity();
        auto measure = [&](const Ring &ring) {
          for (std::size_t i = 1; i < ring.size(); ++i)
            margin = std::min(
                margin, segment_distance(location, vertices.points[ring[i - 1]],
                                         vertices.points[ring[i]]));
        };
        measure(face.exterior);
        for (auto &hole : face.holes)
          measure(hole);
        if ((state.is_field_verification && !verified_sample) ||
            (state.is_field_verification == verified_sample &&
             margin > clearance)) {
          clearance = margin;
          sample_phases = canonical(phases);
          polygon.sample_index = burnman::utils::checked_int(index);
          verified_sample = state.is_field_verification;
        }
      }
      // The exterior loop is the primary evidence. Internal holes and spurs
      // can expose unfinished topology without suppressing its surrounding
      // label.
      Assemblages exterior_labels, perimeter;
      Assemblages candidates;
      bool constrained = false;
      std::set<const Boundary *> sources, observations;
      std::set<Index> perimeter_edges;
      auto collect = [&](Index edge) { perimeter_edges.insert(edge); };
      ring_edges(face.exterior, collect);
      for (const auto &hole : face.holes)
        ring_edges(hole, collect);
      bool physical_perimeter = false, unknown_side = false,
           unresolved_overlap = false;
      auto evidence = [&](const Ring &ring, bool exterior) {
        ring_edges(ring, [&](Index edge) {
          // Traversing both directions is a spur, not a separating perimeter.
          if (perimeter_edges.count(edge ^ 1))
            return;
          physical_perimeter = physical_perimeter || edges[edge].phase_boundary;
          unknown_side = unknown_side || (edges[edge].phase_boundary &&
                                          edges[edge].labels.empty());
          if (edges[edge].source)
            sources.insert(edges[edge].source);
          // An unverified line coincident with a known reaction must not
          // disappear into that edge's trusted labels. Geometry-only inputs
          // can still use their ordinary side-label evidence.
          bool known_reaction = false, unknown_reaction = false;
          for (const auto &[record, follows] : edges[edge].observations) {
            (void)follows;
            known_reaction = known_reaction ||
                             record->reaction_kind != ReactionKind::unknown;
            unknown_reaction = unknown_reaction ||
                               record->reaction_kind == ReactionKind::unknown;
          }
          unresolved_overlap =
              unresolved_overlap || (known_reaction && unknown_reaction);
          for (const auto &[record, follows] : edges[edge].observations) {
            if (!observations.insert(record).second)
              continue;
            const auto &source = *record;
            // A P-S/T-V invariant can change limiting assemblage along its
            // latent interval. Its global phase-out pair cannot constrain
            // every adjacent face; retain side evidence and use the other
            // perimeter reactions to identify each finite field.
            if (edges[edge].latent_invariant)
              continue;
            intersect_assemblages(
                candidates, boundary_assemblages(source, result), constrained);
          }
          for (const auto &phases : edges[edge].labels) {
            if (phases.empty())
              continue;
            if (const auto *source = edges[edge].source;
                source && (source->reaction_kind == ReactionKind::phase_out)) {
              const auto permitted = boundary_assemblages(*source, result);
              unknown_side = unknown_side ||
                             (!permitted.empty() && !permitted.count(phases));
            }
            perimeter.insert(phases);
            if (exterior)
              exterior_labels.insert(phases);
          }
        });
      };
      evidence(face.exterior, true);
      for (const auto &hole : face.holes)
        if (!promoted_holes.count(hole))
          evidence(hole, false);
      for (const auto *source : observations)
        if (source->id >= 0)
          polygon.boundary_ids.push_back(source->id);
      std::sort(polygon.boundary_ids.begin(), polygon.boundary_ids.end());
      // Every reaction constrains the same loop. A unique common assemblage
      // takes priority over finite side probes that can skip a narrow field.
      Phases common = candidates.size() == 1 ? *candidates.begin() : Phases{};
      const bool inconsistent = constrained && candidates.empty();
      bool loop_identified = false;
      // Two records of one univariant curve bound a field of zero width. Its
      // perimeter labels conflict, so label it with every phase present along
      // the curve. Genuine thin fields have consistent labels and skip this.
      Phases univariant;
      if (exterior_labels.size() != 1 && sources.size() == 2) {
        const auto &p = **sources.begin(), &q = **sources.rbegin();
        const auto p_phases = canonical_assemblage(p.assemblage),
                   q_phases = canonical_assemblage(q.assemblage);
        if (p.start_node >= 0 && p.end_node >= 0 &&
            p.start_node != p.end_node && p_phases != q_phases &&
            detail::same_boundary_nodes(p, q)) {
          // Both records must trace the same curve, not just join the same
          // nodes; otherwise this is a genuine field between distinct curves.
          auto lies_on = [&](const Boundary &one, const Boundary &two) {
            return !one.points.empty() && two.points.size() >= 2 &&
                   detail::follows_polyline(
                       one.points, two.points,
                       [&](const auto &point) { return coordinate(point); },
                       result.settings.node_tolerance * 2.);
          };
          if (lies_on(p, q) && lies_on(q, p)) {
            univariant = p_phases;
            univariant.insert(univariant.end(), q_phases.begin(),
                              q_phases.end());
            univariant = canonical(std::move(univariant));
          }
        }
      }
      if (!univariant.empty()) {
        polygon.phases = std::move(univariant);
        loop_identified = true;
      } else if (!face.dangling && !common.empty()) {
        polygon.phases = std::move(common);
        loop_identified = true;
      } else if (exterior_labels.size() == 1)
        polygon.phases = *exterior_labels.begin();
      else if (exterior_labels.empty() && perimeter.size() == 1)
        polygon.phases = *perimeter.begin();
      else if (!sample_phases.empty())
        polygon.phases = sample_phases;
      else if (perimeter.empty()) {
        // No usable loop or interior sample: retain a provisional label from
        // the closest successful saved minimization. This performs no solves.
        const auto pole = label_point(face, vertices.points).first;
        double distance = std::numeric_limits<double>::infinity();
        for (std::size_t i = 0; i < result.samples.size(); ++i) {
          if (sample_labels[i].empty())
            continue;
          const double next =
              (coordinate(result.samples[i]) - pole).squaredNorm();
          if (next < distance) {
            polygon.phases = sample_labels[i];
            distance = next;
          }
        }
      }
      if (sample_phases != polygon.phases) {
        polygon.sample_index = -1;
        verified_sample = false;
      }
      polygon.n_phases = burnman::utils::checked_int(polygon.phases.size());
      const auto identified = field_ids.find(polygon.phases);
      if (identified != field_ids.end())
        polygon.field_id = identified->second;
      const bool unresolved_geometry = failed_verification && !verified_sample;
      polygon.has_unresolved_interior = unresolved_geometry || face.inverted;
      bool rejected_perimeter = false;
      for (const auto &certificate : result.field_verifications)
        if (certificate.graph_signature == verification_signature &&
            certificate.phases == polygon.phases &&
            certificate.boundary_ids == polygon.boundary_ids) {
          polygon.has_verified_reaction_perimeter = certificate.success;
          rejected_perimeter = rejected_perimeter || !certificate.success;
        }
      // Require compatible reactions in a connected cycle through saved
      // vertices, including any closing segments on the calculation frame.
      polygon.has_closed_reaction_ring =
          !inconsistent && !unresolved_overlap && !rejected_perimeter &&
          closed_reaction_ring(face, polygon.phases, observations,
                               perimeter_edges);
      // A separate line passing through the ring requires correction before
      // the connectivity fallback can be used. A crossing of drawing chords
      // does not itself establish a thermodynamic vertex. Crossings at saved
      // common endpoints are already accounted for by the reaction graph.
      if (polygon.has_closed_reaction_ring && unresolved_geometry &&
          ring_crosses_other_lines(observations, low, high))
        polygon.has_closed_reaction_ring = false;
      polygon.is_provisional =
          (unresolved_geometry && !polygon.has_verified_reaction_perimeter &&
           !polygon.has_closed_reaction_ring) ||
          face.dangling || inconsistent || unresolved_overlap ||
          (!loop_identified && (unknown_side || perimeter.size() > 1)) ||
          (perimeter.empty() && (physical_perimeter || !uniform));
      if (polygon.is_provisional || polygon.phases.empty())
        output.diagnostics.push_back(
            {DiagnosticCategory::field, polygon.field_number,
             (polygon.phases.empty() && perimeter.size() > 1
                  ? " has conflicting perimeter assemblages; no consistent "
                    "label "
                    "was found."
              : polygon.phases.empty() ? " has no assemblage evidence."
              : unresolved_geometry
                  ? " has no interior resolved at equilibrium coordinate "
                    "accuracy; its label is provisional."
              : unresolved_overlap
                  ? " has an overlapping reaction with unresolved identity; "
                    "its label is provisional."
              : face.dangling ? " contains an unfinished boundary; its label "
                                "is provisional."
              : inconsistent
                  ? " has conflicting perimeter reactions; its label "
                    "is provisional."
              : unknown_side
                  ? " has an unlabelled perimeter side; its label is "
                    "provisional."
              : perimeter.empty()
                  ? " has no labelled perimeter; its saved-sample "
                    "label is provisional."
                  : " has conflicting perimeter assemblages; its "
                    "label is provisional.")});
      else if (unresolved_geometry)
        output.coordinate_diagnostics.push_back(
            {DiagnosticCategory::field, polygon.field_number,
             (polygon.has_verified_reaction_perimeter
                  ? " has a reaction-verified assemblage; its interior "
                    "coordinates remain unresolved."
                  : " has an assemblage identified by a complete reaction "
                    "ring; its interior coordinates remain unresolved.")});
      else if (face.inverted)
        output.coordinate_diagnostics.push_back(
            {DiagnosticCategory::field, polygon.field_number,
             " follows consistent perimeter reactions; drawing chords reverse "
             "its orientation, so fine interior coordinates remain "
             "unresolved."});
      Point sample;
      if (polygon.sample_index >= 0) {
        auto &state =
            result.samples[static_cast<std::size_t>(polygon.sample_index)];
        sample = coordinate(state);
      }
      auto label = label_point(face, vertices.points,
                               polygon.sample_index >= 0 ? &sample : nullptr);
      if (polygon.sample_index >= 0 && verified_sample) {
        label.first = sample;
        label.second = clearance;
      }
      polygon.label_position = origin + label.first.cwiseProduct(scale);
      polygon.label_clearance = label.second;
      output.polygons.push_back(std::move(polygon));
    }
  }
  // Export reaction geometry and recover sides supported by trusted adjacent
  // fields. Continuous drawing strokes stop at junctions, accepted endpoints
  // or a change of neighbours; joining strokes does not alter thermodynamics.
  void record_boundaries() {
    // Assign actual rings; dangling excursions remain unassigned.
    std::vector<Index> edge_faces(edges.size(), no_index);
    for (std::size_t i = 0; i < faces.size(); ++i) {
      auto assign = [&](Index edge) { edge_faces[edge] = i; };
      ring_edges(faces[i].exterior, assign);
      for (auto &hole : faces[i].holes)
        if (!promoted_holes.count(hole))
          ring_edges(hole, assign);
    }
    std::vector<Phases> face_phases;
    for (const auto &polygon : output.polygons)
      face_phases.push_back(polygon.is_provisional ? Phases{} : polygon.phases);
    std::vector<bool> removed(edges.size(), false);
    std::vector<int> degree(vertices.points.size(), 0);
    for (Index i = 0; i < edges.size(); i += 2) {
      const auto &path = edges[i].path;
      bool masked = false;
      Point middle = .5 * (vertices.points[path[0]] + vertices.points[path[1]]);
      for (const auto &region : excluded) {
        Ring ring;
        for (Index j = 0; j < region.size(); ++j)
          ring.push_back(j);
        masked = masked || contains(ring, region, middle, tolerance) == 1;
      }
      if (masked) {
        removed[i] = removed[i ^ 1] = true;
        continue;
      }
      for (Index j = 1; j < path.size(); ++j)
        output.boundary_segments.push_back(coordinates(
            {path[j - 1], path[j]}, vertices.points, origin, scale));
      ++degree[edges[i].from];
      ++degree[edges[i].to];
    }
    // Reuse graph adjacency rather than probing across an entire thin field.
    // Every arc of a record must have the same trusted neighbour on each side.
    std::map<int, std::array<Assemblages, 2>> adjacent;
    std::set<int> incomplete;
    for (Index i = 0; i < edges.size(); ++i)
      for (const auto &[record, follows] : edges[i].observations) {
        const Index face = edge_faces[i];
        if (removed[i] || face == no_index || face_phases[face].empty())
          incomplete.insert(record->id);
        else
          adjacent[record->id][follows ? 1 : 0].insert(face_phases[face]);
      }
    for (const auto &line : result.boundaries) {
      const auto it = adjacent.find(line.id);
      if (line.id < 0 || line.is_solution_replacement ||
          incomplete.count(line.id) || it == adjacent.end() ||
          it->second[0].size() != 1 || it->second[1].size() != 1)
        continue;
      const auto right =
                     canonical_phase_ids(*it->second[0].begin(),
                                         result.settings.max_phase_instances),
                 left =
                     canonical_phase_ids(*it->second[1].begin(),
                                         result.settings.max_phase_instances);
      const auto choices = boundary_assemblages(line, result);
      if (right != left && choices.count(right) && choices.count(left))
        output.boundary_sides.emplace(line.id,
                                      std::array<Phases, 2>{right, left});
    }
    std::vector<bool> endpoint(vertices.points.size(), false);
    for (Index vertex : stable_endpoints)
      endpoint[vertex] = true;
    for (const auto &[id, vertex] : nodes)
      if (degree[vertex] >= 3)
        output.boundary_nodes.push_back(id);
    // Keep each continuous boundary as one stroke, with its original vertices.
    // Verified fields identify the neighbours; otherwise use unambiguous edge
    // labels. Unknown sides and junctions cannot establish a continuation.
    const Phases unknown;
    auto side = [&](Index edge) -> const Phases & {
      Index face = edge_faces[edge];
      if (face != no_index && !face_phases[face].empty())
        return face_phases[face];
      if (edges[edge].labels.size() == 1)
        return *edges[edge].labels.begin();
      return unknown;
    };
    auto same_assemblages = [&](Index first, Index second) {
      const auto &a = side(first), &b = side(first ^ 1), &c = side(second),
                 &d = side(second ^ 1);
      return !a.empty() && !b.empty() &&
             ((a == c && b == d) || (a == d && b == c));
    };
    auto continuation = [&](Index edge) {
      Index vertex = edges[edge].to;
      if (!endpoint[vertex] && degree[vertex] == 2)
        for (Index next : outgoing[vertex])
          if (next != (edge ^ 1) && !removed[next] &&
              same_assemblages(edge, next))
            return next;
      return no_index;
    };
    std::vector<bool> seen(edges.size(), false);
    auto join = [&](Index edge) {
      Ring path{edges[edge].from};
      while (edge != no_index && !seen[edge]) {
        seen[edge] = seen[edge ^ 1] = true;
        const auto &arc = edges[edge].path;
        path.insert(path.end(), arc.begin() + 1, arc.end());
        edge = continuation(edge);
      }
      output.boundary_lines.push_back(
          coordinates(path, vertices.points, origin, scale));
    };
    // Start at the ends first, then walk any remaining closed loops.
    for (Index edge = 0; edge < edges.size(); ++edge)
      if (!removed[edge] && !seen[edge] && continuation(edge ^ 1) == no_index)
        join(edge);
    for (Index edge = 0; edge < edges.size(); edge += 2)
      if (!removed[edge] && !seen[edge])
        join(edge);
  }

public:
  PolygonBuilder(const Result &source, double tol)
      : result(source), tolerance(tol), vertices(tol) {
    if (!std::isfinite(tolerance) || tolerance < 1.e-12 || tolerance > 1.e-3)
      throw std::invalid_argument("Polygon tolerance must be between 1e-12 and "
                                  "1e-3 of the P/T domain.");
    const auto ranges = result.coordinate_ranges();
    origin = Point(ranges[0][0], ranges[1][0]);
    scale = Point(ranges[0][1] - origin.x(), ranges[1][1] - origin.y());
    if (!origin.allFinite() || !scale.allFinite() ||
        (scale.array() <= 0.).any())
      throw std::invalid_argument(
          "Polygon diagram ranges must be finite and increasing.");
    if (!result.field_verifications.empty())
      verification_signature = detail::field_verification_signature(result);
  }
  // Geometry/identification pipeline. No stage moves the saved equilibrium
  // traces or creates a thermodynamic junction from a drawing intersection.
  FieldPolygons build(bool close_domain) {
    read_sample_labels();
    add_stable_vertices();
    add_phase_boundaries();
    add_model_boundaries(close_domain);
    if (close_domain)
      close_frame();
    link_edges();
    find_closed_loops();
    label_fields();
    record_boundaries();
    return std::move(output);
  }
};
} // namespace

FieldPolygons field_polygons(const Result &result, double tolerance,
                             bool close_domain) {
  return PolygonBuilder(result, tolerance).build(close_domain);
}

} // namespace burnman::phase_diagrams
