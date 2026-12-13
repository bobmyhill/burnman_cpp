// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: Copyright (C) 2026 by the BurnMan Team.

#pragma once

#include "burnman/core/solution.hpp"

namespace burnman::minerals::detail {
inline std::shared_ptr<Solution>
with_nonnegative_endmembers(std::shared_ptr<Solution> solution) {
  const auto size = solution->get_n_endmembers();
  const auto &existing = solution->endmember_constraints;
  const Eigen::Index existing_rows = existing ? existing->rows() : 0;
  Eigen::MatrixXd bounds(existing_rows + size, size);
  if (existing_rows > 0)
    bounds.topRows(existing_rows) = *existing;
  bounds.bottomRows(size).setIdentity();
  solution->set_endmember_constraints(bounds);
  return solution;
}
} // namespace burnman::minerals::detail
