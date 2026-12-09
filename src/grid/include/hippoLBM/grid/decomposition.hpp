/*
   Licensed to the Apache Software Foundation (ASF) under one
   or more contributor license agreements.  See the NOTICE file
   distributed with this work for additional information
   regarding copyright ownership.  The ASF licenses this file
   to you under the Apache License, Version 2.0 (the
   "License"); you may not use this file except in compliance
   with the License.  You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing,
software distributed under the License is distributed on an
"AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
KIND, either express or implied.  See the License for the
specific language governing permissions and limitations
under the License.
 */

#pragma once

#include <mpi.h>
#include <onika/log.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <hippoLBM/core/box3d.hpp>
#include <iostream>
#include <string>
#include <vector>

namespace hippoLBM {

/// Subdomain [lo, hi) in global node indices.
struct Block {
  int3d lo{0, 0, 0};
  int3d hi{0, 0, 0};

  int length(int d) const { return hi[d] - lo[d]; }
  bool empty() const { return length(0) <= 0 || length(1) <= 0 || length(2) <= 0; }
  uint64_t volume() const { return empty() ? 0 : uint64_t(length(0)) * uint64_t(length(1)) * uint64_t(length(2)); }
  bool operator==(const Block& o) const { return lo == o.lo && hi == o.hi; }
};

inline Block intersection(const Block& a, const Block& b) {
  Block r;
  for (int d = 0; d < 3; d++) {
    r.lo[d] = std::max(a.lo[d], b.lo[d]);
    r.hi[d] = std::min(a.hi[d], b.hi[d]);
  }
  return r;
}

inline Block translate(const Block& b, const int3d& t) {
  Block r = b;
  for (int d = 0; d < 3; d++) {
    r.lo[d] += t[d];
    r.hi[d] += t[d];
  }
  return r;
}

inline Block grow(const Block& b, int g) {
  Block r = b;
  for (int d = 0; d < 3; d++) {
    r.lo[d] -= g;
    r.hi[d] += g;
  }
  return r;
}

/// Local (inclusive) box of a non-empty block; origin = global index of local node 0.
inline Box3D to_local_box(const Block& b, const int3d& origin) {
  Box3D r;
  for (int d = 0; d < 3; d++) {
    r.inf_[d] = b.lo[d] - origin[d];
    r.sup_[d] = b.hi[d] - 1 - origin[d];
  }
  return r;
}

/// MPI tag of a periodic shift s in {-1,0,1}^3.
inline int shift_tag(const int3d& s) { return (s[0] + 1) + 3 * (s[1] + 1) + 9 * (s[2] + 1); }

/// Calls f(s, t) for each periodic image: s in {-1,0,1}^3 (0 on non-periodic dims), t = s * dims.
template <typename F>
inline void for_each_periodic_image(const int3d& dims, const std::array<bool, 3>& periodic, F&& f) {
  for (int i = 0; i < 27; i++) {
    int3d s = {i % 3 - 1, (i / 3) % 3 - 1, i / 9 - 1};
    bool valid = true;
    for (int d = 0; d < 3; d++) valid = valid && (s[d] == 0 || periodic[d]);
    if (!valid) continue;
    f(s, int3d{s[0] * dims[0], s[1] * dims[1], s[2] * dims[2]});
  }
}

[[noreturn]] inline void decomposition_abort(const std::string& msg) {
  onika::lout << "[Error, decomposition] " << msg << std::endl;
  std::cerr << "[Error, decomposition] " << msg << std::endl;
  MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
  std::abort();
}

inline std::string to_string(const Block& b) {
  return "[" + std::to_string(b.lo[0]) + "," + std::to_string(b.lo[1]) + "," + std::to_string(b.lo[2]) + "] -> [" +
         std::to_string(b.hi[0]) + "," + std::to_string(b.hi[1]) + "," + std::to_string(b.hi[2]) + ")";
}

/// Aborts unless blocks tile [0, dims), each at least min_size nodes thick.
inline void check_partition(const int3d& dims, const std::vector<Block>& blocks, int min_size) {
  const Block domain = {{0, 0, 0}, dims};
  uint64_t total = 0;
  for (size_t i = 0; i < blocks.size(); i++) {
    const Block& b = blocks[i];
    if (!(intersection(b, domain) == b)) decomposition_abort("subdomain " + std::to_string(i) + " " + to_string(b) + " is outside the grid.");
    for (int d = 0; d < 3; d++) {
      if (b.length(d) < min_size) {
        decomposition_abort("subdomain " + std::to_string(i) + " " + to_string(b) + " is thinner than " +
                            std::to_string(min_size) + " nodes.");
      }
    }
    total += b.volume();
    for (size_t j = 0; j < i; j++) {
      if (!intersection(b, blocks[j]).empty()) {
        decomposition_abort("subdomains " + std::to_string(j) + " and " + std::to_string(i) + " overlap.");
      }
    }
  }
  if (total != domain.volume()) decomposition_abort("subdomains do not cover the whole grid.");
}

/// Cartesian partition, ranks in row-major order (z fastest). sizes[d]: optional block sizes along d.
/// mpi_dims[d] = 0: chosen by MPI_Dims_create.
inline std::vector<Block> cartesian_partition(const int3d& dims, int nranks, int3d mpi_dims,
                                              const std::array<std::vector<int>, 3>& sizes, int3d* rank_dims = nullptr) {
  for (int d = 0; d < 3; d++) {
    if (sizes[d].empty()) continue;
    const int n = int(sizes[d].size());
    if (mpi_dims[d] != 0 && mpi_dims[d] != n) {
      decomposition_abort("mpi_dims[" + std::to_string(d) + "] does not match the number of subdomain sizes.");
    }
    mpi_dims[d] = n;
    long sum = 0;
    for (int s : sizes[d]) sum += s;
    if (sum != dims[d]) {
      decomposition_abort("subdomain sizes along dim " + std::to_string(d) + " sum to " + std::to_string(sum) +
                          " instead of " + std::to_string(dims[d]) + " nodes.");
    }
  }

  int fixed = 1;
  bool all_fixed = true;
  for (int d = 0; d < 3; d++) {
    if (mpi_dims[d] < 0) decomposition_abort("negative MPI dimension.");
    if (mpi_dims[d] > 0) fixed *= mpi_dims[d];
    else all_fixed = false;
  }
  if (nranks % fixed != 0 || (all_fixed && fixed != nranks)) {
    decomposition_abort("MPI dimensions [" + std::to_string(mpi_dims[0]) + "," + std::to_string(mpi_dims[1]) + "," +
                        std::to_string(mpi_dims[2]) + "] incompatible with " + std::to_string(nranks) + " ranks.");
  }
  MPI_Dims_create(nranks, 3, mpi_dims.data());

  // cuts[d][c] = first node of slab c along d
  std::array<std::vector<int>, 3> cuts;
  for (int d = 0; d < 3; d++) {
    const int n = mpi_dims[d];
    cuts[d].resize(n + 1);
    cuts[d][0] = 0;
    for (int c = 0; c < n; c++) {
      cuts[d][c + 1] = sizes[d].empty() ? (c + 1 == n ? dims[d] : (dims[d] / n) * (c + 1)) : cuts[d][c] + sizes[d][c];
    }
  }

  std::vector<Block> blocks(nranks);
  for (int r = 0; r < nranks; r++) {
    const int3d c = {r / (mpi_dims[1] * mpi_dims[2]), (r / mpi_dims[2]) % mpi_dims[1], r % mpi_dims[2]};
    for (int d = 0; d < 3; d++) {
      blocks[r].lo[d] = cuts[d][c[d]];
      blocks[r].hi[d] = cuts[d][c[d] + 1];
    }
  }
  if (rank_dims) *rank_dims = mpi_dims;
  return blocks;
}

/// Concatenated weight profiles of the boxes along their axis. Must be identical on all ranks.
using RCBProfile = std::function<std::vector<double>(const std::vector<Block>& boxes, const std::vector<int>& axes)>;

/// Profile with weight 1 per node.
inline std::vector<double> uniform_profile(const std::vector<Block>& boxes, const std::vector<int>& axes) {
  std::vector<double> res;
  for (size_t k = 0; k < boxes.size(); k++) {
    const int a = axes[k];
    const double section = double(boxes[k].volume()) / double(boxes[k].length(a));
    res.insert(res.end(), boxes[k].length(a), section);
  }
  return res;
}

/// Profile of per-node weights, each rank providing weight(x, y, z) on its owned block.
template <typename WeightFunc>
inline RCBProfile distributed_profile(MPI_Comm comm, const Block& owned, WeightFunc weight) {
  return [comm, owned, weight](const std::vector<Block>& boxes, const std::vector<int>& axes) {
    std::vector<size_t> offsets(boxes.size() + 1, 0);
    for (size_t k = 0; k < boxes.size(); k++) offsets[k + 1] = offsets[k] + boxes[k].length(axes[k]);
    std::vector<double> res(offsets.back(), 0.0);
    for (size_t k = 0; k < boxes.size(); k++) {
      const Block in = intersection(owned, boxes[k]);
      if (in.empty()) continue;
      const int a = axes[k];
      double* h = res.data() + offsets[k] - boxes[k].lo[a];
      for (int z = in.lo[2]; z < in.hi[2]; z++)
        for (int y = in.lo[1]; y < in.hi[1]; y++)
          for (int x = in.lo[0]; x < in.hi[0]; x++) {
            const int3d p = {x, y, z};
            h[p[a]] += weight(x, y, z);
          }
    }
    MPI_Allreduce(MPI_IN_PLACE, res.data(), int(res.size()), MPI_DOUBLE, MPI_SUM, comm);
    return res;
  };
}

/// Recursive coordinate bisection: each box is cut so that the weight ratio matches the rank ratio, along the
/// best-balanced axis among those at least half as long as the longest one. One profile call per level.
inline std::vector<Block> rcb_partition(const int3d& dims, int nranks, int min_size, const RCBProfile& profile) {
  struct Part {
    Block box;
    int first_rank;
    int nranks;
  };
  struct Candidate {
    size_t part;
    int axis;
  };
  std::vector<Part> parts = {{{{0, 0, 0}, dims}, 0, nranks}};

  while (true) {
    std::vector<Candidate> cands;
    std::vector<Block> boxes;
    std::vector<int> axes;
    for (size_t p = 0; p < parts.size(); p++) {
      if (parts[p].nranks == 1) continue;
      const Block& b = parts[p].box;
      const int longest = std::max({b.length(0), b.length(1), b.length(2)});
      bool found = false;
      for (int d = 0; d < 3; d++) {
        if (b.length(d) < 2 * min_size || 2 * b.length(d) < longest) continue;
        cands.push_back({p, d});
        boxes.push_back(b);
        axes.push_back(d);
        found = true;
      }
      if (!found) decomposition_abort("RCB: box " + to_string(b) + " is too small to be split further.");
    }
    if (cands.empty()) break;

    const std::vector<double> prof = profile(boxes, axes);

    // best cut per part: lowest relative error, longest axis on ties
    struct Cut {
      double err = -1;
      int axis = -1;
      int left = 0;
    };
    std::vector<Cut> best(parts.size());
    size_t offset = 0;
    for (size_t k = 0; k < cands.size(); k++) {
      const Part& p = parts[cands[k].part];
      const int a = cands[k].axis;
      const int L = p.box.length(a);
      const double* h = prof.data() + offset;
      offset += L;
      double total = 0;
      for (int i = 0; i < L; i++) total += h[i];
      const double target = total * double(p.nranks / 2) / double(p.nranks);

      double sum = 0;
      for (int c = 1; c <= L - min_size; c++) {
        sum += h[c - 1];
        if (c < min_size) continue;
        const double err = total > 0 ? std::abs(sum - target) / total : 0.0;
        Cut& b = best[cands[k].part];
        const bool better = b.err < 0 || err < b.err - 1e-12 ||
                            (std::abs(err - b.err) <= 1e-12 && L > p.box.length(b.axis));
        if (better) b = {err, a, c};
        if (sum > target) break;
      }
    }

    std::vector<Part> next;
    for (size_t i = 0; i < parts.size(); i++) {
      const Part& p = parts[i];
      if (p.nranks == 1) {
        next.push_back(p);
        continue;
      }
      const int a = best[i].axis;
      Part left = p, right = p;
      left.box.hi[a] = p.box.lo[a] + best[i].left;
      right.box.lo[a] = p.box.lo[a] + best[i].left;
      left.nranks = p.nranks / 2;
      right.first_rank = p.first_rank + left.nranks;
      right.nranks = p.nranks - left.nranks;
      next.push_back(left);
      next.push_back(right);
    }
    parts = std::move(next);
  }

  std::vector<Block> blocks(nranks);
  for (auto& p : parts) blocks[p.first_rank] = p.box;
  return blocks;
}

/// Sizes of n slabs of a weight profile h of length L, balancing the weight (each slab >= min_size).
inline std::vector<int> balanced_slabs(const double* h, int L, int n, int min_size) {
  if (L < n * min_size) decomposition_abort("cannot cut " + std::to_string(L) + " nodes into " + std::to_string(n) + " slabs.");
  std::vector<double> cumul(L + 1, 0.0);
  for (int i = 0; i < L; i++) cumul[i + 1] = cumul[i] + h[i];
  std::vector<int> sizes(n);
  int prev = 0;
  for (int k = 1; k < n; k++) {
    const double target = cumul[L] * double(k) / double(n);
    int best = prev + min_size;
    for (int c = best; c <= L - (n - k) * min_size; c++) {
      if (std::abs(cumul[c] - target) < std::abs(cumul[best] - target)) best = c;
    }
    sizes[k - 1] = best - prev;
    prev = best;
  }
  sizes[n - 1] = L - prev;
  return sizes;
}

/// Cartesian partition on a rank_dims process grid, with slab sizes balancing the weight along each dimension.
inline std::vector<Block> weighted_cartesian_partition(const int3d& dims, int nranks, const int3d& rank_dims,
                                                       int min_size, const RCBProfile& profile) {
  const Block whole = {{0, 0, 0}, dims};
  const std::vector<double> prof = profile({whole, whole, whole}, {0, 1, 2});
  std::array<std::vector<int>, 3> sizes;
  size_t offset = 0;
  for (int d = 0; d < 3; d++) {
    sizes[d] = balanced_slabs(prof.data() + offset, dims[d], rank_dims[d], min_size);
    offset += dims[d];
  }
  return cartesian_partition(dims, nranks, rank_dims, sizes);
}

/// Makes all ranks use rank 0's blocks.
inline void broadcast_blocks(MPI_Comm comm, std::vector<Block>& blocks) {
  static_assert(sizeof(Block) == 6 * sizeof(int));
  MPI_Bcast(blocks.data(), int(blocks.size() * 6), MPI_INT, 0, comm);
}

/// Prints blocks, loads and imbalance.
inline void print_partition(const std::vector<Block>& blocks, const std::vector<double>& loads) {
  double max_load = 0, sum = 0;
  for (double l : loads) {
    max_load = std::max(max_load, l);
    sum += l;
  }
  const double avg = sum / double(loads.size());
  for (size_t r = 0; r < blocks.size(); r++) {
    onika::lout << "  rank " << r << ": " << to_string(blocks[r]) << " load " << loads[r] << std::endl;
  }
  onika::lout << "  imbalance (max/avg): " << (avg > 0 ? max_load / avg : 1.0) << std::endl;
}
}  // namespace hippoLBM
