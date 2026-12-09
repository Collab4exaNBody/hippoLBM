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
#include <onika/cuda/cuda_context.h>

#include <hippoLBM/core/enum.hpp>
#include <hippoLBM/grid/decomposition.hpp>
#include <hippoLBM/grid/domain.hpp>
#include <hippoLBM/grid/fields.hpp>
#include <hippoLBM/grid/make_domain.hpp>
#include <limits>
#include <vector>

namespace hippoLBM {

/// Node values moved by migrate_fields: f, density, flux, obstacle flag.
template <int Q>
struct NodePacker {
  static constexpr int NC = Q + 5;
  LBMFields<Q>& fields;
  const LBMGrid& grid;

  uint64_t index(int x, int y, int z) const { return grid(grid.convert<Area::Local>(x, y, z)); }

  void pack(uint64_t idx, double* out) {
    FieldView<Q> f = fields.distributions();
    FieldView<3> m1 = fields.flux();
    for (int c = 0; c < Q; c++) out[c] = f(idx, c);
    out[Q] = fields.densities()[idx];
    for (int c = 0; c < 3; c++) out[Q + 1 + c] = m1(idx, c);
    out[Q + 4] = double(fields.obstacles()[idx]);
  }

  void unpack(uint64_t idx, const double* in) {
    FieldView<Q> f = fields.distributions();
    FieldView<3> m1 = fields.flux();
    for (int c = 0; c < Q; c++) f(idx, c) = in[c];
    fields.densities()[idx] = in[Q];
    for (int c = 0; c < 3; c++) m1(idx, c) = in[Q + 1 + c];
    fields.obstacles()[idx] = int(in[Q + 4]);
  }
};

/// Calls f(x, y, z) on each node of b, x fastest.
template <typename F>
inline void for_each_node(const Block& b, F&& f) {
  for (int z = b.lo[2]; z < b.hi[2]; z++)
    for (int y = b.lo[1]; y < b.hi[1]; y++)
      for (int x = b.lo[0]; x < b.hi[0]; x++) f(x, y, z);
}

/// Fills each node of the new local box (ghosts included) from its owner, or the owner of its periodic image,
/// in the old partition. Nodes beyond a non-periodic boundary are left untouched.
template <int Q>
inline void migrate_fields(const LBMDomain<Q>& old_domain, LBMFields<Q>& old_fields, const LBMDomain<Q>& new_domain,
                           LBMFields<Q>& new_fields) {
  constexpr int NC = NodePacker<Q>::NC;
  const MPI_Comm comm = new_domain.comm_;
  int rank;
  MPI_Comm_rank(comm, &rank);
  const int ghost = new_domain.grid().ghost_layer_;
  const auto& old_blocks = old_domain.blocks_;
  const auto& new_blocks = new_domain.blocks_;
  const int nranks = int(new_blocks.size());

  NodePacker<Q> src = {old_fields, old_domain.grid()};
  NodePacker<Q> dst = {new_fields, new_domain.grid()};
  ONIKA_CU_DEVICE_SYNCHRONIZE();

  auto count = [](const Block& b) {
    const uint64_t n = b.volume() * NC;
    if (n > uint64_t(std::numeric_limits<int>::max())) decomposition_abort("migration message too large.");
    return int(n);
  };

  std::vector<std::vector<double>> buffers;
  std::vector<MPI_Request> requests;
  struct PendingRecv {
    size_t buffer;
    Block region;
  };
  std::vector<PendingRecv> pending;

  // receive: my new box inter image of q's old block
  const Block my_new_all = grow(new_blocks[rank], ghost);
  for (int q = 0; q < nranks; q++) {
    for_each_periodic_image(new_domain.domain_size_, new_domain.periodic_, [&](const int3d& s, const int3d& t) {
      const Block region = intersection(my_new_all, translate(old_blocks[q], t));
      if (region.empty()) return;
      if (q == rank) {
        double tmp[NC];
        for_each_node(region, [&](int x, int y, int z) {
          src.pack(src.index(x - t[0], y - t[1], z - t[2]), tmp);
          dst.unpack(dst.index(x, y, z), tmp);
        });
        return;
      }
      buffers.emplace_back(region.volume() * NC);
      requests.emplace_back();
      MPI_Irecv(buffers.back().data(), count(region), MPI_DOUBLE, q, shift_tag(s), comm, &requests.back());
      pending.push_back({buffers.size() - 1, region});
    });
  }

  // send: image of my old block inter r's new box
  for (int r = 0; r < nranks; r++) {
    if (r == rank) continue;
    const Block r_new_all = grow(new_blocks[r], ghost);
    for_each_periodic_image(new_domain.domain_size_, new_domain.periodic_, [&](const int3d& s, const int3d& t) {
      const Block region = intersection(r_new_all, translate(old_blocks[rank], t));
      if (region.empty()) return;
      buffers.emplace_back(region.volume() * NC);
      double* out = buffers.back().data();
      for_each_node(region, [&](int x, int y, int z) {
        src.pack(src.index(x - t[0], y - t[1], z - t[2]), out);
        out += NC;
      });
      requests.emplace_back();
      MPI_Isend(buffers.back().data(), count(region), MPI_DOUBLE, r, shift_tag(s), comm, &requests.back());
    });
  }

  MPI_Waitall(int(requests.size()), requests.data(), MPI_STATUSES_IGNORE);

  for (auto& p : pending) {
    const double* in = buffers[p.buffer].data();
    for_each_node(p.region, [&](int x, int y, int z) {
      dst.unpack(dst.index(x, y, z), in);
      in += NC;
    });
  }
}

/// Sum of weights in each block (weights known on `owned` only).
template <typename WeightFunc>
inline std::vector<double> block_loads(MPI_Comm comm, const std::vector<Block>& blocks, const Block& owned,
                                       WeightFunc weight) {
  std::vector<double> loads(blocks.size(), 0.0);
  for (size_t r = 0; r < blocks.size(); r++) {
    for_each_node(intersection(blocks[r], owned), [&](int x, int y, int z) { loads[r] += weight(x, y, z); });
  }
  MPI_Allreduce(MPI_IN_PLACE, loads.data(), int(loads.size()), MPI_DOUBLE, MPI_SUM, comm);
  return loads;
}

inline double imbalance(const std::vector<double>& loads) {
  double max_load = 0, sum = 0;
  for (double l : loads) {
    max_load = std::max(max_load, l);
    sum += l;
  }
  return sum > 0 ? max_load * double(loads.size()) / sum : 1.0;
}

/// Rebuilds the domain on `blocks` and migrates the fields. cart_dims: process grid if blocks is Cartesian.
template <int Q>
inline void repartition(LBMDomain<Q>& domain, LBMFields<Q>& fields, const std::vector<Block>& blocks,
                        const int3d* cart_dims = nullptr) {
  GridConfig grid;
  grid.dims_ = convert<onika::math::IJK>(domain.domain_size_);
  grid.bounds_ = domain.bounds_;
  grid.periodic_ = domain.periodic_;
  grid.bounce_back_planes_ = domain.bounce_back_planes_;

  SubGridConfig subgrid = make_subgrid(grid, domain.comm_, blocks, domain.dx(), cart_dims);
  LBMDomain<Q> new_domain = make_domain<Q>(grid, subgrid);

  LBMFields<Q> new_fields;
  resize_lbm_fields<Q>(new_domain, new_fields);
  std::fill(new_fields.obst_.begin(), new_fields.obst_.end(), FLUID_CELL);

  migrate_fields(domain, fields, new_domain, new_fields);
  domain = std::move(new_domain);
  fields = std::move(new_fields);
}
}  // namespace hippoLBM
