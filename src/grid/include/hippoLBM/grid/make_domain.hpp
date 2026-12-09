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

#include <mpi.h>
#include <onika/math/basic_types_yaml.h>

#include <hippoLBM/grid/comm.hpp>
#include <hippoLBM/grid/decomposition.hpp>
#include <hippoLBM/grid/domain.hpp>

namespace hippoLBM {
/**
 * @brief Static configuration for HippoLBM grid.
 */
struct hippoLBMGridConfig {
  static constexpr int dim = 3;
  static constexpr int ghost_layer = 2;
};

/**
 * @brief Describes the global simulation grid.
 */
struct GridConfig {
  onika::math::IJK dims_;                               ///< Number of nodes in each direction (i,j,k).
  onika::math::AABB bounds_;                            ///< Physical bounding box of the grid domain.
  std::array<bool, hippoLBMGridConfig::dim> periodic_;  ///< Periodicity flags along each axis.
  std::array<bool, 2 * DIM_MAX> bounce_back_planes_{};  ///< Named planes with a bounce-back wall boundary condition.

  /** @brief Display the grid configuration. */
  void display() const {
    std::cout << "=================================" << std::endl;
    std::cout << "GridConfig: " << std::endl;
    std::cout << "Grid dim size: [" << dims_ << "]" << std::endl;
    std::cout << "Bounds inf:    [" << bounds_.bmin << "]" << std::endl;
    std::cout << "Bounds sup:    [" << bounds_.bmax << "]" << std::endl;
    std::cout << "=================================" << std::endl;
  }
};

/**
 * @brief Describes a subgrid, e.g. a partition of the global grid for parallel computations.
 */
struct SubGridConfig {
  double dx_;                                           ///< Grid node size.
  onika::math::IJK cart_coordinate_;  ///< Cartesian: rank coordinates. Otherwise: 0 iff on the lower boundary.
  onika::math::IJK cart_dims_;        ///< Cartesian: process grid dims. Otherwise: coord+1 iff on the upper boundary.
  MPI_Comm comm_ = MPI_COMM_WORLD;    ///< Communicator indexing blocks_.
  int rank_ = 0;                      ///< Rank of this process in comm_.
  std::vector<Block> blocks_;         ///< Subdomain of every rank (global node indices).
  bool cartesian_ = false;            ///< True if blocks_ is a Cartesian partition.
  onika::math::Vec3d offset_;                           ///< Offset of the subgrid relative to the global origin.
  onika::math::GridBlock block_;                        ///< Local block of cells owned by this subgrid.
  std::array<bool, hippoLBMGridConfig::dim> periodic_;  ///< Periodicity flags along each axis.
  std::array<bool, 2 * DIM_MAX> bounce_back_planes_{};  ///< Named planes with a bounce-back wall boundary condition.

  /** @brief Display the subgrid configuration. */
  void display() const {
    std::cout << "=================================" << std::endl;
    std::cout << "SubGridConfig: " << std::endl;
    std::cout << "SubGrid node size:   " << dx_ << std::endl;
    std::cout << "SubGrid offset:      [" << offset_ << "]" << std::endl;
    std::cout << "SubGrid block start: [" << block_.start << "]" << std::endl;
    std::cout << "SubGrid block end:   [" << block_.end << "]" << std::endl;
    std::cout << "Periodicity:         [" << periodic_[0] << "," << periodic_[1] << "," << periodic_[2] << "]"
              << std::endl;
    std::cout << "=================================" << std::endl;
  }
};

/**
 * @brief Refines a subgrid resolution by a given factor.
 *
 * @param coarse_grid Input coarse subgrid.
 * @param resolution Refinement factor.
 * @return SubGridDetails Refined grid with updated block indices.
 */
inline SubGridConfig sub_grid_resolution(const SubGridConfig& coarse_grid, ssize_t resolution) {
  SubGridConfig refined_grid = coarse_grid;
  refined_grid.block_.start = refined_grid.block_.start * resolution;
  refined_grid.block_.end = refined_grid.block_.end * resolution;
  for (auto& b : refined_grid.blocks_) {
    for (int d = 0; d < 3; d++) {
      b.lo[d] *= resolution;
      b.hi[d] *= resolution;
    }
  }
  refined_grid.dx_ /= double(resolution);
  return refined_grid;
}

/**
 * @brief Refines a grid resolution by a given factor.
 * @param coarse_grid Input coarse grid.
 * @param resolution Refinement factor.
 * @return GridDetails Refined grid with updated block indices.
 */
inline GridConfig grid_resolution(const GridConfig& coarse_grid, ssize_t resolution) {
  GridConfig refined_grid = coarse_grid;
  refined_grid.dims_ = refined_grid.dims_ * resolution;
  return refined_grid;
}

/** @brief Converts between different types.
 * @param in The input value to convert.
 * @tparam A The target type to convert to.
 * @tparam B The source type to convert from.
 * @return The converted value of type A.
 */
template <typename A, typename B>
inline A convert(const B& in) {
  return A(in);
}

template <>
inline int3d convert<int3d, onika::math::IJK>(const onika::math::IJK& b) {
  int3d a;
  a[0] = b.i;
  a[1] = b.j;
  a[2] = b.k;
  return a;
}

template <>
inline onika::math::IJK convert<onika::math::IJK, int3d>(const int3d& b) {
  onika::math::IJK a;
  a.i = b[0];
  a.j = b[1];
  a.k = b[2];
  return a;
}

template <>
inline std::array<bool, hippoLBMGridConfig::dim> convert(const std::vector<bool>& b) {
  std::array<bool, hippoLBMGridConfig::dim> a;
  for (int dim = 0; dim < hippoLBMGridConfig::dim; dim++) {
    a[dim] = b[dim];
  }
  return a;
}

/// Ghost communications of `rank`: one send/recv pair per (block, periodic image) overlapping its ghost layer.
/// Tag = periodic shift of the sender image seen by the receiver.
template <int Q>
inline void build_ghost_comms(LBMGhostManager<Q>& manager, const std::vector<Block>& blocks, int rank,
                              const int3d& dims, const std::array<bool, 3>& periodic, int ghost_layer) {
  const Block& me = blocks[rank];
  const Block me_all = grow(me, ghost_layer);
  const int3d origin = me_all.lo;

  for (int r = 0; r < int(blocks.size()); r++) {
    for_each_periodic_image(dims, periodic, [&](const int3d& s, const int3d& t) {
      const bool self = (r == rank);
      if (self && s == int3d{0, 0, 0}) return;
      // self: the send of shift -s fills the recv of shift s
      const int3d send_s = self ? int3d{-s[0], -s[1], -s[2]} : s;
      const int3d send_t = self ? int3d{-t[0], -t[1], -t[2]} : t;
      const Block recv_region = intersection(me_all, translate(blocks[r], t));
      const Block send_region = intersection(me, grow(translate(blocks[r], send_t), ghost_layer));

      LBMComm<Q> send, recv;
      if (!send_region.empty()) {
        send = LBMComm<Q>(r, shift_tag({-send_s[0], -send_s[1], -send_s[2]}), to_local_box(send_region, origin));
      }
      if (!recv_region.empty()) {
        recv = LBMComm<Q>(r, shift_tag(s), to_local_box(recv_region, origin));
      }
      assert(!self || send.get_size() == recv.get_size());
      if (send.get_size() != 0 || recv.get_size() != 0) manager.add_comm(send, recv);
    });
  }
}

/// Builds the local LBM domain of subgrid.rank_ (its block plus ghost layers) and its ghost communications.
template <int Q>
LBMDomain<Q> make_domain(const GridConfig grid, const SubGridConfig& subgrid) {
  constexpr int ghost_layer = hippoLBMGridConfig::ghost_layer;

  auto periodic = subgrid.periodic_;
  int3d domain_size = convert<int3d>(grid.dims_);
  onika::math::IJK mpi_coords = subgrid.cart_coordinate_;
  onika::math::IJK mpi_grid_dims = subgrid.cart_dims_;

  const Block& me = subgrid.blocks_[subgrid.rank_];
  int3d offset, upper;
  for (int dim = 0; dim < 3; dim++) {
    offset[dim] = me.lo[dim] - ghost_layer;
    upper[dim] = me.length(dim) + 2 * ghost_layer - 1;
  }

  /// Local domain including ghost cells
  Box3D local_box = {{0, 0, 0}, upper};

  /// Extended real domain (skip invalid points at non-periodic boundaries)
  Box3D ext = local_box;
  for (int dim = 0; dim < hippoLBMGridConfig::dim; dim++) {
    if (!periodic[dim]) {
      if (me.lo[dim] == 0) ext.inf_[dim] += ghost_layer;
      if (me.hi[dim] == domain_size[dim]) ext.sup_[dim] -= ghost_layer;
    }
  }

  LBMGrid g;
  g.set_box(local_box);
  g.set_ext(ext);
  g.set_offset({offset[0], offset[1], offset[2]});
  g.set_ghost_layer(ghost_layer);
  g.set_dx(subgrid.dx_);
  g.set_origin(grid.bounds_.bmin);  // origin of the domain, not the subdomain

  LBMGhostManager<Q> manager;
  manager.comm_ = subgrid.comm_;
  build_ghost_comms(manager, subgrid.blocks_, subgrid.rank_, domain_size, periodic, ghost_layer);
  // manager.debug_print_comm();
  // write_comm(manager);

  bounce_back_manager<Q> bb_manager;
  auto local_all_box = g.build_box<Area::Local, Traversal::All>();
  onika::math::IJK local_grid_size(local_all_box.get_length(0), local_all_box.get_length(1),
                                   local_all_box.get_length(2));
  bb_manager.resize_data(subgrid.bounce_back_planes_, local_grid_size, mpi_coords, mpi_grid_dims);

  auto bounds_cpy = grid.bounds_;

  LBMDomain<Q> domain(manager, bb_manager, local_box, g, bounds_cpy, domain_size, mpi_coords, mpi_grid_dims, periodic);
  domain.blocks_ = subgrid.blocks_;
  domain.comm_ = subgrid.comm_;
  domain.bounce_back_planes_ = subgrid.bounce_back_planes_;
  domain.cartesian_ = subgrid.cartesian_;
  return domain;
}

inline bool equal_rel_tol(double a, double b, double rel_tol) {
  double diff = std::abs(a - b);
  double scale = std::max({1.0, std::abs(a), std::abs(b)});
  return diff <= rel_tol * scale;
}

/// Node spacing (warns if it differs between dimensions).
inline double grid_spacing(const GridConfig& grid, bool use_periodic = true) {
  using onika::lout;
  auto& [grid_size, bounds, periodic, bounce_back_planes] = grid;
  auto nb_intervals = [&](int dim, ssize_t n) { return periodic[dim] && use_periodic ? n : n - 1; };
  double dx = double(bounds.bmax.x - bounds.bmin.x) / double(nb_intervals(0, grid_size.i));
  if (!equal_rel_tol(dx, double(bounds.bmax.y - bounds.bmin.y) / double(nb_intervals(1, grid_size.j)), 1e-6)) {
    lout << "Grid dimensions and bounds are inconsistent: dx must be equal in X and Y." << std::endl;
  }
  if (!equal_rel_tol(dx, double(bounds.bmax.z - bounds.bmin.z) / double(nb_intervals(2, grid_size.k)), 1e-6)) {
    lout << "dx = " << dx
         << " computed dx: " << double(bounds.bmax.z - bounds.bmin.z) / double(nb_intervals(2, grid_size.k))
         << std::endl;
    lout << "Grid dimensions and bounds are inconsistent: dx must be equal in Z." << std::endl;
  }
  return dx;
}

/// Subgrid of the calling rank for a partition (one block per rank of comm).
/// cart_dims: process grid dims if the partition is Cartesian, nullptr otherwise.
inline SubGridConfig make_subgrid(const GridConfig& grid, MPI_Comm comm, const std::vector<Block>& blocks, double dx,
                                  const int3d* cart_dims = nullptr) {
  int rank, size;
  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &size);
  if (int(blocks.size()) != size) {
    decomposition_abort(std::to_string(blocks.size()) + " subdomains given for " + std::to_string(size) +
                        " MPI processes.");
  }
  const int3d dims = convert<int3d>(grid.dims_);
  check_partition(dims, blocks, hippoLBMGridConfig::ghost_layer);

  const Block& me = blocks[rank];
  SubGridConfig res;
  res.dx_ = dx;
  res.comm_ = comm;
  res.rank_ = rank;
  res.blocks_ = blocks;
  res.periodic_ = grid.periodic_;
  res.bounce_back_planes_ = grid.bounce_back_planes_;
  res.block_ = {convert<onika::math::IJK>(me.lo), convert<onika::math::IJK>(me.hi)};
  res.offset_ = grid.bounds_.bmin + convert<onika::math::IJK>(me.lo) * dx;
  res.cartesian_ = cart_dims != nullptr;

  if (cart_dims) {
    const int3d& n = *cart_dims;
    res.cart_dims_ = convert<onika::math::IJK>(n);
    res.cart_coordinate_ = {rank / (n[1] * n[2]), (rank / n[2]) % n[1], rank % n[2]};
  } else {
    int3d coord, n;
    for (int d = 0; d < 3; d++) {
      coord[d] = me.lo[d] == 0 ? 0 : 1;
      n[d] = me.hi[d] == dims[d] ? coord[d] + 1 : coord[d] + 2;
    }
    res.cart_coordinate_ = convert<onika::math::IJK>(coord);
    res.cart_dims_ = convert<onika::math::IJK>(n);
  }
  return res;
}

/// Cartesian partition. requested_dims: ranks per dimension (0 = automatic). sizes: optional block sizes per dimension.
/// use_periodic: false if the grid is refined afterwards.
inline SubGridConfig load_balancing(const GridConfig& grid, MPI_Comm comm, bool use_periodic = true,
                                    onika::math::IJK requested_dims = {0, 0, 0},
                                    const std::array<std::vector<int>, 3>& sizes = {}) {
  const double dx = grid_spacing(grid, use_periodic);
  int mpi_size;
  MPI_Comm_size(comm, &mpi_size);
  int3d rank_dims;
  auto blocks = cartesian_partition(convert<int3d>(grid.dims_), mpi_size, convert<int3d>(requested_dims), sizes,
                                    &rank_dims);
  return make_subgrid(grid, comm, blocks, dx, &rank_dims);
}

/// RCB partition with uniform weights.
inline SubGridConfig rcb_balancing(const GridConfig& grid, MPI_Comm comm, bool use_periodic = true) {
  const double dx = grid_spacing(grid, use_periodic);
  int mpi_size;
  MPI_Comm_size(comm, &mpi_size);
  auto blocks = rcb_partition(convert<int3d>(grid.dims_), mpi_size, hippoLBMGridConfig::ghost_layer, uniform_profile);
  return make_subgrid(grid, comm, blocks, dx);
}

/// Partition with uniform weights for a load balancing method (cartesian or rcb).
inline SubGridConfig default_balancing(const GridConfig& grid, MPI_Comm comm, const std::string& method) {
  if (method == "cartesian") return load_balancing(grid, comm);
  if (method == "rcb") return rcb_balancing(grid, comm);
  decomposition_abort("unknown load_balancing_method \"" + method + "\" (cartesian or rcb).");
}
}  // namespace hippoLBM
