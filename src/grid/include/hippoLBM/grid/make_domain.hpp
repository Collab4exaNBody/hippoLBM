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
  onika::math::IJK cart_coordinate_;                    ///< Cartesian coordinates of the subgrid in the process grid.
  onika::math::IJK cart_dims_;                          ///< Dimensions of the Cartesian process grid.
  MPI_Comm cart_comm_;                                  ///< MPI Cartesian communicator.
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

/**
 * @brief Build a distributed LBM domain from a global and subgrid configuration.
 *
 * This function partitions the global domain into subdomains assigned to MPI ranks,
 * sets up local boxes including ghost layers (2), applies periodicity rules,
 * and initializes ghost communication patterns between neighboring subdomains.
 *
 * @tparam Q Number of discrete velocities in the LBM stencil (e.g. 19 for D3Q19).
 * @param grid Global grid configuration (domain size, bounds).
 * @param subgrid Subgrid configuration for this MPI rank (coordinates, communicator, periodicity).
 * @return LBMDomain<Q> Fully constructed distributed LBM domain.
 */
template <int Q>
LBMDomain<Q> make_domain(const GridConfig grid, const SubGridConfig& subgrid) {
  // grid.display(); -> useful for debugging
  // subgrid.display();
  constexpr int ghost_layer = hippoLBMGridConfig::ghost_layer;

  auto periodic = subgrid.periodic_;
  int3d domain_size = convert<int3d>(grid.dims_);

  onika::math::IJK mpi_coords = subgrid.cart_coordinate_;
  onika::math::IJK mpi_grid_dims = subgrid.cart_dims_;

  int3d coord = convert<int3d>(mpi_coords);
  int3d ndims = convert<int3d>(mpi_grid_dims);

  int3d relative_position;

  int3d subdomain_with_ghost_size = convert<int3d>(subgrid.block_.end - subgrid.block_.start + 2 * ghost_layer - 1);
  int3d offset = convert<int3d>(subgrid.block_.start - ghost_layer);

  /// Local domain including ghost cells
  Box3D local_box = {{0, 0, 0}, subdomain_with_ghost_size};

  /// Extended real domain (skip invalid points at non-periodic boundaries)
  Box3D ext = local_box;
  for (int dim = 0; dim < hippoLBMGridConfig::dim; dim++) {
    if (!periodic[dim])  // not periodic
    {
      if (coord[dim] == 0) ext.inf_[dim] += ghost_layer;
      if (coord[dim] == ndims[dim] - 1) ext.sup_[dim] -= ghost_layer;
    }
  }

  // ----------------------------
  // Initialize grid object
  // ----------------------------
  LBMGrid g;

  g.set_box(local_box);
  g.set_ext(ext);
  g.set_offset({offset[0], offset[1], offset[2]});
  g.set_ghost_layer(ghost_layer);
  g.set_dx(subgrid.dx_);
  g.set_origin(grid.bounds_.bmin);  // orgin of the domain, not the subdomain

  // ----------------------------
  // Setup ghost communication manager
  // ----------------------------
  LBMGhostManager<Q> manager;

  int neig;
  const MPI_Comm& MPI_COMM_CART = subgrid.cart_comm_;
  int mpi_rank;
  MPI_Comm_rank(MPI_COMM_CART, &mpi_rank);

  // Build ghost communications with 26 neighbors (3^3 - 1)
  for (int i = 0; i < 27; i++) {
    int idx = i;
    for (int dim = 0; dim < hippoLBMGridConfig::dim; dim++) {
      int d = idx % 3;  // keep 3 first bits
      relative_position[dim] = d - 1;
      idx = (idx - d) / 3;  // shift 3 bits
    }

    if (relative_position == int3d{0, 0, 0}) continue;

    // Find neighbor coordinates in MPI grid
    auto [exists, coord_neig] = build_comm(relative_position, coord, periodic, ndims);

    if (!exists) continue;

    MPI_Cart_rank(MPI_COMM_CART, coord_neig.data(), &neig);

    // Build send/receive boxes for this neighbor
    auto [send_box, recv_box] = build_boxes(relative_position, g);

    int rtag;
    int stag = relative_position[0] + 1 + (relative_position[1] + 1) * 3 + (relative_position[2] + 1) * 9;
    if (neig == mpi_rank) {
      // ----------------------------
      // Case 1: periodic self-communication
      // ----------------------------
      send_box = fix_box_with_periodicity(relative_position, g);
      rtag = stag;
    } else {
      rtag = 2 - relative_position[0] - 1 + (2 - relative_position[1] - 1) * 3 + (2 - relative_position[2] - 1) * 9;
    }

    hippoLBM::LBMComm<Q> send(neig, stag, send_box);
    hippoLBM::LBMComm<Q> recv(neig, rtag, recv_box);

    assert(recv.get_size() == send.get_size());
    if (recv.get_size() != 0) {
      manager.add_comm(send, recv);
    }
  }

  // manager.debug_print_comm();
  // write_comm(manager);

  // ----------------------------
  // Setup bounce-back manager
  // ----------------------------
  bounce_back_manager<Q> bb_manager;
  auto local_all_box = g.build_box<Area::Local, Traversal::All>();
  onika::math::IJK local_grid_size(local_all_box.get_length(0), local_all_box.get_length(1),
                                   local_all_box.get_length(2));
  bb_manager.resize_data(subgrid.bounce_back_planes_, local_grid_size, mpi_coords, mpi_grid_dims);

  auto bounds_cpy = grid.bounds_;

  LBMDomain<Q> domain(manager, bb_manager, local_box, g, bounds_cpy, domain_size, mpi_coords, mpi_grid_dims, periodic);
  return domain;
}

inline bool equal_rel_tol(double a, double b, double rel_tol) {
  double diff = std::abs(a - b);
  double scale = std::max({1.0, std::abs(a), std::abs(b)});
  return diff <= rel_tol * scale;
}

/**
 * @brief Partition the global grid across MPI ranks using load balancing.
 *
 * @param grid   Global grid configuration (size, bounds, periodicity).
 * @param comm   MPI communicator (will be converted into a Cartesian communicator).
 * @param use_periodic Whether to respect periodicity when partitioning (default: true).
 *                     Use false if you will refined the grid after.
 * @param requested_dims MPI ranks per dimension, 0 = chosen by MPI_Dims_create (default: all 0).
 * @return SubGridConfig Subdomain configuration for the current MPI rank.
 */
SubGridConfig load_balancing(const GridConfig& grid, MPI_Comm comm, bool use_periodic = true,
                             onika::math::IJK requested_dims = {0, 0, 0}) {
  using onika::lout;

  auto& [grid_size, bounds, periodic, bounce_back_planes] = grid;
  auto nb_intervals = [&](int dim, ssize_t n) { return periodic[dim] && use_periodic ? n : n - 1; };
  double GridDx = double(bounds.bmax.x - bounds.bmin.x) / double(nb_intervals(0, grid_size.i));

  // Consistency check: ensure dx is the same in all directions
  if (!equal_rel_tol(GridDx, double(bounds.bmax.y - bounds.bmin.y) / double(nb_intervals(1, grid_size.j)), 1e-6)) {
    lout << "Grid dimensions and bounds are inconsistent: dx must be equal in X and Y." << std::endl;
  }
  if (!equal_rel_tol(GridDx, double(bounds.bmax.z - bounds.bmin.z) / double(nb_intervals(2, grid_size.k)), 1e-6)) {
    lout << "dx = " << GridDx
         << " computed dx: " << double(bounds.bmax.z - bounds.bmin.z) / double(nb_intervals(2, grid_size.k))
         << std::endl;
    lout << "Grid dimensions and bounds are inconsistent: dx must be equal in Z." << std::endl;
  }

  // ----------------------------
  // Setup periodic boundary conditions
  // ----------------------------
  std::array<int, hippoLBMGridConfig::dim> periods;
  for (size_t dim = 0; dim < hippoLBMGridConfig::dim; dim++) {
    periods[dim] = periodic[dim] ? 1 : 0;
  }

  int3d mpi_dims;
  MPI_Comm MPI_COMM_CART;
  int mpi_rank, mpi_size;
  MPI_Comm_rank(comm, &mpi_rank);
  MPI_Comm_size(comm, &mpi_size);

  mpi_dims[0] = requested_dims.i;
  mpi_dims[1] = requested_dims.j;
  mpi_dims[2] = requested_dims.k;
  int fixed = 1;
  bool all_fixed = true;
  for (int dim = 0; dim < hippoLBMGridConfig::dim; dim++) {
    if (mpi_dims[dim] < 0) {
      lout << "[Error, load_balancing] negative MPI dimension: " << mpi_dims[dim] << std::endl;
      std::exit(EXIT_FAILURE);
    }
    if (mpi_dims[dim] > 0) {
      fixed *= mpi_dims[dim];
    } else {
      all_fixed = false;
    }
  }
  if ((mpi_size % fixed) != 0 || (all_fixed && fixed != mpi_size)) {
    lout << "[Error, load_balancing] the requested MPI dimensions [" << requested_dims.i << "," << requested_dims.j
         << "," << requested_dims.k << "] are not compatible with " << mpi_size << " MPI processes" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  MPI_Dims_create(mpi_size, hippoLBMGridConfig::dim, mpi_dims.data());
  MPI_Cart_create(comm, hippoLBMGridConfig::dim, mpi_dims.data(), periods.data(), true, &MPI_COMM_CART);
  int3d mpi_coords;
  MPI_Cart_coords(MPI_COMM_CART, mpi_rank, hippoLBMGridConfig::dim, mpi_coords.data());

  onika::math::IJK block_size;

  auto set_block_size = [&mpi_coords, &mpi_dims](int dim, const int global_dim_size) -> int {
    if (mpi_coords[dim] != mpi_dims[dim] - 1) {
      // Regular block (all but last rank in this dimension)
      return global_dim_size / mpi_dims[dim];
    } else {
      // Last rank in this dimension: handle remainder
      return global_dim_size - (global_dim_size / mpi_dims[dim]) * mpi_coords[dim];
    }
  };

  // ----------------------------
  // Compute block indices in the global grid
  // ----------------------------
  block_size.i = set_block_size(0, grid_size.i);
  block_size.j = set_block_size(1, grid_size.j);
  block_size.k = set_block_size(2, grid_size.k);

  onika::math::IJK inf = {(grid_size.i / mpi_dims[0]) * mpi_coords[0], (grid_size.j / mpi_dims[1]) * mpi_coords[1],
                          (grid_size.k / mpi_dims[2]) * mpi_coords[2]};
  onika::math::Vec3d offset = bounds.bmin + inf * GridDx;
  onika::math::IJK sup = inf + block_size;

  // ----------------------------
  // Build subgrid configuration
  // ----------------------------
  SubGridConfig res;
  res.dx_ = GridDx;
  res.cart_coordinate_ = convert<onika::math::IJK>(mpi_coords);
  res.cart_dims_ = convert<onika::math::IJK>(mpi_dims);
  res.offset_ = offset;
  res.block_ = {inf, sup};
  res.periodic_ = periodic;
  res.bounce_back_planes_ = bounce_back_planes;
  res.cart_comm_ = MPI_COMM_CART;

  return res;
}
}  // namespace hippoLBM
