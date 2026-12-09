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

#include <hippoLBM/core/box3d.hpp>
#include <hippoLBM/grid/bounce_back_manager.hpp>
#include <hippoLBM/grid/decomposition.hpp>
#include <hippoLBM/grid/ghost_manager.hpp>
#include <hippoLBM/grid/grid.hpp>

namespace hippoLBM {
template <int Q>
struct LBMDomain {
  LBMGhostManager<Q> ghost_manager_;  //< The ghost manager for handling ghost cell communication.
  bounce_back_manager<Q> bounce_back_manager_;  //< The manager for wall bounce-back boundary conditions.
  Box3D box_;                         //< The computational box representing the local domain, including ghost layers.
  LBMGrid grid_;                      //< The LBM grid containing the distribution functions and macroscopic variables.
  onika::math::AABB bounds_;          //< The axis-aligned bounding box representing the physical domain boundaries.
  int3d domain_size_;               //< The size of the local domain in terms of the number of nodes in each dimension.
  onika::math::IJK MPI_coord_;      //< The MPI coordinates of the current process in the Cartesian communicator.
  onika::math::IJK MPI_grid_size_;  //< The size of the MPI grid in terms of the number of processes in each dimension.
  std::array<bool, 3> periodic_;    //< Periodicity flags along each axis.
  std::vector<Block> blocks_;       //< Subdomain of every rank.
  MPI_Comm comm_ = MPI_COMM_WORLD;  //< Communicator indexing blocks_.
  std::array<bool, 2 * DIM_MAX> bounce_back_planes_{};  //< Active bounce-back planes.
  bool cartesian_ = true;                               //< True if blocks_ is a Cartesian partition.

  LBMDomain() : domain_size_{0, 0, 0}, MPI_coord_{0, 0, 0}, MPI_grid_size_{1, 1, 1}, periodic_{false, false, false} {};

  LBMDomain(LBMGhostManager<Q>& g, bounce_back_manager<Q>& bbm, Box3D& b, LBMGrid& gr, onika::math::AABB& bd,
            int3d& ds, onika::math::IJK& mc, onika::math::IJK& mgs, std::array<bool, 3>& pr)
      : ghost_manager_(g),
        bounce_back_manager_(bbm),
        box_(b),
        grid_(gr),
        bounds_(bd),
        domain_size_(ds),
        MPI_coord_(mc),
        MPI_grid_size_(mgs),
        periodic_(pr) {}

  int3d size() { return domain_size_; }  // return the number of nodes in each dimension, without ghost_layers
  double dx() { return grid_.dx_; }
  LBMGrid& grid() { return grid_; }
  const LBMGrid& grid() const { return grid_; }
  Box3D& box() { return box_; }
  onika::math::AABB& bounds() { return bounds_; }
  LBMGhostManager<Q>& ghost_manager() { return ghost_manager_; }
  bounce_back_manager<Q>& bb_manager() { return bounce_back_manager_; }
};
};  // namespace hippoLBM
