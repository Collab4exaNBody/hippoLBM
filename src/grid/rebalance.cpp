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
#include <onika/log.h>
#include <onika/math/basic_types_yaml.h>
#include <onika/scg/operator.h>
#include <onika/scg/operator_factory.h>
#include <onika/scg/operator_slot.h>

#include <hippoLBM/core/enum.hpp>
#include <hippoLBM/grid/grid_region.hpp>
#include <hippoLBM/grid/make_variant_operator.hpp>
#include <hippoLBM/grid/rebalance.hpp>

namespace hippoLBM {
using namespace onika;
using namespace scg;

template <int Q>
class RebalanceLBM : public OperatorNode {
 public:
  ADD_SLOT(LBMDomain<Q>, domain, INPUT_OUTPUT, REQUIRED, DocString{"The LBM domain."});
  ADD_SLOT(LBMFields<Q>, fields, INPUT_OUTPUT, REQUIRED, DocString{"The LBM fields, migrated to the new partition."});
  ADD_SLOT(LBMGridRegion, grid_region, INPUT_OUTPUT, REQUIRED, DocString{"Traversals, rebuilt on the new partition."});
  ADD_SLOT(std::string, load_balancing_method, INPUT, std::string("cartesian"),
           DocString{"cartesian: keeps the process grid, balances slab sizes. rcb: weighted RCB. user: no rebalancing."});
  ADD_SLOT(double, fluid_weight, INPUT, 1.0, DocString{"Cost of a fluid node."});
  ADD_SLOT(double, obstacle_weight, INPUT, 1.0, DocString{"Cost of an obstacle node."});
  ADD_SLOT(double, imbalance_threshold, INPUT, 1.0,
           DocString{"Repartition only if the load imbalance (max/avg) is above this value."});
  ADD_SLOT(bool, verbose, INPUT, false, DocString{"Print the partition and loads."});

  inline std::string documentation() const final {
    return R"EOF(
    Rebalances the subdomains (load_balancing_method: cartesian or rcb) and migrates
    the fields (f, density, flux, obstacle flags) to the new partition.
    Node weight: fluid_weight, or obstacle_weight for obstacle nodes.
    Called every simulation_rebalance_freq iterations by the default compute loop.

    YAML example:

      - rebalance:
         obstacle_weight: 0.333
         imbalance_threshold: 1.05
         verbose: true
    )EOF";
  }

  inline void execute() final {
    const std::string& method = *load_balancing_method;
    if (method == "user") return;
    if (method != "cartesian" && method != "rcb") {
      decomposition_abort("unknown load_balancing_method \"" + method + "\" (cartesian, rcb or user).");
    }
    LBMDomain<Q>& dom = *domain;
    MPI_Comm comm = dom.comm_;
    int rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);
    const Block owned = dom.blocks_[rank];

    ONIKA_CU_DEVICE_SYNCHRONIZE();
    const LBMGrid& G = dom.grid();
    const int* obst = fields->obstacles();
    const double fw = *fluid_weight, ow = *obstacle_weight;
    auto weight = [&G, obst, fw, ow](int x, int y, int z) {
      return obst[G(G.convert<Area::Local>(x, y, z))] == FLUID_CELL ? fw : ow;
    };

    const std::vector<double> old_loads = block_loads(comm, dom.blocks_, owned, weight);
    const double old_imbalance = imbalance(old_loads);
    if (old_imbalance <= *imbalance_threshold) {
      if (*verbose) lout << "[rebalance] imbalance " << old_imbalance << " <= threshold, nothing to do" << std::endl;
      return;
    }

    const RCBProfile profile = distributed_profile(comm, owned, weight);
    std::vector<Block> blocks;
    int3d rank_dims = {0, 0, 0};
    if (method == "rcb") {
      blocks = rcb_partition(dom.domain_size_, size, G.ghost_layer_, profile);
    } else {
      if (dom.cartesian_) rank_dims = convert<int3d>(dom.MPI_grid_size_);
      else MPI_Dims_create(size, 3, rank_dims.data());
      blocks = weighted_cartesian_partition(dom.domain_size_, size, rank_dims, G.ghost_layer_, profile);
    }
    broadcast_blocks(comm, blocks);

    const std::vector<double> new_loads = block_loads(comm, blocks, owned, weight);
    const double new_imbalance = imbalance(new_loads);
    if (*verbose) {
      lout << "[rebalance] old partition:" << std::endl;
      print_partition(dom.blocks_, old_loads);
      lout << "[rebalance] new partition (" << method << "):" << std::endl;
      print_partition(blocks, new_loads);
    }
    if (blocks == dom.blocks_ || new_imbalance >= old_imbalance) {
      if (*verbose) lout << "[rebalance] no improvement, partition kept" << std::endl;
      return;
    }

    repartition(dom, *fields, blocks, method == "cartesian" ? &rank_dims : nullptr);
    LBMGridRegion traversal;
    traversal.build_traversal(dom.grid(), dom.MPI_coord_, dom.MPI_grid_size_);
    *grid_region = traversal;
  }
};

// === register factories ===
ONIKA_AUTORUN_INIT(rebalance) {
  OperatorNodeFactory::instance()->register_factory("rebalance", make_variant_operator<RebalanceLBM>);
}
}  // namespace hippoLBM
