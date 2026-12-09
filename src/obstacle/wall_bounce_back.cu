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
// onika
#include <onika/cuda/cuda.h>
#include <onika/log.h>
#include <onika/math/basic_types.h>
#include <onika/memory/allocator.h>
#include <onika/parallel/parallel_for.h>
#include <onika/scg/operator.h>
#include <onika/scg/operator_factory.h>
#include <onika/scg/operator_slot.h>

// hippoLBM
#include <hippoLBM/core/enum.hpp>
#include <hippoLBM/grid/comm.hpp>
#include <hippoLBM/grid/domain.hpp>
#include <hippoLBM/grid/fields.hpp>
#include <hippoLBM/grid/grid_region.hpp>
#include <hippoLBM/grid/make_variant_operator.hpp>
#include <hippoLBM/grid/update_ghost.hpp>
#include <hippoLBM/obstacle/obstacles.hpp>

// impl
#include <hippoLBM/obstacle/bounce_back_obstacles.hpp>

namespace hippoLBM {
using namespace onika;
using namespace scg;
using namespace onika::cuda;
using namespace bcs;

template <int Q>
class WallBounceBack : public OperatorNode {
 public:
  ADD_SLOT(LBMFields<Q>, fields, INPUT_OUTPUT, REQUIRED,
           DocString{"Grid data for the LBM simulation, including distribution functions and macroscopic fields."});
  ADD_SLOT(LBMDomain<Q>, domain, INPUT, REQUIRED);
  ADD_SLOT(Obstacles, obstacles, INPUT, REQUIRED, DocString{"List of Obstacles"});

  inline std::string documentation() const final {
    return R"EOF(  The WallBounceBack class is described as part of the Lattice Boltzmann Method (LBM) implementation, specifically the wall bounce back steps.)EOF";
  }

  inline void execute() final {
    if (obstacles->size() == 0) {
      return;
    }

    auto& data = *fields;
    LBMGrid& Grid = domain->grid();

    // get fields
    const int* const pobst = data.obstacles();
    FieldView<Q> pf = data.distributions();

    // wall nodes read post-collision values of neighboring ghost nodes
    if (domain->ghost_manager().get_size() > 0) {
      auto par_exec_ctx = [this](const char* exec_name) { return this->parallel_execution_context(exec_name); };
      update_ghost(*domain, pf, par_exec_ctx);
    }

    // define functors
    wall_bounce_back<Q> func = {Grid, pobst, pf};

    // run kernel
    Box3D extend = Grid.build_box<Area::Local, Traversal::Extend>();
    onika::parallel::ParallelExecutionSpace<3> parallel_range = set(extend);
    parallel_for(parallel_range, func, parallel_execution_context("wall_bounce_back"));
  }
};

// === register factories ===
ONIKA_AUTORUN_INIT(wall_bounce_back) {
  OperatorNodeFactory::instance()->register_factory("wall_bounce_back", make_variant_operator<WallBounceBack>);
}
}  // namespace hippoLBM
