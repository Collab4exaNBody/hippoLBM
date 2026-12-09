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

#include <algorithm>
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
#include <hippoLBM/compute/parallel_for_core.hpp>
#include <hippoLBM/grid/comm.hpp>
#include <hippoLBM/grid/domain.hpp>
#include <hippoLBM/grid/fields.hpp>
#include <hippoLBM/grid/grid_region.hpp>
#include <hippoLBM/grid/make_variant_operator.hpp>

// impl
#include <hippoLBM/bcs/bounce_back.hpp>

namespace hippoLBM {
using namespace onika;
using namespace scg;
using namespace onika::cuda;
using namespace onika::parallel;
using namespace bcs;

template <int Q>
class PreBounceBack : public OperatorNode {
  ADD_SLOT(LBMFields<Q>, fields, INPUT_OUTPUT, REQUIRED,
           DocString{"Grid data for the LBM simulation, including distribution functions and macroscopic fields."});
  ADD_SLOT(LBMGridRegion, grid_region, INPUT, REQUIRED,
           DocString{"It contains different sets of indexes categorizing the grid points into Real, Edge, or All."});
  ADD_SLOT(LBMDomain<Q>, domain, INPUT, REQUIRED);
  ADD_SLOT(bool, by_pass_check, INPUT, false, DocString{"Skip the check"});

 public:
  inline std::string documentation() const final {
    return R"EOF( 
    This operator applies the pre-collision bounce-back boundary condition to the distribution functions at the boundary points of the grid.

    YAML example:
      - pre_bounce_back
        )EOF";
  }

  template <int dim, Side dir>
  void launcher(LBMGridRegion& traversals, FieldView<Q>& pf, bounce_back_manager<Q>& bbm) {
    int idx = helper_dim_idx<dim, dir>();
    FieldView<bounce_back_manager<Q>::Un> pfi = bbm.get_data(idx);
    if (pfi.num_elements_ > 0) {
      constexpr Traversal Tr = get_traversal<dim, dir>();
      auto [ptr, size] = traversals.get_data<Tr>();
      assert(size == size_t(pfi.num_elements_));
      assert(ptr != nullptr);

      ParallelForOptions opts;
      opts.omp_scheduling = OMP_SCHED_STATIC;
      pre_bounce_back<dim, dir, Q> kernel = {ptr};
      auto params = std::make_tuple(pf, pfi);
      parallel_for_id_runner runner = {kernel, params};
      parallel_for(size, runner, parallel_execution_context(), opts);
    }
  }

  void check_slots(bounce_back_manager<Q>& bb) {
    if (*by_pass_check) return;
    for (int i = 0; i < 2 * DIM_MAX; i++) {
      if (bb.get_data(i).num_elements_ > 0) return;
    }
    const auto& coord = domain->MPI_coord_;
    const auto& ndims = domain->MPI_grid_size_;
    const auto& planes = domain->bounce_back_planes_;
    const bool any_plane = std::any_of(planes.begin(), planes.end(), [](bool b) { return b; });
    const bool at_active_plane = (planes[0] && coord.i == 0) || (planes[1] && coord.i == ndims.i - 1) ||
                                 (planes[2] && coord.j == 0) || (planes[3] && coord.j == ndims.j - 1) ||
                                 (planes[4] && coord.k == 0) || (planes[5] && coord.k == ndims.k - 1);
    if (any_plane && !at_active_plane) return;
    lout << "[Error, pre_bounce_back], no bounce-back plane has any data to process on this rank, although it sits "
            "on a domain boundary: this operator should not be running unless at least one plane was declared "
            "(domain: bounce_back_planes, or add_bounce_back_bcs). If that boundary is intentionally handled by "
            "another BC (neumann, rho, ...) instead of bounce-back, set by_pass_check: true."
         << std::endl;
    // MPI_Abort, not std::exit: this condition is evaluated per-rank (MPI_coord_, local bounce-back
    // data), so it can be true on only some ranks. std::exit() would only kill those processes and
    // leave the others running, hanging on the next collective call.
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
  }

  inline void execute() final {
    auto& data = *fields;
    auto& traversals = *grid_region;

    // storage
    auto& bb = domain->bb_manager();
    check_slots(bb);

    // get fields
    FieldView<Q> pf = data.distributions();

    // for clarity
    constexpr int dim_x = 0;
    constexpr int dim_y = 1;
    constexpr int dim_z = 2;
    launcher<dim_x, Side::Left>(traversals, pf, bb);
    launcher<dim_x, Side::Right>(traversals, pf, bb);
    launcher<dim_y, Side::Left>(traversals, pf, bb);
    launcher<dim_y, Side::Right>(traversals, pf, bb);
    launcher<dim_z, Side::Left>(traversals, pf, bb);
    launcher<dim_z, Side::Right>(traversals, pf, bb);
  }
};

// === register factories ===
ONIKA_AUTORUN_INIT(pre_bounce_back) {
  OperatorNodeFactory::instance()->register_factory("pre_bounce_back", make_variant_operator<PreBounceBack>);
}
}  // namespace hippoLBM
