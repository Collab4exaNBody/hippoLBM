#pragma once
#include <mpi.h>
#include <onika/cuda/cuda_context.h>
#include <onika/parallel/parallel_execution_context.h>

#include <cstring>
#include <filesystem>
#include <fstream>
#include <hippoLBM/core/box3d.hpp>
#include <hippoLBM/core/point3d.hpp>
#include <hippoLBM/grid/comm.hpp>
#include <hippoLBM/grid/grid.hpp>
#include <hippoLBM/grid/packers.hpp>
#include <iostream>
#include <limits>

namespace hippoLBM {

// Casts a byte count to the `int` MPI_Isend/Irecv expect; aborts instead of silently truncating
// if a message exceeds INT_MAX bytes.
inline int ghost_comm_mpi_count(uint64_t nb_bytes) {
  if (nb_bytes > uint64_t(std::numeric_limits<int>::max())) {
    std::cerr << "[ghost_manager] Error: a single ghost communication is " << nb_bytes
              << " bytes, which does not fit in MPI's int count (max " << std::numeric_limits<int>::max()
              << "). Split it across more ranks or reduce the ghost layer / field components." << std::endl;
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
  }
  return static_cast<int>(nb_bytes);
}

#if defined(ONIKA_CUDA_VERSION) || defined(ONIKA_HIP_VERSION)
// Ghost buffers are plain device memory (hippoLBM::CudaDeviceBuffer in comm.hpp): not host
// accessible, so abort clearly if GPU execution is disabled instead of faulting silently.
inline void check_gpu_enabled_for_ghost_buffers(onika::parallel::ParallelExecutionContext* pec) {
  if (pec->m_cuda_ctx == nullptr) {
    std::cerr << "[ghost_manager] Error: ghost communication buffers are allocated in GPU device memory, "
                 "but GPU execution is disabled for this operator (gpu_enabled: false). Device memory "
                 "cannot be accessed from host/OpenMP pack/unpack kernels. Enable GPU execution "
                 "(gpu_enabled: true) or rebuild hippoLBM without CUDA/HIP support."
              << std::endl;
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
  }
}
#endif

// Manages all ghost cell communications (one LBMGhostComm per neighbor) for a field.
template <int Components>
struct LBMGhostManager {
  using ParExecSpace3d = onika::parallel::ParallelExecutionSpace<3>;
  std::vector<LBMGhostComm<Components>> data_;
  std::vector<MPI_Request> request_;
  int count_request_ = 0;
  MPI_Comm comm_ = MPI_COMM_WORLD;  ///< Communicator of the destination ranks.

  void debug_print_comm() {
    onika::lout << "Debug Print Comms, number of comms" << data_.size() << " Components: " << Components << std::endl;
    for (auto it : data_) it.debug_print_comm();
  }

  uint64_t get_size() { return data_.size(); }
  void add_comm(LBMComm<Components>& s, LBMComm<Components>& r) { data_.push_back(LBMGhostComm(s, r)); }

  void reset() {
    data_.resize(0);
    resize_request();
  }

  void resize_request() {
    const uint64_t nb_request = this->get_size() * 2;
    request_.resize(nb_request);
  }

  void wait_all() {
    MPI_Waitall(count_request_ /* request_.size() */, request_.data(), MPI_STATUSES_IGNORE);
    count_request_ = 0;
  }

  void do_recv() {
    int mpi_rank;
    MPI_Comm_rank(comm_, &mpi_rank);
    count_request_ = 0;
#ifdef PRINT_DEBUG_MPI
    std::cout << "Number of messages " << this->data_.size() << std::endl;
#endif
    for (auto& it : this->data_) {
      auto& recv = it.recv_;
      uint64_t nb_bytes = recv.get_size() * sizeof(double);
#ifdef PRINT_DEBUG_MPI
      std::cout << "I recv " << nb_bytes << " bytes from " << recv.get_dest() << " with tag " << recv.get_tag()
                << std::endl;
#endif
      // bool do_recv = !((send.get_tag() == recv.get_tag()) && (send.get_dest() == recv.get_dest()));
      bool do_recv = nb_bytes > 0 && recv.get_dest() != mpi_rank;
      if (do_recv)  // NOT (periodic case && himself)
      {
        MPI_Irecv(recv.get_data(), ghost_comm_mpi_count(nb_bytes), MPI_CHAR, recv.get_dest(), recv.get_tag(), comm_,
                  &(this->request_[count_request_++]));
      }
    }
  }

  template <typename ParExecCtxFunc>
  void do_unpack(FieldView<Components>& mesh, Box3D& mesh_box, ParExecCtxFunc& par_exec_ctx) {
    for (auto& it : this->data_) {
      auto& recv = it.recv_;
      if (recv.get_size() == 0) continue;
      // Wrap data
      FieldView<Components> wrecv = {recv.get_data(), uint64_t(recv.get_size() / Components)};
      // Define kernel
      unpacker<Components> unpack = {mesh, wrecv, recv.get_box(), mesh_box};
      // Define cuda/omp grid
      ParExecSpace3d parallel_range = set(recv.get_box());
      auto* pec = par_exec_ctx("unpack");
#if defined(ONIKA_CUDA_VERSION) || defined(ONIKA_HIP_VERSION)
      check_gpu_enabled_for_ghost_buffers(pec);
#endif
      // Run kernel
      parallel_for(parallel_range, unpack, pec);
    }
    ONIKA_CU_DEVICE_SYNCHRONIZE();
  }

  template <typename ParExecCtxFunc>
  void do_pack_send(FieldView<Components>& mesh, Box3D& mesh_box, ParExecCtxFunc& par_exec_ctx) {
    int mpi_rank;
    MPI_Comm_rank(comm_, &mpi_rank);

    for (auto& it : this->data_) {
      auto& send = it.send_;
      if (send.get_size() == 0) continue;
      // Wrap data
      FieldView<Components> wsend = {send.get_data(), uint64_t(send.get_size() / Components)};
      // Define kernel
      packer<Components> pack = {wsend, mesh, send.get_box(), mesh_box};
      // Define cuda/omp grid
      ParExecSpace3d parallel_range = set(send.get_box());
      auto* pec = par_exec_ctx("pack");
#if defined(ONIKA_CUDA_VERSION) || defined(ONIKA_HIP_VERSION)
      check_gpu_enabled_for_ghost_buffers(pec);
#endif
      // Run kernel
      parallel_for(parallel_range, pack, pec);
    }
    ONIKA_CU_DEVICE_SYNCHRONIZE();

    for (auto& it : this->data_) {
      auto& send = it.send_;
      auto& recv = it.recv_;
      uint64_t nb_bytes = send.get_size() * sizeof(double);
      if (nb_bytes == 0) continue;
      if (mpi_rank == send.get_dest())  // periodic self-communication
      {
        ONIKA_CU_MEMCPY(recv.get_data(), send.get_data(), nb_bytes);  // cudaMemcpyDefault, 0 /** default stream */);
      } else {
        MPI_Isend(send.get_data(), ghost_comm_mpi_count(nb_bytes), MPI_CHAR, send.get_dest(), send.get_tag(), comm_,
                  &(this->request_[count_request_++]));
      }
    }
  }
};

// Dumps each rank's communication table to a debug file.
template <int Components>
void write_comm(LBMGhostManager<Components>& ghost_manager) {
  auto& comms = ghost_manager.data_;
  const size_t number_of_comms = comms.size();
  int mpi_rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);

  std::string basename = "HippoLBMDebugCommManager";
  if (mpi_rank == 0) {
    std::filesystem::create_directories(basename);
  }
  MPI_Barrier(MPI_COMM_WORLD);

  std::stringstream ss;

  ss << "Rank " << std::to_string(mpi_rank) << std::endl;

  for (size_t comm_id = 0; comm_id < number_of_comms; comm_id++) {
    auto& [send, recv] = comms[comm_id];
    ss << "[Send] to:   " << send.get_dest() << " tag: " << send.get_tag() << " size: " << send.get_size() << std::endl;
    ss << "[Recv] from: " << recv.get_dest() << " tag: " << recv.get_tag() << " size: " << recv.get_size() << std::endl;
  }

  std::string filename = basename + "/proc_" + std::to_string(mpi_rank) + ".txt";
  std::ofstream file(filename);
  file << ss.rdbuf();
}
}  // namespace hippoLBM
