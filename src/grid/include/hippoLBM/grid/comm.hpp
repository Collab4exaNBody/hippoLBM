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

#include <onika/cuda/cuda_context.h>
#include <onika/cuda/cuda_error.h>
#include <onika/cuda/stl_adaptors.h>

#include <hippoLBM/core/box3d.hpp>
#include <vector>

namespace hippoLBM {

#if defined(ONIKA_CUDA_VERSION) || defined(ONIKA_HIP_VERSION)
// RAII buffer in plain device memory (cudaMalloc/cudaFree), not Unified Memory: avoids page
// migration and is what CUDA-aware MPI handles best via GPUDirect RDMA. Not host-dereferenceable
// (see the gpu_enabled check in ghost_manager.hpp).
template <typename T>
struct CudaDeviceBuffer {
  T* ptr_ = nullptr;
  size_t size_ = 0;

  CudaDeviceBuffer() = default;
  CudaDeviceBuffer(const CudaDeviceBuffer& other) { copy_from(other); }
  CudaDeviceBuffer(CudaDeviceBuffer&& other) noexcept : ptr_(other.ptr_), size_(other.size_) {
    other.ptr_ = nullptr;
    other.size_ = 0;
  }
  CudaDeviceBuffer& operator=(const CudaDeviceBuffer& other) {
    if (this != &other) copy_from(other);
    return *this;
  }
  CudaDeviceBuffer& operator=(CudaDeviceBuffer&& other) noexcept {
    if (this != &other) {
      free_();
      ptr_ = other.ptr_;
      size_ = other.size_;
      other.ptr_ = nullptr;
      other.size_ = 0;
    }
    return *this;
  }
  ~CudaDeviceBuffer() { free_(); }

  void resize(size_t n) {
    if (n == size_) return;
    free_();
    size_ = n;
    if (size_ > 0) {
      ONIKA_CU_CHECK_ERRORS(ONIKA_CU_MALLOC(&ptr_, sizeof(T) * size_));
    }
  }

  size_t size() const { return size_; }
  T* data() { return ptr_; }
  const T* data() const { return ptr_; }

 private:
  void copy_from(const CudaDeviceBuffer& other) {
    resize(other.size_);
    if (size_ > 0) {
      ONIKA_CU_CHECK_ERRORS(ONIKA_CU_MEMCPY(ptr_, other.ptr_, sizeof(T) * size_));
    }
  }

  void free_() {
    if (ptr_ != nullptr) {
      ONIKA_CU_CHECK_ERRORS(ONIKA_CU_FREE(ptr_));
      ptr_ = nullptr;
    }
    size_ = 0;
  }
};

template <typename T>
using vector_t = CudaDeviceBuffer<T>;
#else
// No GPU support compiled in: a plain std::vector is host memory, directly usable by MPI and by
// the OpenMP pack/unpack kernels, so there is no need for any CUDA-specific allocator here.
template <typename T>
using vector_t = std::vector<T>;
#endif

// A send or receive communication buffer with its destination/tag and the box it covers.
template <int Components>
struct LBMComm {
  int dest_;
  int tag_;
  Box3D box_;
  vector_t<double> data_;

  void debug_print_comm() {
    onika::lout << "Dest: " << dest_ << " Tag: " << tag_ << " Data Size: " << data_.size() << std::endl;
    onika::lout << "Box: " << std::endl;
    box_.print();
  }

  LBMComm(const int dest, const int tag, const Box3D& b) : dest_(dest), tag_(tag), box_(b), data_() {
    int size = b.number_of_points();
    allocate(size);
  }

  LBMComm() {}

  int get_size() { return static_cast<int>(data_.size()); }
  int get_dest() { return dest_; }
  int get_tag() { return tag_; }
  Box3D& get_box() { return box_; }
  double* get_data() { return data_.data(); }
  void allocate(int size) { data_.resize(size * Components); }
};

// A ghost cell exchange: the send buffer to a neighbor and the matching recv buffer from it.
template <int Components>
struct LBMGhostComm {
  LBMComm<Components> send_;
  LBMComm<Components> recv_;

  LBMGhostComm() {}
  LBMGhostComm(LBMComm<Components>& s, LBMComm<Components>& r) : send_(s), recv_(r) {}

  // used for debugging
  void debug_print_comm() {
    onika::lout << " Ghost Comm[Send]" << std::endl;
    send_.debug_print_comm();
    onika::lout << " Ghost Comm[Recv]" << std::endl;
    recv_.debug_print_comm();
  }
};
}  // namespace hippoLBM
