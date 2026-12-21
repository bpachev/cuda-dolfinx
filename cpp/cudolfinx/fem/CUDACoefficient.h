// Copyright (C) 2024 Benjamin Pachev, James D. Trotter
//
// This file is part of cuDOLFINX
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once

#include <cstdint>
#include <cudolfinx/common/CUDA.h>
#include <cudolfinx/fem/CUDADofMap.h>
#include <dolfinx/fem/Function.h>
#include <dolfinx/fem/interpolate.h>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>
#include <cudolfinx/fem/CUDAInterpolate.h>
#include <basix/interpolation.h>
#include <array>
#include <cstddef>

namespace dolfinx::fem
{
/// @brief a wrapper around a Function
template <dolfinx::scalar T,
          std::floating_point U = dolfinx::scalar_value_t<T>>
class CUDACoefficient
{
public:
  
  /// @brief Construct a new CUDACoefficient
  CUDACoefficient(std::shared_ptr<const Function<T, U>> f)
  {
    _f = f;
    _x = f->x();
    _values.assign(_x->array().begin(), _x->array().end());
    _dvalues_size = _x->bs() * (_x->index_map()->size_local()+_x->index_map()->num_ghosts()) * sizeof(T);
    CUDA::safeMemAlloc(&_dvalues, _dvalues_size);
    copy_host_values_to_device();

    // Count total no. of cells
    auto mesh = f->function_space()->mesh();
    auto map = mesh->topology()->index_map(mesh->topology()->dim());
    _num_cells = map->size_local() + map->num_ghosts();

    const int bs = _f->function_space()->dofmap()->bs();
    // Create global-to-cell DOF map used for interpolation
    _M = CUDA::create_interpolation_map(*_f);
    CUDA::safeMemAlloc(&_dM, _M.size()*sizeof(int));
    CUDA::safeMemcpyHtoD(_dM, (void*)(_M.data()), _M.size()*sizeof(int));
  }

  // Owns device memory, so copying would double free it
  CUDACoefficient(const CUDACoefficient&) = delete;
  CUDACoefficient& operator=(const CUDACoefficient&) = delete;

  /// Copy to device, allocating GPU memory if required
  void copy_host_values_to_device()
  {
    CUDA::safeMemcpyHtoD(_dvalues, (void*)(_x->array().data()), _dvalues_size);
  }

  void copy_device_values_to_host()
  {
    CUDA::safeMemcpyDtoH((void*)_values.data(), _dvalues, _dvalues_size);
  }

  /// @brief Interpolate from CUDACoefficient `d_g` associated with the same mesh over all cells.
  /// This updates the device coefficient vector of this object and, if
  /// `copy_to_host` is true, the host coefficient vector (not the host-side Function).
  ///
  /// The interpolation matrix and scratch buffers are kept between calls, so
  /// repeated interpolation from the same element allocates nothing.
  ///
  /// @pre Both functions must share the same mesh and reference map, and
  /// neither element may need DOF transformations (e.g. N1curl, RT).
  /// @param[in] d_g Coefficient to interpolate from
  /// @param[in] copy_to_host Copy the result to the host vector returned by values().
  /// If false, the call returns without waiting for the device; use
  /// copy_device_values_to_host() before reading values().
  /// @param[in] kernel Kernel to use (see CUDA::InterpolationKernel)
  void interpolate(const CUDACoefficient<T, U>& d_g, bool copy_to_host = true,
                   CUDA::InterpolationKernel kernel = CUDA::InterpolationKernel::gemm)
  {
    auto element0 = d_g.host_function()->function_space()->element();
    assert(element0);
    auto element1 = _f->function_space()->element();

    if (d_g.host_function()->function_space()->mesh() != _f->function_space()->mesh()) {
      throw std::runtime_error("Functions must be defined on the same mesh.");
    }

    if (element0->map_type() != element1->map_type()) {
      throw std::runtime_error("Functions must share the same reference element mapping.");
    }

    if (element0->needs_dof_transformations() || element1->needs_dof_transformations()) {
      throw std::runtime_error(
          "Interpolation between elements that need DOF transformations "
          "(e.g. N1curl, RT) is not supported on the GPU.");
    }

    if (d_g.host_function()->function_space()->dofmap()->bs() !=
        _f->function_space()->dofmap()->bs()) {
      throw std::runtime_error("Functions must have the same block size.");
    }

    // Device-side cofficient vector of g
    CUdeviceptr _dvalues_g = d_g.device_values();

    // Create interpolation operator IM, mapping g to f, unless cached for this element
    if (!_im_element || !(*_im_element == *element0)) {
      auto [IM, im_shape] = basix::compute_interpolation_operator<T>(element0->basix_element(), element1->basix_element());
      // Transpose, used by the block kernel
      std::vector<T> IMt(IM.size());
      for (std::size_t i = 0; i < im_shape[0]; i++)
        for (std::size_t j = 0; j < im_shape[1]; j++)
          IMt[j * im_shape[0] + i] = IM[i * im_shape[1] + j];
      reserve_scratch(_dIM, _dIM_size, IM.size() * sizeof(T));
      reserve_scratch(_dIMt, _dIMt_size, IMt.size() * sizeof(T));
      CUDA::safeMemcpyHtoD(_dIM, (void*)(IM.data()), IM.size()*sizeof(T));
      CUDA::safeMemcpyHtoD(_dIMt, (void*)(IMt.data()), IMt.size()*sizeof(T));
      _im_shape = im_shape;
      _im_element = element0;
    }

    const int bs = _f->function_space()->dofmap()->bs();
    const std::size_t ncols = _num_cells * bs;
    const int n1 = _im_shape[0];
    const int n0 = _im_shape[1];

    if (kernel == CUDA::InterpolationKernel::legacy) {
      reserve_scratch(_dX0, _dX0_size, _im_shape[1] * ncols * sizeof(T));
      reserve_scratch(_dX1, _dX1_size, _im_shape[0] * ncols * sizeof(T));
      CUDA::interpolate_same_map<T>(_dvalues, _dvalues_g, _im_shape, _num_cells, bs, _dIM, _dM,
                                    d_g.device_dof_matrix(), _dX0, _dX1);
    } else if (kernel == CUDA::InterpolationKernel::gemm) {
      reserve_scratch(_dX0, _dX0_size, _im_shape[1] * ncols * sizeof(T));
      reserve_scratch(_dX1, _dX1_size, _im_shape[0] * ncols * sizeof(T));
      CUDA::d_interpolate_gemm<T>((T*)_dvalues, (const T*)_dvalues_g, n1, n0, ncols,
                                  (const T*)_dIMt, (const int*)device_write_map_cell_major(),
                                  (const int*)d_g.device_dof_matrix_cell_major(), (T*)_dX0,
                                  (T*)_dX1);
    }

    if (copy_to_host)
      copy_device_values_to_host();
  }

  /// Return a copy of host-side coefficient vector
  std::vector<T> values() const
  {
    return _values;
  }

  /// Get pointer to vector data on device
  CUdeviceptr device_values() const
  {
    return _dvalues;
  }

  /// Get pointer to the underlying Function
  std::shared_ptr<const dolfinx::fem::Function<T,U>> host_function() const
  {
    return _f;
  }

  CUdeviceptr device_dof_matrix() const
  {
    return _dM;
  }

  /// Device-side write map: the DOF map with every DOF kept in one entry only
  /// and the other entries set to -1, so that each DOF is written once.
  /// Built on first use.
  CUdeviceptr device_write_map()
  {
    if (!_dW) {
      std::vector<std::int32_t> W(_M);
      keep_first_occurrence(W);
      copy_map_to_device(_dW, W);
    }
    return _dW;
  }

  /// Device-side DOF map in cell-major order: entry col * n + j is local DOF j of column col
  /// (the transpose of device_dof_matrix()). Built on first use.
  CUdeviceptr device_dof_matrix_cell_major() const
  {
    if (!_dMc)
      copy_map_to_device(_dMc, cell_major_map());
    return _dMc;
  }

  /// Device-side write map (see device_write_map()) in cell-major order. Built on first use.
  CUdeviceptr device_write_map_cell_major()
  {
    if (!_dWc) {
      std::vector<std::int32_t> W = cell_major_map();
      keep_first_occurrence(W);
      copy_map_to_device(_dWc, W);
    }
    return _dWc;
  }

  ~CUDACoefficient() {
    if (_dvalues)
      cuMemFree(_dvalues);
    if (_dM)
        cuMemFree(_dM);
    if (_dIM)
      cuMemFree(_dIM);
    if (_dIMt)
      cuMemFree(_dIMt);
    if (_dW)
      cuMemFree(_dW);
    if (_dMc)
      cuMemFree(_dMc);
    if (_dWc)
      cuMemFree(_dWc);
    if (_dX0)
      cuMemFree(_dX0);
    if (_dX1)
      cuMemFree(_dX1);
  }

private:
  // Set every entry of a DOF map that repeats an earlier entry to -1
  void keep_first_occurrence(std::vector<std::int32_t>& W) const
  {
    std::vector<char> seen(_x->array().size(), 0);
    for (auto& dof : W) {
      if (seen[dof])
        dof = -1;
      else
        seen[dof] = 1;
    }
  }

  // Transpose of _M: _M[j * ncols + col] becomes entry col * n + j
  std::vector<std::int32_t> cell_major_map() const
  {
    const std::size_t ncols = _num_cells * _f->function_space()->dofmap()->bs();
    const std::size_t n = _M.size() / ncols;
    std::vector<std::int32_t> Mc(_M.size());
    for (std::size_t j = 0; j < n; j++)
      for (std::size_t col = 0; col < ncols; col++)
        Mc[col * n + j] = _M[j * ncols + col];
    return Mc;
  }

  static void copy_map_to_device(CUdeviceptr& ptr, const std::vector<std::int32_t>& M)
  {
    CUDA::safeMemAlloc(&ptr, M.size() * sizeof(std::int32_t));
    CUDA::safeMemcpyHtoD(ptr, (void*)(M.data()), M.size() * sizeof(std::int32_t));
  }

  // Make sure a device buffer holds at least `size` bytes, reallocating if needed
  static void reserve_scratch(CUdeviceptr& ptr, std::size_t& capacity, std::size_t size)
  {
    if (ptr && capacity >= size)
      return;
    if (ptr)
      cuMemFree(ptr);
    ptr = 0;
    CUDA::safeMemAlloc(&ptr, size);
    capacity = size;
  }

  // Host-side coefficient array. Any time _dvalues is updated, this is also updated.
  std::vector<T> _values;
  // Device-side coefficient array
  CUdeviceptr _dvalues = 0;
  // Size of coefficient array
  size_t _dvalues_size;
  // Pointer to host-side Function
  std::shared_ptr<const dolfinx::fem::Function<T, U>> _f;
  // Pointer to host-side coefficient vector
  std::shared_ptr<const dolfinx::la::Vector<T>> _x;

  // Total number of cells
  size_t _num_cells;

  // Interpolation maps
  std::vector<std::int32_t> _M;
  CUdeviceptr _dM = 0;

  // Cached interpolation matrix, valid for interpolation from _im_element
  std::shared_ptr<const FiniteElement<U>> _im_element;
  CUdeviceptr _dIM = 0;
  std::size_t _dIM_size = 0;
  std::array<std::size_t, 2> _im_shape = {0, 0};
  CUdeviceptr _dIMt = 0;
  std::size_t _dIMt_size = 0;

  // Write map (see device_write_map())
  CUdeviceptr _dW = 0;

  // Cell-major DOF and write maps, used by the gemm kernel. Built on first use; the DOF map is
  // also built when this coefficient is the (const) source of an interpolation.
  mutable CUdeviceptr _dMc = 0;
  CUdeviceptr _dWc = 0;

  // Scratch buffers for cell-wise values of the source and target functions
  CUdeviceptr _dX0 = 0;
  std::size_t _dX0_size = 0;
  CUdeviceptr _dX1 = 0;
  std::size_t _dX1_size = 0;
};

template class dolfinx::fem::CUDACoefficient<double>;
}
