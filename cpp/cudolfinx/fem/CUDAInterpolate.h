#pragma once

#include <cstddef>
#include <cstdint>
#include <dolfinx/fem/FiniteElement.h>
#include <dolfinx/fem/Function.h>
#include <dolfinx/mesh/Geometry.h>
#include <dolfinx/fem/interpolate.h>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

namespace dolfinx::CUDA {

/// Kernel used for same-map interpolation.
enum class InterpolationKernel {
  legacy,    ///< separate gather, matrix product and scatter kernels
  gemm       ///< cell-major gather, cuBLAS matrix product, scatter writing each DOF once
};

/// Same-map interpolation on device: cell-major gather, cuBLAS GEMM, scatter.
///
/// @param[out] u1 Device-side coefficient array to interpolate into
/// @param[in] u0 Device-side coefficient array to interpolate from
/// @param[in] n1 No. of DOF per element of u1 (excluding block size)
/// @param[in] n0 No. of DOF per element of u0 (excluding block size)
/// @param[in] ncols No. of cells times block size
/// @param[in] At Transpose of the interpolation matrix, n0 x n1, row-major
/// @param[in] W1c Write map of u1 (see d_interpolate_fused), cell-major: n1 x ncols, column-major
/// @param[in] M0c DOF map of u0, cell-major: n0 x ncols, column-major
/// @param[in] X0 Device-side scratch array of n0 x ncols entries
/// @param[in] X1 Device-side scratch array of n1 x ncols entries
template<std::floating_point T>
void d_interpolate_gemm(T* u1, const T* u0, int n1, int n0, std::size_t ncols, const T* At,
                        const int* W1c, const int* M0c, T* X0, T* X1);

template<std::floating_point T>
void d_interpolate_same_map(T* u1,
                            T* u0,
                            int n1,
                            int n0, std::size_t C, int bs,
                            T* i_m, int* M1, int* M0,
                            T* X0, T* X1);

/// Same-map interpolation on device.
///
/// @param[out] u1 Pointer to device-side coefficient array that will be updated
/// by the interpolation.
/// @param[in] u0 Pointer to device-side coefficient array to be interpolated FROM
/// @param[in] im_shape Shape of interpolation array
/// @param[in] num_cells No. of cells in the mesh
/// @param[in] bs Element block size
/// @param[in] i_m Pointer to device-side interpolation matrix with dim n1 x n0
/// @param[in] M1 Pointer to device-side DOF map for u1
/// @param[in] M0 Pointer to device-side DOF map for u0
/// @param[in] X0 Device-side scratch array of im_shape[1] x num_cells x bs entries
/// @param[in] X1 Device-side scratch array of im_shape[0] x num_cells x bs entries
template<std::floating_point T>
void interpolate_same_map(
                          CUdeviceptr ux1,
                          CUdeviceptr ux0,
                          std::array<std::size_t, 2> im_shape,
                          std::size_t num_cells,
                          std::size_t bs,
                          CUdeviceptr i_m,
                          CUdeviceptr M1,
                          CUdeviceptr M0,
                          CUdeviceptr X0,
                          CUdeviceptr X1) {


  const std::size_t n1 = im_shape[0];
  const std::size_t n0 = im_shape[1];

  d_interpolate_same_map<T>((T*)ux1, (T*)ux0, n1, n0, num_cells, bs, (T*)i_m, (int*)M1, (int*)M0,
                            (T*)X0, (T*)X1);
}

/// @brief Create a global-to-cells DOF map for a given Function object.
/// 
/// @returns Map for Function u, of size dof_per_elem x (num_cells x block_size).
/// M[i,c] contains the index of the
/// global DOF that is mapped to the ith local DOF in cell `c`, in the reference ordering. 
/// @param[in] u Function object
template <dolfinx::scalar T, std::floating_point U>
std::vector<std::int32_t> create_interpolation_map(const dolfinx::fem::Function<T, U> &u) {

  auto V = u.function_space();
  auto mesh = V->mesh();
  auto element = V->element();

  const int tdim = mesh->topology()->dim();
  auto map = mesh->topology()->index_map(tdim);

  std::vector<std::int32_t> cells(map->size_local() + map->num_ghosts(), 0);
  std::iota(cells.begin(), cells.end(), 0);

  std::span<const std::uint32_t> cell_info;
  if (element->needs_dof_transformations())
  {
    mesh->topology_mutable()->create_entity_permutations();
    cell_info = std::span(mesh->topology()->get_cell_permutation_info());
  }

  auto dofmap = V->dofmap();

  // Get block sizes and dof transformation operators
  const int bs = dofmap->bs();
  auto apply_dof_transformation = element->template dof_transformation_fn<std::int32_t>(
      dolfinx::fem::doftransform::transpose, false);

  std::size_t n = element->space_dimension(); // this is dof x block size
  std::size_t dofsize = n / bs;
  std::vector<std::int32_t> local_dofs(dofsize * bs); // base dof count, including blocking
  std::vector<std::int32_t> M(cells.size() * dofsize * bs);

  for (std::size_t c = 0; c < cells.size(); c++) {
    // Pack and transform cell dofs to reference ordering
    std::span<const std::int32_t> D = dofmap->cell_dofs(cells[c]); // D.size() is base DOF count
    // local_dofs0 = [ 0, .. 0, 1, .., 1, ..., k-1 ]
    //                ---bs---, ---bs---, ...
    for (std::size_t i = 0; i < D.size(); i++) {
      for (int k = 0; k < bs; k++) {
        local_dofs[i*bs + k] = i;
      }
    }

    // Permute the local block dof vector
    apply_dof_transformation(local_dofs, cell_info, cells[c], 1);

    for (std::size_t i = 0; i < dofsize; i++) {
      for (int k = 0; k < bs; k++) {
        M[i * cells.size()*bs + c + k*cells.size() ] = bs*D[local_dofs[i*bs]] + k;
      }
    }
  }
  return M;
}
}
