#include <cuda.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <climits>
#include <cstddef>
#include <vector>
#include <array>
#include <concepts>
#include <stdexcept>
#include <string>
#include <algorithm>

namespace {
// Assign A with entries of B as specified in M.
// A and M are of size n.
template<std::floating_point T>
__global__ void _mask_right(T* A, const T* B, const int* M, std::size_t n) {
    std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        A[i] = B[M[i]];
    }
}

// Write each entry B[i] to the location M[i] in A.
// B and M are of size n.
template<std::floating_point T>
__global__ void _mask_left(T* A, const T* B, const int* M, std::size_t n) {
    std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        A[M[i]] = B[i];
    }
}

// Compute C = AB
// A is m x k, B is k x n, C is m x n
template<std::floating_point T>
__global__ void _matmul(T* C, const T* A, const T* B, int m, int k, std::size_t n) {

    std::size_t row = static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    std::size_t col = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    if ((row < static_cast<std::size_t>(m)) && (col < n)) {
        T s = 0;
        for (int kk = 0; kk < k; kk++) {
            s += A[row*k + kk] * B[kk*n + col];
        }
        C[row*n + col] = s;
    }
}

}
namespace {
void check_launch(const char* kernel) {
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("Launch of ") + kernel + " failed: " +
                                 cudaGetErrorString(err));
    }
}
}

namespace dolfinx::CUDA {

/// Same-map interpolation kernel.
///
/// @param[out] u1 Pointer to device-side coefficient array that will be updated
/// by the interpolation.
/// @param[in] u0 Pointer to device-side coefficient array to be interpolated FROM
/// @param[in] n1 No. of DOF per element of Function to interpolate INTO
/// @param[in] n0 No. of DOF per element of Function to interpolate FROM
/// @param[in] C No. of cells in the mesh
/// @param[in] bs Element block size
/// @param[in] i_m Pointer to device-side interpolation matrix with dim n1 x n0
/// @param[in] M1 Pointer to device-side DOF map for u1
/// @param[in] M0 Pointer to device-side DOF map for u0
/// @param[in] X0 Device-side scratch array of size n0 x C x bs
/// @param[in] X1 Device-side scratch array of size n1 x C x bs
template<std::floating_point T>
void d_interpolate_same_map(T* u1,
                            T* u0,
                            int n1,
                            int n0, std::size_t C,
                            int bs,
                            T* i_m, int* M1, int* M0,
                            T* X0, T* X1) {

    const std::size_t ncols = C * bs;
    const std::size_t size0 = ncols * n0;
    const std::size_t size1 = ncols * n1;

    const int numThreads = 128;
    _mask_right<<<size0 / numThreads + 1, numThreads>>>(X0, u0, M0, size0);
    check_launch("_mask_right");

    const int matSize = 16;
    dim3 dimGrid(ncols / matSize + 1, n1 / matSize + 1, 1);
    dim3 dimBlock(matSize, matSize, 1);
    _matmul<<<dimGrid, dimBlock>>>(X1, i_m, X0, n1, n0, ncols);
    check_launch("_matmul");

    _mask_left<<<size1 / numThreads + 1, numThreads>>>(u1, X1, M1, size1);
    check_launch("_mask_left");
}

    template void d_interpolate_same_map<double>(double*, double*, int, int, std::size_t, int, double*, int*, int*, double*, double*);
    template void d_interpolate_same_map<float>(float*, float*, int, int, std::size_t, int, float*, int*, int*, float*, float*);
}


namespace dolfinx::CUDA {

// Same-map interpolation through cuBLAS.
//
// The scratch arrays are cell-major: X0[col * n0 + j] holds local DOF j of column col, so X0 is
// the column-major n0 x ncols matrix of source values and one GEMM gives X1 = A X0. The gather
// and scatter use cell-major DOF maps (M0c[col * n0 + j], W1c[col * n1 + i]), so neighbouring
// threads read neighbouring local DOFs of one cell, which DOLFINx numbers mostly contiguously.

// Write each entry B[i] to the location M[i] in A, skipping entries with M[i] < 0.
// B and M are of size n.
template<std::floating_point T>
__global__ void _mask_left_owned(T* A, const T* B, const int* M, std::size_t n) {
    std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const int dof = M[i];
        if (dof >= 0)
            A[dof] = B[i];
    }
}
}

namespace {
void check_cublas(cublasStatus_t status, const char* call) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(call) + " failed: " + cublasGetStatusString(status));
    }
}

// cuBLAS handle on the current device, created on first use. It is never destroyed: at exit,
// a static destructor could run after the CUDA context is gone.
cublasHandle_t cublas_handle() {
    static cublasHandle_t handle = [] {
        cublasHandle_t h;
        check_cublas(cublasCreate(&h), "cublasCreate");
        return h;
    }();
    return handle;
}

// C = A B for column-major A (m x k), B (k x n) and C (m x n)
cublasStatus_t gemm(int m, int n, int k, const double* A, const double* B, double* C) {
    const double one = 1, zero = 0;
    return cublasDgemm(cublas_handle(), CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &one, A, m, B, k,
                       &zero, C, m);
}

cublasStatus_t gemm(int m, int n, int k, const float* A, const float* B, float* C) {
    const float one = 1, zero = 0;
    return cublasSgemm(cublas_handle(), CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &one, A, m, B, k,
                       &zero, C, m);
}
}

namespace dolfinx::CUDA {

template<std::floating_point T>
void d_interpolate_gemm(T* u1, const T* u0, int n1, int n0, std::size_t ncols, const T* At,
                        const int* W1c, const int* M0c, T* X0, T* X1) {
    if (ncols > static_cast<std::size_t>(INT_MAX))
        throw std::runtime_error("Too many cells for the gemm interpolation kernel.");

    const int numThreads = 256;
    const std::size_t size0 = ncols * n0;
    const std::size_t size1 = ncols * n1;

    _mask_right<<<(size0 + numThreads - 1) / numThreads, numThreads>>>(X0, u0, M0c, size0);
    check_launch("_mask_right");

    // At (n0 x n1, row-major) is A (n1 x n0) in column-major order
    check_cublas(gemm(n1, static_cast<int>(ncols), n0, At, X0, X1), "cuBLAS gemm");

    _mask_left_owned<<<(size1 + numThreads - 1) / numThreads, numThreads>>>(u1, X1, W1c, size1);
    check_launch("_mask_left_owned");
}

    template void d_interpolate_gemm<double>(double*, const double*, int, int, std::size_t, const double*, const int*, const int*, double*, double*);
    template void d_interpolate_gemm<float>(float*, const float*, int, int, std::size_t, const float*, const int*, const int*, float*, float*);
}
