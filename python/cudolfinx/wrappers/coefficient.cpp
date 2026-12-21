// Copyright (C) 2026 Chayanon Wichitrnithed
//
// This file is part of cuDOLFINX
//
// SPDX-License-Identifier:    LGPL-3.0-or-later

#include <memory>
#include <nanobind/nanobind.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/string.h>
#include <stdexcept>
#include <string>
#include <nanobind/ndarray.h>
#include <cudolfinx/fem/CUDACoefficient.h>


namespace nb = nanobind;

template <typename T, typename U>
void declare_cuda_coefficient(nb::module_& m, std::string type)
{
  std::string pyclass_name = std::string("CUDACoefficient_") + type;
  nb::class_<dolfinx::fem::CUDACoefficient<T,U>>(m, pyclass_name.c_str(), "Device side function")
  .def(nb::init<std::shared_ptr<const dolfinx::fem::Function<T,U>>>(),
  "Create device side function from a given dolfinx Function object.")
  .def("interpolate",
       [](dolfinx::fem::CUDACoefficient<T,U>& self,
          dolfinx::fem::CUDACoefficient<T,U>& d_g, bool copy_to_host, const std::string& kernel) {
         using K = dolfinx::CUDA::InterpolationKernel;
         K k;
         if (kernel == "legacy")
           k = K::legacy;
         else if (kernel == "gemm")
           k = K::gemm;
         else
           throw std::invalid_argument("Unknown interpolation kernel '" + kernel
                                       + "'; use 'gemm' or 'legacy'.");
         self.interpolate(d_g, copy_to_host, k);
       },
       nb::arg("d_g"), nb::arg("copy_to_host") = true, nb::arg("kernel") = "gemm",
       "Interpolate from another Function with the same reference element mapping defined on the same mesh.")
  .def("to_host", &dolfinx::fem::CUDACoefficient<T,U>::copy_device_values_to_host,
       "Copy the device coefficient vector to the host, waiting for pending device work.")
  .def("values",
       [](dolfinx::fem::CUDACoefficient<T,U>& self) {
         auto v = self.values();
         return nb::ndarray<T, nb::numpy, nb::c_contig>(v.data(), {v.size()}).cast();
       },
       "Return a copy of the coefficient vector.");
}

namespace cudolfinx_wrappers
{
void coefficient(nb::module_& m) {
    declare_cuda_coefficient<double,double>(m, "float64");
    declare_cuda_coefficient<float,float>(m, "float32");
}
}
