# Copyright (C) 2026 Chayanon Wichitrnithed, Benjamin Pachev
#
# This file is part of cuDOLFINX
#
# SPDX-License-Identifier:    LGPL-3.0-or-later
"""Wrapper for Function."""

from __future__ import annotations

import numpy as np

from cudolfinx import cpp as _cucpp
from cudolfinx.context import get_cuda_context
from dolfinx.fem.function import Function


class Coefficient:
    """CUDA wrapper class for dolfinx.fem.Function."""
    def __init__(self,
                 f: Function):
        """Initialize with a given dolfinx Function f.

        Creates a copy of the global DOF vector on both host and device.
        """
        self._ctx = get_cuda_context()

        def functiontype(dtype):
            if np.issubdtype(dtype, np.float32):
                return _cucpp.fem.CUDACoefficient_float32
            elif np.issubdtype(dtype, np.float64):
                return _cucpp.fem.CUDACoefficient_float64
            else:
                raise NotImplementedError(f"Cannot instantiate Coefficient of type {dtype}.")

        self._cpp_object = functiontype(f.dtype)(f._cpp_object)

    def interpolate(self,
                    coeff0: Coefficient,
                    copy_to_host: bool = True,
                    kernel: str = "gemm"):
        """Interpolate from another Coefficient object.

        Both must share the same mesh and mapping to reference element.
        Elements that need DOF transformations (e.g. N1curl, RT) are not supported.
        The interpolation matrix and device scratch memory are reused between calls.

        Args:
            coeff0: A Coefficient object to interpolate from.
            copy_to_host: Copy the result to the host, so that ``values()``
                returns it. If False, the call returns without waiting for the
                device; call ``to_host()`` before reading ``values()``.
            kernel: ``"gemm"`` (cell-major gather, cuBLAS
                matrix product, scatter), ``"legacy"`` (separate gather, matrix product and
                scatter kernels)
        """
        return self._cpp_object.interpolate(coeff0._cpp_object, copy_to_host, kernel)

    def to_host(self):
        """Copy the device DOF vector to the host, waiting for pending device work."""
        self._cpp_object.to_host()

    def values(self) -> np.ndarray:
        """Return a copy of the global DOF vector, as of the last copy to the host."""
        return self._cpp_object.values()
