# Copyright (C) 2026 Chayanon Wichitrnithed
#
# This file is part of cuDOLFINX
#
# SPDX-License-Identifier:    LGPL-3.0-or-later

from mpi4py import MPI

import numpy as np
import pytest

import basix
import basix.ufl
import cudolfinx as cufem
from dolfinx import fem, mesh

KERNELS = ["gemm", "legacy"]


def scalar_expr(x):
    return 1 + 0.1 * x[0] ** 2 + 0.2 * x[1] ** 2 + 0.3 * x[2] * x[0]


def vector_expr(x):
    return np.vstack([1 + x[1], x[2] * x[0], x[0] ** 2])


def make_mesh(cell_type, n=4, dtype=np.float64):
    return mesh.create_unit_cube(MPI.COMM_WORLD, n, n, n, cell_type, dtype=dtype)


def check_interpolation(V_to, V_from, expr, rtol=1e-12, atol=1e-12):
    """Interpolate on GPU and compare with DOLFINx interpolation on the host."""
    u_from = fem.Function(V_from, dtype=V_from.mesh.geometry.x.dtype)
    u_from.interpolate(expr)
    u_ref = fem.Function(V_to, dtype=u_from.dtype)
    u_ref.interpolate(u_from)

    coeff_from = cufem.Coefficient(u_from)
    for kernel in KERNELS:
        coeff = cufem.Coefficient(fem.Function(V_to, dtype=u_from.dtype))
        coeff.interpolate(coeff_from, kernel=kernel)

        assert np.allclose(coeff.values(), u_ref.x.array, rtol=rtol, atol=atol), kernel


@pytest.mark.parametrize(
    "cell_type, element_to, element_from",
    [
        (mesh.CellType.tetrahedron, ("Lagrange", 1), ("Lagrange", 3)),
        (mesh.CellType.tetrahedron, ("Lagrange", 3), ("Lagrange", 1)),
        (mesh.CellType.tetrahedron, ("Lagrange", 4), ("Lagrange", 5)),
        (mesh.CellType.hexahedron, ("Lagrange", 2), ("Lagrange", 5)),
        (mesh.CellType.hexahedron, ("Lagrange", 4), ("Lagrange", 2)),
        (mesh.CellType.tetrahedron, ("DG", 2), ("DG", 3)),
    ],
)
def test_scalar(cell_type, element_to, element_from):
    domain = make_mesh(cell_type)
    V_to = fem.functionspace(domain, element_to)
    V_from = fem.functionspace(domain, element_from)
    check_interpolation(V_to, V_from, scalar_expr)


@pytest.mark.parametrize("cell_type", [mesh.CellType.tetrahedron, mesh.CellType.hexahedron])
def test_vector(cell_type):
    domain = make_mesh(cell_type)
    V_to = fem.functionspace(domain, ("Lagrange", 1, (3,)))
    V_from = fem.functionspace(domain, ("Lagrange", 2, (3,)))
    check_interpolation(V_to, V_from, vector_expr)


def test_lagrange_variant():
    """Interpolate between two Lagrange variants of the same degree."""
    domain = make_mesh(mesh.CellType.hexahedron)
    gll = basix.LagrangeVariant.gll_warped
    V_to = fem.functionspace(domain, basix.ufl.element("Lagrange", "hexahedron", 4, gll))
    V_from = fem.functionspace(domain, ("Lagrange", 4))
    check_interpolation(V_to, V_from, scalar_expr)


def test_float32():
    domain = make_mesh(mesh.CellType.tetrahedron, dtype=np.float32)
    V_to = fem.functionspace(domain, ("Lagrange", 1))
    V_from = fem.functionspace(domain, ("Lagrange", 2))
    check_interpolation(V_to, V_from, scalar_expr, rtol=1e-5, atol=1e-5)


def test_repeated_and_changed_source():
    """Repeated calls reuse cached data; a new source element must replace it."""
    domain = make_mesh(mesh.CellType.tetrahedron)
    V_to = fem.functionspace(domain, ("Lagrange", 2))
    coeff = cufem.Coefficient(fem.Function(V_to))
    u_ref = fem.Function(V_to)

    for degree, scale in [(3, 1.0), (3, 2.0), (1, 3.0), (3, 4.0)]:
        u_from = fem.Function(fem.functionspace(domain, ("Lagrange", degree)))
        u_from.interpolate(lambda x, s=scale: s * scalar_expr(x))
        u_ref.interpolate(u_from)
        coeff.interpolate(cufem.Coefficient(u_from))
        assert np.allclose(coeff.values(), u_ref.x.array, rtol=1e-12, atol=1e-12)


def test_no_copy_to_host():
    domain = make_mesh(mesh.CellType.hexahedron)
    V_to = fem.functionspace(domain, ("Lagrange", 1))
    u_from = fem.Function(fem.functionspace(domain, ("Lagrange", 2)))
    u_from.interpolate(scalar_expr)
    u_ref = fem.Function(V_to)
    u_ref.interpolate(u_from)

    coeff = cufem.Coefficient(fem.Function(V_to))
    coeff.interpolate(cufem.Coefficient(u_from), copy_to_host=False)
    assert np.allclose(coeff.values(), 0.0)
    coeff.to_host()
    assert np.allclose(coeff.values(), u_ref.x.array, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("family", ["N1curl", "RT"])
def test_dof_transformations_rejected(family):
    """Elements that need DOF transformations would give wrong results, so must raise."""
    domain = make_mesh(mesh.CellType.tetrahedron, n=2)
    u_to = fem.Function(fem.functionspace(domain, (family, 1)))
    u_from = fem.Function(fem.functionspace(domain, (family, 2)))
    with pytest.raises(RuntimeError, match="DOF transformations"):
        cufem.Coefficient(u_to).interpolate(cufem.Coefficient(u_from))


def test_different_mesh_rejected():
    u_to = fem.Function(fem.functionspace(make_mesh(mesh.CellType.tetrahedron), ("Lagrange", 1)))
    u_from = fem.Function(fem.functionspace(make_mesh(mesh.CellType.tetrahedron), ("Lagrange", 2)))
    with pytest.raises(RuntimeError, match="same mesh"):
        cufem.Coefficient(u_to).interpolate(cufem.Coefficient(u_from))


@pytest.mark.parametrize("kernel", ["gemm"])
def test_fused_deterministic(kernel):
    """The gemm kernel write each DOF once, so repeated results are bitwise equal."""
    domain = make_mesh(mesh.CellType.hexahedron, n=6)
    u_from = fem.Function(fem.functionspace(domain, ("Lagrange", 3)))
    u_from.interpolate(scalar_expr)
    coeff_from = cufem.Coefficient(u_from)
    coeff = cufem.Coefficient(fem.Function(fem.functionspace(domain, ("Lagrange", 2))))
    coeff.interpolate(coeff_from, kernel=kernel)
    first = coeff.values()
    for _ in range(5):
        coeff.interpolate(coeff_from, kernel=kernel)
        assert np.array_equal(coeff.values(), first)


def test_unknown_kernel_rejected():
    domain = make_mesh(mesh.CellType.tetrahedron, n=2)
    u_to = fem.Function(fem.functionspace(domain, ("Lagrange", 1)))
    u_from = fem.Function(fem.functionspace(domain, ("Lagrange", 2)))
    with pytest.raises(ValueError, match="Unknown interpolation kernel"):
        cufem.Coefficient(u_to).interpolate(cufem.Coefficient(u_from), kernel="fast")
