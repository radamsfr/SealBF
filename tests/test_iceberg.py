import numpy as np
import pytest

from simulation.iceberg import Iceberg


@pytest.fixture
def square():
    return Iceberg([
        [0, 0],
        [10, 0],
        [10, 10],
        [0, 10]
    ])


@pytest.fixture
def triangle():
    return Iceberg([
        [0, 0],
        [4, 0],
        [0, 3]
    ])


def test_inward_normals(square):
    expected = np.array([
        [0, 1],
        [-1, 0],
        [0, -1],
        [1, 0]
    ])

    np.testing.assert_allclose(square.normals, expected)


def test_unit_normals(triangle):
    lengths = np.linalg.norm(triangle.normals, axis=1)

    np.testing.assert_allclose(lengths, np.ones(3))


def test_perpendicular_normals(triangle):
    edges = np.roll(triangle.vertices, -1, axis=0) - triangle.vertices

    dot_products = np.sum(edges * triangle.normals, axis=1)

    np.testing.assert_allclose(dot_products, 0.0, atol=1e-12)


def test_signed_distances_inside(square):
    distances = square.signed_distances([3, 4])

    np.testing.assert_allclose(distances, [4, 7, 6, 3])


def test_signed_distances_outside(square):
    distances = square.signed_distances([-2, 4])

    np.testing.assert_allclose(distances, [4, 12, 6, -2])


def test_signed_distances_shape(square):
    distances = square.signed_distances([3, 4])

    assert distances.shape == (4,)


def test_contains_point(square):
    assert square.contains([5, 5])


def test_contains_boundary(square):
    assert square.contains([0, 5])


def test_contains_outside(square):
    assert not square.contains([-1, 5])


def test_contains_seal(square):
    assert square.contains([1, 5], radius=0.5)


def test_seal_touching_boundary(square):
    assert square.contains([0.5, 5], radius=0.5)


def test_seal_crossing_boundary(square):
    assert not square.contains([0.2, 5], radius=0.5)


def test_seal_near_corner(square):
    assert square.contains([0.5, 0.5], radius=0.5)
    assert not square.contains([0.5, 0.4], radius=0.5)


def test_diagonal_edge(triangle):
    distances = triangle.signed_distances([1, 1])

    np.testing.assert_allclose(distances, [1, 1, 1])


def test_triangle_contains(triangle):
    assert triangle.contains([1, 1], radius=0.9)
    assert not triangle.contains([1, 1], radius=1.1)