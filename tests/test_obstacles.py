import numpy as np
import pytest

from simulation.obstacles import CircularObstacle


@pytest.fixture
def hole():
    return CircularObstacle(center=[3, 4], radius=1.0)


def test_initialization(hole):
    np.testing.assert_allclose(hole.center, [3, 4])
    assert hole.radius == 1.0


def test_signed_distance_outside(hole):
    assert hole.signed_distance([5, 4]) == pytest.approx(1.0)


def test_signed_distance_inside(hole):
    assert hole.signed_distance([3.5, 4]) == pytest.approx(-0.5)


def test_signed_distance_boundary(hole):
    assert hole.signed_distance([4, 4]) == pytest.approx(0.0)


def test_signed_distance_center(hole):
    assert hole.signed_distance([3, 4]) == pytest.approx(-1.0)


def test_signed_distance_diagonal(hole):
    assert hole.signed_distance([6, 8]) == pytest.approx(4.0)


def test_clearance(hole):
    assert hole.clearance([5, 4], radius=0.5) == pytest.approx(0.5)


def test_negative_clearance(hole):
    assert hole.clearance([4.2, 4], radius=0.5) == pytest.approx(-0.3)


def test_collision(hole):
    assert hole.collides([4.2, 4], radius=0.5)


def test_no_collision(hole):
    assert not hole.collides([5, 4], radius=0.5)


def test_tangency(hole):
    assert not hole.collides([4.5, 4], radius=0.5)


def test_collision_at_center(hole):
    assert hole.collides([3, 4], radius=0.5)


def test_point_collision(hole):
    assert hole.collides([3.5, 4])
    assert not hole.collides([4.5, 4])