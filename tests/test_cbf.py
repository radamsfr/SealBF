import numpy as np
import pytest

from control.cbf import BarrierConstraints
from simulation.iceberg import Iceberg
from simulation.seal import Seal


@pytest.fixture
def iceberg():
    return Iceberg([
        [0, 0],
        [10, 0],
        [10, 10],
        [0, 10]
    ])


@pytest.fixture
def cbf():
    return BarrierConstraints(
        lambda1=2.0,
        lambda2=2.0,
        margin=0.1
    )


def test_constraint_shapes(iceberg, cbf):
    seal = Seal(position=[5, 5], velocity=[0, 0])

    A, b = cbf.iceberg_constraints(seal, iceberg)

    assert A.shape == (4, 2)
    assert b.shape == (4,)


def test_constraint_normals(iceberg, cbf):
    seal = Seal(position=[5, 5], velocity=[0, 0])

    A, b = cbf.iceberg_constraints(seal, iceberg)

    expected = np.array([
        [0, 1],
        [-1, 0],
        [0, -1],
        [1, 0]
    ])

    np.testing.assert_allclose(A, expected)


def test_stationary_center(iceberg, cbf):
    seal = Seal(position=[5, 5], velocity=[0, 0])

    A, b = cbf.iceberg_constraints(seal, iceberg)

    np.testing.assert_allclose(
        b, [-1760, -1760, -1760, -1760]
    )


def test_approaching_boundary(iceberg, cbf):
    seal = Seal(position=[8, 5], velocity=[2, 0])

    A, b = cbf.iceberg_constraints(seal, iceberg)

    np.testing.assert_allclose(
        b, [-1760, 240, -1760, -3760]
    )


def test_retreating_from_boundary(iceberg, cbf):
    seal = Seal(position=[8, 5], velocity=[-2, 0])

    A, b = cbf.iceberg_constraints(seal, iceberg)

    assert b[1] == pytest.approx(-1360)


def test_tangential_velocity(iceberg, cbf):
    stationary = Seal(position=[8, 5], velocity=[0, 0])
    moving = Seal(position=[8, 5], velocity=[0, 3])

    _, b1 = cbf.iceberg_constraints(stationary, iceberg)
    _, b2 = cbf.iceberg_constraints(moving, iceberg)

    assert b1[1] == pytest.approx(b2[1])


def test_mass_scaling(iceberg, cbf):
    light = Seal(position=[8, 5], velocity=[2, 0], mass=100)
    heavy = Seal(position=[8, 5], velocity=[2, 0], mass=200)

    A1, b1 = cbf.iceberg_constraints(light, iceberg)
    A2, b2 = cbf.iceberg_constraints(heavy, iceberg)

    np.testing.assert_allclose(A1, A2)
    np.testing.assert_allclose(b2, 2 * b1)


def test_stationary_at_safety_boundary(iceberg, cbf):
    seal = Seal(position=[9.4, 5], velocity=[0, 0])

    A, b = cbf.iceberg_constraints(seal, iceberg)

    assert b[1] == pytest.approx(0.0, abs=1e-10)


def test_infeasible_boundary_constraint(iceberg, cbf):
    seal = Seal(position=[8, 5], velocity=[2, 0])

    A, b = cbf.iceberg_constraints(seal, iceberg)

    assert b[1] > seal.max_thrust