import numpy as np
import pytest

from simulation.controllers import CursorController


def test_inactive_thrust():
    controller = CursorController()

    force = controller.compute_force(
        position=[0.0, 0.0],
        cursor_position=[5.0, 5.0],
        max_thrust=200.0,
        thrust_active=False
    )

    np.testing.assert_allclose(force, [0.0, 0.0])


def test_missing_cursor():
    controller = CursorController()

    force = controller.compute_force(
        position=[0.0, 0.0],
        cursor_position=None,
        max_thrust=200.0,
        thrust_active=True
    )

    np.testing.assert_allclose(force, [0.0, 0.0])


def test_zero_distance():
    controller = CursorController()

    force = controller.compute_force(
        position=[1.0, 2.0],
        cursor_position=[1.0, 2.0],
        max_thrust=200.0,
        thrust_active=True
    )

    np.testing.assert_allclose(force, [0.0, 0.0])


def test_proportional_thrust():
    controller = CursorController(saturation_distance=2.0)

    force = controller.compute_force(
        position=[1.0, 1.0],
        cursor_position=[1.5, 2.0],
        max_thrust=200.0,
        thrust_active=True
    )

    np.testing.assert_allclose(force, [50.0, 100.0])


def test_saturated_thrust():
    controller = CursorController(saturation_distance=2.0)

    force = controller.compute_force(
        position=[0.0, 0.0],
        cursor_position=[3.0, 4.0],
        max_thrust=200.0,
        thrust_active=True
    )

    np.testing.assert_allclose(force, [120.0, 160.0])


def test_saturation_boundary():
    controller = CursorController(saturation_distance=2.0)

    force = controller.compute_force(
        position=[0.0, 0.0],
        cursor_position=[2.0, 0.0],
        max_thrust=200.0,
        thrust_active=True
    )

    np.testing.assert_allclose(force, [200.0, 0.0])


def test_thrust_direction():
    controller = CursorController()

    position = np.array([2.0, 3.0])
    cursor_position = np.array([-4.0, 5.0])

    force = controller.compute_force(
        position=position,
        cursor_position=cursor_position,
        max_thrust=200.0,
        thrust_active=True
    )

    error = cursor_position - position

    np.testing.assert_allclose(
        force / np.linalg.norm(force),
        error / np.linalg.norm(error)
    )


@pytest.mark.parametrize("distance", [0.0, -1.0])
def test_invalid_saturation_distance(distance):
    with pytest.raises(ValueError):
        CursorController(saturation_distance=distance)


def test_randomized_thrust_bounds():
    rng = np.random.default_rng(67)

    controller = CursorController()

    for _ in range(1000):
        position = rng.uniform(-10, 10, size=2)
        cursor_position = rng.uniform(-10, 10, size=2)
        max_thrust = rng.uniform(10, 500)

        force = controller.compute_force(
            position=position,
            cursor_position=cursor_position,
            max_thrust=max_thrust,
            thrust_active=True
        )

        assert np.linalg.norm(force) <= max_thrust + 1e-10