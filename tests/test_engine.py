import numpy as np
import pytest

from simulation.engine import Simulation


def test_initialization():
    sim = Simulation()

    np.testing.assert_allclose(sim.seal.position, [5.0, 5.0])
    np.testing.assert_allclose(sim.seal.velocity, [0.0, 0.0])
    np.testing.assert_allclose(sim.nominal_force, [0.0, 0.0])
    np.testing.assert_allclose(sim.filtered_force, [0.0, 0.0])

    assert sim.time == 0.0


def test_step_without_input():
    sim = Simulation()
    initial_state = sim.seal.state.copy()

    sim.step(dt=1.0)

    np.testing.assert_allclose(sim.seal.state, initial_state)
    assert sim.time == pytest.approx(1.0)


def test_step_with_input():
    sim = Simulation()

    sim.step(
        dt=1.0,
        cursor_position=[8.0, 5.0],
        thrust_active=True
    )

    np.testing.assert_allclose(sim.nominal_force, [200.0, 0.0])
    np.testing.assert_allclose(sim.filtered_force, [200.0, 0.0])

    np.testing.assert_allclose(sim.seal.position, [6.0, 5.0])
    np.testing.assert_allclose(sim.seal.velocity, [2.0, 0.0])


def test_force_passthrough():
    sim = Simulation()

    sim.step(
        dt=0.1,
        cursor_position=[7.0, 8.0],
        thrust_active=True
    )

    np.testing.assert_allclose(
        sim.nominal_force,
        sim.filtered_force
    )

    assert not np.shares_memory(
        sim.nominal_force,
        sim.filtered_force
    )


def test_coasting():
    sim = Simulation()

    sim.step(
        dt=1.0,
        cursor_position=[8.0, 5.0],
        thrust_active=True
    )

    sim.step(dt=1.0, thrust_active=False)

    np.testing.assert_allclose(sim.seal.position, [8.0, 5.0])
    np.testing.assert_allclose(sim.seal.velocity, [2.0, 0.0])

    np.testing.assert_allclose(sim.nominal_force, [0.0, 0.0])


def test_simulation_time():
    sim = Simulation()

    for _ in range(100):
        sim.step(dt=0.01)

    assert sim.time == pytest.approx(1.0)


def test_mass_change():
    light = Simulation()
    heavy = Simulation()

    heavy.seal.eat_fish(fish_mass=100.0)

    for sim in (light, heavy):
        sim.step(
            dt=1.0,
            cursor_position=[8.0, 5.0],
            thrust_active=True
        )

    np.testing.assert_allclose(
        light.nominal_force,
        heavy.nominal_force
    )

    np.testing.assert_allclose(
        light.seal.velocity,
        2 * heavy.seal.velocity
    )
    
def test_initial_position_safe():
    sim = Simulation()

    assert not sim.in_collision


def test_collision_outside_iceberg():
    sim = Simulation()

    sim.seal.state[:2] = [0.0, 0.0]

    assert sim.in_collision


def test_collision_near_iceberg_edge():
    sim = Simulation()

    sim.seal.state[:2] = [0.7, 5.0]

    assert sim.in_collision


def test_collision_inside_obstacle():
    sim = Simulation()

    obstacle = sim.obstacles[0]
    sim.seal.state[:2] = obstacle.center

    assert sim.in_collision


def test_partial_obstacle_collision():
    sim = Simulation()

    obstacle = sim.obstacles[0]

    distance = obstacle.radius + sim.seal.radius - 0.1

    sim.seal.state[:2] = obstacle.center + np.array([distance, 0.0])

    assert sim.in_collision


def test_collision_recovery():
    sim = Simulation()

    sim.seal.state[:2] = sim.obstacles[0].center

    assert sim.in_collision

    sim.seal.state[:2] = [5.0, 5.0]

    assert not sim.in_collision


def test_collision_without_obstacles():
    sim = Simulation()
    sim.obstacles = []

    assert not sim.in_collision

    sim.seal.state[:2] = [0.0, 0.0]

    assert sim.in_collision