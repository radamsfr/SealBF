import numpy as np
import pytest

from simulation.seal import Seal


def test_initialization():
    seal = Seal(
        position=[1.0, 2.0],
        velocity=[3.0, 4.0]
    )

    np.testing.assert_allclose(seal.position, [1.0, 2.0])
    np.testing.assert_allclose(seal.velocity, [3.0, 4.0])

    assert seal.mass == 100.0
    assert seal.radius == 0.5
    assert seal.max_thrust == 200.0


def test_zero_thrust():
    seal = Seal(
        position=[1.0, 2.0],
        velocity=[2.0, -1.0]
    )

    seal.apply_force(dt=2.0, force=[0.0, 0.0])

    np.testing.assert_allclose(seal.position, [5.0, 0.0])
    np.testing.assert_allclose(seal.velocity, [2.0, -1.0])


def test_constant_thrust():
    seal = Seal(
        position=[0.0, 0.0],
        velocity=[1.0, 2.0],
        mass=100.0
    )

    seal.apply_force(dt=2.0, force=[100.0, -50.0])

    np.testing.assert_allclose(seal.position, [4.0, 3.0])
    np.testing.assert_allclose(seal.velocity, [3.0, 1.0])


def test_mass_dependence():
    light = Seal(
        position=[0.0, 0.0],
        velocity=[0.0, 0.0],
        mass=100.0
    )

    heavy = Seal(
        position=[0.0, 0.0],
        velocity=[0.0, 0.0],
        mass=200.0
    )

    force = [100.0, 50.0]

    light.apply_force(dt=1.0, force=force)
    heavy.apply_force(dt=1.0, force=force)

    np.testing.assert_allclose(light.velocity, 2 * heavy.velocity)
    np.testing.assert_allclose(light.position, 2 * heavy.position)


def test_max_acceleration():
    seal = Seal(
        position=[0.0, 0.0],
        velocity=[0.0, 0.0]
    )

    assert seal.max_acceleration == pytest.approx(2.0)

    seal.eat_fish(fish_mass=100.0)

    assert seal.max_acceleration == pytest.approx(1.0)


def test_eat_fish():
    seal = Seal(
        position=[1.0, 2.0],
        velocity=[3.0, 4.0]
    )

    initial_state = seal.state.copy()
    initial_radius = seal.radius

    seal.eat_fish()

    assert seal.mass == 120.0
    assert seal.radius == initial_radius

    np.testing.assert_allclose(seal.state, initial_state)


def test_timestep_consistency():
    seal_a = Seal(
        position=[1.0, 2.0],
        velocity=[3.0, 4.0]
    )

    seal_b = Seal(
        position=[1.0, 2.0],
        velocity=[3.0, 4.0]
    )

    force = [100.0, -50.0]

    seal_a.apply_force(dt=1.0, force=force)

    for _ in range(100):
        seal_b.apply_force(dt=0.01, force=force)

    np.testing.assert_allclose(
        seal_a.state,
        seal_b.state,
        atol=1e-10,
        rtol=1e-10
    )