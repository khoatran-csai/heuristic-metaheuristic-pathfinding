import math

import numpy as np
import pytest

from src.env.terrain_3d import Terrain3DEnv, ThreatZone


def test_dem_interpolation_and_clearance_units():
    env = Terrain3DEnv(np.array([[0., 10.], [20., 30.]]), resolution=2, h_min=5, h_max=15)
    assert env.get_elevation(1, 1) == pytest.approx(15)
    assert env.is_valid((1, 1, 20))
    assert env.is_valid((1, 1, 30))
    assert not env.is_valid((1, 1, 19.9))
    assert not env.is_valid((3, 1, 20))
    assert not env.is_valid((1, 1, math.nan))


def test_interior_bilinear_extremum_cannot_be_missed():
    env = Terrain3DEnv(np.array([[0., 20.], [20., 0.]]), h_min=10, h_max=30)
    start, goal = (0., 0., 15.), (1., 1., 15.)
    assert env.is_valid(start) and env.is_valid(goal)
    low, high = env.clearance_ranges(np.array([start, goal]))
    assert low[0] == pytest.approx(5)
    assert high[0] == pytest.approx(15)
    assert not env.is_collision_free(start, goal)
    valley = Terrain3DEnv(np.array([[20., 0.], [0., 20.]]), h_min=0, h_max=10)
    assert not valley.is_collision_free((0, 0, 25), (1, 1, 25))


def test_multi_cell_clearance_extrema_bound_dense_samples():
    rng = np.random.default_rng(17)
    env = Terrain3DEnv(rng.uniform(0, 20, (8, 9)), h_min=0, h_max=100)
    path = np.column_stack([rng.uniform(0, 8, 8), rng.uniform(0, 7, 8), rng.uniform(30, 40, 8)])
    lows, highs = env.clearance_ranges(path)
    for i, (a, b) in enumerate(zip(path[:-1], path[1:])):
        pts = a + np.linspace(0, 1, 20001)[:, None] * (b-a)
        heights = pts[:, 2] - env.elevations(pts[:, 0], pts[:, 1])
        assert lows[i] <= heights.min() + 1e-9
        assert highs[i] >= heights.max() - 1e-9
        assert abs(lows[i] - heights.min()) < .01
        assert abs(highs[i] - heights.max()) < .01
    reverse = env.clearance_ranges(path[::-1])
    np.testing.assert_allclose(lows, reverse[0][::-1])
    np.testing.assert_allclose(highs, reverse[1][::-1])


def test_threat_boundaries_danger_band_and_uav_margin():
    env = Terrain3DEnv(np.zeros((21, 21)), h_min=0, threats=[ThreatZone(10, 10, 2)],
                       uav_diameter=1, danger_distance=4)
    assert math.isinf(env.compute_segment_threat_cost((0, 13, 20), (20, 13, 20)))
    assert not env.is_collision_free((0, 13, 20), (20, 13, 20))
    assert env.compute_segment_threat_cost((0, 15, 20), (20, 15, 20)) == pytest.approx(2)
    assert env.compute_segment_threat_cost((0, 17, 20), (20, 17, 20)) == 0
    assert env.is_collision_free((0, 15, 20), (20, 15, 20))
    assert not env.is_collision_free((0, 10, 20), (20, 10, 20))


def test_finite_cylinder_ceiling_and_vertical_segment():
    env = Terrain3DEnv(np.zeros((21, 21)), h_min=0, h_max=100,
                       threats=[ThreatZone(10, 10, 2, height=20)])
    assert env.is_collision_free((0, 10, 21), (20, 10, 21))
    assert not env.is_collision_free((0, 10, 20), (20, 10, 20))
    # Cylinder is crossed in XY, but only after climbing above its ceiling.
    assert env.is_collision_free((0, 10, 15), (20, 10, 55))
    assert env.is_collision_free((0, 0, 10), (0, 0, 30))
    assert not env.is_collision_free((10, 10, 30), (10, 10, 10))


def test_zero_length_segment_and_npy_roundtrip(tmp_path):
    env = Terrain3DEnv(np.zeros((3, 3)))
    assert env.is_collision_free((1, 1, 20), (1, 1, 20))
    file = tmp_path / 'dem.npy'
    np.save(file, env.dem_matrix)
    np.testing.assert_array_equal(Terrain3DEnv.from_npy(file).dem_matrix, env.dem_matrix)


@pytest.mark.parametrize('kwargs', [dict(resolution=0), dict(h_min=20, h_max=10),
                                    dict(uav_diameter=-1), dict(danger_distance=math.nan)])
def test_invalid_environment_parameters(kwargs):
    with pytest.raises(ValueError):
        Terrain3DEnv(np.zeros((3, 3)), **kwargs)


def test_synthetic_terrain_is_reproducible_and_supports_small_maps():
    a = Terrain3DEnv.create_synthetic_terrain(size=16, seed=2)
    b = Terrain3DEnv.create_synthetic_terrain(size=16, seed=2)
    np.testing.assert_array_equal(a.dem_matrix, b.dem_matrix)
    assert a.dem_matrix.shape == (16, 16)
    with pytest.raises(ValueError):
        Terrain3DEnv(np.full((2, 2), math.nan))
