# Author: Hoang Nhut Huynh
import numpy as np
import pytest

from divot.data.coords import pairwise_displacement_um, um_to_voxel, voxel_to_um

SCALE = (1.625, 0.40625, 0.40625)  # competition (Z, Y, X)


def test_roundtrip():
    rng = np.random.default_rng(0)
    v = rng.uniform(0, 256, size=(100, 3))
    back = um_to_voxel(voxel_to_um(v, SCALE), SCALE)
    np.testing.assert_allclose(back, v, rtol=0, atol=1e-12)


def test_known_value():
    # one voxel step in Z is 1.625 µm; in X it is 0.40625 µm
    um = voxel_to_um(np.array([[1.0, 0.0, 0.0]]), SCALE)
    np.testing.assert_allclose(um, [[1.625, 0.0, 0.0]])


def test_displacement_respects_anisotropy():
    src = np.array([[0.0, 0.0, 0.0]])
    dst_z = np.array([[4.0, 0.0, 0.0]])   # 4 voxels in Z = 6.5 µm  (< 7 µm radius)
    dst_x = np.array([[0.0, 0.0, 4.0]])   # 4 voxels in X = 1.625 µm
    assert pairwise_displacement_um(src, dst_z, SCALE)[0] == pytest.approx(6.5)
    assert pairwise_displacement_um(src, dst_x, SCALE)[0] == pytest.approx(1.625)
    # ignoring anisotropy would wrongly treat these as equal
    assert pairwise_displacement_um(src, dst_z, SCALE)[0] != pytest.approx(
        pairwise_displacement_um(src, dst_x, SCALE)[0]
    )


def test_shape_validation():
    with pytest.raises(ValueError):
        voxel_to_um(np.zeros((3, 4)), SCALE)
