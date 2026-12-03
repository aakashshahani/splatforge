import numpy as np
import pytest

from splatforge import colmap


@pytest.fixture
def model():
    cams = {
        1: colmap.ColmapCamera(1, "PINHOLE", 640, 480, np.array([500.0, 510.0, 320.0, 240.0])),
        2: colmap.ColmapCamera(2, "SIMPLE_PINHOLE", 800, 600, np.array([700.0, 400.0, 300.0])),
    }
    q = np.array([0.9, 0.1, -0.3, 0.2])
    q /= np.linalg.norm(q)
    images = {
        3: colmap.ColmapImage(
            3, q, np.array([1.0, -2.0, 3.5]), 1, "frame_001.jpg",
            np.array([[10.5, 20.25], [30.0, 40.0]]), np.array([7, -1]),
        ),
        5: colmap.ColmapImage(
            5, np.array([1.0, 0, 0, 0]), np.zeros(3), 2, "frame 002.png",
            np.zeros((0, 2)), np.zeros(0, dtype=np.int64),
        ),
    }
    points = colmap.ColmapPoints(
        ids=np.array([7, 9]),
        xyz=np.array([[0.1, 0.2, 0.3], [-1.0, 5.0, 2.0]]),
        rgb=np.array([[255, 0, 10], [1, 2, 3]], dtype=np.uint8),
        error=np.array([0.5, 1.25]),
    )
    return cams, images, points


def test_binary_round_trip(tmp_path, model):
    cams, images, points = model
    colmap.write_cameras_binary(cams, tmp_path / "cameras.bin")
    colmap.write_images_binary(images, tmp_path / "images.bin")
    colmap.write_points3d_binary(points, tmp_path / "points3D.bin")

    rc, ri, rp = colmap.read_model(tmp_path)

    assert rc.keys() == cams.keys()
    for k in cams:
        assert rc[k].model == cams[k].model
        assert (rc[k].width, rc[k].height) == (cams[k].width, cams[k].height)
        np.testing.assert_array_equal(rc[k].params, cams[k].params)

    assert ri.keys() == images.keys()
    for k in images:
        assert ri[k].name == images[k].name
        assert ri[k].camera_id == images[k].camera_id
        np.testing.assert_array_equal(ri[k].qvec, images[k].qvec)
        np.testing.assert_array_equal(ri[k].tvec, images[k].tvec)
        np.testing.assert_array_equal(ri[k].xys, images[k].xys)
        np.testing.assert_array_equal(ri[k].point3d_ids, images[k].point3d_ids)

    np.testing.assert_array_equal(rp.ids, points.ids)
    np.testing.assert_array_equal(rp.xyz, points.xyz)
    np.testing.assert_array_equal(rp.rgb, points.rgb)
    np.testing.assert_array_equal(rp.error, points.error)


def test_text_format(tmp_path):
    (tmp_path / "cameras.txt").write_text(
        "# Camera list\n1 PINHOLE 640 480 500 510 320 240\n"
    )
    # second image has an empty keypoints line, which must not break the pairing
    (tmp_path / "images.txt").write_text(
        "# Image list\n"
        "1 1 0 0 0 0.5 0.25 2 1 a.jpg\n"
        "10.0 20.0 3 11.0 21.0 -1\n"
        "2 0.7071067811865476 0 0.7071067811865476 0 0 0 0 1 b.jpg\n"
        "\n"
    )
    (tmp_path / "points3D.txt").write_text("# pts\n3 1 2 3 10 20 30 0.5 1 0\n")

    cams, images, points = colmap.read_model(tmp_path)
    assert cams[1].intrinsics() == (500, 510, 320, 240)
    assert images[1].name == "a.jpg"
    np.testing.assert_array_equal(images[1].point3d_ids, [3, -1])
    np.testing.assert_array_equal(images[1].xys, [[10, 20], [11, 21]])
    assert images[2].name == "b.jpg" and len(images[2].xys) == 0
    np.testing.assert_allclose(images[2].rotation(), [[0, 0, 1], [0, 1, 0], [-1, 0, 0]], atol=1e-12)
    np.testing.assert_array_equal(points.rgb, [[10, 20, 30]])


def test_rotation_is_orthonormal():
    rng = np.random.default_rng(0)
    for _ in range(20):
        R = colmap.qvec_to_rotmat(rng.normal(size=4))
        np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-12)
        assert np.linalg.det(R) == pytest.approx(1.0)


def test_distorted_camera_rejected():
    cam = colmap.ColmapCamera(1, "OPENCV", 10, 10, np.zeros(8))
    with pytest.raises(ValueError, match="undistort"):
        cam.intrinsics()
