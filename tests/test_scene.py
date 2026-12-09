import numpy as np
from PIL import Image

from splatforge import colmap
from splatforge.scene import load_scene


def test_every_eighth_image_by_name_is_held_out(tmp_path):
    """The paper's protocol: sort by file name, test on images 0, 8, 16, ..."""
    sparse = tmp_path / "sparse" / "0"
    sparse.mkdir(parents=True)
    (tmp_path / "images").mkdir()
    cams = {1: colmap.ColmapCamera(1, "PINHOLE", 16, 12, np.array([20.0, 20.0, 8.0, 6.0]))}
    names = [f"img_{i:02d}.png" for i in range(17)]
    order = np.random.default_rng(0).permutation(17)  # COLMAP ids deliberately not in name order
    images = {}
    for image_id, i in enumerate(order, start=1):
        images[image_id] = colmap.ColmapImage(
            image_id, np.array([1.0, 0, 0, 0]), np.array([float(i), 0.0, 0.0]), 1, names[i],
            np.zeros((0, 2)), np.zeros(0, dtype=np.int64),
        )
        img = np.full((12, 16, 3), i * 10, np.uint8)
        Image.fromarray(img).save(tmp_path / "images" / names[i])
    points = colmap.ColmapPoints(ids=np.array([1]), xyz=np.zeros((1, 3)),
                                 rgb=np.zeros((1, 3), np.uint8), error=np.zeros(1))
    colmap.write_cameras_binary(cams, sparse / "cameras.bin")
    colmap.write_images_binary(images, sparse / "images.bin")
    colmap.write_points3d_binary(points, sparse / "points3D.bin")

    s = load_scene(tmp_path)
    assert [c.name for c in s.test_cameras] == ["img_00.png", "img_08.png", "img_16.png"]
    assert len(s.train_cameras) == 14
    assert not {c.name for c in s.train_cameras} & {c.name for c in s.test_cameras}
    # each image stays paired with its own camera
    for cam, img in zip(s.test_cameras + s.train_cameras, s.test_images + s.train_images):
        assert int(img[0, 0, 0]) == int(cam.name[4:6]) * 10
