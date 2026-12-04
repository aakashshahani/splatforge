import torch
import torch.nn.functional as F

from splatforge import semantic


class FakeClip:
    """Embeds a crop as its mean color, padded to 512-D, so outputs are predictable."""

    device = "cpu"

    def images(self, x):
        e = torch.zeros(len(x), 512)
        e[:, :3] = x.mean(dim=(2, 3))
        e[:, 3] = 1.0
        return F.normalize(e, dim=-1)


def test_dense_features_shape_and_constant_image():
    img = torch.full((70, 123, 3), 128, dtype=torch.uint8)
    f = semantic.dense_features(img, FakeClip(), down=8)
    assert f.shape == (9, 16, 512)
    expected = FakeClip().images(torch.full((1, 3, 8, 8), 128 / 255))[0]
    torch.testing.assert_close(f, expected.expand_as(f), atol=1e-5, rtol=1e-5)


def test_dense_features_follow_the_image():
    # left half red, right half blue: features on each side should lean that way
    img = torch.zeros(64, 160, 3, dtype=torch.uint8)
    img[:, :80, 0] = 255
    img[:, 80:, 2] = 255
    f = semantic.dense_features(img, FakeClip(), scales=(0.5,), down=8)
    assert f[:, 1, 0].mean() > f[:, 1, 2].mean()
    assert f[:, -2, 2].mean() > f[:, -2, 0].mean()


def test_relevancy_prefers_the_query():
    q = F.normalize(torch.randn(512), dim=0)
    negs = F.normalize(torch.randn(4, 512), dim=-1)
    feats = torch.stack([q, F.normalize(torch.randn(512), dim=0)])
    r = semantic.relevancy(feats, q, negs)
    assert r[0] > 0.99 and r[1] < r[0]
    assert ((r >= 0) & (r <= 1)).all()
