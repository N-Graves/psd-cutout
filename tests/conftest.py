import numpy as np
import pytest
from PIL import Image


def coverage(h, w, inside, ss=8):
    """Anti-aliased matte from an inside(x, y) test, ``ss``x``ss`` supersampled."""
    ys = (np.arange(h * ss) + 0.5) / ss
    xs = (np.arange(w * ss) + 0.5) / ss
    X, Y = np.meshgrid(xs, ys)
    return inside(X, Y).reshape(h, ss, w, ss).mean(axis=(1, 3)).astype(np.float32)


def disc_matte(h=300, w=320, cx=160.3, cy=150.7, r=100.0):
    return coverage(h, w, lambda X, Y: np.hypot(X - cx, Y - cy) <= r)


def ring_matte(h=300, w=320, cx=160.0, cy=150.0, r_out=100.0, r_in=50.0):
    return coverage(h, w, lambda X, Y: (np.hypot(X - cx, Y - cy) <= r_out) & (np.hypot(X - cx, Y - cy) > r_in))


def chain_matte(h=400, w=1024):
    def inside(X, Y):
        m = np.zeros_like(X, dtype=bool)
        for i in range(12):
            cx, cy = 80 + i * 72, 200
            rx, ry = (40, 22) if i % 2 == 0 else (40, 14)
            d = ((X - cx) / rx) ** 2 + ((Y - cy) / ry) ** 2
            din = ((X - cx) / (rx - 8)) ** 2 + ((Y - cy) / (ry - 8)) ** 2
            m |= (d <= 1) & (din > 1)
        m |= (np.abs(Y - 120 - 0.05 * (X - 500)) < 1.5) & (X > 60) & (X < 960)  # a fine wire
        return m
    return coverage(h, w, inside, ss=4)


def photo_for(matte, seed=7):
    """A textured photo the size of the matte: product warm, background cool."""
    rng = np.random.default_rng(seed)
    h, w = matte.shape
    base = np.empty((h, w, 3), np.float32)
    base[:] = (70, 110, 160)
    prod = np.array([200, 150, 90], np.float32)
    a = matte[:, :, None]
    img = base * (1 - a) + prod * a + rng.normal(0, 6, (h, w, 3))
    return Image.fromarray(img.clip(0, 255).astype(np.uint8), "RGB")


@pytest.fixture
def mug_like(tmp_path):
    """Photo + greyscale matte files of a ring (an outline with a hole)."""
    m = ring_matte()
    photo = photo_for(m)
    pp, mp = tmp_path / "photo.png", tmp_path / "matte.png"
    photo.save(pp)
    Image.fromarray(np.round(m * 255).astype(np.uint8), "L").convert("RGB").save(mp)
    return pp, mp, m, np.asarray(photo)
