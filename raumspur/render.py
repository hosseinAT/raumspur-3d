"""Procedural indoor RGB-D benchmark. Metric world coordinates, y points down.

The renderer is deliberately separate from the inference package. All six labels
are object assignments at the first ray hit, not a threshold on the RGB pixels.
"""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Surface:
    axis: int
    position: float
    lo: tuple[float, float]
    hi: tuple[float, float]
    material: str
    rgb: tuple
    label: int


def camera(w, h, f):
    return np.array([[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1.0]], np.float64)


def rotation(yaw, pitch):
    c, s = np.cos(yaw), np.sin(yaw)
    a, b = np.cos(pitch), np.sin(pitch)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]) @ np.array(
        [[1, 0, 0], [0, a, b], [0, -b, a]]
    )


def room(seed):
    """Build a furnished room with randomized openings and furniture geometry."""
    rng = np.random.default_rng(seed)
    u = rng.uniform
    width, height, far = u(4.4, 6.6), u(2.53, 3.2), u(4, 6.3)
    dim = np.array([width, height, far])
    walls = []
    wood = rng.choice([[148, 92, 60], [179, 132, 91], [115, 79, 63], [185, 153, 119], [87, 73, 65]])
    plaster = rng.choice(
        [[205, 203, 194], [182, 198, 193], [215, 204, 186], [183, 191, 201], [202, 200, 189]]
    )
    seat = rng.choice(
        [[53, 104, 102], [86, 100, 121], [153, 90, 54], [168, 117, 72], [99, 120, 105]]
    )

    def plane(axis, p, low, high, material, color, label):
        walls.append(Surface(axis, p, tuple(low), tuple(high), material, tuple(color), label))

    def block(x, y, z, dx, dy, dz, color, mat="fabric", label=5):
        lo = np.array([x, y, z])
        hi = lo + np.array([dx, dy, dz])
        for k in range(3):
            # All views are inside the room, facing the back wall.
            for pos in [lo[k]] if k == 2 else [lo[k], hi[k]]:
                plane(k, pos, np.delete(lo, k), np.delete(hi, k), mat, color, label)

    # Plane coordinate order is the order of the remaining world axes.
    for x in (0, width):
        plane(0, x, (0, -4), (height, far), "paint", plaster, 0)
    plane(2, far, (0, 0), (width, height), "paint", plaster, 0)
    plane(1, height, (0, -4), (width, far), "oak", wood, 1)
    plane(1, 0, (0, -4), (width, far), "ceiling", [232, 231, 222], 2)
    left = rng.random() < 0.5
    door = u(0.2, 0.8) if left else width - u(1.15, 1.7)
    dw = u(0.84, 1.02)
    plane(2, far - 0.025, (door, height - u(2, 2.24)), (door + dw, height), "door", wood, 3)
    win = width * 0.56 if left else width * 0.12
    plane(
        2,
        far - 0.03,
        (win, u(0.26, 0.64)),
        (win + width * u(0.26, 0.395), height - u(0.72, 1.08)),
        "glass",
        [176, 211, 226],
        4,
    )
    if rng.random() < 0.75:
        plane(
            0,
            0.035 if rng.random() < 0.5 else width - 0.035,
            (0.5, far * 0.27),
            (height - 0.9, far * 0.66),
            "glass",
            [180, 210, 226],
            4,
        )
    # An unlabelled decorative element stays part of the wall.
    plane(2, far - 0.02, (width * 0.426, 0.62), (width * 0.554, 1.32), "print", seat, 0)
    x = win + u(-0.12, 0.18)
    z = far - u(0.95, 1.32)
    sw = width * u(0.27, 0.35)
    block(x, height - 0.46, z, sw, 0.42, 0.77, seat)
    block(x, height - 0.88, z + 0.49, sw, 0.58, 0.24, seat)
    for edge in (x, x + sw - 0.16):
        block(edge, height - 0.65, z, 0.16, 0.48, 0.72, seat)
    for edge in (x + 0.18, x + sw * 0.5 + 0.01):
        block(edge, height - 0.51, z + 0.015, sw * 0.5 - 0.19, 0.135, 0.48, seat * 1.14)
    # Low table with four separate legs and a book.
    tx = width * u(0.325, 0.52)
    tz = far * u(0.46, 0.61)
    tw = u(0.86, 1.27)
    th = u(0.42, 0.65)
    block(tx, height - th, tz, tw, 0.085, 0.59, wood, "wood")
    for ox in (0.055, tw - 0.12):
        for oz in (0.04, 0.46):
            block(
                tx + ox, height - th + 0.08, tz + oz, 0.068, th - 0.08, 0.069, [58, 55, 49], "metal"
            )
    block(tx + 0.15, height - th - 0.045, tz + 0.15, 0.30, 0.043, 0.20, [184, 143, 82], "fabric")
    shelf_x = 0.035 if left else width - 0.435
    shelf_z = far * u(0.36, 0.51)
    block(shelf_x, height - 1.6, shelf_z, 0.40, 1.6, 0.32, wood, "wood")
    for i in range(4):
        block(shelf_x, height - 1.61 + i * 0.38, shelf_z, 0.405, 0.055, 1.24, wood, "wood")
    block(shelf_x, height - 1.61, shelf_z + 1.18, 0.40, 1.61, 0.06, wood, "wood")
    if rng.random() < 0.75:
        bx = width - 0.9 if left else 0.27
        block(bx, height - 0.69, far * 0.48, 0.6, 0.67, 0.67, seat * 0.8)
        block(bx + 0.03, height - 0.76, far * 0.48 + 0.03, 0.54, 0.07, 0.61, seat)
    return dim, walls


def shade(s, a, b, u, v, dim):
    """Surface-local texture stays fixed in world coordinates across views."""
    h, w = dim[1], dim[0]
    rgb = np.broadcast_to(np.float32(s.rgb), (len(u), 3)).copy()
    mat = s.material
    edge = np.minimum.reduce([u, 1 - u, v, 1 - v])
    if mat in ("oak", "wood", "door"):
        row = np.floor(b * 4.8)
        q = (a + 0.35 * np.sin(34 * row)) * 1.12
        grain = np.sin(121 * b + 2 * np.sin(5.3 * a) + np.sin(b * 10))
        if mat == "oak":
            rgb *= (1 + 0.075 * np.sin(79 * row + 8 * np.floor(q)) + 0.028 * grain)[:, None]
            rgb[(b * 4.8 % 1 < 0.018) | (q % 1 < 0.004)] *= 0.63
        else:
            rgb *= (1 + 0.047 * np.sin(a * 96 + 2 * np.sin(b * 3)))[:, None]
        if mat == "door":
            rgb[(u < 0.063) | (u > 0.937) | (v < 0.029)] *= 0.53
            rgb[((u > 0.09) & (u < 0.91)) & (np.abs((v * 3.6 % 1) - 0.5) < 0.013)] *= 0.57
            rgb[(v > 0.50) & (v < 0.537) & (u > 0.71) & (u < 0.90)] = [55, 52, 49]
    elif mat == "glass":
        if s.axis == 0:
            u, v = v, u
        rgb[:] = [180, 217, 232]
        rgb += ((1 - v) * 34)[:, None]
        # Silhouettes behind the glazing.
        trees = v > 0.70 + 0.10 * np.sin(u * 19) + 0.05 * np.sin(63 * u)
        rgb[trees] = [118, 154, 144]
        rgb[(edge < 0.041) | (abs(u - 0.5) < 0.014) | (abs(v - 0.31) < 0.014)] = [244, 240, 226]
        rgb[edge < 0.013] = [64, 76, 80]
    elif mat == "print":
        rgb[:] = [223, 211, 182]
        rgb[(u - 0.6) ** 2 + (v - 0.3) ** 2 < 0.041] = [191, 91, 57]
        rgb[v > 0.68 - 0.1 * np.cos(u * 7)] = s.rgb
        rgb[edge < 0.045] = [68, 54, 49]
    elif mat == "paint":
        y = a if s.axis == 0 else b
        rgb[y > h - 0.09] = [132, 124, 111]
        rgb *= np.minimum(1, 0.79 + np.minimum(y, h - y) * 0.77)[:, None]
        # Low-contrast seams plus small fixtures give the wall stable features.
        rgb[np.abs(a % 1.12 - 0.56) < 0.004] *= 0.91
        plug = (abs(y - (h - 0.36)) < 0.055) & (
            abs(b % 2.1 - 0.6 if s.axis == 0 else a % 2.1 - 0.6) < 0.074
        )
        rgb[plug] *= 0.51
    elif mat == "ceiling":
        lamp = (a - w * 0.5) ** 2 + (b - dim[2] * 0.55) ** 2
        rgb[lamp < 0.094] = [154, 149, 139]
        rgb[lamp < 0.078] = [255, 254, 233]
    else:
        rgb[edge < 0.025] *= 0.82
    # Analytic stipple and fixed knots, independent of pixel location.
    d = np.floor(a * 7) + 113 * np.floor(b * 7)
    noise = np.sin(d * 86.83) * 139.93 % 1
    knots = (noise < 0.29) & (((a * 7 % 1) - 0.5) ** 2 + ((b * 7 % 1) - 0.5) ** 2 < 0.018)
    rgb[knots] *= 0.93 if mat in ("paint", "ceiling", "glass", "print") else 0.84
    # Fine world-space texture, sampled at the actual surface hit.
    for rate, amplitude in [(11, 0.047), (31, 0.035), (63, 0.027)]:
        ix = np.floor(a * rate)
        iy = np.floor(b * rate)
        grain = (np.sin(ix * 31.21 + iy * 27.43) * 128.559 % 1) - 0.5
        rgb *= (1 + amplitude * grain)[:, None]
    return rgb


def render(scene, K, R, C, size):
    """Return RGB uint8, class ids and optical-axis depth in metres."""
    dim, planes = scene
    w, h = size
    v, u = np.indices((h, w), dtype=np.float32)
    ray = R.astype("f") @ np.stack(
        ((u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(v))
    ).reshape(3, -1).astype("f")
    z = np.full(h * w, np.inf, "f")
    ids = np.full(h * w, -1, np.int32)
    for i, s in enumerate(planes):
        axis = s.axis
        a, b = ((1, 2), (0, 2), (0, 1))[axis]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.float32(s.position - C[axis]) / ray[axis]
            mask = (t > 0.08) & (t < z)
            # Test only potentially visible points.
            for j, k in enumerate((a, b)):
                pos = np.float32(C[k]) + ray[k] * t
                mask &= (pos >= s.lo[j]) & (pos <= s.hi[j])
        ids[mask] = i
        z[mask] = t[mask]
    if ids.min() < 0:
        raise ValueError("Camera outside enclosure")
    labels = np.zeros(h * w, np.uint8)
    rgb = np.zeros((h * w, 3), np.float32)
    order = np.argsort(ids, kind="stable")
    offsets = np.r_[0, np.bincount(ids, minlength=len(planes)).cumsum()]
    for i, s in enumerate(planes):
        idx = order[offsets[i] : offsets[i + 1]]
        if not len(idx):
            continue
        point = C[:, None] + ray[:, idx] * z[idx]
        a, b = np.delete(point, s.axis, axis=0)
        u = (a - s.lo[0]) / (s.hi[0] - s.lo[0])
        v = (b - s.lo[1]) / (s.hi[1] - s.lo[1])
        paint = shade(s, a, b, u, v, dim)
        gain = (0.88, 0.97, 1.0)[s.axis] + 0.065 * np.cos(point[0] * 0.97 + point[2] * 0.8)
        if s.label == 5:
            gain -= 0.18 * (point[1] / dim[1])
        if s.label == 1:
            gain -= 0.20 * np.exp(-((point[2] - dim[2] * 0.57) ** 2 + (point[0] - dim[0] / 2) ** 2))
        rgb[idx] = paint * gain[:, None]
        labels[idx] = s.label
    return rgb.clip(0, 255).astype("uint8").reshape(h, w, 3), labels.reshape(h, w), z.reshape(h, w)


def sequence(seed, n=4, size=(128, 96), survey=False, shift=False):
    """Generate independent scenes. Each scene belongs to only one split."""
    rng = np.random.default_rng(907 + seed)
    scene = room(seed)
    dim = scene[0]
    w, h = size
    K = camera(w, h, w * (0.73 if survey else rng.uniform(0.61, 0.86)))
    for i in range(n):
        if survey:
            offset = (i - (n - 1) / 2) * 0.40
            center = np.array([dim[0] * 0.5 + offset, dim[1] - 1.46, 0.25])
            R = rotation(-offset * 0.118, 0.028)
        else:
            center = np.array(
                [
                    dim[0] * rng.uniform(0.30, 0.70),
                    dim[1] - rng.uniform(1.22, 1.78),
                    rng.uniform(0.08, 0.72),
                ]
            )
            R = rotation(rng.uniform(-0.255, 0.255), rng.uniform(-0.11, 0.22))
        x, y, z = render(scene, K, R, center, size)
        if shift:
            # Warm low-light images, blur and noise are unseen during training.
            x = cv2.GaussianBlur(x, (5, 5), 0.95) * np.array([0.78, 0.57, 0.45])
            x = (x + rng.normal(0, 4, x.shape)).clip(0, 255).astype("uint8")
        yield x, y, z, K, R, center
