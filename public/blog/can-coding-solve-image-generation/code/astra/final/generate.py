"""Generate 128x128 RGB portraits from a fitted distribution of three local parts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from io import BytesIO
import os
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, uniform_filter

ROOT = Path(__file__).resolve().parent
Y, X = np.mgrid[:128, :128]
SIDE = abs(X - 63.5)
# The outer atom has a hole. Overlap measurements must never use the missing pixels.
OVERLAP = ((Y >= 24) & (Y < 87) & (SIDE < 54)
           & ((Y < 51) | (SIDE > 27)) & ((Y < 73) | (SIDE > 32)))

# A 17 by 17 deformation mesh shared by registration and random shape variation.
GY, GX = np.mgrid[0:129:8, 0:129:8].astype('f')
BOXES = [(x, y, x + 8, y + 8) for y in range(0, 128, 8) for x in range(0, 128, 8)]
SX, SY = np.meshgrid(np.arange(-8, 9, 2), np.arange(-4, 5, 2))
SX, SY = SX.ravel(), SY.ravel()
PAIR = (1.35 * (SX[:, None] - SX)**2 + 1.65 * (SY[:, None] - SY)**2).astype('f')


def supports():
    """Block samples and interpolation weights for the two registration curves."""
    # Up the temple, across the forehead, and down the other temple.
    cx = np.r_[np.full(8, 27), np.arange(27, 102, 4), np.full(8, 100)]
    cy = np.r_[np.arange(72, 40, -4), np.full(19, 40), np.arange(44, 76, 4)]
    du, dv = np.mgrid[-4:5:2, -4:5:2].reshape(2, -1)
    ridge = (cx[:, None] + du, cy[:, None] + dv)
    brow = np.exp(-((GX[..., None] - cx)**2 + (GY[..., None] - cy)**2) / (2 * 9**2))
    brow /= np.maximum(brow.sum(axis=-1, keepdims=True), 2.6)

    # Across the cheeks, rising slightly at the bridge of the nose.
    cx = np.arange(2, 128, 4)
    cy = (73 + 4 * np.clip((abs(cx - 63.5) - 14) / 23, 0, 1)).round().astype(int)
    du, dv = np.mgrid[-4:5:2, -6:7:2].reshape(2, -1)
    row = (cx[:, None] + du, cy[:, None] + dv)
    jaw = np.exp(-.5 * ((GX[..., None] - cx) / 6.7)**2)
    jaw /= jaw.sum(axis=-1, keepdims=True)
    jaw *= np.exp(-.5 * ((GY[..., None] - cy) / 17)**2)
    return ridge, brow.astype('f'), row, jaw.astype('f')


BROW, BROW_WEIGHTS, JAW, JAW_WEIGHTS = supports()


def match(a, b, points, symmetric):
    """Choose one of 45 discrete shifts per block by dynamic programming."""
    x, y = (v[..., None] for v in points)
    dx, dy = (SX, SY) if symmetric else (SX // 2, SY // 2)
    ox, oy = (dx // 2, dy // 2) if symmetric else (0, 0)
    ca = a[(y - oy).clip(0, 127), (x - ox).clip(0, 127)]
    cb = b[(y + dy - oy).clip(0, 127), (x + dx - ox).clip(0, 127)]
    cost = np.minimum(abs(ca - cb), 110).mean(axis=(1, 3))
    cost += .125 * SX**2 + .23 * SY**2
    if symmetric:
        cost += (.20 * np.exp(-((x[:, 0] - 64) / 23)**2)) * (SX**2 + SY**2)
    indices = np.arange(len(SX))
    path = np.empty(len(x), dtype=int)
    back = np.empty_like(cost, dtype=int)
    dp = cost[0]
    for i in range(1, len(x)):
        link = dp[:, None] + PAIR
        back[i] = link.argmin(axis=0)
        dp = link[back[i], indices] + cost[i]
    path[-1] = dp.argmin()
    for i in range(len(x) - 1, 0, -1):
        path[i - 1] = back[i, path[i]]
    return np.stack((dx[path], dy[path]), axis=-1).astype('f')


def warp(a, field):
    u = GX + field[..., 0] * np.minimum(1, np.minimum(GX, 128 - GX) / 13)
    v = GY + field[..., 1] * np.minimum(1, np.minimum(GY, 128 - GY) / 13)
    uv = np.stack((u, v), axis=-1)
    quad = np.concatenate((uv[:-1, :-1], uv[1:, :-1], uv[1:, 1:], uv[:-1, 1:]), axis=-1)
    mesh = list(zip(BOXES, quad.reshape(-1, 8).tolist()))
    im = Image.fromarray(a.round().clip(0, 255).astype('u1'))
    warped = im.transform((128, 128), Image.Transform.MESH, mesh, Image.Resampling.BICUBIC)
    return np.asarray(warped, dtype='f')


def shape(rng):
    # Correlated displacement with lower variance around the eyes and mouth.
    t = np.linspace(0, 4, 17)
    m = np.exp(-.5 * ((t[:, None] - np.arange(5)) / .64)**2)
    m /= np.sqrt((m*m).sum(axis=1, keepdims=True))
    field = np.stack([m @ rng.normal(size=(5, 5)) @ m.T for _ in range(2)], axis=2)
    scale = 2.92 - 2.35 * np.exp(-.5 * (((GX - 64) / 34)**2 + ((GY - 68) / 29)**2))
    return (scale[..., None] * np.clip(field, -2.1, 2.1)).astype('f')


def smooth(a, r):
    if r < 2:
        return gaussian_filter(a, (r, r, 0), mode='reflect', truncate=3)
    # Three box filters approximate a large Gaussian.
    k = 2 * round(r) + 1
    for _ in range(3):
        a = uniform_filter(a, (k, k, 1))
    return a


def error(a, b):
    rough = abs(a - smooth(a, 1.5)) + abs(b - smooth(b, 1.5))
    return (.62 * abs(a - b) + .98 * rough).mean(axis=-1)


def shortest(cost):
    """Continuous minimum-cost seam, one point per column."""
    h, w = cost.shape
    back = np.empty((w, h), dtype=int)
    rows = np.arange(h)
    dp = cost[:, 0]
    adjacent = np.empty((h, 3), 'f')
    adjacent[0, 0] = adjacent[-1, 2] = np.inf
    for x in range(1, w):
        adjacent[:, 1] = dp
        adjacent[1:, 0] = dp[:-1]
        adjacent[:-1, 2] = dp[1:]
        adjacent[:, 0] += 3
        adjacent[:, 2] += 3
        choice = np.argmin(adjacent, axis=1)
        back[x] = rows + choice - 1
        dp = cost[:, x] + adjacent[rows, choice]
    path = np.empty(w, dtype=int)
    path[-1] = dp.argmin()
    for x in range(w - 1, 0, -1):
        path[x - 1] = back[x, path[x]]
    return path


def blend(a, b, mask, valid):
    """Use a narrow cut for detail and progressively wider cuts for illumination."""
    m = mask[..., None].astype('f')
    soft = smooth(m, .50)
    diff = a - b
    result = b + soft * diff
    band = smooth(m, 3)
    weights = valid[..., None] * (.12 + 3.52 * band * (1 - band))
    weighted = np.concatenate((weights * diff, weights), axis=2)
    for s, rad in [(1.15, 1.3), (3, 3.8), (6, 7.5), (11, 12.5)]:
        lo = smooth(weighted, s)
        wide = smooth(m, rad)
        result += lo[..., :3] * ((wide - soft) / np.maximum(lo[..., 3:], .115))
        soft = wide
    return result


def assemble(a, b, c, rng):
    # A supplies the hair and temples, B the eyes, and C the mouth and shoulders.
    a = np.pad(a, ((0, 128 - len(a)), (0, 0), (0, 0)), mode="edge")
    b = np.pad(b, ((24, 41), (10, 10), (0, 0)), mode="edge")
    c = np.pad(c, ((57, 0), (0, 0), (0, 0)), mode="edge")
    b = warp(b, BROW_WEIGHTS @ match(a, b, BROW, False))
    d = error(a, b)
    d[~OVERLAP] = 10000
    bridge = shortest(d[29:48] + .15 * (Y[29:48] - 40)**2) + 29
    sides = []
    target = 25.25 - 1.6 * np.clip((np.arange(87) - 55) / 18, 0, 1)
    penalty = .18 * (np.arange(14, 34)[:, None] - target)**2
    for z in (d, d[:, ::-1]):
        sides.append(shortest(z[:87, 14:34].T + penalty) + 14)
    eyes = ((Y[:87] >= bridge) & (X[:87] >= sides[0][:, None])
            & (127 - X[:87] >= sides[1][:, None]))
    upper = blend(a[:87], b[:87], ~eyes, OVERLAP[:87])
    upper = np.pad(upper, ((0, 41), (0, 0), (0, 0)), mode="edge")

    delta = JAW_WEIGHTS @ match(upper, c, JAW, True)
    geom = shape(rng)
    top = warp(upper, geom - .47 * delta)
    bot = warp(c, geom + .53 * delta)
    target = 72.6 + 4 * np.clip((SIDE - 14) / 23, 0, 1)
    cost = error(top, bot) + (.14 + .18 * (SIDE < 22)) * (Y - target)**2
    cost[:68, SIDE[0] < 32] = 10000
    path = shortest(cost[64:82]) + 64
    return blend(top, bot, Y < path, (Y >= 60) & (Y < 85))


def balance(patches, tone):
    offset = np.median(tone, axis=0) - tone
    lum = offset @ np.array([.299, .587, .114], 'f')
    dc = .68 * np.clip(offset - lum[:, None], -28, 28) + .53 * np.clip(lum[:, None], -44, 44)
    return [p + d * np.minimum(1, np.minimum(p, 255 - p) / 49) for p, d in zip(patches, dc)]


def finish(im, rng):
    gain = rng.normal(1.055, .031)
    bias = (rng.normal(0, 5.4) + rng.normal(0, 3.8, 3)).astype('f')
    adj = bias + (im - 121) * (gain - 1)
    return im + adj * np.minimum(1, np.maximum(0, np.minimum(im, 255 - im) / 28))


@lru_cache(maxsize=2)
def shuffled(block, size):
    # A random permutation per block avoids repeated anchors in ordinary batches.
    return np.random.default_rng([17721, block]).permutation(size)


class Generator:
    def __init__(self):
        with np.load(ROOT / "model.npz", allow_pickle=False) as t:
            self.a, self.b, self.c = t["a"], t["b"], t["c"]
            self.cdf, self.tone, self.offsets = t["cdf"], t["tone"], t["offsets"]
        self.atoms = np.memmap(ROOT / "atoms.bin", dtype='u1', mode='r')

    def atom(self, code):
        # A negative code refers to the same part in the opposite orientation.
        i = code if code >= 0 else ~code
        lo, hi = self.offsets[i:i+2]
        with Image.open(BytesIO(self.atoms[lo:hi])) as im:
            patch = np.asarray(im, dtype='f')
        return (patch if code >= 0 else patch[:, ::-1]), self.tone[i]

    def sample(self, seed):
        rng = np.random.default_rng(seed)
        block, pos = divmod(seed, len(self.a))
        row = shuffled(block, len(self.a))[pos]
        j = np.searchsorted(self.cdf[row], rng.random())
        codes = (self.a[row], self.b[row, j], self.c[row, j])
        flip = rng.random() < .5
        patches, colors = zip(*(self.atom(i) for i in codes))
        a, b, c = balance(patches, np.stack(colors))
        im = finish(assemble(a, b, c, rng), rng)
        if flip:
            im = im[:, ::-1]
        return im.round().clip(0, 255).astype('u1')


@lru_cache(maxsize=1)
def model():
    return Generator()


def write_range(args):
    out, base, lo, hi = args
    gen = model()
    for i in range(lo, hi):
        im = Image.fromarray(gen.sample(base + i))
        im.save(out / f"{i:05d}.png", compress_level=4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not 0 <= args.seed < 2**31 or args.count < 0:
        parser.error("Expected a nonnegative 31-bit seed and nonnegative count.")
    args.out.mkdir(exist_ok=True, parents=True)
    workers = min(6, os.cpu_count() or 1)
    if args.count < 96 or workers == 1:
        write_range((args.out, args.seed, 0, args.count))
    else:
        jobs = [(args.out, args.seed, i, min(i + 16, args.count)) for i in range(0, args.count, 16)]
        with ProcessPoolExecutor(workers) as pool:
            list(pool.map(write_range, jobs))


if __name__ == "__main__":
    main()
