"""Sample a top, an eye strip and a bottom from disjoint patch banks."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parent


def smooth(im, r):
    return gaussian_filter(im, (r, r, 0), mode="reflect")


def join(a, b):
    # Find a continuous left-to-right join by shortest path in a strip.
    h, w = a.shape[:2]
    error = np.mean(abs(a-b), axis=-1)
    error += (.65 * (np.arange(h) - (h-1)*.5)**2)[:, None]
    cost = error[:, 0]
    prev = np.zeros((w, h), dtype=np.int16)
    for x in range(1, w):
        adjacent = np.lib.stride_tricks.sliding_window_view(np.pad(cost, 1, constant_values=np.inf), 3)
        choice = np.argmin(adjacent + [2, 0, 2], axis=1)
        prev[x] = np.arange(h) + choice - 1
        cost = error[:, x] + adjacent[np.arange(h), choice]
    path = np.zeros(w, dtype=int)
    path[-1] = cost.argmin()
    for x in range(w-1, 0, -1):
        path[x-1] = prev[x, path[x]]
    m = (np.arange(h)[:, None, None] <= path[None, :, None]).astype('f')
    low = smooth(a-b, 2)
    return b + (a-b-low)*smooth(m, .85) + low*smooth(m, 3.25)


class Generator:
    def __init__(self):
        self.banks = [np.load(ROOT / f"strips{i}.npy", mmap_mode='r') for i in range(3)]
        self.top, self.mid, self.bot = [np.load(ROOT / f"match{i}.npy") for i in range(3)]
        self.sq = [np.einsum("ij,ij->i", m, m) for m in (self.top[0], self.bot[0])]

    def sample(self, seed):
        rng = np.random.default_rng(seed)
        i = rng.integers(len(self.banks[1]))
        j = np.argmin(self.sq[0] - 2 * (self.top[0] @ self.mid[0, i]))
        k = np.argmin(self.sq[1] - 2 * (self.bot[0] @ self.mid[1, i]))
        a, b, c = [s[t].astype('f') for s, t in zip(self.banks, [j, i, k])]
        im = np.concatenate((a[:-22], join(a[-22:], b[:22]), b[22:-22],
                             join(b[-22:], c[:22]), c[22:]), axis=0)
        if rng.random() < .5:
            im = im[:, ::-1]
        return im.round().clip(0, 255).astype('u1')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    gen = Generator()
    for i in range(args.count):
        Image.fromarray(gen.sample(args.seed+i)).save(args.out / f"{i:05d}.png")


if __name__ == "__main__":
    main()
