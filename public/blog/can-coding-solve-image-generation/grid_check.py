"""Reproduce the grid diagnostic in 'Can Heuristic Learning Solve Image Generation?'

Run 'python grid_check.py' alongside assets/ and grid_scores.csv. Requires
NumPy and Pillow. To recompute the 5,000 reference scores as well, pass the
path to a flat directory of the official 128px FFHQ PNGs as the only argument.
The CSV supplies the real-photo scores when no image directory is supplied.
All paths are local. Images are never sent anywhere.
"""
from pathlib import Path
import sys
import csv
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent


def score(x):
    """x has shape (batch, 128, 128, 3), uint8 RGB. Return two ratios per photo."""
    y = x.astype(np.float32) @ np.array([.299, .587, .114], np.float32)
    rows = np.abs(np.diff(y, axis=1)).mean(2)
    cols = np.abs(np.diff(y, axis=2)).mean(1)
    d = (rows + cols) * .5

    def ratio(a):
        across = a[:, 1::2]
        within = .5 * (a[:, :-1:2] + a[:, 2::2])
        return across.mean(1) / within.mean(1)

    return np.column_stack((ratio(d), ratio(d[:, 1:-1])))


def load(path):
    with Image.open(path) as im:
        return np.asarray(im.convert('RGB'))


def sheet(name):
    x = load(ROOT / 'assets' / (name + '.png'))
    # Our sheets use 2px gutters. The archived Claude sheet has no gutters.
    stride = 128 if x.shape[0] == 1024 else 130
    assert x.shape == (stride*7 + 128, stride*7 + 128, 3)
    return np.stack([x[i:i+128, j:j+128] for i in range(0, 8*stride, stride)
                     for j in range(0, 8*stride, stride)])


def auc(fake, real):
    diff = fake[:, None] - real[None, :]
    return (diff > 0).mean() + .5 * (diff == 0).mean()


def main():
    with (ROOT / 'grid_scores.csv').open() as f:
        rows = list(csv.DictReader(f))

    def saved(group):
        return np.array([[float(r['ratio']), float(r['shifted'])] for r in rows
                         if r['group'] == group], dtype=np.float32)

    real = saved('ffhq')
    assert real.shape == (5000, 2)
    if len(sys.argv) > 1:
        folder = Path(sys.argv[1])
        q = []
        for start in range(55000, 60000, 50):
            q.append(score(np.stack([load(folder / f'{j:05}.png')
                                     for j in range(start, start + 50)])))
        check = np.concatenate(q)
        np.testing.assert_allclose(check, real, atol=2e-6)
        real = check
    print('FFHQ, first 64', real[:64, 0].mean())
    for name in ('gemini-final', 'astra-final', 'claude-first', 'claude-final',
                 'claude-archive'):
        q = score(sheet(name))
        np.testing.assert_allclose(q, saved(name), atol=2e-6)
        print(name, q[:, 0].mean())
    a = score(sheet('claude-archive'))
    print('Archived Claude vs FFHQ 55064 through 59999')
    print('AUC', auc(a[:, 0], real[64:, 0]))
    print('AUC after one-pixel shift', auc(a[:, 1], real[64:, 1]))


if __name__ == '__main__':
    main()
