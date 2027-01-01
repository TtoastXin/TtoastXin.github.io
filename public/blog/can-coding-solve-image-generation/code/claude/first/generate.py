"""首版生成器：整图 PCA + 高斯系数。用法: python generate.py --seed S --count N --out DIR"""
import argparse, os
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--count", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    p = np.load(os.path.join(HERE, "params.npz"))
    mean, std = p["mean"], p["std"]
    basis = p["pcs"].astype(np.float32) * std[:, None]
    for i in range(a.count):
        z = np.random.default_rng(a.seed + i).standard_normal(len(std)).astype(np.float32)
        x = mean + z @ basis
        img = np.clip(x * 255 + 0.5, 0, 255).astype(np.uint8).reshape(128, 128, 3)
        Image.fromarray(img).save(os.path.join(a.out, f"{i:05d}.png"))

if __name__ == "__main__":
    main()
