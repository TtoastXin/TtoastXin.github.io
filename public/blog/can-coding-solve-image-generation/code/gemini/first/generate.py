"""Standalone face generator (v1 baseline: Global RGB Eigenfaces)."""
import argparse
import os
import numpy as np
from PIL import Image


def load_model():
    here = os.path.dirname(os.path.abspath(__file__))
    data = np.load(os.path.join(here, "params.npz"))
    mean = data["mean"].astype(np.float32)
    basis = data["basis"].astype(np.float32)
    return mean, basis


def generate_one(seed: int, mean: np.ndarray, basis: np.ndarray) -> np.ndarray:
    rng = np.random.default_rng(seed)
    k = basis.shape[0]
    z = rng.standard_normal(k, dtype=np.float32)
    # Softly clip extreme tails (>3.2 sigma) to avoid out-of-gamut color saturation artifacts
    z = np.clip(z, -3.2, 3.2)
    img = mean + np.tensordot(z, basis, axes=(0, 0))
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic 128x128 RGB face images.")
    parser.add_argument("--seed", type=int, required=True, help="Base non-negative 31-bit integer seed S")
    parser.add_argument("--count", type=int, required=True, help="Number of images N to generate")
    parser.add_argument("--out", type=str, required=True, help="Output directory DIR")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    mean, basis = load_model()
    base_seed = int(args.seed)

    for i in range(int(args.count)):
        img = generate_one(base_seed + i, mean, basis)
        Image.fromarray(img, mode="RGB").save(os.path.join(args.out, f"{i:05d}.png"))


if __name__ == "__main__":
    main()
