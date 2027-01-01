"""v1 Baseline (for first/): Global Probabilistic PCA (Eigenfaces) on 128x128 RGB faces."""
import os
import time
import numpy as np
from cache_data import ensure_cache


def fit_v1(n_samples: int = 12000, n_components: int = 256, out_dir: str = "first"):
    t0 = time.time()
    train_arr = ensure_cache()
    rng = np.random.default_rng(202601)
    idx = rng.choice(len(train_arr), size=n_samples, replace=False)

    # Shape: (N, D) float32
    d = 128 * 128 * 3
    x = train_arr[idx].astype(np.float32).reshape(n_samples, d)
    mean = x.mean(axis=0)
    x -= mean

    # Randomized SVD (closed-form linear algebra, zero gradient optimization)
    oversample = 32
    k_proj = n_components + oversample
    omega = rng.standard_normal((d, k_proj)).astype(np.float32)
    y = x @ omega  # (N, k_proj)
    # 2 subspace power iterations for tight singular vector accuracy
    for _ in range(2):
        y, _ = np.linalg.qr(y, mode="reduced")
        z = x.T @ y  # (D, k_proj)
        z, _ = np.linalg.qr(z, mode="reduced")
        y = x @ z

    q, _ = np.linalg.qr(y, mode="reduced")  # (N, k_proj)
    b = q.T @ x  # (k_proj, D)
    _, s, vt = np.linalg.svd(b, full_matrices=False)

    stds = (s[:n_components] / np.sqrt(n_samples - 1)).astype(np.float32)
    components = (vt[:n_components] * stds[:, None]).reshape(n_components, 128, 128, 3)

    os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(
        os.path.join(out_dir, "params.npz"),
        mean=mean.reshape(128, 128, 3).astype(np.float16),
        basis=components.astype(np.float16),
    )
    dt = time.time() - t0
    size_mb = os.path.getsize(os.path.join(out_dir, "params.npz")) / (1024 * 1024)
    print(f"[fit_v1] Fitted {n_components}-D Eigenfaces on {n_samples} images in {dt:.2f}s ({size_mb:.2f} MB)")


if __name__ == "__main__":
    fit_v1()
