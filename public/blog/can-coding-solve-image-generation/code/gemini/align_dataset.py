"""Cluster all 60,000 training faces by facial topology and cache dense 16->32->64 optical-flow alignment."""
import os
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy import ndimage
from cache_data import ensure_cache
from exp_v2_mfa import rgb_to_ycbcr, extract_clustering_features, kmeans_closed_form


ALIGN_META_PATH = "cache/align_meta_v3.npz"
ALIGNED_YCC_PATH = "cache/aligned_ycc_u8.npy"
U64_PATH = "cache/u64_f16.npy"
V64_PATH = "cache/v64_f16.npy"


def smooth2d(arr: np.ndarray, sigma: float) -> np.ndarray:
    return ndimage.gaussian_filter1d(
        ndimage.gaussian_filter1d(arr, sigma, axis=1, mode="nearest"),
        sigma, axis=2, mode="nearest",
    )


def local_norm_fast(y: np.ndarray, sigma: float = 2.2) -> np.ndarray:
    mean = smooth2d(y, sigma)
    diff = y - mean
    var = smooth2d(diff * diff, sigma)
    return diff / (np.sqrt(var) + 3.5)


def batch_warp(imgs: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    is_3d = imgs.ndim == 3
    if is_3d:
        imgs = imgs[..., None]
    n, h, w, c = imgs.shape
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    x = np.clip(xx[None] + u, 0.0, w - 1.001)
    y = np.clip(yy[None] + v, 0.0, h - 1.001)
    x0 = x.astype(np.int32)
    y0 = y.astype(np.int32)
    wx = (x - x0)[..., None]
    wy = (y - y0)[..., None]
    n_idx = np.arange(n, dtype=np.int32)[:, None, None]
    out = (1.0 - wy) * ((1.0 - wx) * imgs[n_idx, y0, x0] + wx * imgs[n_idx, y0, x0 + 1]) + \
          wy * ((1.0 - wx) * imgs[n_idx, y0 + 1, x0] + wx * imgs[n_idx, y0 + 1, x0 + 1])
    return out[..., 0] if is_3d else out


def invert_flow_64(u64: np.ndarray, v64: np.ndarray, n_iter: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Invert smooth diffeomorphic 64x64 flow (u64, v64) via fixed-point Picard iteration."""
    if u64.ndim == 2:
        u_inv, v_inv = invert_flow_64(u64[None], v64[None], n_iter=n_iter)
        return u_inv[0], v_inv[0]
    u_inv = -u64.copy()
    v_inv = -v64.copy()
    for _ in range(n_iter):
        u_inv = -batch_warp(u64, u_inv, v_inv)
        v_inv = -batch_warp(v64, u_inv, v_inv)
    return u_inv, v_inv


def upsample_flow_64_to_128(u64: np.ndarray, v64: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    single = u64.ndim == 2
    if single:
        u64 = u64[None]
        v64 = v64[None]
    u128 = smooth2d(np.repeat(np.repeat(u64.astype(np.float32), 2, axis=1), 2, axis=2), 1.0) * 2.0
    v128 = smooth2d(np.repeat(np.repeat(v64.astype(np.float32), 2, axis=1), 2, axis=2), 1.0) * 2.0
    if single:
        return u128[0], v128[0]
    return u128, v128


def align_cluster_fast(imgs_ycc: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(imgs_ycc)
    yy64, xx64 = np.mgrid[:64, :64].astype(np.float32)
    mask64 = np.exp(-(((yy64 - 33.5) / 23.0) ** 4 + ((xx64 - 31.75) / 20.0) ** 4)).astype(np.float32)

    u = np.zeros((n, 16, 16), dtype=np.float32)
    v = np.zeros((n, 16, 16), dtype=np.float32)
    y128 = imgs_ycc[..., 0]

    for scale, iters, win_sig, du_sig, max_disp in [
        (16, 2, 1.2, 1.0, 2.0),
        (32, 3, 1.6, 1.2, 4.5),
        (64, 3, 2.2, 1.5, 8.5),
    ]:
        if u.shape[1] != scale:
            u = smooth2d(np.repeat(np.repeat(u, 2, axis=1), 2, axis=2), 0.8) * 2.0
            v = smooth2d(np.repeat(np.repeat(v, 2, axis=1), 2, axis=2), 0.8) * 2.0
        step = 128 // scale
        ys = y128.reshape(n, scale, step, scale, step).mean(axis=(2, 4))
        ms = mask64.reshape(scale, 64 // scale, scale, 64 // scale).mean(axis=(1, 3)) if scale < 64 else mask64
        ln_imgs = local_norm_fast(ys, sigma=max(1.4, scale / 32.0 * 1.6))

        for _ in range(iters):
            warped = batch_warp(ln_imgs, u, v)
            tmpl = warped.mean(axis=0)
            tx = np.zeros_like(tmpl)
            ty = np.zeros_like(tmpl)
            tx[:, 1:-1] = 0.5 * (tmpl[:, 2:] - tmpl[:, :-2])
            ty[1:-1, :] = 0.5 * (tmpl[2:, :] - tmpl[:-2, :])
            wx = np.zeros_like(warped)
            wy = np.zeros_like(warped)
            wx[:, :, 1:-1] = 0.5 * (warped[:, :, 2:] - warped[:, :, :-2])
            wy[:, 1:-1, :] = 0.5 * (warped[:, 2:, :] - warped[:, :-2, :])
            ix = 0.5 * (tx[None] + wx)
            iy = 0.5 * (ty[None] + wy)
            dt = warped - tmpl[None]

            a11 = smooth2d(ix * ix, win_sig) + 0.025
            a22 = smooth2d(iy * iy, win_sig) + 0.025
            a12 = smooth2d(ix * iy, win_sig)
            b1 = -smooth2d(ix * dt, win_sig)
            b2 = -smooth2d(iy * dt, win_sig)

            det = a11 * a22 - a12 * a12 + 1e-6
            du = smooth2d((a22 * b1 - a12 * b2) / det, du_sig)
            dv = smooth2d((-a12 * b1 + a11 * b2) / det, du_sig)
            u = np.clip((u + du) * ms[None], -max_disp, max_disp)
            v = np.clip((v + dv) * ms[None], -max_disp, max_disp)

    u = smooth2d(u, 1.4)
    v = smooth2d(v, 1.4)
    u -= u.mean(axis=0, keepdims=True)
    v -= v.mean(axis=0, keepdims=True)

    u128, v128 = upsample_flow_64_to_128(u, v)
    aligned = batch_warp(imgs_ycc, u128, v128)
    return aligned, u, v


def ensure_aligned_dataset(k_clusters: int = 300):
    train_arr = ensure_cache()
    if (
        os.path.exists(ALIGN_META_PATH)
        and os.path.exists(ALIGNED_YCC_PATH)
        and os.path.exists(U64_PATH)
        and os.path.exists(V64_PATH)
    ):
        meta = np.load(ALIGN_META_PATH)
        aligned_ycc = np.load(ALIGNED_YCC_PATH, mmap_mode="r")
        u64 = np.load(U64_PATH, mmap_mode="r")
        v64 = np.load(V64_PATH, mmap_mode="r")
        return train_arr, meta["labels"], aligned_ycc, u64, v64

    t0 = time.time()
    print(f"[align] Clustering 60,000 faces into ~{k_clusters} topology modes...")
    feats = extract_clustering_features(train_arr)
    labels, _ = kmeans_closed_form(feats, k=k_clusters, n_iter=35, min_size=80, seed=202603)
    k_actual = int(labels.max() + 1)
    counts = np.bincount(labels, minlength=k_actual)
    print(f"[align] Got {k_actual} face clusters (min={counts.min()}, med={int(np.median(counts))}, max={counts.max()})")

    n = len(train_arr)
    aligned_mm = np.lib.format.open_memmap(ALIGNED_YCC_PATH, mode="w+", dtype=np.uint8, shape=(n, 128, 128, 3))
    u64_mm = np.lib.format.open_memmap(U64_PATH, mode="w+", dtype=np.float16, shape=(n, 64, 64))
    v64_mm = np.lib.format.open_memmap(V64_PATH, mode="w+", dtype=np.float16, shape=(n, 64, 64))

    t1 = time.time()

    def process_cluster(c: int):
        idx = np.where(labels == c)[0]
        imgs_ycc = rgb_to_ycbcr(train_arr[idx])
        aligned, u, v = align_cluster_fast(imgs_ycc)
        aligned_mm[idx] = np.clip(np.rint(aligned), 0, 255).astype(np.uint8)
        u64_mm[idx] = u.astype(np.float16)
        v64_mm[idx] = v.astype(np.float16)

    with ThreadPoolExecutor(max_workers=10) as ex:
        list(ex.map(process_cluster, range(k_actual)))

    aligned_mm.flush()
    u64_mm.flush()
    v64_mm.flush()
    np.savez(ALIGN_META_PATH, labels=labels)
    print(f"[align] Flow-aligned 60,000 faces in {time.time() - t1:.2f}s (total {time.time() - t0:.2f}s)")
    return (
        train_arr,
        labels,
        np.load(ALIGNED_YCC_PATH, mmap_mode="r"),
        np.load(U64_PATH, mmap_mode="r"),
        np.load(V64_PATH, mmap_mode="r"),
    )


if __name__ == "__main__":
    ensure_aligned_dataset()
