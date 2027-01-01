"""Standalone 128x128 RGB face photo generator (final version: v13).

Method summary (zero neural networks, zero pretrained models, zero gradient optimization):
1. Hierarchical Deformable Backbone (699 joint modes fitted on 60,000 FFHQ photos, every mode >= 50 photos):
   - Clustered with full-128x128 high-pass gradient energy features (separating thin eyeglasses, bangs, teeth, pose)
     and bicubic illumination-invariant multi-scale Lucas-Kanade dense optical flow alignment, then sub-partitioned
     by outer 32x32 scene & hair palette with L1-median central-face occlusion trimming.
   - Multi-resolution frequency-tapered canonical head basis (deconvolved non-negative cluster mean at 120x104,
     12 mid-resolution modes at 60x52, 28 smooth lighting/shading modes at 30x26) + 64x64/32x32 scene basis +
     16x16 diffeomorphic warp field basis.
2. Purely Additive Non-Negative Orthogonal Residual Organ Prototypes (Eyes+Brows+Glasses, Nose+Mouth+Teeth,
   Hair-Crown; every prototype averages >= 52 aligned training faces) + lighting-consistent binocular pupil
   clarity and specular catchlights.
3. Catmull-Rom bicubic geometric unwarping, seamless multi-band head/scene fusion, and 2-pass (5x5 + 3x3)
   morphological range-clamped edge & bokeh restoration with calibrated 3-band natural photographic micro-texture
   (fine sensor/pore grain, mid-fine skin/bokeh band, and anisotropic isophote-tangent hair filaments).
"""
import argparse
import os
import numpy as np
from PIL import Image
from scipy import ndimage


HEAD_Y0, HEAD_Y1 = 6, 126    # 120 rows
HEAD_X0, HEAD_X1 = 12, 116   # 104 cols


def ycbcr_to_rgb_u8(ycc: np.ndarray) -> np.ndarray:
    y = ycc[..., 0]
    cb = ycc[..., 1] - 128.0
    cr = ycc[..., 2] - 128.0
    r = y + 1.402 * cr
    g = y - 0.344136 * cb - 0.714136 * cr
    b = y + 1.772 * cb
    return np.clip(np.rint(np.stack([r, g, b], axis=-1)), 0, 255).astype(np.uint8)


def downsample2x_box(x: np.ndarray) -> np.ndarray:
    h2, w2, c = x.shape[-3], x.shape[-2], x.shape[-1]
    return x.reshape(x.shape[:-3] + (h2 // 2, 2, w2 // 2, 2, c)).mean(axis=(-4, -2))


def upsample2x_bilinear(x: np.ndarray) -> np.ndarray:
    pad_spec = [(0, 0)] * (x.ndim - 3) + [(1, 1), (1, 1), (0, 0)]
    xp = np.pad(x, pad_spec, mode="edge")
    h, w, c = x.shape[-3], x.shape[-2], x.shape[-1]
    vy = np.empty(x.shape[:-3] + (2 * h, w + 2, c), dtype=np.float32)
    vy[..., 0::2, :, :] = 0.75 * xp[..., 1:-1, :, :] + 0.25 * xp[..., :-2, :, :]
    vy[..., 1::2, :, :] = 0.75 * xp[..., 1:-1, :, :] + 0.25 * xp[..., 2:, :, :]
    out = np.empty(x.shape[:-3] + (2 * h, 2 * w, c), dtype=np.float32)
    out[..., :, 0::2, :] = 0.75 * vy[..., :, 1:-1, :] + 0.25 * vy[..., :, :-2, :]
    out[..., :, 1::2, :] = 0.75 * vy[..., :, 1:-1, :] + 0.25 * vy[..., :, 2:, :]
    return out


def gaussian_blur_img(img: np.ndarray, sigma: float) -> np.ndarray:
    tmp = ndimage.gaussian_filter1d(img, sigma, axis=-3, mode="nearest")
    return ndimage.gaussian_filter1d(tmp, sigma, axis=-2, mode="nearest")


def smooth2d_hw(arr: np.ndarray, sigma: float) -> np.ndarray:
    tmp = ndimage.gaussian_filter1d(arr, sigma, axis=-2, mode="nearest")
    return ndimage.gaussian_filter1d(tmp, sigma, axis=-1, mode="nearest")


def warp_bilinear_2d(field: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    h, w = field.shape
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    x = np.clip(xx + u, 0.0, w - 1.001)
    y = np.clip(yy + v, 0.0, h - 1.001)
    x0 = x.astype(np.int32)
    y0 = y.astype(np.int32)
    wx = x - x0
    wy = y - y0
    return (1.0 - wy) * ((1.0 - wx) * field[y0, x0] + wx * field[y0, x0 + 1]) + \
           wy * ((1.0 - wx) * field[y0 + 1, x0] + wx * field[y0 + 1, x0 + 1])


def invert_flow_64_single(u64: np.ndarray, v64: np.ndarray, n_iter: int = 4) -> tuple[np.ndarray, np.ndarray]:
    u_inv = -u64.copy()
    v_inv = -v64.copy()
    for _ in range(n_iter):
        u_inv = -warp_bilinear_2d(u64, u_inv, v_inv)
        v_inv = -warp_bilinear_2d(v64, u_inv, v_inv)
    return u_inv, v_inv


def warp_bicubic_single(img: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    h, w, _ = img.shape
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    x = np.clip(xx + u, 0.0, w - 1.001)
    y = np.clip(yy + v, 0.0, h - 1.001)
    ix0 = np.floor(x).astype(np.int32)
    iy0 = np.floor(y).astype(np.int32)
    tx = (x - ix0)[..., None]
    ty = (y - iy0)[..., None]

    def cr_w(t):
        t2 = t * t
        t3 = t2 * t
        return (
            -0.5 * t + t2 - 0.5 * t3,
            1.0 - 2.5 * t2 + 1.5 * t3,
            0.5 * t + 2.0 * t2 - 1.5 * t3,
            -0.5 * t2 + 0.5 * t3,
        )

    wx = cr_w(tx)
    wy = cr_w(ty)
    xs = [np.clip(ix0 + d, 0, w - 1) for d in (-1, 0, 1, 2)]
    ys = [np.clip(iy0 + d, 0, h - 1) for d in (-1, 0, 1, 2)]

    out = np.zeros_like(img, dtype=np.float32)
    for jy in range(4):
        row = (
            wx[0] * img[ys[jy], xs[0]]
            + wx[1] * img[ys[jy], xs[1]]
            + wx[2] * img[ys[jy], xs[2]]
            + wx[3] * img[ys[jy], xs[3]]
        )
        out += wy[jy] * row
    return out


def make_hann_mask(h_tot: int, w_tot: int, y0: int, y1: int, x0: int, x1: int, border: int) -> np.ndarray:
    mask = np.zeros((h_tot, w_tot), dtype=np.float32)
    wy = np.ones(y1 - y0, dtype=np.float32)
    wx = np.ones(x1 - x0, dtype=np.float32)
    ramp = np.sin(0.5 * np.pi * (np.arange(border, dtype=np.float32) + 0.5) / border) ** 2
    wy[:border] = ramp
    wy[-border:] = ramp[::-1]
    wx[:border] = ramp
    wx[-border:] = ramp[::-1]
    mask[y0:y1, x0:x1] = wy[:, None] * wx[None, :]
    return mask


def sample_organ_proto(low_crop: np.ndarray, prefix: str, params: dict, rng: np.random.Generator) -> np.ndarray:
    lo2 = downsample2x_box(low_crop).ravel()
    u = (lo2 - params[f"{prefix}_x_mu"]) @ params[f"{prefix}_proj_x"]
    diff = u[None, :] - params[f"{prefix}_u_means"]
    maha = 0.5 * np.sum((diff * diff) * params[f"{prefix}_inv_u_vars"], axis=1)
    log_post = params[f"{prefix}_log_pi"] - params[f"{prefix}_log_det_u"] - maha
    log_post -= log_post.max()
    probs = np.exp(np.clip(log_post, -30.0, 0.0))
    probs /= probs.sum()

    c1 = int(rng.choice(len(probs), p=probs))
    c2 = int(rng.choice(len(probs), p=probs))
    w1 = float(rng.uniform(0.68, 0.92))
    p1 = params[f"{prefix}_protos_q"][c1].astype(np.float32) * float(params[f"{prefix}_protos_s"][c1])
    p2 = params[f"{prefix}_protos_q"][c2].astype(np.float32) * float(params[f"{prefix}_protos_s"][c2])
    return w1 * p1 + (1.0 - w1) * p2


def add_binocular_catchlights(can_img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = can_img.copy()
    y_l = out[51:64, 38:53, 0]
    y_r = out[51:64, 75:90, 0]
    min_l = float(y_l.min())
    min_r = float(y_r.min())
    mean_l = float(out[46:68, 33:58, 0].mean())
    mean_r = float(out[46:68, 70:95, 0].mean())

    if min_l < 78.0 and min_r < 78.0 and (mean_l - min_l) > 25.0 and (mean_r - min_r) > 25.0:
        ly_i, lx_i = np.unravel_index(int(np.argmin(y_l)), y_l.shape)
        ry_i, rx_i = np.unravel_index(int(np.argmin(y_r)), y_r.shape)
        py_l, px_l = 51.0 + ly_i, 38.0 + lx_i
        py_r, px_r = 51.0 + ry_i, 75.0 + rx_i

        light_dx = float(out[35:80, 72:98, 0].mean() - out[35:80, 30:56, 0].mean())
        off_x = np.clip(light_dx / 25.0, -1.1, 1.1) + float(rng.uniform(-0.35, 0.35))
        off_y = float(rng.uniform(-1.15, -0.45))
        amp = float(rng.uniform(32.0, 56.0))
        sig2 = 2.0 * (0.72 ** 2)

        yy, xx = np.mgrid[:128, :128].astype(np.float32)
        for py, px in ((py_l, px_l), (py_r, px_r)):
            pupil_g = np.exp(-((yy - py) ** 2 + (xx - px) ** 2) / (2.0 * 1.45 ** 2))
            out[..., 0] -= 9.0 * pupil_g
            glint = np.exp(-((yy - (py + off_y)) ** 2 + (xx - (px + off_x)) ** 2) / sig2)
            out[..., 0] += amp * glint
            out[..., 1] = out[..., 1] * (1.0 - 0.35 * glint) + 128.0 * (0.35 * glint)
            out[..., 2] = out[..., 2] * (1.0 - 0.35 * glint) + 128.0 * (0.35 * glint)
    return out


def finish_photographic_detail(img_ycc: np.ndarray, rng: np.random.Generator, head_mask: np.ndarray) -> np.ndarray:
    """2-pass (5x5 + 3x3) halo-free morphological range-clamped edge restoration + 3-band natural spectrum."""
    out = img_ycc.copy()
    y = out[..., 0]

    # Pass 1: Mid-scale (64x64 / 32x32) 5x5 range-clamped edge & bokeh restoration
    g16 = ndimage.gaussian_filter(y, sigma=1.55, mode="nearest")
    g34 = ndimage.gaussian_filter(y, sigma=3.40, mode="nearest")
    gx1 = np.zeros_like(g16)
    gy1 = np.zeros_like(g16)
    gx1[:, 1:-1] = 0.5 * (g16[:, 2:] - g16[:, :-2])
    gy1[1:-1, :] = 0.5 * (g16[2:, :] - g16[:-2, :])
    gm1 = np.hypot(gx1, gy1)
    gate1 = (gm1 * gm1) / (gm1 * gm1 + 9.5)
    ymin5 = ndimage.minimum_filter(y, size=5, mode="nearest") - 1.0
    ymax5 = ndimage.maximum_filter(y, size=5, mode="nearest") + 1.4
    y = np.clip(y + (0.45 + 0.55 * head_mask) * gate1 * (0.78 * (y - g16) + 0.40 * (g16 - g34)), ymin5, ymax5)

    # Pass 2: Fine 1-pixel edge crispness inside 3x3 morphological bounds
    g08 = ndimage.gaussian_filter(y, sigma=0.78, mode="nearest")
    g18 = ndimage.gaussian_filter(y, sigma=1.80, mode="nearest")
    gx = np.zeros_like(g08)
    gy = np.zeros_like(g08)
    gx[:, 1:-1] = 0.5 * (g08[:, 2:] - g08[:, :-2])
    gy[1:-1, :] = 0.5 * (g08[2:, :] - g08[:-2, :])
    gmag = np.hypot(gx, gy)
    edge_gate = (gmag * gmag) / (gmag * gmag + 7.5)

    ymin3 = ndimage.minimum_filter(y, size=3, mode="nearest") - 1.5
    ymax3 = ndimage.maximum_filter(y, size=3, mode="nearest") + 1.9
    boost_w = (0.35 + 0.65 * head_mask) * edge_gate
    y_deconv = np.clip(y + boost_w * (0.98 * (y - g08) + 0.48 * (g08 - g18)), ymin3, ymax3)

    # 3-band natural photographic spectrum restoration
    n1 = rng.standard_normal((128, 128)).astype(np.float32)
    n1_hi = n1 - ndimage.gaussian_filter(n1, sigma=0.92, mode="nearest")
    n1_hi /= (np.std(n1_hi) + 1e-6)

    n2 = ndimage.gaussian_filter(rng.standard_normal((128, 128)).astype(np.float32), sigma=0.65, mode="nearest")
    n2_mid = n2 - ndimage.gaussian_filter(n2, sigma=1.85, mode="nearest")
    n2_mid /= (np.std(n2_mid) + 1e-6)

    n_str = ndimage.gaussian_filter(rng.standard_normal((128, 128)).astype(np.float32), sigma=0.48, mode="nearest")
    n_str -= ndimage.gaussian_filter(n_str, sigma=2.10, mode="nearest")
    inv_g = 1.0 / (gmag + 2.2)
    tx, ty = -gy * inv_g, gx * inv_g
    yy, xx = np.meshgrid(np.arange(128, dtype=np.float32), np.arange(128, dtype=np.float32), indexing="ij")
    strand_acc = n_str.copy()
    for step in (-1.5, -0.75, 0.75, 1.5):
        xs = np.clip(np.rint(xx + step * tx).astype(np.int32), 0, 127)
        ys = np.clip(np.rint(yy + step * ty).astype(np.int32), 0, 127)
        strand_acc += 0.75 * n_str[ys, xs]
    strand_acc -= ndimage.gaussian_filter(strand_acc, sigma=1.8, mode="nearest")
    strand_acc /= (np.std(strand_acc) + 1e-6)

    inner_skin = np.exp(-(((yy - 72.0) / 28.0) ** 2 + ((xx - 63.5) / 22.5) ** 2))
    hair_zone = np.clip(head_mask - 0.76 * inner_skin, 0.0, 1.0)
    bg_activity = gm1 / (gm1 + 4.5)
    bg_weight = (1.0 - head_mask) * (0.48 + 0.95 * bg_activity)
    tone_env = np.clip(4.0 * (y_deconv / 255.0) * (1.0 - y_deconv / 255.0) + 0.16, 0.16, 1.05)

    out[..., 0] = y_deconv + tone_env * (
        (1.38 * head_mask + 1.12 * bg_weight) * n1_hi
        + (0.78 * head_mask + 0.90 * bg_weight) * n2_mid
        + 2.85 * hair_zone * (0.25 + 0.75 * edge_gate) * strand_acc
    )

    for ch in (1, 2):
        cp = out[..., ch]
        cg = ndimage.gaussian_filter(cp, sigma=1.10, mode="nearest")
        cmin = ndimage.minimum_filter(cp, size=3, mode="nearest")
        cmax = ndimage.maximum_filter(cp, size=3, mode="nearest")
        nc_hi = rng.standard_normal((128, 128)).astype(np.float32)
        nc_hi -= ndimage.gaussian_filter(nc_hi, sigma=0.9, mode="nearest")
        out[..., ch] = np.clip(cp + 0.22 * boost_w * (cp - cg), cmin, cmax) + 0.22 * tone_env * nc_hi

    return out


class FacePhotoGenerator:
    def __init__(self, params_path: str):
        raw = np.load(params_path)
        self.p = {k: raw[k] for k in raw.files}
        self.cdf = np.cumsum(self.p["j_weights"].astype(np.float64))
        self.cdf[-1] = 1.0

        hh, hw = HEAD_Y1 - HEAD_Y0, HEAD_X1 - HEAD_X0
        yy128, xx128 = np.mgrid[:128, :128].astype(np.float32)
        r_head = (((yy128 - 66.0) / 47.0) ** 2 + ((xx128 - 63.5) / 38.5) ** 2)
        neck_ext = 0.86 * np.exp(-(((yy128 - 114.0) / 16.0) ** 2 + ((xx128 - 63.5) / 28.5) ** 2))
        can_mask = np.maximum(np.clip((1.08 - r_head) / 0.42, 0.0, 1.0).astype(np.float32), neck_ext)
        box_win = make_hann_mask(128, 128, HEAD_Y0, HEAD_Y1, HEAD_X0, HEAD_X1, border=8)
        self.can_head_mask = ndimage.gaussian_filter(can_mask * box_win, sigma=3.0)[:, :, None]

        ey_y0, ey_y1, ey_x0, ey_x1 = 38 - HEAD_Y0, 70 - HEAD_Y0, 24 - HEAD_X0, 104 - HEAD_X0
        mo_y0, mo_y1, mo_x0, mo_x1 = 68 - HEAD_Y0, 112 - HEAD_Y0, 34 - HEAD_X0, 94 - HEAD_X0
        hr_y0, hr_y1, hr_x0, hr_x1 = 6 - HEAD_Y0, 42 - HEAD_Y0, 18 - HEAD_X0, 110 - HEAD_X0
        self.coords = (ey_y0, ey_y1, ey_x0, ey_x1, mo_y0, mo_y1, mo_x0, mo_x1, hr_y0, hr_y1, hr_x0, hr_x1)
        self.m_eye = make_hann_mask(hh, hw, ey_y0, ey_y1, ey_x0, ey_x1, border=5)[ey_y0:ey_y1, ey_x0:ey_x1, None]
        self.m_mo = make_hann_mask(hh, hw, mo_y0, mo_y1, mo_x0, mo_x1, border=5)[mo_y0:mo_y1, mo_x0:mo_x1, None]
        self.m_hr = make_hann_mask(hh, hw, hr_y0, hr_y1, hr_x0, hr_x1, border=6)[hr_y0:hr_y1, hr_x0:hr_x1, None]

    def generate_one(self, seed: int) -> np.ndarray:
        rng = np.random.default_rng(int(seed))
        p = self.p
        jc = int(np.searchsorted(self.cdf, rng.random()))
        r_hi = p["head_hi_q"].shape[1]
        r_lo = p["head_lo_q"].shape[1]
        rank = r_hi + r_lo
        z = np.clip(rng.standard_normal(rank, dtype=np.float32), -3.0, 3.0)

        z_s = z.copy()
        z_s[:10] *= 1.28
        z_s[10:] *= 0.70
        s_basis = p["s32_q"][jc].astype(np.float32) * p["s32_s"][jc][:, None, None, None].astype(np.float32)
        s32_delta = np.tensordot(z_s, s_basis, axes=(0, 0))
        s64 = p["s64_mu"][jc].astype(np.float32) + upsample2x_bilinear(s32_delta)
        s128_low = upsample2x_bilinear(s64)

        z_h = z * 1.15
        h_mu = p["head_mu"][jc].astype(np.float32)
        b_hi = p["head_hi_q"][jc].astype(np.float32) * p["head_hi_s"][jc][:, None, None, None].astype(np.float32)
        b_lo = p["head_lo_q"][jc].astype(np.float32) * p["head_lo_s"][jc][:, None, None, None].astype(np.float32)
        delta_60 = np.tensordot(z_h[:r_hi], b_hi, axes=(0, 0)) + upsample2x_bilinear(
            np.tensordot(z_h[r_hi:], b_lo, axes=(0, 0))
        )
        h_can = h_mu + upsample2x_bilinear(delta_60)

        ey_y0, ey_y1, ey_x0, ey_x1, mo_y0, mo_y1, mo_x0, mo_x1, hr_y0, hr_y1, hr_x0, hr_x1 = self.coords
        hr_d = sample_organ_proto(h_can[hr_y0:hr_y1, hr_x0:hr_x1, :], "hr", p, rng)
        hr_d -= gaussian_blur_img(hr_d, sigma=2.2)
        h_can[hr_y0:hr_y1, hr_x0:hr_x1, :] += self.m_hr * hr_d * 0.92

        ey_d = sample_organ_proto(h_can[ey_y0:ey_y1, ey_x0:ey_x1, :], "ey", p, rng)
        ey_d -= gaussian_blur_img(ey_d, sigma=2.0)
        h_can[ey_y0:ey_y1, ey_x0:ey_x1, :] += self.m_eye * ey_d * 0.96

        mo_d = sample_organ_proto(h_can[mo_y0:mo_y1, mo_x0:mo_x1, :], "mo", p, rng)
        mo_d -= gaussian_blur_img(mo_d, sigma=2.0)
        h_can[mo_y0:mo_y1, mo_x0:mo_x1, :] += self.m_mo * mo_d * 0.96

        can_full = np.zeros((128, 128, 3), dtype=np.float32)
        can_full[HEAD_Y0:HEAD_Y1, HEAD_X0:HEAD_X1] = h_can
        can_full = add_binocular_catchlights(can_full, rng)

        fl_b = p["fl16_q"][jc].astype(np.float32) * p["fl16_s"][jc][:, None, None, None].astype(np.float32)
        fl16 = p["fl16_mu"][jc].astype(np.float32) + np.tensordot(z_h, fl_b, axes=(0, 0))
        fl64 = upsample2x_bilinear(upsample2x_bilinear(fl16))
        u64 = smooth2d_hw(fl64[..., 0], 0.9)
        v64 = smooth2d_hw(fl64[..., 1], 0.9)
        u64_inv, v64_inv = invert_flow_64_single(u64, v64, n_iter=4)
        u128_inv = smooth2d_hw(np.repeat(np.repeat(u64_inv, 2, axis=0), 2, axis=1), 1.0) * 2.0
        v128_inv = smooth2d_hw(np.repeat(np.repeat(v64_inv, 2, axis=0), 2, axis=1), 1.0) * 2.0

        w_mask = np.clip(warp_bicubic_single(self.can_head_mask, u128_inv, v128_inv), 0.0, 1.0)
        w_head = warp_bicubic_single(can_full, u128_inv, v128_inv)

        wh_low = upsample2x_bilinear(upsample2x_bilinear(downsample2x_box(downsample2x_box(w_head))))
        fused = (w_mask * wh_low + (1.0 - w_mask) * s128_low) + w_mask * (w_head - wh_low)
        final_ycc = finish_photographic_detail(fused, rng, w_mask[..., 0])
        return ycbcr_to_rgb_u8(final_ycc)


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic 128x128 RGB face photos.")
    parser.add_argument("--seed", type=int, required=True, help="Base non-negative 31-bit integer seed S")
    parser.add_argument("--count", type=int, required=True, help="Number of images N to generate")
    parser.add_argument("--out", type=str, required=True, help="Output directory DIR")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    here = os.path.dirname(os.path.abspath(__file__))
    gen = FacePhotoGenerator(os.path.join(here, "params.npz"))
    base_seed = int(args.seed)

    for i in range(int(args.count)):
        img = gen.generate_one(base_seed + i)
        Image.fromarray(img, mode="RGB").save(os.path.join(args.out, f"{i:05d}.png"))


if __name__ == "__main__":
    main()
