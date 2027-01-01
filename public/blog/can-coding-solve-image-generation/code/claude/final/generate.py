#!/usr/bin/env python3
"""人脸照片生成器：无神经网络、无预训练模型、无梯度优化；运行时只读同目录 params/，只依赖 numpy。

    python generate.py --seed S --count N --out DIR [--jobs J]

写出 DIR/00000.png ... 编号 i 的图片只由种子 S+i 决定（每张图各用一个随机数发生器、单独计算）。

流程（由粗到细，每级把 S/2 的图放大到 S）：
  4x4   ：逐维高斯化后的混合高斯，抽 32 个候选，按密度比重采样一个；
  8..128：1) 采样局部对数能量场（逐位置岭回归 + 主成分混合高斯）；
          2) 在能量场归一化的 Haar 细节上，用 2x2 格小窗口的条件混合高斯做迭代去噪采样，
             重叠窗口取平均，再加一项闭式拟合的线性残差修正；
          3) 逐格能量分位数校正；
          4) 在低分辨率各级，用核岭回归拟合的“真/生成”对数密度比做多轮 Metropolis 接受/拒绝。
"""
import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
import argparse, json, struct, sys, zlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
F = np.float32
CM = np.array([[1, 1, 1], [1, 0, -1], [1, -2, 1]], F); CM /= np.linalg.norm(CM, axis=1, keepdims=True)   # RGB -> 亮度/色度正交基
LUM = np.array([.299, .587, .114], F)
SGN = np.array([-1, -1, -1, 1, 1, 1, -1, -1, -1], F)      # 水平镜像时细节 (h,v,q)x3 色 的符号
E0, EPS = 0.002, 0.0015
PRUNE = 9.0                                               # 门控对数权重低于最大值这么多的分量不参与计算


def load(name): return np.load(os.path.join(HERE, "params", name + ".npy"), mmap_mode="r")
def f32(name): return np.ascontiguousarray(load(name), F)


# ---------------------------------------------------------------- 图像与 Haar 细节（数组形状 (1,s,s,c)）
def klt(a): return a @ CM.T
def split(x):
    p, q, r, t = x[:, 0::2, 0::2], x[:, 0::2, 1::2], x[:, 1::2, 0::2], x[:, 1::2, 1::2]
    return (p+q+r+t)/4, np.stack([(p-q+r-t)/2, (p+q-r-t)/2, (p-q-r+t)/2], 3) @ CM.T
def merge(a, d):
    d = d @ CM; h, v, q = d[..., 0, :]/2, d[..., 1, :]/2, d[..., 2, :]/2; n, s = a.shape[:2]; x = np.empty((n, 2*s, 2*s, 3), F)
    x[:, 0::2, 0::2] = a+h+v+q; x[:, 0::2, 1::2] = a-h+v-q; x[:, 1::2, 0::2] = a+h-v-q; x[:, 1::2, 1::2] = a-h-v+q
    return x
def pool2(z): return 0.25*(z[:, 0::2, 0::2]+z[:, 1::2, 0::2]+z[:, 0::2, 1::2]+z[:, 1::2, 1::2])
def edge(z, r): return np.pad(z, ((0, 0), (r, r), (r, r), (0, 0)), mode="edge")
def up2(z):
    p = edge(z, 1); t = z.shape[1]; o = np.empty((len(z), 2*t, 2*t, z.shape[3]), F)
    for i in (0, 1):
        for j in (0, 1): o[:, i::2, j::2] = .5625*p[:, 1:-1, 1:-1]+.1875*p[:, 2*i:t+2*i, 1:-1]+.1875*p[:, 1:-1, 2*j:t+2*j]+.0625*p[:, 2*i:t+2*i, 2*j:t+2*j]
    return o
def upto(E, s):
    while E.shape[1] < s: E = up2(E)
    return E
def downto(z, t):
    while z.shape[1] > t: z = pool2(z)
    return z
def blur3(P):
    Q = edge(P, 1); Q = .25*Q[:, :-2]+.5*Q[:, 1:-1]+.25*Q[:, 2:]; return .25*Q[:, :, :-2]+.5*Q[:, :, 1:-1]+.25*Q[:, :, 2:]
def power(d): return np.stack([(d[..., 0]**2).mean(-1), (d[..., 1:]**2).mean((-1, -2))], -1)
def lg(P): return (0.5*np.log(P+E0**2)).astype(F)
def lim(A, B): p = A*B; pos = p > 0; return np.where(pos, 2*p/np.where(pos, A+B, 1), 0).astype(F)     # 限幅斜率
def slopes(k): p = edge(k, 1); c = k; return lim(c-p[:, 1:-1, :-2], p[:, 1:-1, 2:]-c), lim(c-p[:, :-2, 1:-1], p[:, 2:, 1:-1]-c)


# ---------------------------------------------------------------- 单调映射（分位数对应）
def mapq(v, A, B):
    """v (d,)；A,B (d,k) 递增结点：逐维分段线性映射，两端有限外推"""
    i = (v[:, None] >= A[:, 1:-1]).sum(1); j = np.arange(len(v)); a0, a1, b0, b1 = A[j, i], A[j, i+1], B[j, i], B[j, i+1]
    return (b0+np.clip((v-a0)/np.maximum(a1-a0, 1e-5), -0.5, 1.3)*(b1-b0)).astype(F)
def interp(l, A, B):
    """l (s,s)；A,B (s,s,k)：逐位置分段线性映射，两端平移外推"""
    i = (l[..., None] >= A).sum(-1).clip(1, A.shape[-1]-1)[..., None]; g = lambda T, k: np.take_along_axis(T, k, -1)[..., 0]; a0, a1, b0, b1 = g(A, i-1), g(A, i), g(B, i-1), g(B, i)
    t = (l-a0)/np.maximum(a1-a0, 1e-6); return np.where(t < 0, b0+(l-a0), np.where(t > 1, b1+(l-a1), b0+t*(b1-b0)))


# ---------------------------------------------------------------- 能量场模型
def sat(a, t):
    a = np.clip(a, 0, 1); y = a@LUM; mx, mn = a.max(-1), a.min(-1)
    return downto(np.stack([np.exp(-(1-mx)/0.05), np.exp(-(1-mn)/0.05), np.exp(-mn/0.05), np.exp(-mx/0.05), 4*(y-.5)**2], -1), t).astype(F)
def cellf(a, t):
    """父图 a (1,s,s,3) -> 每格特征 (1,t,t,m)：像素、梯度能量、饱和度、各粗级能量场、斜率能量"""
    k = klt(a); p = edge(k, 1); g = ((p[:, 1:-1, 2:]-k)**2+(p[:, 1:-1, :-2]-k)**2+(p[:, 2:, 1:-1]-k)**2+(p[:, :-2, 1:-1]-k)**2)/4
    g = np.exp(2*lg(np.stack([g[..., 0], g[..., 1:].mean(-1)], -1))); f = [downto(k, t)*2, 0.5*np.log(downto(g, t)+E0**2)*0.5, sat(a, t)]; y = a
    for _ in range(3):
        if y.shape[1] < 4: break
        y, d = split(y); P = downto(power(d), t); f.append(upto(lg(blur3(P) if P.shape[1] > 4 else P), t)*0.5)
    h, v = slopes(k); P = np.stack([h[..., 0]**2+v[..., 0]**2, (h[..., 1:]**2+v[..., 1:]**2).mean(-1)], -1)*0.2; f.append(lg(blur3(downto(P, t)))*0.5)
    return np.concatenate(f, -1).astype(F)
class LocReg:
    """逐位置局部线性回归：窗口内的格特征 + 整图主成分；左半位置各有一组系数，右半用镜像"""
    def __init__(s, n, h, t):
        s.gm, s.gU, s.gs, s.B, s.h = f32(n+"_gm"), f32(n+"_gU"), F(load(n+"_gs")), f32(n+"_B"), h; k = np.arange(2*h+1); y, x = np.mgrid[0:t, 0:t//2]; s.t = t
        s.iy = (y.ravel()[:, None]+k)[:, :, None]; s.ix = (x.ravel()[:, None]+k)[:, None, :]; s.B = s.B.reshape(t*t//2, -1, s.B.shape[-1])
    def gl(s, C): return ((C.reshape(-1)-s.gm)@s.gU)*s.gs
    def half(s, C):
        P = edge(C, s.h)[0]; n = len(s.iy); X = np.concatenate([P[s.iy, s.ix].reshape(n, -1), np.broadcast_to(s.gl(C), (n, s.gU.shape[1])), np.ones((n, 1), F)], 1); return np.matmul(X[:, None], s.B)[:, 0].reshape(1, s.t, s.t//2, -1)
    def __call__(s, C, Cf): return np.concatenate([s.half(C), s.half(Cf)[:, :, ::-1]], 2)
class Energy:
    def __init__(s, S):
        n = f"E{S}"; s.t = min(S//2, 32); s.full = S//2; s.reg, s.var = LocReg(n+"_reg", 2, s.t), LocReg(n+"_var", 1, s.t)
        for k in ("mc", "Uc", "sc", "gLi", "gb", "gcst", "muc", "muq", "G", "L", "sr", "UT", "mr", "qg", "qt", "sg0"): setattr(s, k, f32(f"{n}_{k}"))
        s.nq = s.muq.shape[1]
    def prep(s, a, rng):
        """与父图有关的量；同时抽定混合分量 k"""
        C, Cf = cellf(a, s.t), cellf(a[:, :, ::-1], s.t); c = ((s.reg.gl(C)-s.mc)@s.Uc)/s.sc; e = np.matmul(s.gLi, c)-s.gb; lp = s.gcst-0.5*(e**2).sum(1); p = np.exp(lp-lp.max()); p = np.cumsum(p/p.sum())
        k = min(int((p < rng.random()).sum()), len(p)-1); s.m = s.reg(C, Cf); s.sg = np.exp(np.clip(0.5*s.var(C, Cf)+0.63, -1.8, 0.7)+s.sg0).astype(F); s.q0 = s.muq[k]+(c-s.muc[k])@s.G[k]; s.Lk = s.L[k]
    def __call__(s, z):
        """隐变量 z -> 细节网格上的对数能量 (1,S/2,S/2,2)"""
        q = z.copy(); q[:s.nq] = s.q0+s.Lk@z[:s.nq]; r = s.m+s.sg*((q*s.sr)@s.UT+s.mr).reshape(s.m.shape); return upto(mapq(r.reshape(-1), s.qg, s.qt).reshape(r.shape), s.full)


# ---------------------------------------------------------------- 细节模型：小窗口条件混合 + 重叠去噪 + 线性残差修正
WC = None
def ctx_weight():
    y, x = np.mgrid[0:6, 0:6]; d = lambda u: np.maximum(np.maximum(2-u, u-3), 0); return (0.15+0.85*np.exp(-(np.hypot(d(y), d(x))/1.8)**2)).astype(F)
WC = ctx_weight()
class Detail:
    """归一化细节 u (n,n,9) 在噪声 sig 下的后验均值。窗口 2x2 格，按位置分单元，左右镜像共用参数"""
    def __init__(s, S, g):
        n = s.n = S//2; P = s.P = n-1; name = f"U{S}_"; X = list(range((P-1)//2+1)); Y = list(range(P)); gx = [X[i:i+g] for i in range(0, len(X), g)]; gy = [Y[i:i+g] for i in range(0, P, g)]
        if len(gy) > 1 and len(gy[-1]) < g/2: gy[-2] += gy.pop()
        if len(gx) > 1 and len(gx[-1]) < g/2: gx[-2] += gx.pop()
        W, s.sl = [], []
        for ys in gy:
            for xs in gx:
                a = len(W); W += [(len(s.sl), y, x, f) for y in ys for x in xs for f in ((0, 1) if 2*x != P-1 else (0,))]; s.sl.append((a, len(W)))
        s.cell, y, x, fl = np.array(W).T; s.W = len(W); r, q = np.arange(6), np.arange(2)
        s.iy = (y[:, None]+r)[:, :, None]; s.ix = np.where(fl[:, None] == 1, n+3-x[:, None]-r, x[:, None]+r)[:, None, :]; s.uy = (y[:, None]+q)[:, :, None]; s.ux = np.where(fl[:, None] == 1, n-1-x[:, None]-q, x[:, None]+q)[:, None, :]
        s.sg = np.where(fl[:, None] == 1, SGN[None], 1).astype(F)[:, None, None]; s.oy, s.ox, s.flip = y, np.where(fl == 1, P-1-x, x), fl == 1; den = np.zeros((n, n, 1), F)
        for i in (0, 1):
            for j in (0, 1): den[i:i+P, j:j+P] += 1
        s.iden = 1/den; s.p = {k: f32(name+k) for k in ("B0", "mf", "base", "B", "mc", "Uc", "sc", "lgc", "muc", "m", "lam")}; s.big = {k: load(name+k) for k in ("G", "U")}; L = s.L = f32(name+"Lc") if S <= 16 else load(name+"Lc"); s.K, s.nc = L.shape[1:3]; s.shared = g > 1
        # 线性残差修正：噪声结点 ks 上的系数 cW (结点, 组, 9, f+1)
        s.ks, s.cW, gid = load(name+"ks"), f32(name+"cW"), np.asarray(load(name+"gid")); s.str = F(load(name+"str")); yy, xx = np.mgrid[0:n, 0:n]; o = np.argsort(gid.ravel(), kind="stable"); s.co, s.ng = o, s.cW.shape[1]; s.cy, s.cx = yy.ravel()[o], xx.ravel()[o]
        s.cf = s.cx >= n//2; d = np.arange(5); e = np.arange(3); s.ky = (s.cy[:, None]+d)[:, :, None]; s.kx = np.where(s.cf[:, None], s.cx[:, None]+4-d, s.cx[:, None]+d)[:, None, :]; s.ey = (s.cy[:, None]+e)[:, :, None]; s.ex = np.where(s.cf[:, None], s.cx[:, None]+2-e, s.cx[:, None]+e)[:, None, :]; s.csg = np.where(s.cf[:, None], SGN[None], 1).astype(F)
        s.V = np.ones((len(o), 25*18+18+1), F)
    def feats(s, C, Er):
        n = len(C); I = slice(2, 4); m = C[:, I, I].mean((1, 2)); Z = C-m[:, None, None]; Z1 = np.concatenate([Z.reshape(n, -1), np.ones((n, 1), F)], 1); dh = np.empty((n, 36), F)
        for j, (a, b) in enumerate(s.sl): dh[a:b] = Z1[a:b]@s.p["B0"][j]
        dh = dh.reshape(n, 2, 2, 3, 3); e = np.exp(Er[:, I, I]); eY, eC = e[..., 0], e[..., 1]; uY = dh[..., 0]/eY[..., None]; uC = dh[..., 1:]/eC[..., None, None]; uY = uY/np.sqrt(1+(uY**2).mean(-1, keepdims=True)); uC = uC/np.sqrt(1+(uC**2).mean((-1, -2), keepdims=True))
        W = WC[..., None]; gY = ((Z[..., 0]*WC)**2).mean((1, 2)); gC = ((Z[..., 1:]*W)**2).mean((1, 2, 3)); sY = np.sqrt(gY+(eY**2).mean((1, 2)))[:, None]; sC = np.sqrt(gC+(eC**2).mean((1, 2)))[:, None]; mE = Er[:, I, I].mean((1, 2)); rel = (Er-mE[:, None, None])*W*F(0.35)
        c = C[:, I, I]; h = lim(c-C[:, I, 1:3], C[:, I, 3:5]-c); v = lim(c-C[:, 1:3, I], C[:, 3:5, I]-c); sl = np.stack([h, v], 3)*F(-0.8); sl = np.concatenate([sl[..., :1]/eY[..., None, None], sl[..., 1:]/eC[..., None, None]], -1); sl = sl/np.sqrt(1+(sl**2).mean(3, keepdims=True)*F(0.5))
        r = m@CM; mx, mn = r.max(1), r.min(1); st = 0.5*np.stack([np.exp(-np.maximum(q, 0)/F(0.05)) for q in (1-mx, 1-mn, mn, mx)], 1)
        return np.concatenate([1.2*sl.reshape(n, -1), 1.5*np.concatenate([uY[..., None], uC], -1).reshape(n, -1), (Z[..., 0]*WC).reshape(n, -1)/sY, 0.6*(Z[..., 1:]*W).reshape(n, -1)/sC, rel.reshape(n, -1), 0.4*mE, 0.7*m, 0.3*np.log(gY+F(1e-6))[:, None], 0.3*np.log(gC+F(1e-6))[:, None], st], 1).astype(F)
    def set_ctx(s, k, E):
        """k (1,n,n,3) 父图 KLT；E (1,n,n,2) 对数能量：预先算好各窗口的门控、条件均值"""
        p = s.p; f = s.feats(edge(k, 2)[0][s.iy, s.ix], edge(E, 2)[0][s.iy, s.ix]); s.base = np.empty((s.W, 36), F); c = np.empty((s.W, s.nc), F); l = np.empty((s.W, s.K), F)
        for j, (a, b) in enumerate(s.sl):
            q = f[a:b]-p["mf"][j]; s.base[a:b] = p["base"][j]+q@p["B"][j]; cj = (q-p["mc"][j])@p["Uc"][j]/p["sc"][j]; c[a:b] = cj; Lj = np.asarray(s.L[j], F); e = (Lj.reshape(-1, s.nc)@cj.T).reshape(s.K, s.nc, b-a)-np.matmul(Lj, p["muc"][j][..., None]); l[a:b] = (p["lgc"][j][:, None]-0.5*np.einsum("kab,kab->kb", e, e)).T
        l -= l.max(1, keepdims=True); s.V[:, 450:468] = edge(E, 1)[0][s.ey, s.ex].reshape(len(s.V), 18)*F(0.35)
        if s.shared:
            s.gr = []
            for j, (a, b) in enumerate(s.sl): q = l[a:b]; ks = np.flatnonzero((q > -PRUNE).any(0)); q = q[:, ks].T; s.gr.append((a, b, np.where(q > -PRUNE, q, F(-1e9)), p["m"][j][ks][:, None]+np.matmul(c[a:b][None]-p["muc"][j][ks][:, None], np.asarray(s.big["G"][j][ks], F).transpose(0, 2, 1)), np.asarray(s.big["U"][j][ks], F), p["lam"][j][ks]))
            return
        w, kk = np.nonzero(l > -PRUNE); i = s.cell[w]*s.K+kk; g = lambda T: np.asarray(T.reshape((-1,)+T.shape[2:])[i], F); s.pw, s.lgp = w, l[w, kk]; s.mk = g(p["m"])+np.matmul(g(s.big["G"]), (c[w]-g(p["muc"]))[..., None])[..., 0]; s.UU = g(s.big["U"]); s.la = g(p["lam"]); s.st = np.r_[0, np.flatnonzero(np.diff(w))+1]
    def post_shared(s, t, s2):
        """各窗口后验均值：同一单元的窗口共用分量矩阵，逐单元计算（省内存）"""
        o = np.empty((s.W, 36), F)
        for a, b_, lg_, mk, U, la in s.gr:
            r = t[a:b_][None]-mk; b = np.matmul(r, U.transpose(0, 2, 1)); v = la+s2; lp = lg_-0.5*((b*b/v[:, None]).sum(2)+np.log(v).sum(1)[:, None]); lp -= lp.max(0); w = np.exp(lp); w /= w.sum(0); o[a:b_] = (np.matmul(b*(la/v)[:, None]*w[..., None], U)+w[..., None]*mk).sum(0)
        return o
    def post_pairs(s, t, s2):
        """同上，但逐（窗口, 分量）对计算，适合每个单元只有一两个窗口的低分辨率级"""
        r = t[s.pw]-s.mk; b = np.matmul(s.UU, r[..., None])[..., 0]; v = s.la+s2; lp = s.lgp-0.5*((b*b/v).sum(1)+np.log(v).sum(1)); mx = np.maximum.reduceat(lp, s.st); w = np.exp(lp-mx[s.pw]); w /= np.add.reduceat(w, s.st)[s.pw]
        return np.add.reduceat(np.matmul((b*(s.la/v)*w[:, None])[:, None], s.UU)[:, 0]+w[:, None]*s.mk, s.st, axis=0)
    def __call__(s, u, sig):
        t = (u[s.uy, s.ux]*s.sg).reshape(s.W, 36)-s.base; s2 = F(sig*sig); o = s.post_shared(t, s2) if s.shared else s.post_pairs(t, s2); o = (o+s.base).reshape(s.W, 2, 2, 9)*s.sg; o[s.flip] = o[s.flip][:, :, ::-1]; P, n = s.P, s.n; Q = np.empty((P, P, 2, 2, 9), F); Q[s.oy, s.ox] = o; D = np.zeros((n, n, 9), F)
        for i in (0, 1):
            for j in (0, 1): D[i:i+P, j:j+P] += Q[:, :, i, j]
        D *= s.iden; y = float(np.interp(-np.log(sig), -np.log(s.ks), np.arange(len(s.ks)))); k = min(int(y), len(s.ks)-2); y = F(y-k); W = (1-y)*s.cW[k]+y*s.cW[k+1]; pad = np.zeros((n+4, n+4, 18), F); pad[2:-2, 2:-2, :9] = D; pad[2:-2, 2:-2, 9:] = (u-D)*F(1/np.sqrt(1+sig*sig))
        q = pad[s.ky, s.kx]; q[s.cf] *= np.concatenate([SGN, SGN]); s.V[:, :450] = q.reshape(len(q), -1); t = np.matmul(s.V.reshape(s.ng, -1, 469), W.transpose(0, 2, 1)).reshape(-1, 9)*s.csg; D[s.cy, s.cx] += s.str*t; return D
def sample(den, x, sg, rng):
    """二阶多步随机采样（反向扩散 SDE）；den(x,sigma) 为去噪器"""
    old = None
    for i in range(len(sg)):
        D = den(x, sg[i])
        if i == len(sg)-1: return D
        s, t = sg[i], sg[i+1]; h = np.log(s/t); Dt = D+(D-old)*F(h/(2*hl)) if old is not None else D
        x = F(t/s*np.exp(-h))*x-F(np.expm1(-2*h))*Dt+F(t*np.sqrt(-np.expm1(-2*h)))*rng.standard_normal(x.shape, dtype=F); old, hl = D, h


# ---------------------------------------------------------------- 对数密度比（分组核岭回归）
def orient(g, cell):
    gx = np.zeros_like(g); gy = np.zeros_like(g); gx[:, :, 1:-1] = g[:, :, 2:]-g[:, :, :-2]; gy[:, 1:-1] = g[:, 2:]-g[:, :-2]; m = np.sqrt(gx*gx+gy*gy); an = (np.arctan2(gy, gx)/(2*np.pi)*8) % 8; b = np.floor(an).astype(int) % 8; f = an-np.floor(an); n, s, _ = g.shape; c = s//cell; H = np.zeros((n, c, c, 8), F)
    for q in range(8): H[..., q] = (m*((b == q)*(1-f)+(((b+1) % 8) == q)*f)).reshape(n, c, cell, c, cell).mean((2, 4))
    e = np.sqrt((H**2).sum(-1, keepdims=True)); return H/(e.mean((1, 2), keepdims=True)*0.3+e+0.01), np.log(e+0.003)
def coher(g, cell):
    gx = np.zeros_like(g); gy = np.zeros_like(g); gx[:, :, 1:-1] = g[:, :, 2:]-g[:, :, :-2]; gy[:, 1:-1] = g[:, 2:]-g[:, :-2]; n, s, _ = g.shape; c = s//cell; q = lambda z: z.reshape(n, c, cell, c, cell).mean((2, 4)); a, b, t = q(gx*gx-gy*gy), q(2*gx*gy), q(gx*gx+gy*gy)+2e-5; return np.stack([a/t, b/t, np.sqrt(a*a+b*b)/t], -1)
def groups(x):
    """图像 (n,S,S,3) -> 各组特征：像素、多尺度能量、归一化细节、梯度方向、取向一致性、左右差"""
    n, S = len(x), x.shape[1]; r1 = lambda z: z.reshape(n, -1)
    if S == 4:
        y = r1(x); d = np.concatenate([r1(x[:, 1:]-x[:, :-1]), r1(x[:, :, 1:]-x[:, :, :-1])], 1); return [np.concatenate([y, 0.5*np.exp(-y/0.03), 0.5*np.exp((y-1)/0.03)], 1), np.log(np.abs(d)+0.02)]
    o = [r1(klt(downto(x, 16)))]; es = []; y = x
    for lv in range(3):
        if y.shape[1] < 8: break
        y, dc = split(y); P = power(dc); s = P.shape[1]; q = max(1, s//8); E = 0.5*np.log(P+0.0015**2); R = E.reshape(n, s//q, q, s//q, q, 2); es.append(r1(R.mean((2, 4))))
        if q > 1: es.append(r1(R.min((2, 4)))*0.7)
        if lv == 0: sc = np.sqrt(P+0.01**2); us = r1(np.concatenate([dc[..., :1]/sc[..., None, :1], dc[..., 1:]/sc[..., None, 1:]*0.6], -1)); l = np.sort(E.reshape(n, -1, 2), 1); es.append(r1(l[:, (np.array([.02, .1, .25, .5, .75, .9, .98])*(l.shape[1]-1)).astype(int)])*1.5)
    o += [np.concatenate(es, 1), us]; g = x@LUM
    if S >= 16: H, e = orient(g, 4 if S <= 32 else S//8); o += [np.concatenate([r1(H), 0.3*r1(e)], 1), r1(coher(g, 2 if S <= 32 else S//16))]
    else: o.append(r1(coher(g, 2)))
    df = np.abs(x-x[:, :, ::-1])[:, :, :S//2].mean(-1); c = max(1, S//16); o.append(r1(np.log(df.reshape(n, S//c, c, S//2//c, c).mean((2, 4))+0.01))); return o
class Ratio:
    """累计对数密度比：每组特征 -> 线性投影 -> 高斯核(固定中心) -> 每轮一组系数"""
    def __init__(s, name):
        s.g = []; s.c = f32(name+"_const"); i = 0
        while os.path.exists(os.path.join(HERE, "params", f"{name}_{i}_C.npy")): C = f32(f"{name}_{i}_C"); s.g.append((f32(f"{name}_{i}_m"), f32(f"{name}_{i}_U"), C, (C**2).sum(1), F(load(f"{name}_{i}_g")), f32(f"{name}_{i}_A"))); i += 1
    def __call__(s, x, r):
        o = s.c[r]
        for (m, U, C, c2, g, A), f in zip(s.g, groups(x)): z = (f.astype(F)-m)@U; o = o+np.exp(-g*np.maximum((z**2).sum(1)[:, None]+c2-2*(z@C.T), 0))@A[r]
        return o


# ---------------------------------------------------------------- 一级放大
class Level:
    def __init__(s, S, cfg):
        s.S, s.n, s.T, s.sch = S, S//2, cfg["T"], cfg["sch"]; s.E = Energy(S); s.D = Detail(S, cfg["g"]); s.ec = [(f32(f"EC{S}_{c}_a"), f32(f"EC{S}_{c}_b")) for c in (0, 1)]; s.R = Ratio(f"R{S}") if cfg["rounds"] else None; s.rounds = cfg["rounds"]; s.main = np.geomspace(6.0, 0.05, cfg["steps"])
    def image(s, a, u, E):
        """细节乘回能量场、与父图合成，再做逐格能量分位数校正"""
        e = np.exp(E); d = u.reshape(1, s.n, s.n, 3, 3)*np.stack([e[..., 0], e[..., 1], e[..., 1]], -1)[..., None, :]; x = np.clip(merge(a, d), 0, 1); a2, r = split(x); l = 0.5*np.log(power(r)+EPS**2)[0]
        g = np.stack([np.exp(np.clip(interp(l[..., c], *s.ec[c])-l[..., c], -2.5, 0.8)) for c in (0, 1, 1)], -1).astype(F); return np.clip(merge(a2, r*g[None, :, :, None]), 0, 1).astype(F)
    def __call__(s, a, rng):
        E, D, n = s.E, s.D, s.n; E.prep(a, rng); z = rng.standard_normal(len(E.sr), dtype=F); e = E(z); k = klt(a); D.set_ctx(k, e); u = sample(D, F(6.0)*rng.standard_normal((n, n, 9), dtype=F), s.main, rng); x = s.image(a, u, e); live = True
        for r in range(s.rounds):
            l = s.R(x, r)[0]
            for t in range(s.T):
                rho, sig, ns = s.sch[t % len(s.sch)]
                if rho < 1: z2 = F(rho)*z+F(np.sqrt(1-rho*rho))*rng.standard_normal(len(z), dtype=F); e2 = E(z2); D.set_ctx(k, e2); live = False
                else:
                    z2, e2 = z, e
                    if not live: D.set_ctx(k, e); live = True
                u2 = sample(D, u+F(sig)*rng.standard_normal(u.shape, dtype=F), np.geomspace(sig, 0.05, int(ns)), rng); x2 = s.image(a, u2, e2); l2 = s.R(x2, r)[0]
                if np.log(rng.random()) < l2-l: z, e, u, x, l = z2, e2, u2, x2, l2; live = True
        return x


class Base:
    """4x4 底图：逐维高斯化的混合高斯 + 候选重采样"""
    def __init__(s, M):
        s.M = M; s.p = np.cumsum(f32("B4_pi").astype(np.float64)); s.p /= s.p[-1]; s.mu, s.L, s.UT, s.sd, s.m, s.zk, s.qt = (f32("B4_"+k) for k in ("mu", "L", "UT", "s", "m", "zk", "qt")); s.R = Ratio("R4")
    def __call__(s, rng):
        k = np.searchsorted(s.p, rng.random(s.M)).clip(max=len(s.p)-1); z = np.matmul(s.L[k], rng.standard_normal((s.M, 48), dtype=F)[..., None])[..., 0]+s.mu[k]; y = (z*s.sd)@s.UT+s.m; A = np.broadcast_to(s.zk, s.qt.shape); x = np.clip(np.stack([mapq(v, A, s.qt) for v in y]), 0, 1).reshape(s.M, 4, 4, 3)
        l = s.R(x, 0); p = np.exp((l-l.max()).astype(np.float64)); p = np.cumsum(p/p.sum()); i = min(int((p < rng.random()).sum()), s.M-1); return x[i:i+1]
class Generator:
    def __init__(s):
        c = json.load(open(os.path.join(HERE, "params", "config.json"))); s.base = Base(c["cand4"]); s.lv = [Level(int(S), v) for S, v in c["levels"].items()]
    def __call__(s, seed, trace=None):
        rng = np.random.default_rng(int(seed)); x = s.base(rng)
        for L in s.lv:
            x = L(x, rng)
            if trace is not None: trace.append(x)
        return np.rint(x[0]*255).clip(0, 255).astype(np.uint8)


# ---------------------------------------------------------------- 输出
def write_png(path, im):
    h, w, _ = im.shape; raw = np.concatenate([np.zeros((h, 1), np.uint8), im.reshape(h, -1)], 1).tobytes(); ch = lambda t, d: struct.pack(">I", len(d))+t+d+struct.pack(">I", zlib.crc32(t+d))
    with open(path, "wb") as f: f.write(b"\x89PNG\r\n\x1a\n"+ch(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))+ch(b"IDAT", zlib.compress(raw, 6))+ch(b"IEND", b""))
_G = None
def work(t):
    global _G
    if _G is None: _G = Generator()
    seed, path = t; write_png(path, _G(seed)); return path
def main():
    p = argparse.ArgumentParser(); p.add_argument("--seed", type=int, required=True); p.add_argument("--count", type=int, required=True); p.add_argument("--out", required=True); p.add_argument("--jobs", type=int, default=0, help="并行进程数，默认不超过 4 以节省内存；不影响结果"); a = p.parse_args()
    os.makedirs(a.out, exist_ok=True); T = [(a.seed+i, os.path.join(a.out, f"{i:05d}.png")) for i in range(a.count)]; j = min(a.jobs or min(4, os.cpu_count() or 1), a.count)
    if j <= 1:
        for t in T: work(t)
    else:
        from multiprocessing import get_context
        with get_context("spawn").Pool(j) as pool:
            for i, _ in enumerate(pool.imap_unordered(work, T, chunksize=1)):
                if (i+1) % 100 == 0: print(f"{i+1}/{a.count}", file=sys.stderr, flush=True)
if __name__ == "__main__": main()
