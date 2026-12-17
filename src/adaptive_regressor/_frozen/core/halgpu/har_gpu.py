"""GPU version of the HAR kernel (halmodel.har.har_kernel) and drop-in HAR estimators.

Kernel: K(x, x') = sum_i [ prod_j (1 + gamma f(x_j - r_ij) f(x'_j - r_ij)) - 1 ].

s = 0. The product is (1 + gamma)^c - 1 with c = #{j : x_j >= r_ij and x'_j >= r_ij}.
  We store one bit mask per (row, knot): bit j is set when x_j >= r_ij. Then c = popcount(m_a & m_b).
  Each thread holds one (a, b) pair and counts how many knots give each c (an integer histogram in shared memory).
  At the end K = sum_c pw[c] * count[c], with pw[c] = (1 + gamma)^c - 1 in float64.
  The counts are exact integers, so the result is exact up to one float64 dot product of length d + 1.
  One pass gives K for all gamma values.
s = 1, 2. Each thread holds one (a, b) pair and multiplies the d factors in float64.
  Each block keeps tiles T_a = gamma f(a_j - r_ij) and T_b = f(b_j - r_ij) in shared memory.
  The inner step is p *= fma(T_a, T_b, 1). One pass per gamma.
Duplicate knot rows are merged. Each unique knot gets its count as a weight (the sum does not change).
"""
import time

import numpy as np
import torch

from halmodel.har import HARClassifier, HARRegressor

from ._cuda import device, kernel

_SRC = r"""
typedef unsigned long long u64;

extern "C" __global__ void masks(const double* A, const double* R, u64* M, int na, int r, int d)
{
    long long q = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= (long long)na * r) return;
    int a = (int)(q / r), i = (int)(q % r);
    u64 m = 0;
    for (int j = 0; j < d; j++)
        if (A[(long long)a * d + j] >= R[(long long)i * d + j]) m |= (1ULL << j);
    M[q] = m;
}

// One thread = one (a, b) pair. Block = 16 x 16 pairs. TI knots per shared tile.
extern "C" __global__ void har_s0(const u64* MA, const u64* MB, const int* W, const double* PW, double* K,
                                  int na, int nb, int r, int d1, int G, int sym, int TI)
{
    int tA = blockIdx.y, tB = blockIdx.x;
    if (sym && tB < tA) return;
    extern __shared__ unsigned char smem[];
    unsigned int* hist = (unsigned int*)smem;               // d1 x 256
    u64* sa = (u64*)(hist + d1 * 256);                     // 16 x (TI + 1)
    u64* sb = sa + 16 * (TI + 1);                          // 16 x (TI + 1)
    int* sw = (int*)(sb + 16 * (TI + 1));                  // TI
    int tx = threadIdx.x, ty = threadIdx.y, tid = ty * 16 + tx;
    for (int c = 0; c < d1; c++) hist[c * 256 + tid] = 0;
    int a = tA * 16 + ty, b = tB * 16 + tx;
    for (int i0 = 0; i0 < r; i0 += TI) {
        for (int q = tid; q < 16 * TI; q += 256) {
            int row = q / TI, ii = q % TI, gi = i0 + ii;
            int ga = tA * 16 + row, gb = tB * 16 + row;
            sa[row * (TI + 1) + ii] = (ga < na && gi < r) ? MA[(long long)ga * r + gi] : 0ULL;
            sb[row * (TI + 1) + ii] = (gb < nb && gi < r) ? MB[(long long)gb * r + gi] : 0ULL;
        }
        for (int q = tid; q < TI; q += 256) sw[q] = (i0 + q < r) ? W[i0 + q] : 0;
        __syncthreads();
        const u64* pa = sa + ty * (TI + 1);
        const u64* pb = sb + tx * (TI + 1);
        for (int ii = 0; ii < TI; ii++) {
            int c = __popcll(pa[ii] & pb[ii]);
            hist[c * 256 + tid] += sw[ii];
        }
        __syncthreads();
    }
    if (a < na && b < nb) {
        for (int g = 0; g < G; g++) {
            double acc = 0.0;
            for (int c = 1; c < d1; c++) acc += PW[g * d1 + c] * (double)hist[c * 256 + tid];
            K[(long long)g * na * nb + (long long)a * nb + b] = acc;
            if (sym) K[(long long)g * na * nb + (long long)b * nb + a] = acc;
        }
    }
}

// s = 1, 2. Tiles are laid out [ii][j][16] so that the 16 threads of a row read 16 consecutive doubles.
extern "C" __global__ void har_s12(const double* A, const double* B, const double* R, const double* W, double* K,
                                   int na, int nb, int r, int d, int s, double gamma, int sym, int TI)
{
    int tA = blockIdx.y, tB = blockIdx.x;
    if (sym && tB < tA) return;
    extern __shared__ double sm[];
    double* TA = sm;                       // TI * d * 16
    double* TB = sm + TI * d * 16;         // TI * d * 16
    double* sw = TB + TI * d * 16;         // TI
    int tx = threadIdx.x, ty = threadIdx.y, tid = ty * 16 + tx;
    int a = tA * 16 + ty, b = tB * 16 + tx;
    double acc = 0.0;
    int tile = TI * d * 16;
    for (int i0 = 0; i0 < r; i0 += TI) {
        for (int q = tid; q < tile; q += 256) {
            int row = q % 16, jj = (q / 16) % d, ii = q / (16 * d), gi = i0 + ii;
            int ga = tA * 16 + row, gb = tB * 16 + row;
            double va = 0.0, vb = 0.0;
            if (gi < r) {
                double rr = R[(long long)gi * d + jj];
                if (ga < na) { double t = A[(long long)ga * d + jj] - rr; if (t > 0.0) va = (s == 1) ? t : t * t; }
                if (gb < nb) { double t = B[(long long)gb * d + jj] - rr; if (t > 0.0) vb = (s == 1) ? t : t * t; }
            }
            TA[q] = gamma * va;
            TB[q] = vb;
        }
        for (int q = tid; q < TI; q += 256) sw[q] = (i0 + q < r) ? W[i0 + q] : 0.0;
        __syncthreads();
        for (int ii = 0; ii < TI; ii++) {
            const double* pa = TA + ii * d * 16 + ty;
            const double* pb = TB + ii * d * 16 + tx;
            double p = 1.0;
            for (int j = 0; j < d; j++) p *= fma(pa[j * 16], pb[j * 16], 1.0);
            acc += sw[ii] * (p - 1.0);
        }
        __syncthreads();
    }
    if (a < na && b < nb) {
        K[(long long)a * nb + b] = acc;
        if (sym) K[(long long)b * nb + a] = acc;
    }
}
"""

SMEM_MAX = 96 * 1024


def _t(x, dev, dtype=torch.float64):
    return torch.as_tensor(np.ascontiguousarray(x), dtype=dtype, device=dev)


def unique_knots(R):
    """Unique knot rows and their counts (the kernel is a sum over knots, so counts are exact weights)."""
    U, cnt = np.unique(np.asarray(R, dtype=np.float64), axis=0, return_counts=True)
    return np.ascontiguousarray(U), cnt.astype(np.int64)


def _masks(A, R, dev):
    na, d = A.shape
    r = R.shape[0]
    M = torch.empty((na, r), dtype=torch.int64, device=dev)
    k = kernel(_SRC, "masks")
    tot = na * r
    k(grid=((tot + 255) // 256, 1, 1), block=(256, 1, 1), args=[A, R, M, na, r, d])
    return M


def s0_pw_table(gammas, d, max_order=None):
    """PW[g, c] for the s0 kernel. Full order: (1 + g)^c - 1 = sum_{s=1..c} C(c, s) g^s.
    max_order k: sum_{s=1..min(c, k)} C(c, s) g^s. This keeps only the products of at most k indicators,
    so each term is a function of at most k features (an order-k ANOVA kernel)."""
    from scipy.special import comb
    c = np.arange(d + 1)
    out = []
    for g in gammas:
        g = float(g)
        if max_order is None or max_order >= d:
            out.append(np.expm1(c * np.log1p(g)))
        else:
            s = np.arange(1, int(max_order) + 1)
            out.append((comb(c[:, None], s[None, :]) * g ** s[None, :]).sum(1))
    return np.array(out, dtype=np.float64)


def har_kernel_gpu(A, B, R, s, gamma, out="numpy", dedup=True, row_chunk=None, max_order=None, weights=None):
    """GPU HAR kernel. Same values as halmodel.har.har_kernel(A, B, R, s, gamma).

    max_order (s = 0 only): keep the products of at most max_order indicators (see s0_pw_table).
    weights (s = 0 only): integer knot weights for the rows of R (then R is used as is, no dedup).

    gamma: a float (returns na x nb) or a sequence (returns G x na x nb).
    The symmetric case (A is B) computes only the upper block triangle.
    out: "numpy" or "torch" (a CUDA float64 tensor).
    row_chunk: rows of A per pass (bounds the VRAM for large prediction sets).
    """
    dev = device()
    sym = A is B
    scalar = np.isscalar(gamma)
    gam = [float(gamma)] if scalar else [float(g) for g in gamma]
    A = np.ascontiguousarray(A, dtype=np.float64)
    B = A if sym else np.ascontiguousarray(B, dtype=np.float64)
    if weights is not None:
        Ru, w = np.ascontiguousarray(R, dtype=np.float64), np.asarray(weights, np.int64)
    elif dedup:
        Ru, w = unique_knots(R)
    else:
        Ru, w = np.ascontiguousarray(R, dtype=np.float64), np.ones(len(R), np.int64)
    na, d = A.shape
    nb = B.shape[0]
    r = Ru.shape[0]
    if d > 64:
        raise ValueError("har_kernel_gpu supports d <= 64")
    if s != 0 and (max_order is not None or weights is not None):
        raise ValueError("max_order and weights are for s = 0 only")
    G = len(gam)
    Kt = torch.empty((G, na, nb), dtype=torch.float64, device=dev)
    Rt = _t(Ru, dev)
    Bt = _t(B, dev)
    if row_chunk is None or sym:
        row_chunk = na
    s = int(s)
    if s == 0:
        wt = _t(w, dev, torch.int32)
        d1 = d + 1
        pw = s0_pw_table(gam, d, max_order)
        pwt = _t(pw, dev)
        MB = _masks(Bt, Rt, dev)
        TI = 64
        while d1 * 256 * 4 + 2 * 16 * (TI + 1) * 8 + TI * 4 > SMEM_MAX and TI > 4:
            TI //= 2
        shm = d1 * 256 * 4 + 2 * 16 * (TI + 1) * 8 + TI * 4
        k = kernel(_SRC, "har_s0", shm)
        for a0 in range(0, na, row_chunk):
            a1 = min(na, a0 + row_chunk)
            m = a1 - a0
            MA = MB if sym else _masks(_t(A[a0:a1], dev), Rt, dev)
            Kc = Kt if (a0 == 0 and a1 == na) else torch.empty((G, m, nb), dtype=torch.float64, device=dev)
            k(grid=((nb + 15) // 16, (m + 15) // 16, 1), block=(16, 16, 1),
              args=[MA, MB, wt, pwt, Kc, m, nb, r, d1, G, int(sym), TI], shared_mem=shm)
            if Kc is not Kt:
                Kt[:, a0:a1] = Kc
            del MA
    else:
        wt = _t(w.astype(np.float64), dev)
        TI = max(1, min(16, (SMEM_MAX - 64 * 8) // (2 * 16 * d * 8)))
        shm = (2 * TI * d * 16 + TI) * 8
        k = kernel(_SRC, "har_s12", shm)
        for a0 in range(0, na, row_chunk):
            a1 = min(na, a0 + row_chunk)
            m = a1 - a0
            At = Bt if sym else _t(A[a0:a1], dev)
            for gi, g in enumerate(gam):
                Kc = torch.empty((m, nb), dtype=torch.float64, device=dev)
                k(grid=((nb + 15) // 16, (m + 15) // 16, 1), block=(16, 16, 1),
                  args=[At, Bt, Rt, wt, Kc, m, nb, r, d, s, g, int(sym), TI], shared_mem=shm)
                Kt[gi, a0:a1] = Kc
                del Kc
    if scalar:
        Kt = Kt[0]
    if out == "torch":
        return Kt
    return Kt.cpu().numpy()


class _GPUMixin:
    """Overrides the kernel builds, the eigendecomposition and the LOO sweep of HARRegressor.

    eig: "gpu" (torch.linalg.eigh, float64) or "cpu" (numpy.linalg.eigh).
    The choice rule is the same as on the CPU: the first (gamma, lambda) with the lowest LOO score wins.
    """

    eig = "gpu"

    def _fit(self, X, y):
        from halmodel.preprocess import Preprocessor
        t0 = time.perf_counter()
        dev = device()
        self.prep_ = Preprocessor(cat_cols=self.cat_cols, max_onehot=self.max_onehot, high_card=self.high_card,
                                  seed=self.seed)
        Z = self.prep_.fit_transform(X, y)
        Xb = self._input(Z)
        n = Xb.shape[0]
        self.notes_ = []
        if self.max_knots and n > self.max_knots:
            rng = np.random.default_rng(self.seed)
            self.R_ = Xb[np.sort(rng.choice(n, self.max_knots, replace=False))]
            self.notes_.append(f"sieve: {self.max_knots} of {n} rows as knots")
        else:
            self.R_ = Xb
        self.Xtr_ = Xb
        self.ybar_ = float(y.mean())
        yc = y - self.ybar_
        yct = torch.as_tensor(yc, device=dev)
        self.times_ = dict(kernel=0.0, eig=0.0, loo=0.0)
        best = None
        self.cv_table_ = []
        gams = list(self.gammas)
        Kall = None
        if self.smoothness == 0:
            tk = time.perf_counter()
            Kall = har_kernel_gpu(Xb, Xb, self.R_, 0, gams, out="torch")
            torch.cuda.synchronize()
            self.times_["kernel"] += time.perf_counter() - tk
        for gi, g in enumerate(gams):
            tk = time.perf_counter()
            if Kall is not None:
                K = Kall[gi]
            else:
                K = har_kernel_gpu(Xb, Xb, self.R_, self.smoothness, g, out="torch")
                torch.cuda.synchronize()
            self.times_["kernel"] += time.perf_counter() - tk
            te = time.perf_counter()
            if self.eig == "gpu":
                e, U = torch.linalg.eigh(K)
            else:
                e_, U_ = np.linalg.eigh(K.cpu().numpy())
                e, U = torch.as_tensor(e_, device=dev), torch.as_tensor(U_, device=dev)
            del K
            torch.cuda.synchronize()
            self.times_["eig"] += time.perf_counter() - te
            tl = time.perf_counter()
            e = torch.clamp(e, min=0.0)
            Uy = U.T @ yct
            top = float(e.max())
            lams = top * np.logspace(-9, 0, self.n_lambda)
            lt = torch.as_tensor(lams, device=dev)
            SH = e[None, :] / (e[None, :] + lt[:, None])              # L x n
            YH = (U @ (SH * Uy[None, :]).T)                           # n x L
            HII = (U * U) @ SH.T                                      # n x L
            LOO = yct[:, None] - (yct[:, None] - YH) / torch.clamp(1.0 - HII, min=1e-12)
            LOO = LOO.cpu().numpy()
            for li, lam in enumerate(lams):
                sc = self._score(y, LOO[:, li] + self.ybar_)
                self.cv_table_.append((g, float(lam), sc))
                if best is None or sc < best[0]:
                    best = (sc, g, lam, U, e, Uy)
            self.times_["loo"] += time.perf_counter() - tl
            if best[3] is not U:
                del U
        sc, g, lam, U, e, Uy = best
        self.gamma_, self.lambda_, self.cv_score_ = g, float(lam), float(sc)
        self.alpha_ = (U @ (Uy / (e + lam))).cpu().numpy()
        del Kall, U, best
        torch.cuda.empty_cache()
        self.fit_seconds_ = time.perf_counter() - t0
        return self

    def decision_function(self, X):
        Xb = self._input(self.prep_.transform(X))
        K = har_kernel_gpu(Xb, self.Xtr_, self.R_, self.smoothness, self.gamma_, out="torch", row_chunk=4096)
        f = K @ torch.as_tensor(self.alpha_, device=K.device)
        return self.ybar_ + f.cpu().numpy()


class HARRegressorGPU(_GPUMixin, HARRegressor):
    """Drop-in GPU HARRegressor (same arguments; n_threads only sets nothing on the GPU path)."""


class HARClassifierGPU(_GPUMixin, HARClassifier):
    """Drop-in GPU HARClassifier."""
