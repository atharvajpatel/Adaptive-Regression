"""GPU cross kernels for the smooth Nystrom HAR family (halmodel.har_nys_smooth). Float64. Any number of features d.

Family "s1" (hinge HAL kernel, knots R with weights w):
    K_g(a, b) = sum_k w_k [ prod_j (1 + gamma_g (a_j - r_kj)_+ (b_j - r_kj)_+) - 1 ].
  One thread = one (a, b) pair. Block = 16 x 16 pairs. The knots are read in tiles of TI knots and the features in
  chunks of DJ features. For each (knot tile, feature chunk) the block puts the hinge values of its 16 A rows and
  16 B rows in shared memory. Each thread keeps TI x NG running products in registers. Shared memory is
  2 * TI * DJ * 16 * 8 bytes (32 KB) for every d, so the kernel works for any d (halgpu.har_gpu.har_s12 keeps all d
  features of a tile in shared memory and fails for large d).
  One pass gives NG gamma values (the hinge product is shared).
Family "s1u" (s1 with a uniform product knot measure on [0, 1]^d; closed form, no knot sum):
    K_g(a, b) = prod_j (1 + gamma_g phi(a_j, b_j)) - 1,  phi = int_0^1 (a - r)_+ (b - r)_+ dr = m^2 (3 M - m) / 6,
  m = min(a, b), M = max(a, b) (the cubic-spline kernel). Inputs must be in [0, 1].
Family "rbf" (ANOVA-RBF, scalar width h and scale c):
    K_g(a, b) = prod_j (1 + c_g exp(-h_g (a_j - b_j)^2)) - 1.
Order restriction (s1u and rbf, ProdCross(order=k)): prod_j (1 + c t_j) - 1 = sum_{s >= 1} c^s e_s(t), with e_s the
  elementary symmetric polynomial of the factors t_j. order = k keeps sum_{s=1..k} c^s e_s(t): only the products of
  at most k features (an order-k ANOVA kernel). The thread updates E_s += c t_j E_{s-1} for s = k..1 (k + 1 registers
  per parameter value).
The numpy functions *_cpu are brute-force references (small sizes only).
"""
import numpy as np
import torch

from ._cuda import device, kernel

TI, DJ = 8, 16          # s1: knots per tile, features per chunk
DJP = 64                # s1u / rbf: features per chunk

_S1 = r"""
extern "C" __global__ void hinge_cross(const double* A, const double* B, const double* R, const double* W,
                                       const double* GAM, double* K, int na, int nb, int r, int d)
{
    __shared__ double TA[TI_ * DJ_ * 16];
    __shared__ double TB[TI_ * DJ_ * 16];
    int tx = threadIdx.x, ty = threadIdx.y, tid = ty * 16 + tx;
    int a0 = blockIdx.y * 16, b0 = blockIdx.x * 16;
    int a = a0 + ty, b = b0 + tx;
    double gam[NG_], acc[NG_];
    #pragma unroll
    for (int g = 0; g < NG_; g++) { gam[g] = GAM[g]; acc[g] = 0.0; }
    for (int i0 = 0; i0 < r; i0 += TI_) {
        double p[NG_][TI_];
        #pragma unroll
        for (int g = 0; g < NG_; g++)
            #pragma unroll
            for (int ii = 0; ii < TI_; ii++) p[g][ii] = 1.0;
        for (int j0 = 0; j0 < d; j0 += DJ_) {
            for (int q = tid; q < 16 * TI_ * DJ_; q += 256) {
                int jj = q % DJ_, ii = (q / DJ_) % TI_, row = q / (DJ_ * TI_);
                int j = j0 + jj, gi = i0 + ii, ga = a0 + row, gb = b0 + row;
                double va = 0.0, vb = 0.0;
                if (j < d && gi < r) {
                    double rr = R[(long long)gi * d + j];
                    if (ga < na) va = fmax(A[(long long)ga * d + j] - rr, 0.0);
                    if (gb < nb) vb = fmax(B[(long long)gb * d + j] - rr, 0.0);
                }
                TA[(ii * DJ_ + jj) * 16 + row] = va;
                TB[(ii * DJ_ + jj) * 16 + row] = vb;
            }
            __syncthreads();
            #pragma unroll
            for (int ii = 0; ii < TI_; ii++) {
                #pragma unroll 4
                for (int jj = 0; jj < DJ_; jj++) {
                    double t = TA[(ii * DJ_ + jj) * 16 + ty] * TB[(ii * DJ_ + jj) * 16 + tx];
                    #pragma unroll
                    for (int g = 0; g < NG_; g++) p[g][ii] *= fma(gam[g], t, 1.0);
                }
            }
            __syncthreads();
        }
        #pragma unroll
        for (int ii = 0; ii < TI_; ii++) {
            double w = (i0 + ii < r) ? W[i0 + ii] : 0.0;
            #pragma unroll
            for (int g = 0; g < NG_; g++) acc[g] += w * (p[g][ii] - 1.0);
        }
    }
    if (a < na && b < nb) {
        #pragma unroll
        for (int g = 0; g < NG_; g++) K[(long long)g * na * nb + (long long)a * nb + b] = acc[g];
    }
}
"""

_PROD = r"""
extern "C" __global__ void prod_cross(const double* A, const double* B, const double* H, const double* C,
                                      double* K, int na, int nb, int d, int mode)
{
    __shared__ double SA[16][DJP_ + 1];
    __shared__ double SB[16][DJP_ + 1];
    int tx = threadIdx.x, ty = threadIdx.y, tid = ty * 16 + tx;
    int a0 = blockIdx.y * 16, b0 = blockIdx.x * 16;
    int a = a0 + ty, b = b0 + tx;
    double h[NG_], c[NG_], p[NG_];
    #pragma unroll
    for (int g = 0; g < NG_; g++) { h[g] = H[g]; c[g] = C[g]; p[g] = 1.0; }
    for (int j0 = 0; j0 < d; j0 += DJP_) {
        for (int q = tid; q < 16 * DJP_; q += 256) {
            int jj = q % DJP_, row = q / DJP_, j = j0 + jj, ga = a0 + row, gb = b0 + row;
            SA[row][jj] = (j < d && ga < na) ? A[(long long)ga * d + j] : 0.0;
            SB[row][jj] = (j < d && gb < nb) ? B[(long long)gb * d + j] : 0.0;
        }
        __syncthreads();
        int nj = min(DJP_, d - j0);
        for (int jj = 0; jj < nj; jj++) {
            double x = SA[ty][jj], y = SB[tx][jj];
            if (mode == 0) {
                double t = (x - y) * (x - y);
                #pragma unroll
                for (int g = 0; g < NG_; g++) p[g] *= fma(c[g], exp(-h[g] * t), 1.0);
            } else {
                double m = fmin(x, y), M = fmax(x, y);
                double phi = m * m * (3.0 * M - m) * (1.0 / 6.0);
                #pragma unroll
                for (int g = 0; g < NG_; g++) p[g] *= fma(c[g], phi, 1.0);
            }
        }
        __syncthreads();
    }
    if (a < na && b < nb) {
        #pragma unroll
        for (int g = 0; g < NG_; g++) K[(long long)g * na * nb + (long long)a * nb + b] = p[g] - 1.0;
    }
}
"""


_PRODK = r"""
extern "C" __global__ void prod_cross_k(const double* A, const double* B, const double* H, const double* C,
                                        double* K, int na, int nb, int d, int mode)
{
    __shared__ double SA[16][DJP_ + 1];
    __shared__ double SB[16][DJP_ + 1];
    int tx = threadIdx.x, ty = threadIdx.y, tid = ty * 16 + tx;
    int a0 = blockIdx.y * 16, b0 = blockIdx.x * 16;
    int a = a0 + ty, b = b0 + tx;
    double h[NG_], c[NG_], E[NG_][ORD_ + 1];
    #pragma unroll
    for (int g = 0; g < NG_; g++) {
        h[g] = H[g]; c[g] = C[g]; E[g][0] = 1.0;
        #pragma unroll
        for (int s = 1; s <= ORD_; s++) E[g][s] = 0.0;
    }
    for (int j0 = 0; j0 < d; j0 += DJP_) {
        for (int q = tid; q < 16 * DJP_; q += 256) {
            int jj = q % DJP_, row = q / DJP_, j = j0 + jj, ga = a0 + row, gb = b0 + row;
            SA[row][jj] = (j < d && ga < na) ? A[(long long)ga * d + j] : 0.0;
            SB[row][jj] = (j < d && gb < nb) ? B[(long long)gb * d + j] : 0.0;
        }
        __syncthreads();
        int nj = min(DJP_, d - j0);
        for (int jj = 0; jj < nj; jj++) {
            double x = SA[ty][jj], y = SB[tx][jj];
            double t;
            if (mode == 0) {
                t = (x - y) * (x - y);
            } else {
                double m = fmin(x, y), M = fmax(x, y);
                t = m * m * (3.0 * M - m) * (1.0 / 6.0);
            }
            #pragma unroll
            for (int g = 0; g < NG_; g++) {
                double v = (mode == 0) ? c[g] * exp(-h[g] * t) : c[g] * t;
                #pragma unroll
                for (int s = ORD_; s >= 1; s--) E[g][s] = fma(E[g][s - 1], v, E[g][s]);
            }
        }
        __syncthreads();
    }
    if (a < na && b < nb) {
        #pragma unroll
        for (int g = 0; g < NG_; g++) {
            double acc = 0.0;
            #pragma unroll
            for (int s = 1; s <= ORD_; s++) acc += E[g][s];
            K[(long long)g * na * nb + (long long)a * nb + b] = acc;
        }
    }
}
"""


def _src(base, ng, order=None):
    head = f"#define TI_ {TI}\n#define DJ_ {DJ}\n#define DJP_ {DJP}\n#define NG_ {ng}\n"
    if order is not None:
        head += f"#define ORD_ {int(order)}\n"
    return head + base


def _t(x, dev, dtype=torch.float64):
    return torch.as_tensor(np.ascontiguousarray(x), dtype=dtype, device=dev)


def _as_dev(A, dev):
    """A as a contiguous float64 tensor on dev. The kernels read raw row-major float64 memory."""
    if torch.is_tensor(A):
        return A.to(device=dev, dtype=torch.float64).contiguous()
    return _t(A, dev)


def _groups(n, ng_max):
    """Split n parameter values into passes of at most ng_max (sizes 1, 2 or 4: few compiled variants)."""
    out, i = [], 0
    while i < n:
        k = 4 if n - i >= 4 and ng_max >= 4 else (2 if n - i >= 2 and ng_max >= 2 else 1)
        out.append((i, i + k))
        i += k
    return out


class HingeCross:
    """s1 cross kernels K_g(A, L) for fixed landmarks L, knots R, knot weights w, gammas. Returns (G, na, nL)."""

    def __init__(self, L, R, w, gammas, ng_max=4):
        self.dev = device()
        self.Lt = _t(L, self.dev)
        self.Rt = _t(R, self.dev)
        self.wt = _t(np.asarray(w, np.float64), self.dev)
        self.gammas = [float(g) for g in gammas]
        self.d = self.Lt.shape[1]
        self.ng_max = ng_max

    def __call__(self, A, work=2e10):
        """work: the maximum of rows x landmarks x knots x d per launch. Short launches keep each kernel well
        below the Windows display-driver timeout (TDR)."""
        At = _as_dev(A, self.dev)
        na, nb, r = At.shape[0], self.Lt.shape[0], self.Rt.shape[0]
        G = len(self.gammas)
        K = torch.empty((G, na, nb), dtype=torch.float64, device=self.dev)
        # Landmark columns per launch: 16 rows x cols x r x d <= work (at least 16 columns).
        cols = min(nb, max(16, int(work // max(1, 16 * r * self.d)) // 16 * 16))
        step = max(16, int(work // max(1, cols * r * self.d)) // 16 * 16)
        step = min(step, 65535 * 16)                                   # gridDim.y limit
        for g0, g1 in _groups(G, self.ng_max):
            k = kernel(_src(_S1, g1 - g0), "hinge_cross")
            gt = _t(self.gammas[g0:g1], self.dev)
            for b0 in range(0, nb, cols):
                b1 = min(nb, b0 + cols)
                Lb = self.Lt if (b0 == 0 and b1 == nb) else self.Lt[b0:b1].contiguous()
                for a0 in range(0, na, step):
                    a1 = min(na, a0 + step)
                    Kg = torch.empty((g1 - g0, a1 - a0, b1 - b0), dtype=torch.float64, device=self.dev)
                    k(grid=((b1 - b0 + 15) // 16, (a1 - a0 + 15) // 16, 1), block=(16, 16, 1),
                      args=[At[a0:a1].contiguous(), Lb, self.Rt, self.wt, gt, Kg, a1 - a0, b1 - b0, r, self.d])
                    K[g0:g1, a0:a1, b0:b1] = Kg
        return K


class ProdCross:
    """s1u (mode 1, params = gammas) or rbf (mode 0, params = (h, c) pairs) cross kernels K_g(A, L).
    order = k < d: the order-k truncation (see the module text). order = None or >= d: the full product."""

    def __init__(self, L, params, mode, ng_max=4, order=None):
        self.dev = device()
        self.Lt = _t(L, self.dev)
        self.mode = int(mode)
        d = self.Lt.shape[1]
        self.order = None if (order is None or int(order) >= d) else int(order)
        if self.mode == 1:
            self.h = np.zeros(len(params))
            self.c = np.array([float(g) for g in params])
        else:
            self.h = np.array([float(p[0]) for p in params])
            self.c = np.array([float(p[1]) for p in params])
        self.d = self.Lt.shape[1]
        self.ng_max = ng_max

    def __call__(self, A):
        At = _as_dev(A, self.dev)
        na, nb = At.shape[0], self.Lt.shape[0]
        if (na + 15) // 16 > 65535:
            raise ValueError("too many rows for one launch: call with row blocks")
        G = len(self.c)
        K = torch.empty((G, na, nb), dtype=torch.float64, device=self.dev)
        for g0, g1 in _groups(G, self.ng_max):
            if self.order is None:
                k = kernel(_src(_PROD, g1 - g0), "prod_cross")
            else:
                k = kernel(_src(_PRODK, g1 - g0, self.order), "prod_cross_k")
            k(grid=((nb + 15) // 16, (na + 15) // 16, 1), block=(16, 16, 1),
              args=[At, self.Lt, _t(self.h[g0:g1], self.dev), _t(self.c[g0:g1], self.dev), K[g0:g1],
                    na, nb, self.d, self.mode])
        return K


# ---------------------------------------------------------------------------------------------- references
def hinge_cross_cpu(A, L, R, w, gammas):
    """Brute force s1 kernel (numpy float64). Shape (G, na, nL)."""
    ha = np.maximum(A[:, None, :] - R[None, :, :], 0.0)            # (na, r, d)
    hl = np.maximum(L[:, None, :] - R[None, :, :], 0.0)            # (nl, r, d)
    t = ha[:, None, :, :] * hl[None, :, :, :]                      # (na, nl, r, d)
    return np.stack([((np.prod(1.0 + g * t, -1) - 1.0) * np.asarray(w, float)[None, None, :]).sum(-1)
                     for g in gammas])


def prod_cross_cpu(A, L, params, mode, order=None):
    """Brute force s1u (mode 1) or rbf (mode 0) kernel. Shape (G, na, nL).
    order: sum over the feature subsets S with 1 <= |S| <= order of prod_{j in S} (c t_j) (explicit subsets)."""
    from itertools import combinations
    x, y = A[:, None, :], L[None, :, :]
    d = A.shape[1]
    out = []
    for p in params:
        if mode == 1:
            m, M = np.minimum(x, y), np.maximum(x, y)
            t = float(p) * m * m * (3.0 * M - m) / 6.0
        else:
            t = float(p[1]) * np.exp(-float(p[0]) * (x - y) ** 2)
        if order is None or order >= d:
            out.append(np.prod(1.0 + t, -1) - 1.0)
        else:
            K = np.zeros(t.shape[:2])
            for s in range(1, int(order) + 1):
                for S in combinations(range(d), s):
                    K += np.prod(t[:, :, list(S)], -1)
            out.append(K)
    return np.stack(out)
