"""GPU s0 HAR cross kernel for any number of features (multi-word bit masks), all gamma values in one pass.

K_g(a, l) = sum_k w_k [ (1 + gamma_g)^c(a, l, k) - 1 ],   c = #{j : a_j >= r_kj and l_j >= r_kj}.
One bit mask per (row, knot) with ceil(d / 64) words. One thread = one (a, l) pair; knot tiles in shared memory.
The counts are exact integers. For each pair the thread adds PW[g, c] for every gamma (PW = (1+g)^c - 1, float64,
read from global memory). d <= 64 uses halgpu.har_gpu.har_kernel_gpu (histogram kernel, same values).
"""
import numpy as np
import torch

from ._cuda import device, kernel

_SRC = r"""
typedef unsigned long long u64;

extern "C" __global__ void masks_w(const double* A, const double* R, u64* M, int na, int r, int d, int nw)
{
    long long q = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= (long long)na * r) return;
    int a = (int)(q / r), i = (int)(q % r);
    for (int w = 0; w < nw; w++) {
        u64 m = 0;
        int j1 = min(d, (w + 1) * 64);
        for (int j = w * 64; j < j1; j++)
            if (A[(long long)a * d + j] >= R[(long long)i * d + j]) m |= (1ULL << (j - w * 64));
        M[q * nw + w] = m;
    }
}

// Block 16 x 16 pairs. TI knots per tile. G <= 16 gamma values.
extern "C" __global__ void har_s0w(const u64* MA, const u64* MB, const int* W, const double* PW, double* K,
                                   int na, int nb, int r, int nw, int d1, int G, int TI)
{
    extern __shared__ unsigned char smem[];
    u64* sa = (u64*)smem;                         // 16 x TI x nw
    u64* sb = sa + 16 * TI * nw;                  // 16 x TI x nw
    int* sw = (int*)(sb + 16 * TI * nw);          // TI
    int tx = threadIdx.x, ty = threadIdx.y, tid = ty * 16 + tx;
    int tA = blockIdx.y, tB = blockIdx.x;
    int a = tA * 16 + ty, b = tB * 16 + tx;
    double acc[16];
    for (int g = 0; g < 16; g++) acc[g] = 0.0;
    int tile = 16 * TI * nw;
    for (int i0 = 0; i0 < r; i0 += TI) {
        for (int q = tid; q < tile; q += 256) {
            int row = q / (TI * nw), rest = q % (TI * nw), ii = rest / nw, w = rest % nw, gi = i0 + ii;
            int ga = tA * 16 + row, gb = tB * 16 + row;
            sa[q] = (ga < na && gi < r) ? MA[((long long)ga * r + gi) * nw + w] : 0ULL;
            sb[q] = (gb < nb && gi < r) ? MB[((long long)gb * r + gi) * nw + w] : 0ULL;
        }
        for (int q = tid; q < TI; q += 256) sw[q] = (i0 + q < r) ? W[i0 + q] : 0;
        __syncthreads();
        const u64* pa = sa + ty * TI * nw;
        const u64* pb = sb + tx * TI * nw;
        for (int ii = 0; ii < TI; ii++) {
            int c = 0;
            for (int w = 0; w < nw; w++) c += __popcll(pa[ii * nw + w] & pb[ii * nw + w]);
            double wt = (double)sw[ii];
            if (c > 0 && wt != 0.0)
                for (int g = 0; g < G; g++) acc[g] += wt * PW[g * d1 + c];
        }
        __syncthreads();
    }
    if (a < na && b < nb)
        for (int g = 0; g < G; g++) K[(long long)g * na * nb + (long long)a * nb + b] = acc[g];
}
"""

SMEM_MAX = 96 * 1024


def _t(x, dev, dtype=torch.float64):
    return torch.as_tensor(np.ascontiguousarray(x), dtype=dtype, device=dev)


def pw_table(gammas, d, max_order=None):
    from .har_gpu import s0_pw_table
    return s0_pw_table(gammas, d, max_order)


class S0Cross:
    """Cross kernels K_g(A, L) for fixed landmarks L, knots R (unique rows) with weights w, gammas (G <= 16)."""

    def __init__(self, L, R, w, gammas, max_order=None):
        self.dev = device()
        self.L = np.ascontiguousarray(L, dtype=np.float64)
        self.R = np.ascontiguousarray(R, dtype=np.float64)
        self.d = self.L.shape[1]
        self.gammas = [float(g) for g in gammas]
        assert len(self.gammas) <= 16
        self.w = np.asarray(w, np.int64)
        self.nw = (self.d + 63) // 64
        self.Rt = _t(self.R, self.dev)
        self.wt = _t(self.w, self.dev, torch.int32)
        self.pw = _t(pw_table(self.gammas, self.d, max_order), self.dev)
        TI = 32
        while 2 * 16 * TI * self.nw * 8 + TI * 4 > SMEM_MAX and TI > 1:
            TI //= 2
        self.TI = TI
        self.shm = 2 * 16 * TI * self.nw * 8 + TI * 4
        self.MB = self._masks(_t(self.L, self.dev))

    def _masks(self, At):
        na, r = At.shape[0], self.R.shape[0]
        M = torch.empty((na, r, self.nw), dtype=torch.int64, device=self.dev)
        k = kernel(_SRC, "masks_w")
        tot = na * r
        k(grid=((tot + 255) // 256, 1, 1), block=(256, 1, 1), args=[At, self.Rt, M, na, r, self.d, self.nw])
        return M

    def __call__(self, A):
        """(G, na, nL) float64 torch tensor on the GPU."""
        At = _t(A, self.dev)
        na, nb, r = At.shape[0], self.L.shape[0], self.R.shape[0]
        MA = self._masks(At)
        G = len(self.gammas)
        K = torch.empty((G, na, nb), dtype=torch.float64, device=self.dev)
        k = kernel(_SRC, "har_s0w", self.shm)
        k(grid=((nb + 15) // 16, (na + 15) // 16, 1), block=(16, 16, 1),
          args=[MA, self.MB, self.wt, self.pw, K, na, nb, r, self.nw, self.d + 1, G, self.TI], shared_mem=self.shm)
        del MA
        return K


def s0_cross_cpu(A, L, R, w, gammas, max_order=None):
    """Reference (numpy, small sizes only)."""
    pw = pw_table(gammas, A.shape[1], max_order)
    ca = (A[:, None, :] >= R[None, :, :])                          # (na, r, d)
    cl = (L[:, None, :] >= R[None, :, :])                          # (nl, r, d)
    c = np.einsum("ard,lrd->alr", ca.astype(np.int64), cl.astype(np.int64))
    return np.stack([(pw[g][c] * w[None, None, :]).sum(-1) for g in range(len(gammas))])
