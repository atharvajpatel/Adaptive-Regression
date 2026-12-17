"""Fast exact GPU kernels for the HAR s0 Nystrom members (new file; halgpu is not edited).

1. CUBIN disk cache. halgpu._cuda.kernel compiles each NVRTC kernel once per PROCESS (0.08-0.33 s each). A predict
   process compiles 2-4 kernels. The cache stores the CUBIN bytes that NVRTC returns, keyed by sha256 of (source,
   name, options, NVRTC version, compute capability, torch version). A cache hit loads the same bytes with
   cuModuleLoadData: the same machine code runs, so the results are the same bit for bit.

2. FastS0Cross: exact twin of halgpu.har_nys_gpu.S0Cross (d > 64; superconductivity, QSAR-TID-11).
   Frozen kernel har_s0w: one thread = one (a, l) pair; per knot k in increasing order:
       c = popcount(MA[a,k] & MB[l,k]);  if (c > 0 && w_k != 0) acc[g] += w_k * PW[g, c]
   Twin s0w_fast: the same per-pair sequence of float64 operations, in the same knot order. Changes:
     - each thread holds RA_ x RB_ pairs (register tile: fewer shared-memory loads per FMA),
     - the shared tiles are [knot][word][row] (no bank conflicts; frozen: [row][knot][word], stride TI*nw),
     - PW and the knot weights (as double) are in shared memory; G and nw are compile-time constants.
   FMA_ = 1: acc = fma(w, PW, acc) (what nvcc/NVRTC contraction makes of `acc += w * PW`, --fmad=true default).
   FMA_ = 0: acc = acc + rn(w * PW) (no contraction). The test picks the variant that is bitwise equal.
"""
from __future__ import annotations

import hashlib
import os

import numpy as np
import torch

CACHE_DIR = os.environ.get("HAR_CUBIN_CACHE", os.path.join(os.path.dirname(os.path.abspath(__file__)), "cubin_cache"))
_MEM = {}
STATS = dict(hits=0, misses=0, seconds_compile=0.0, seconds_load=0.0)


def _cc():
    p = torch.cuda.get_device_properties(torch.cuda.current_device())
    return f"{p.major}{p.minor}"


def _nvrtc_version():
    import ctypes
    from torch.cuda._utils import _get_gpu_rtc_library
    lib = _get_gpu_rtc_library()
    a, b = ctypes.c_int(), ctypes.c_int()
    lib.nvrtcVersion(ctypes.byref(a), ctypes.byref(b))
    return f"{a.value}.{b.value}"


_KEY_BASE = None


def _key(src, name):
    global _KEY_BASE
    if _KEY_BASE is None:
        from torch.cuda._utils import _get_gpu_rtc_compatible_flags
        _KEY_BASE = "|".join([torch.__version__, str(torch.version.cuda), _cc(), _nvrtc_version(),
                              " ".join(_get_gpu_rtc_compatible_flags())])
    return hashlib.sha256((_KEY_BASE + "\x00" + name + "\x00" + src).encode()).hexdigest()


def cubin(src, name):
    """(cubin bytes, mangled name) from the disk cache, else NVRTC (as torch.cuda._compile_kernel) + store."""
    import time
    from torch.cuda._utils import _nvrtc_compile
    k = _key(src, name)
    p = os.path.join(CACHE_DIR, k + ".cubin")
    if os.path.exists(p):
        t = time.perf_counter()
        with open(p, "rb") as f:
            data = f.read()
        nl = data.index(b"\n")
        STATS["hits"] += 1
        STATS["seconds_load"] += time.perf_counter() - t
        return data[nl + 1:], data[:nl].decode()
    t = time.perf_counter()
    binary, mangled = _nvrtc_compile(src, name)          # same call as torch.cuda._compile_kernel (cc auto)
    STATS["misses"] += 1
    STATS["seconds_compile"] += time.perf_counter() - t
    os.makedirs(CACHE_DIR, exist_ok=True)
    tmp = p + f".tmp{os.getpid()}"
    with open(tmp, "wb") as f:
        f.write(mangled.encode() + b"\n" + binary)
    os.replace(tmp, p)
    return binary, mangled


def kernel(src, name, shared=0):
    """Drop-in for halgpu._cuda.kernel with the CUBIN disk cache (same per-process memo and shared-memory rule)."""
    from torch.cuda._utils import _cuda_load_module
    key = (name, hash(src))
    k = _MEM.get(key)
    if k is None:
        binary, mangled = cubin(src, name)
        res = _cuda_load_module(binary, [mangled])
        k = res[mangled] if isinstance(res, dict) else getattr(res, mangled)
        _MEM[key] = k
    if shared >= 48 * 1024 and getattr(k, "_max_shared_mem_bytes", 0) < shared:
        k.set_shared_memory_config(shared)
    return k


def install_cubin_cache():
    """Point the halgpu modules (bound `kernel` names) to the cached loader. Returns the replaced originals."""
    import halgpu._cuda as C
    import halgpu.har_gpu as HG
    import halgpu.har_nys_gpu as NG
    import halgpu.har_smooth_gpu as SG
    old = {}
    for mod in (C, HG, NG, SG):
        old[mod.__name__] = mod.kernel
        mod.kernel = kernel
    return old


# ------------------------------------------------------------------------------------------------ fast s0w kernel
_S0W_FAST = r"""
typedef unsigned long long u64;
// defines: NW_ (words per mask), G_ (gammas), TI_ (knots per tile), RA_, RB_ (pairs per thread), FMA_
extern "C" __global__ void s0w_fast(const u64* MA, const u64* MB, const int* W, const double* PW, double* K,
                                    int na, int nb, int r, int d1)
{
    extern __shared__ unsigned char smem[];
    const int TA = 16 * RA_, TB = 16 * RB_;
    u64* sa = (u64*)smem;                              // [TI_][NW_][TA]
    u64* sb = sa + TI_ * NW_ * TA;                     // [TI_][NW_][TB]
    double* sw = (double*)(sb + TI_ * NW_ * TB);       // [TI_]
    double* spw = sw + TI_;                            // [G_][d1]
    int tx = threadIdx.x, ty = threadIdx.y, tid = ty * 16 + tx;
    int a0 = blockIdx.y * TA, b0 = blockIdx.x * TB;
    for (int q = tid; q < G_ * d1; q += 256) spw[q] = PW[q];
    double acc[RA_][RB_][G_];
#pragma unroll
    for (int i = 0; i < RA_; i++)
#pragma unroll
        for (int j = 0; j < RB_; j++)
#pragma unroll
            for (int g = 0; g < G_; g++) acc[i][j][g] = 0.0;
    for (int i0 = 0; i0 < r; i0 += TI_) {
        for (int q = tid; q < TA * TI_ * NW_; q += 256) {
            int row = q / (TI_ * NW_), rest = q % (TI_ * NW_), ii = rest / NW_, w = rest % NW_;
            int ga = a0 + row, gi = i0 + ii;
            sa[(ii * NW_ + w) * TA + row] = (ga < na && gi < r) ? MA[((long long)ga * r + gi) * NW_ + w] : 0ULL;
        }
        for (int q = tid; q < TB * TI_ * NW_; q += 256) {
            int row = q / (TI_ * NW_), rest = q % (TI_ * NW_), ii = rest / NW_, w = rest % NW_;
            int gb = b0 + row, gi = i0 + ii;
            sb[(ii * NW_ + w) * TB + row] = (gb < nb && gi < r) ? MB[((long long)gb * r + gi) * NW_ + w] : 0ULL;
        }
        for (int q = tid; q < TI_; q += 256) sw[q] = (i0 + q < r) ? (double)W[i0 + q] : 0.0;
        __syncthreads();
        int ti = min(TI_, r - i0);
        for (int ii = 0; ii < ti; ii++) {
            double wt = sw[ii];
            if (wt == 0.0) continue;
            int c[RA_][RB_];
#pragma unroll
            for (int i = 0; i < RA_; i++)
#pragma unroll
                for (int j = 0; j < RB_; j++) c[i][j] = 0;
#pragma unroll
            for (int w = 0; w < NW_; w++) {
                u64 ma[RA_], mb[RB_];
#pragma unroll
                for (int i = 0; i < RA_; i++) ma[i] = sa[(ii * NW_ + w) * TA + ty + 16 * i];
#pragma unroll
                for (int j = 0; j < RB_; j++) mb[j] = sb[(ii * NW_ + w) * TB + tx + 16 * j];
#pragma unroll
                for (int i = 0; i < RA_; i++)
#pragma unroll
                    for (int j = 0; j < RB_; j++) c[i][j] += __popcll(ma[i] & mb[j]);
            }
#pragma unroll
            for (int i = 0; i < RA_; i++)
#pragma unroll
                for (int j = 0; j < RB_; j++)
                    if (c[i][j] > 0) {
#pragma unroll
                        for (int g = 0; g < G_; g++) {
#if FMA_
                            acc[i][j][g] = fma(wt, spw[g * d1 + c[i][j]], acc[i][j][g]);
#else
                            acc[i][j][g] = __dadd_rn(acc[i][j][g], __dmul_rn(wt, spw[g * d1 + c[i][j]]));
#endif
                        }
                    }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < RA_; i++)
#pragma unroll
        for (int j = 0; j < RB_; j++) {
            int a = a0 + ty + 16 * i, b = b0 + tx + 16 * j;
            if (a < na && b < nb)
#pragma unroll
                for (int g = 0; g < G_; g++) K[(long long)g * na * nb + (long long)a * nb + b] = acc[i][j][g];
        }
}
"""

S0W_CFG = dict(RA=4, RB=4, FMA=1, SMEM_MAX=96 * 1024)


def _s0w_src(nw, G, TI, RA, RB, fma):
    return (f"#define NW_ {nw}\n#define G_ {G}\n#define TI_ {TI}\n#define RA_ {RA}\n#define RB_ {RB}\n"
            f"#define FMA_ {int(fma)}\n") + _S0W_FAST


class FastS0Cross:
    """Same API and values as halgpu.har_nys_gpu.S0Cross: __call__(A) -> (G, na, nL) float64 CUDA tensor."""
    _fast_s0 = True                                   # knot-side state is read-only in __call__: safe to keep

    def __init__(self, L, R, w, gammas, max_order=None, cfg=None):
        from halgpu.har_nys_gpu import S0Cross, _t, pw_table
        from halgpu._cuda import device
        cfg = dict(S0W_CFG, **(cfg or {}))
        self.ref = None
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
        self.RA, self.RB, self.fma = int(cfg["RA"]), int(cfg["RB"]), int(cfg["FMA"])
        G = len(self.gammas)
        TI = 64
        tile = lambda ti: ti * self.nw * 16 * (self.RA + self.RB) * 8 + ti * 8 + G * (self.d + 1) * 8  # noqa: E731
        while tile(TI) > cfg["SMEM_MAX"] and TI > 1:
            TI //= 2
        if tile(TI) > cfg["SMEM_MAX"]:
            raise ValueError("FastS0Cross: PW table too large for shared memory")
        self.TI, self.shm = TI, tile(TI)
        self.src = _s0w_src(self.nw, G, TI, self.RA, self.RB, self.fma)
        self.MB = self._masks(_t(self.L, self.dev))
        self._S0 = S0Cross                           # the frozen mask kernel is reused (integer masks: exact)

    def _masks(self, At):
        import halgpu.har_nys_gpu as NG
        na, r = At.shape[0], self.R.shape[0]
        M = torch.empty((na, r, self.nw), dtype=torch.int64, device=self.dev)
        k = NG.kernel(NG._SRC, "masks_w")
        tot = na * r
        k(grid=((tot + 255) // 256, 1, 1), block=(256, 1, 1), args=[At, self.Rt, M, na, r, self.d, self.nw])
        return M

    def __call__(self, A):
        from halgpu.har_nys_gpu import _t
        import halgpu.har_nys_gpu as NG
        At = _t(A, self.dev)
        na, nb, r = At.shape[0], self.L.shape[0], self.R.shape[0]
        MA = self._masks(At)
        G = len(self.gammas)
        K = torch.empty((G, na, nb), dtype=torch.float64, device=self.dev)
        k = NG.kernel(self.src, "s0w_fast", self.shm)
        TA, TB = 16 * self.RA, 16 * self.RB
        k(grid=((nb + TB - 1) // TB, (na + TA - 1) // TA, 1), block=(16, 16, 1),
          args=[MA, self.MB, self.wt, self.pw, K, na, nb, r, self.d + 1], shared_mem=self.shm)
        del MA
        return K


def weighted_cross(m, L, w, gams, fast_s0w=True, fast_s0h=True):
    """Exact twin of m._weighted_cross(L, w, gams) for the member engines of HAR (har_nys_port.PortNys /
    PortSmooth). Only NysHAR's d > 64 branch (S0Cross) is replaced; every other branch calls the frozen code."""
    from halmodel.har_nys import NysHAR
    if (fast_s0w or fast_s0h) and type(m)._weighted_cross is NysHAR._weighted_cross:
        R, wR = (L, w) if m.R_ is None else (m.R_, m.wR_)
        wR = np.asarray(wR, np.int64)
        if fast_s0w and L.shape[1] > 64:
            return FastS0Cross(L, R, wR, gams, m.max_order)
        if fast_s0h and L.shape[1] <= 32 and np.all(wR == 1):
            kf = FastS0Hist(L, R, wR, gams, m.max_order)

            def f(A):
                K = kf(np.ascontiguousarray(A))
                return K if K.dim() == 3 else K[None]
            f._fast_s0 = True                         # FastS0Hist state is read-only in __call__: safe to keep
            return f
    return m._weighted_cross(L, w, gams)


# ------------------------------------------------------------------------------------------- fast s0 histogram kernel
# Exact twin of halgpu.har_gpu.har_kernel_gpu(A, L, R, 0, gammas, weights=w) for d <= 32 and all w == 1.
# Frozen har_s0: per pair, an integer histogram hist[c] = #{knots k : popcount(m_ak & m_bk) = c} (weights 1), then
# K = sum_{c=1..d} PW[g, c] * hist[c] in this c order (NVRTC contracts to fma(PW, hist, acc)).
# Twin: the same integer histogram by bit-sliced counting (64 knots per word, one bit plane per feature, ripple
# counters, then popcount of the equality mask of each c), and the same final loop with fma: equal bit for bit.
_S0H_FAST = r"""
typedef unsigned long long u64;
// defines: D_ (features), NB_ (counter bits), QT_ (knot words per tile), G_
extern "C" __global__ void bits_w(const double* A, const double* R, u64* M, int na, int r, int nq)
{
    // M[a][q][j] bit k = (A[a, j] >= R[64 q + k, j]) for knot 64 q + k < r
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long long)na * nq * D_) return;
    int j = (int)(t % D_);
    long long u = t / D_;
    int q = (int)(u % nq);
    int a = (int)(u / nq);
    double x = A[(long long)a * D_ + j];
    u64 m = 0;
    int k1 = min(64, r - 64 * q);
    for (int k = 0; k < k1; k++)
        if (x >= R[(long long)(64 * q + k) * D_ + j]) m |= (1ULL << k);
    M[t] = m;
}

extern "C" __global__ void s0h_fast(const u64* MA, const u64* MB, const double* PW, double* K, int na, int nb, int nq)
{
    __shared__ u64 sa[QT_ * D_ * 16];   // [q][j][row]
    __shared__ u64 sb[QT_ * D_ * 16];
    int tx = threadIdx.x, ty = threadIdx.y, tid = ty * 16 + tx;
    int a0 = blockIdx.y * 16, b0 = blockIdx.x * 16;
    unsigned int hist[D_ + 1];
#pragma unroll
    for (int c = 0; c <= D_; c++) hist[c] = 0;
    for (int q0 = 0; q0 < nq; q0 += QT_) {
        for (int e = tid; e < 16 * QT_ * D_; e += 256) {
            int row = e / (QT_ * D_), rest = e % (QT_ * D_), qq = rest / D_, j = rest % D_;
            int ga = a0 + row, gb = b0 + row, q = q0 + qq;
            sa[(qq * D_ + j) * 16 + row] = (ga < na && q < nq) ? MA[((long long)ga * nq + q) * D_ + j] : 0ULL;
            sb[(qq * D_ + j) * 16 + row] = (gb < nb && q < nq) ? MB[((long long)gb * nq + q) * D_ + j] : 0ULL;
        }
        __syncthreads();
        int qn = min(QT_, nq - q0);
        for (int qq = 0; qq < qn; qq++) {
            u64 s[NB_];
#pragma unroll
            for (int b = 0; b < NB_; b++) s[b] = 0ULL;
#pragma unroll
            for (int j = 0; j < D_; j++) {
                u64 carry = sa[(qq * D_ + j) * 16 + ty] & sb[(qq * D_ + j) * 16 + tx];
#pragma unroll
                for (int b = 0; b < NB_; b++) { u64 t2 = s[b] & carry; s[b] ^= carry; carry = t2; }
            }
#pragma unroll
            for (int c = 1; c <= D_; c++) {
                u64 eq = ~0ULL;
#pragma unroll
                for (int b = 0; b < NB_; b++) eq &= ((c >> b) & 1) ? s[b] : ~s[b];
                hist[c] += __popcll(eq);
            }
        }
        __syncthreads();
    }
    int a = a0 + ty, b = b0 + tx;
    if (a < na && b < nb) {
#pragma unroll
        for (int g = 0; g < G_; g++) {
            double acc = 0.0;
            for (int c = 1; c <= D_; c++) acc = fma(PW[g * (D_ + 1) + c], (double)hist[c], acc);
            K[(long long)g * na * nb + (long long)a * nb + b] = acc;
        }
    }
}
"""


_S0H_INNER_RIPPLE = r"""            u64 s[NB_];
#pragma unroll
            for (int b = 0; b < NB_; b++) s[b] = 0ULL;
#pragma unroll
            for (int j = 0; j < D_; j++) {
                u64 carry = sa[(qq * D_ + j) * 16 + ty] & sb[(qq * D_ + j) * 16 + tx];
#pragma unroll
                for (int b = 0; b < NB_; b++) { u64 t2 = s[b] & carry; s[b] ^= carry; carry = t2; }
            }
#pragma unroll
            for (int c = 1; c <= D_; c++) {
                u64 eq = ~0ULL;
#pragma unroll
                for (int b = 0; b < NB_; b++) eq &= ((c >> b) & 1) ? s[b] : ~s[b];
                hist[c] += __popcll(eq);
            }"""

S0H_CFG = dict(CSA=0)        # CSA=0 (default, tested). CSA=1 (NOT yet tested on GPU): carry-save adder tree + shared-prefix decoder (same integer histogram)


def _s0h_inner_csa(d):
    """Straight-line CUDA for one knot word: x_j = a_j & b_j (j < d); bit-sliced count of the d bits per knot by a
    carry-save adder tree (full / half adders, exact integer sum); then hist[c] += popcount(knots with count c) for
    c = 1..d, with a decoder tree that shares the AND of the high count bits. Integer arithmetic only: the histogram is
    the same as the ripple-counter loop."""
    L = []
    for j in range(d):
        L.append(f"u64 x{j} = sa[(qq * D_ + {j}) * 16 + ty] & sb[(qq * D_ + {j}) * 16 + tx];")
    cols = {0: [f"x{j}" for j in range(d)]}
    n = [0]

    def tmp():
        n[0] += 1
        return f"t{n[0]}"
    w = 0
    while w in cols:
        col = cols[w]
        while len(col) >= 2:
            if len(col) >= 3:
                a_, b_, c_ = col.pop(0), col.pop(0), col.pop(0)
                u, sm, cy = tmp(), tmp(), tmp()
                L.append(f"u64 {u} = {a_} ^ {b_}; u64 {sm} = {u} ^ {c_}; u64 {cy} = ({a_} & {b_}) | ({c_} & {u});")
            else:
                a_, b_ = col.pop(0), col.pop(0)
                sm, cy = tmp(), tmp()
                L.append(f"u64 {sm} = {a_} ^ {b_}; u64 {cy} = {a_} & {b_};")
            col.append(sm)
            cols.setdefault(w + 1, []).append(cy)
        w += 1
    nb = max(cols) + 1
    bits = [cols[b][0] if cols.get(b) else "0ULL" for b in range(nb)]

    def gen(b, prefix, var):
        if b < 0:
            if 1 <= prefix <= d:
                L.append(f"hist[{prefix}] += __popcll({var});")
            return
        for bit in (0, 1):
            p2 = prefix | (bit << b)
            if p2 > d or p2 + (1 << b) - 1 < 1:
                continue
            lit = bits[b] if bit else f"~{bits[b]}"
            v = tmp()
            L.append(f"u64 {v} = {lit};" if var is None else f"u64 {v} = {var} & {lit};")
            gen(b - 1, p2, v)
    gen(nb - 1, 0, None)
    return "\n            ".join(["{"] + L) + "\n            }"


def _s0h_src(d, G, QT, csa=None):
    nb = max(1, int(d).bit_length())
    csa = S0H_CFG["CSA"] if csa is None else csa
    src = _S0H_FAST if not csa else _S0H_FAST.replace(_S0H_INNER_RIPPLE, _s0h_inner_csa(int(d)))
    assert (not csa) or src != _S0H_FAST
    return f"#define D_ {d}\n#define NB_ {nb}\n#define QT_ {QT}\n#define G_ {G}\n" + src


class FastS0Hist:
    """Same values as the d <= 64 branch of NysHAR._weighted_cross (har_kernel_gpu, s = 0, weights w), for
    d <= 32 and all weights 1. __call__(A) -> (G, na, nb) float64 CUDA tensor."""

    def __init__(self, L, R, w, gammas, max_order=None):
        from halgpu.har_gpu import _t, s0_pw_table
        from halgpu._cuda import device
        self.dev = device()
        L = np.ascontiguousarray(L, dtype=np.float64)
        R = np.ascontiguousarray(R, dtype=np.float64)
        self.d = L.shape[1]
        assert self.d <= 32 and np.all(np.asarray(w) == 1)
        self.gam = [float(g) for g in gammas]
        self.r = R.shape[0]
        self.nq = (self.r + 63) // 64
        self.Rt = _t(R, self.dev)
        self.pw = _t(s0_pw_table(self.gam, self.d, max_order), self.dev)
        QT = 8
        while 2 * QT * self.d * 16 * 8 > 40 * 1024 and QT > 1:
            QT //= 2
        self.src = _s0h_src(self.d, len(self.gam), QT)
        self.nb = L.shape[0]
        self.MB = self._bits(_t(L, self.dev))

    def _bits(self, At):
        import halgpu.har_gpu as HG
        na = At.shape[0]
        M = torch.empty((na, self.nq, self.d), dtype=torch.int64, device=self.dev)
        k = HG.kernel(self.src, "bits_w")
        tot = na * self.nq * self.d
        k(grid=((tot + 255) // 256, 1, 1), block=(256, 1, 1), args=[At, self.Rt, M, na, self.r, self.nq])
        return M

    def __call__(self, A):
        from halgpu.har_gpu import _t
        import halgpu.har_gpu as HG
        At = _t(np.ascontiguousarray(A), self.dev)
        na = At.shape[0]
        MA = self._bits(At)
        G = len(self.gam)
        K = torch.empty((G, na, self.nb), dtype=torch.float64, device=self.dev)
        k = HG.kernel(self.src, "s0h_fast")
        k(grid=((self.nb + 15) // 16, (na + 15) // 16, 1), block=(16, 16, 1),
          args=[MA, self.MB, self.pw, K, na, self.nb, self.nq])
        del MA
        return K
