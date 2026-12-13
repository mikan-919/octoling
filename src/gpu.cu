// Inkling 2 Mini の GPU カーネル。T 個のトークンをまとめて処理する (生成中は T = 1、prefill では T <= TMAX)。
// 計算の順序と式は src/model.rs の CPU 版と同じ。
// バッファの並びは [種類][T][要素]。たとえば blocks は [ブロック番号][T][D]、inp は [Q/K/V][T][D]。

#define D 2304
#define HD 128
#define NREL 16
#define EXTENT 1024
#define FF 1152
#define TOPK 8
#define NEXP 128
#define QX 6552 // [q 3072, r 384, gate 3072, sink 24]
#define R_OFF 3072
#define GATE_OFF 3456
#define SINK_OFF 6528
#define INFINITY __int_as_float(0x7f800000)
// PDL (Programmatic Dependent Launch)。前のカーネルが終わる (書いたものが見える) まで待ち、すぐ次のカーネルの起動を許す。
// 次のカーネルのブロックは、このカーネルの最後の波と重なって SM に載り、ここで待つ。起動の待ちが隠れる
#define PDL() asm volatile("griddepcontrol.wait;\n\tgriddepcontrol.launch_dependents;" ::: "memory")

typedef unsigned short bf16;
typedef unsigned char u8;
typedef unsigned short half_t; // 重み GEMM 側の f16
typedef unsigned short kv_t;   // KV キャッシュは bf16 (重みと同じ丸め、指数は f32 と同じ範囲)

// 下の GEMM 用の bf16 ヘルパーを、KV 側からも使うため先に宣言する
__device__ __forceinline__ float bf(unsigned x);
__device__ __forceinline__ unsigned short f2bf(float f);
__device__ __forceinline__ unsigned pack2(float a, float b);

__device__ __forceinline__ half_t f2h(float f) {
    half_t h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}

__device__ __forceinline__ float h2f(half_t h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

__device__ __forceinline__ float2 h2f2(unsigned u) { return make_float2(h2f((half_t)u), h2f((half_t)(u >> 16))); }

// KV キャッシュの丸め。f2bf / bf / pack2 は下の GEMM 用の定義と同じものを使う
__device__ __forceinline__ kv_t f2kv(float f) { return f2bf(f); }
__device__ __forceinline__ float kv2f(kv_t h) { return bf(h); }
__device__ __forceinline__ float2 kv2f2(unsigned u) { return make_float2(kv2f((kv_t)u), kv2f((kv_t)(u >> 16))); }

// bf16 4つを f32 4つに
__device__ __forceinline__ float4 kv4f(const kv_t* p) {
    uint2 u = *(const uint2*)p;
    float2 a = kv2f2(u.x), b = kv2f2(u.y);
    return make_float4(a.x, a.y, b.x, b.y);
}

__device__ __forceinline__ float bf(unsigned x) { return __uint_as_float(x << 16); }

// E2M1 と E4M3 は、ビットを f32 の指数部と仮数部の位置へずらすと 2^-126 倍、2^-120 倍の値になる (非正規化数も同じ式で合う)
__device__ __forceinline__ float e2m1(unsigned n) { return __uint_as_float(((n & 7u) << 22) | ((n & 8u) << 28)) * 0x1p126f; }
__device__ __forceinline__ float e4m3(unsigned b) { return __uint_as_float(((b & 0x7fu) << 20) | ((b & 0x80u) << 24)) * 0x1p120f; }

// global 層 (ring == 0) の KV キャッシュの形式。0: bf16、1: FP8 (E4M3、スケールなし。行は 1024 バイト)。
// K は L2 ノルムを 22.6 以下に、V は RMS を 1 にしてあるので、E4M3 の範囲 (448) に収まる
#ifndef KVQ
#define KVQ 0
#endif
__device__ __forceinline__ unsigned f2e4m3(float x) {
    unsigned short r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(0.f), "f"(x));
    return r & 0xffu;
}
// E4M3 2つ (下位バイトが先) を bf16 2つに
__device__ __forceinline__ unsigned e4m3x2_bf(unsigned b) {
    return pack2(e4m3(b & 0xffu), e4m3((b >> 8) & 0xffu));
}
// KV の行の要素 i に x を書く
__device__ __forceinline__ void kv_put(kv_t* base, size_t i, float x, int ring) {
    if (KVQ == 1 && !ring) ((u8*)base)[i] = f2e4m3(x);
    else base[i] = f2kv(x);
}
// KV の行の要素 i から 4 個を f32 で
__device__ __forceinline__ float4 kv4(const kv_t* base, size_t i, int ring) {
    if (KVQ == 1 && !ring) {
        unsigned u = *(const unsigned*)((const u8*)base + i);
        float2 a = kv2f2(e4m3x2_bf(u & 0xffffu)), b = kv2f2(e4m3x2_bf(u >> 16));
        return make_float4(a.x, a.y, b.x, b.y);
    }
    return kv4f(base + i);
}
// KV の行の要素 i から 8 個を bf16 x 8 (MMA の B フラグメントそのまま) で
__device__ __forceinline__ uint4 kv8(const kv_t* base, size_t i, int ring) {
    if (KVQ == 1 && !ring) {
        uint2 u = *(const uint2*)((const u8*)base + i);
        return make_uint4(e4m3x2_bf(u.x & 0xffffu), e4m3x2_bf(u.x >> 16), e4m3x2_bf(u.y & 0xffffu), e4m3x2_bf(u.y >> 16));
    }
    return *(const uint4*)(base + i);
}
__device__ __forceinline__ float sigmoidf(float x) { return 1.f / (1.f + expf(-x)); }
__device__ __forceinline__ float situ(float g, float u) { return 4.f * tanhf(g / 4.f) * sigmoidf(g) * 25.f * tanhf(u / 25.f); }

__device__ __forceinline__ float warp_sum(float s) {
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    return s;
}

__device__ __forceinline__ float warp_max(float s) {
    for (int o = 16; o > 0; o >>= 1) s = fmaxf(s, __shfl_xor_sync(0xffffffffu, s, o));
    return s;
}

// blockDim.x は 32 の倍数
__device__ float block_sum(float s) {
    __shared__ float sh[32];
    int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    s = warp_sum(s);
    __syncthreads();
    if (lane == 0) sh[w] = s;
    __syncthreads();
    s = threadIdx.x < (blockDim.x >> 5) ? sh[threadIdx.x] : 0.f;
    if (w == 0) s = warp_sum(s);
    if (threadIdx.x == 0) sh[0] = s;
    __syncthreads();
    return sh[0];
}

__device__ float block_max(float s) {
    __shared__ float sh[32];
    int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    s = warp_max(s);
    __syncthreads();
    if (lane == 0) sh[w] = s;
    __syncthreads();
    s = threadIdx.x < (blockDim.x >> 5) ? sh[threadIdx.x] : -INFINITY;
    if (w == 0) s = warp_max(s);
    if (threadIdx.x == 0) sh[0] = s;
    __syncthreads();
    return sh[0];
}

// y = W x (T = 1 用)。W は BF16 の [rows, cols]、cols は 8 の倍数。1行を1ワープで計算する
extern "C" __global__ void mv_bf16(const bf16* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int rows, int cols) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (row >= rows) return;
    const uint4* wr = (const uint4*)(w + (size_t)row * cols);
    // 重みは前のカーネルに依存しないので、待つあいだに L2 へ読み込んでおく (128 バイトずつ)
    for (int i = lane * 8; i < cols / 8; i += 256) asm volatile("prefetch.global.L2 [%0];" :: "l"(wr + i));
    PDL();
    float s = 0.f;
    #pragma unroll 4
    for (int i = lane; i < cols / 8; i += 32) {
        uint4 v = __ldg(wr + i);
        const float4* xx = (const float4*)(x + i * 8);
        float4 a = xx[0], b = xx[1];
        s += bf(v.x & 0xffffu) * a.x + bf(v.x >> 16) * a.y + bf(v.y & 0xffffu) * a.z + bf(v.y >> 16) * a.w;
        s += bf(v.z & 0xffffu) * b.x + bf(v.z >> 16) * b.y + bf(v.w & 0xffffu) * b.z + bf(v.w >> 16) * b.w;
    }
    s = warp_sum(s);
    if (lane == 0) y[row] = s;
}

// ---- テンソルコアの行列積 (prefill 用) ----
// mma.sync m16n8k16 (BF16 入力、f32 累積) を使う。ブロックは 128スレッド (4ワープ) で 64行 x 32列 (トークン) を受け持ち、
// ワープ w が行 16w..16w+15 と 32列 (8列のタイル4つ) を計算する。K は 32 ずつ共有メモリに載せる。
// 共有メモリの行は 40 個の BF16 (32 + 8 の詰め物) で、フラグメントを読むときにバンクが衝突しない。
#define TS 40
#define WST 72 // f16 の行列積の共有メモリの行の長さ (64 + 8 の詰め物)

__device__ __forceinline__ unsigned short f2bf(float f) {
    unsigned u = __float_as_uint(f);
    return (unsigned short)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ unsigned pack2(float a, float b) { return (unsigned)f2bf(a) | ((unsigned)f2bf(b) << 16); }

// Ws [64][TS]、Xs [2][32][TS] (どちらも K が連続) から、K 32 個分の積和を acc[4][4] に足す。
// Xs は活性を BF16 2つの和 (上位 + 残り) に分けたもので、重みと2回掛けて足す。重みは BF16 で誤差がないので、
// 活性の精度は約16ビットになる (BF16 1つだけだと 8ビットで、48層を通すと logits が 1% ほどずれた)
__device__ __forceinline__ void mma_tile(const unsigned short* Ws, const unsigned short* Xs, float acc[4][4]) {
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const unsigned* W32 = (const unsigned*)Ws;
    #pragma unroll
    for (int ks = 0; ks < 32; ks += 16) {
        int r = warp * 16 + g, k = ks / 2 + t;
        unsigned a0 = W32[r * (TS / 2) + k], a1 = W32[(r + 8) * (TS / 2) + k];
        unsigned a2 = W32[r * (TS / 2) + k + 4], a3 = W32[(r + 8) * (TS / 2) + k + 4];
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            const unsigned* X32 = (const unsigned*)(Xs + h * 32 * TS);
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                unsigned b0 = X32[(j * 8 + g) * (TS / 2) + k], b1 = X32[(j * 8 + g) * (TS / 2) + k + 4];
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                             : "+f"(acc[j][0]), "+f"(acc[j][1]), "+f"(acc[j][2]), "+f"(acc[j][3])
                             : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
    }
}

__device__ __forceinline__ unsigned h2pack(float lo, float hi) {
    unsigned d;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(hi), "f"(lo));
    return d;
}

// 共有メモリの 8x8 の行列 4つを読む。レーン l は行列 l/8 の行 l%8 の場所を渡す
__device__ __forceinline__ void ldsm4(const void* p, unsigned r[4]) {
    unsigned addr = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

// Xs [列][K] (行の長さ st) から、列 n0..n0+15、K k0..k0+15 の B フラグメントを読む。b[0], b[1] が列 n0..n0+7、b[2], b[3] が n0+8..n0+15
__device__ __forceinline__ void ldb(const unsigned* Xs, int st, int n0, int k0, unsigned b[4]) {
    int l = threadIdx.x & 31;
    ldsm4((const half_t*)Xs + (n0 + (l & 7) + (l >> 4) * 8) * st + k0 + ((l >> 3) & 1) * 8, b);
}

// FP8 (e4m3) 2つを f16 2つにする。下位バイトが下位の f16
__device__ __forceinline__ unsigned e4m3x2(unsigned v) {
    unsigned r;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"((unsigned short)v));
    return r;
}

__device__ __forceinline__ void mma_f16(float c[4], const unsigned a[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// KV が bf16 なので注意の MMA も bf16 入力 (重み GEMM の f16 用 mma_f16 とは別)
__device__ __forceinline__ void mma_bf16(float c[4], const unsigned a[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// x を BF16 の上位と残りに分ける
__device__ __forceinline__ void split2(float a, float b, unsigned& hi, unsigned& lo) {
    unsigned short ha = f2bf(a), hb = f2bf(b);
    hi = (unsigned)ha | ((unsigned)hb << 16);
    lo = pack2(a - bf(ha), b - bf(hb));
}

// X の 32 行 x K 32 個を BF16 2つの和にして Xs [2][32][TS] に置く。row(j) が負なら 0 で埋める。1スレッド 8 要素
template <typename F>
__device__ __forceinline__ void load_x(unsigned short* Xs, const float* x, int cols, int k0, F row) {
    int j = threadIdx.x / 4, c = (threadIdx.x % 4) * 8, r = row(j);
    uint4 hi = make_uint4(0, 0, 0, 0), lo = hi;
    if (r >= 0) {
        const float4* p = (const float4*)(x + (size_t)r * cols + k0 + c);
        float4 a = p[0], b = p[1];
        split2(a.x, a.y, hi.x, lo.x);
        split2(a.z, a.w, hi.y, lo.y);
        split2(b.x, b.y, hi.z, lo.z);
        split2(b.z, b.w, hi.w, lo.w);
    }
    *(uint4*)&Xs[j * TS + c] = hi;
    *(uint4*)&Xs[32 * TS + j * TS + c] = lo;
}

// 出力: acc[j] は行 16w+g と 16w+g+8、列 8j+2t と 8j+2t+1
template <typename F>
__device__ __forceinline__ void store_y(float acc[4][4], int r0, F put) {
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    for (int j = 0; j < 4; j++) {
        int r = r0 + warp * 16 + g, c = j * 8 + 2 * t;
        put(r, c, acc[j][0]);
        put(r, c + 1, acc[j][1]);
        put(r + 8, c, acc[j][2]);
        put(r + 8, c + 1, acc[j][3]);
    }
}

// Y[t][r] = sum_c W[r][c] X[t][c]。W は BF16 (F16W=false) または FP16 (F16W=true) の [rows, cols]、cols は 64 の倍数。グリッドは (rows/64, T/32)、128スレッド。
// 重みと活性を f16 にしてテンソルコア (f32 累積) で掛ける。BF16 の重みは f16 の正規数の範囲なら誤差なく移る。
// ブロックは 64行 x 32列 (トークン) を受け持ち、K は 64 ずつ共有メモリに載せる。次の K の分は、今の分の積和の前にレジスタへ読んでおく
template <bool F16W, bool QX_WR = false>
__device__ __forceinline__ void gemm_w16_impl(const unsigned short* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int rows, int cols, int T) {
    PDL();
    __shared__ __align__(16) unsigned Ws[64 * WST / 2], Xs[2][32 * WST / 2];
    int r0 = blockIdx.x * 64, t0 = blockIdx.y * 32, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    // 重みはスレッドあたり 行 tid/2 の 32 要素、活性は トークン tid/4 の 16 要素
    int wr = tid / 2, wc = (tid % 2) * 32, xj = tid / 4, xc = (tid % 4) * 16;
    bool wok = r0 + wr < rows, xok = t0 + xj < T;
    uint4 wv[4];
    float4 xv[4];
    auto fetch = [&](int k0) {
        #pragma unroll
        for (int q = 0; q < 4; q++) {
            wv[q] = wok ? __ldg((const uint4*)(w + (size_t)(r0 + wr) * cols + k0 + wc) + q) : make_uint4(0, 0, 0, 0);
            xv[q] = xok ? ((const float4*)(x + (size_t)(t0 + xj) * cols + k0 + xc))[q] : make_float4(0.f, 0.f, 0.f, 0.f);
        }
    };
    auto bf2h = [](unsigned u) { return h2pack(__uint_as_float(u << 16), __uint_as_float(u & 0xffff0000u)); };
    float acc[4][4] = {};
    fetch(0);
    for (int k0 = 0; k0 < cols; k0 += 64) {
        __syncthreads();
        #pragma unroll
        for (int q = 0; q < 4; q++) {
            if constexpr (F16W) {
                *(uint4*)(Ws + wr * (WST / 2) + wc / 2 + q * 4) = wv[q];
            } else {
                *(uint4*)(Ws + wr * (WST / 2) + wc / 2 + q * 4) = make_uint4(bf2h(wv[q].x), bf2h(wv[q].y), bf2h(wv[q].z), bf2h(wv[q].w));
            }
        }
        #pragma unroll
        for (int q = 0; q < 4; q += 2) {
            const float* f = (const float*)&xv[q];
            unsigned hi[4], lo[4];
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                hi[i] = h2pack(f[2 * i], f[2 * i + 1]);
                lo[i] = h2pack(f[2 * i] - h2f(hi[i] & 0xffff), f[2 * i + 1] - h2f(hi[i] >> 16));
            }
            *(uint4*)(Xs[0] + xj * (WST / 2) + xc / 2 + q * 2) = make_uint4(hi[0], hi[1], hi[2], hi[3]);
            *(uint4*)(Xs[1] + xj * (WST / 2) + xc / 2 + q * 2) = make_uint4(lo[0], lo[1], lo[2], lo[3]);
        }
        __syncthreads();
        if (k0 + 64 < cols) fetch(k0 + 64);
        #pragma unroll
        for (int ks = 0; ks < 4; ks++) {
            int r = warp * 16 + g, k = ks * 8 + t;
            unsigned a[4] = {Ws[r * (WST / 2) + k], Ws[(r + 8) * (WST / 2) + k], Ws[r * (WST / 2) + k + 4], Ws[(r + 8) * (WST / 2) + k + 4]};
            #pragma unroll
            for (int j = 0; j < 4; j++)
                #pragma unroll
                for (int h = 0; h < 2; h++) mma_f16(acc[j], a, Xs[h][(j * 8 + g) * (WST / 2) + k], Xs[h][(j * 8 + g) * (WST / 2) + k + 4]);
        }
    }
    store_y(acc, r0, [&](int r, int c, float v) {
        if (r < rows && t0 + c < T) {
            if constexpr (QX_WR) {
                int dst = r < 384 ? R_OFF + r : SINK_OFF + (r - 384);
                y[(size_t)(t0 + c) * QX + dst] = v;
            } else {
                y[(size_t)(t0 + c) * rows + r] = v;
            }
        }
    });
}

extern "C" __global__ void gemm_bf16(const bf16* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int rows, int cols, int T) {
    gemm_w16_impl<false, false>(w, x, y, rows, cols, T);
}

extern "C" __global__ void gemm_bf16_wr(const bf16* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int rows, int cols, int T) {
    gemm_w16_impl<false, true>(w, x, y, rows, cols, T);
}

extern "C" __global__ void gemm_f16(const half_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int rows, int cols, int T) {
    gemm_w16_impl<true, false>(w, x, y, rows, cols, T);
}

// ---- Q8 の行列 (SQ 形式の本体): [rows] の f32 スケールのあとに int8 [rows][cols] ----
// int8 4つを u ^ 0x80808080 にしておくと、バイト k を f32 の仮数部に置いた値は 2^23 + 128 + q になる
__device__ __forceinline__ float q8f(unsigned u, int k) { return __int_as_float(__byte_perm(u, 0x4B000000u, 0x7540 | k)) - 8388736.f; }

// int8 16個 (v) と x[0..16] の内積
__device__ __forceinline__ float q8dot16(uint4 v, const float4* xx) {
    unsigned w[4] = {v.x ^ 0x80808080u, v.y ^ 0x80808080u, v.z ^ 0x80808080u, v.w ^ 0x80808080u};
    float s = 0.f;
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        float4 a = xx[j];
        s += q8f(w[j], 0) * a.x + q8f(w[j], 1) * a.y + q8f(w[j], 2) * a.z + q8f(w[j], 3) * a.w;
    }
    return s;
}

__device__ __forceinline__ const uint4* q8row(const float* w, int rows, int cols, int row) { return (const uint4*)((const u8*)(w + rows) + (size_t)row * cols); }

// (T = 1 用) 半ワープ (16 レーン) が行 row, row + 1 を計算する。x は 2 行で共有する。
// 半ワープの片方だけが範囲外でもシャッフルにはワープ全体で加わるので、早く抜けない
template <bool QX_GAP = false>
__device__ __forceinline__ void mv_q8_pair(const float* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int rows, int cols, int row, int l16) {
    bool ok0 = row < rows, ok1 = row + 1 < rows;
    const uint4* wr0 = q8row(w, rows, cols, ok0 ? row : 0);
    const uint4* wr1 = q8row(w, rows, cols, ok1 ? row + 1 : 0);
    for (int i = l16 * 8; i < cols / 16; i += 128) {
        asm volatile("prefetch.global.L2 [%0];" :: "l"(wr0 + i));
        asm volatile("prefetch.global.L2 [%0];" :: "l"(wr1 + i));
    }
    PDL();
    float s0 = 0.f, s1 = 0.f;
    #pragma unroll 4
    for (int i = l16; i < cols / 16; i += 16) {
        const float4* xx = (const float4*)(x + i * 16);
        s0 += q8dot16(__ldg(wr0 + i), xx);
        s1 += q8dot16(__ldg(wr1 + i), xx);
    }
    for (int o = 8; o > 0; o >>= 1) {
        s0 += __shfl_xor_sync(0xffffffffu, s0, o);
        s1 += __shfl_xor_sync(0xffffffffu, s1, o);
    }
    int d0 = QX_GAP && row >= 3072 ? row + 384 : row;
    if (l16 == 0 && ok0) y[d0] = s0 * w[row];
    if (l16 == 0 && ok1) y[d0 + 1] = s1 * w[row + 1];
}

// y = W x (T = 1 用)。W は Q8、cols は 16 の倍数。半ワープが 2 行を計算する
extern "C" __global__ void mv_q8(const float* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int rows, int cols) {
    int hw = (blockIdx.x * blockDim.x + threadIdx.x) >> 4;
    mv_q8_pair<false>(w, x, y, rows, cols, hw * 2, threadIdx.x & 15);
}

// (T = 1 用) mv3_bf16 の Q8 版
// 半ワープが 2 行を計算する。r0, r1 は偶数 (2 行の組が行列の境目をまたがない)
extern "C" __global__ void mv3_q8(const float* __restrict__ w0, const float* __restrict__ x0, float* __restrict__ y0, int r0,
                                  const float* __restrict__ w1, const float* __restrict__ x1, float* __restrict__ y1, int r1,
                                  const float* __restrict__ w2, const float* __restrict__ x2, float* __restrict__ y2, int r2) {
    int row = ((blockIdx.x * blockDim.x + threadIdx.x) >> 4) * 2;
    const float* w = w0;
    const float* x = x0;
    float* y = y0;
    int rows = r0;
    if (row >= r0 + r1) w = w2, x = x2, y = y2, row -= r0 + r1, rows = r2;
    else if (row >= r0) w = w1, x = x1, y = y1, row -= r0, rows = r1;
    mv_q8_pair<false>(w, x, y, rows, D, row, threadIdx.x & 15);
}

// (T = 1 用) global 層の QKV: wq_q8 ([wq 3072; gate 3072] の Q8) と wq_bf ([wr 384; sink 24]), wk, wv (BF16) を 1 回の起動で計算する。
// ブロック 0..rq8/32 が Q8 (16 半ワープ x 2 行 = 32 行)、それ以降が BF16 (8 ワープ x 1 行 = 8 行)。256 スレッド
extern "C" __global__ void mv3_q8_bf16(const float* __restrict__ wq_q8, const float* __restrict__ xq, float* __restrict__ yq, int rq8,
                                       const bf16* __restrict__ wq_bf, int rqbf,
                                       const bf16* __restrict__ wk, const float* __restrict__ xk, float* __restrict__ yk, int rk,
                                       const bf16* __restrict__ wv, const float* __restrict__ xv, float* __restrict__ yv, int rv) {
    int bq8 = rq8 / 32;
    if ((int)blockIdx.x < bq8) {
        int row = ((blockIdx.x * blockDim.x + threadIdx.x) >> 4) * 2;
        mv_q8_pair<true>(wq_q8, xq, yq, rq8, D, row, threadIdx.x & 15);
        return;
    }
    int brow = ((blockIdx.x - bq8) * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (brow >= rqbf + rk + rv) return;
    const bf16* w;
    const float* x;
    float* y;
    int row, dst;
    if (brow < rqbf) {
        w = wq_bf, x = xq, y = yq, row = brow;
        dst = row < 384 ? R_OFF + row : SINK_OFF + (row - 384);
    } else if (brow < rqbf + rk) {
        w = wk, x = xk, y = yk, row = brow - rqbf, dst = row;
    } else {
        w = wv, x = xv, y = yv, row = brow - rqbf - rk, dst = row;
    }
    const uint4* wr = (const uint4*)(w + (size_t)row * D);
    for (int i = lane * 8; i < D / 8; i += 256) asm volatile("prefetch.global.L2 [%0];" :: "l"(wr + i));
    PDL();
    float s = 0.f;
    #pragma unroll 4
    for (int i = lane; i < D / 8; i += 32) {
        uint4 v = __ldg(wr + i);
        const float4* xx = (const float4*)(x + i * 8);
        float4 a = xx[0], b = xx[1];
        s += bf(v.x & 0xffffu) * a.x + bf(v.x >> 16) * a.y + bf(v.y & 0xffffu) * a.z + bf(v.y >> 16) * a.w;
        s += bf(v.z & 0xffffu) * b.x + bf(v.z >> 16) * b.y + bf(v.w & 0xffffu) * b.z + bf(v.w >> 16) * b.w;
    }
    s = warp_sum(s);
    if (lane == 0) y[dst] = s;
}

// (T <= 8 用) y[t][r] = sc[r] * sum_c W[r][c] x[t][c]。W は Q8 なら int8、そうでなければ FP8 (e4m3) の [rows][cols]、cols は 128 の倍数。
// tensor core (f16 入力、f32 累積) で計算する。ブロック (128 スレッド = 4 ワープ) は行 r0..r0+31 を受け持ち、4 ワープが K を 64 要素ずつ分ける。
// cols = 2304 (36*64) や 6912 (108*64) も 4 ワープで割り切れるためワープの偏りがない。
// K の 64 要素ごとに、スレッド q = lane % 4 は 16q..16q+15 を読み、mma の論理 K 2q+j, 2q+8+j を物理 16q+4s+j, 16q+4s+2+j (s = 0..3) に対応させる
template <bool Q8> __device__ __forceinline__ unsigned cvt8x2(unsigned u, int hi) {
    if (!Q8) return e4m3x2(hi ? u >> 16 : u);
    unsigned r; // (1024 + (q ^ 0x80)) - 1152 = q
    asm("sub.f16x2 %0, %1, %2;" : "=r"(r) : "r"(__byte_perm(u ^ 0x80808080u, 0x64646464u, hi ? 0x4342 : 0x4140)), "r"(0x64806480u));
    return r;
}
template <bool Q8, bool QX_GAP = false>
__device__ __forceinline__ void mv_tc(const u8* __restrict__ w, const float* __restrict__ sc, const float* __restrict__ x, float* __restrict__ y, int rows, int cols, int T, int r0) {
    __shared__ float red[7][32][8];
    int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5, g = lane >> 2, q = lane & 3;
    // 重みは前のカーネルに依存しないので、待つあいだに L2 へ読み込んでおく
    int nl = min(32, rows - r0) * cols / 128;
    for (int i = tid; i < nl; i += 256) asm volatile("prefetch.global.L2 [%0];" :: "l"(w + (size_t)r0 * cols + i * 128));
    PDL();
    const u8* wr[4]; // 行 r0+g+8i。i = 0,1 と 2,3 が2つの m タイル。rows を超える行は最後の行を読み、書かない
    #pragma unroll
    for (int i = 0; i < 4; i++) wr[i] = w + (size_t)min(r0 + g + 8 * i, rows - 1) * cols + 16 * q;
    bool tok = g < T;
    const float* xr = x + (size_t)(tok ? g : 0) * cols + 16 * q;
    float c[8] = {};
    for (int k = wp * 64; k < cols; k += 512) {
        uint4 a[4];
        #pragma unroll
        for (int i = 0; i < 4; i++) a[i] = __ldg((const uint4*)(wr[i] + k));
        #pragma unroll
        for (int s = 0; s < 4; s++) {
            float4 v = tok ? __ldg((const float4*)(xr + k) + s) : make_float4(0.f, 0.f, 0.f, 0.f);
            unsigned b0 = h2pack(v.x, v.y), b1 = h2pack(v.z, v.w);
            unsigned u[4] = {(&a[0].x)[s], (&a[1].x)[s], (&a[2].x)[s], (&a[3].x)[s]};
            unsigned A0[4] = {cvt8x2<Q8>(u[0], 0), cvt8x2<Q8>(u[1], 0), cvt8x2<Q8>(u[0], 1), cvt8x2<Q8>(u[1], 1)};
            unsigned A1[4] = {cvt8x2<Q8>(u[2], 0), cvt8x2<Q8>(u[3], 0), cvt8x2<Q8>(u[2], 1), cvt8x2<Q8>(u[3], 1)};
            mma_f16(c, A0, b0, b1);
            mma_f16(c + 4, A1, b0, b1);
        }
    }
    if (wp) {
        #pragma unroll
        for (int i = 0; i < 8; i++) red[wp - 1][lane][i] = c[i];
    }
    __syncthreads();
    if (wp) return;
    // c[2i + j] は 行 r0 + g + 8i、トークン 2q + j
    int ystride = QX_GAP ? QX : rows;
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        int r = r0 + g + 8 * i;
        if (r >= rows) continue;
        float s = sc[r];
        int dst = QX_GAP && r >= 3072 ? r + 384 : r;
        #pragma unroll
        for (int j = 0; j < 2; j++) {
            float v = c[2 * i + j];
            #pragma unroll
            for (int m = 0; m < 7; m++) v += red[m][lane][2 * i + j];
            if (2 * q + j < T) y[(size_t)(2 * q + j) * ystride + dst] = v * s;
        }
    }
}

// W は Q8 (先頭に行ごとのスケール [rows]、続けて int8 [rows][cols])。グリッドは rows / 32 (切り上げ)
extern "C" __global__ void __launch_bounds__(256) mv_q8_t(const float* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int rows, int cols, int T) {
    mv_tc<true>((const u8*)(w + rows), w, x, y, rows, cols, T, blockIdx.x * 32);
}

// Q, K, V の3つの行列 (列は D) を1回の起動で。ブロックは行列ごとに rows / 32 (切り上げ) 個ずつ、Q, K, V の順
extern "C" __global__ void __launch_bounds__(256) mv3_q8_t(const float* w0, const float* x0, float* y0, int r0, const float* w1, const float* x1, float* y1, int r1,
                                                           const float* w2, const float* x2, float* y2, int r2, int T) {
    int b = blockIdx.x, b0 = (r0 + 31) / 32, b1 = (r1 + 31) / 32;
    if (b < b0) mv_tc<true>((const u8*)(w0 + r0), w0, x0, y0, r0, D, T, b * 32);
    else if (b < b0 + b1) mv_tc<true>((const u8*)(w1 + r1), w1, x1, y1, r1, D, T, (b - b0) * 32);
    else mv_tc<true>((const u8*)(w2 + r2), w2, x2, y2, r2, D, T, (b - b0 - b1) * 32);
}

// S6_K 32 行タイル (Pack::s6): [lo 32*1152][hi 32*576][u 36*32 (u8)][d 9*32 (f16)] = 57024 B/タイル
#define S6_LO_OFF 0
#define S6_HI_OFF (32 * (D / 2))
#define S6_U_OFF (32 * (D / 2 + D / 4))
#define S6_D_OFF (32 * (D / 2 + D / 4 + D / 64))
#define S6_TILE (32 * (D / 2 + D / 4 + D / 64 + (D / 256) * 2))

// S6_K タイル配列の行 r0..r0+gridDim.x を BF16 に広げて out [gridDim.x][D] に書く。下書きモデル (DSpark) の初期化で使う
extern "C" __global__ void s6_to_bf16(const u8* w, int rows, int r0, bf16* out) {
    PDL();
    int r = r0 + blockIdx.x, tile = r >> 5, lr = r & 31;
    const u8* base = w + (size_t)tile * S6_TILE;
    const u8* lo = base + S6_LO_OFF + (size_t)lr * (D / 2);
    const u8* hi = base + S6_HI_OFF + (size_t)lr * (D / 4);
    const u8* ub = base + S6_U_OFF;
    const half_t* db = (const half_t*)(base + S6_D_OFF);
    for (int k = threadIdx.x; k < D; k += blockDim.x) {
        int q = ((lo[k / 2] >> (4 * (k & 1))) & 15) | (((hi[k / 4] >> (2 * (k & 3))) & 3) << 4);
        float sc = h2f(db[(k >> 8) * 32 + lr]) * (float)ub[(k >> 6) * 32 + lr] * (1.f / 255.f);
        out[(size_t)blockIdx.x * D + k] = f2bf((q - 31.5f) * sc);
    }
}

// logits: y[t][r] = sum_c W[r][c] x[t][c] (t < T <= 8, c < D)。W は 32 行タイル形式の S6_K。
// y が 0 なら書かない。best が 0 でなければ、トークン t の行 r < vocab の最大の (値, 位置) を best[t] に atomicMax する (mv_iq4xs と同じ)
__device__ __forceinline__ unsigned s6x2(uint2 l, unsigned h, int e) {
    unsigned n = (unsigned)((((unsigned long long)l.y << 32) | l.x) >> (4 * e)) & 0xffu, hb = (h >> (2 * e)) & 0xfu, r;
    unsigned u = ((n & 0xfu) << 1) | ((n & 0xf0u) << 13) | ((hb & 3u) << 5) | ((hb & 0xcu) << 19);
    asm("sub.f16x2 %0, %1, %2;" : "=r"(r) : "r"(u | 0x64006400u), "r"(0x643F643Fu)); // (1024 + 2q) - 1087 = 2(q - 31.5)
    return r;
}
extern "C" __global__ void __launch_bounds__(256) mv_s6(const u8* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int rows, int T,
                                                        int vocab, unsigned long long* __restrict__ best) {
    __shared__ float red[7][32][8];
    int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5, g = lane >> 2, q = lane & 3, r0 = blockIdx.x * 32;
    const u8* base = w + (size_t)blockIdx.x * S6_TILE;
    for (int i = tid * 128; i < S6_TILE; i += 256 * 128) asm volatile("prefetch.global.L2 [%0];" :: "l"(base + i));
    PDL();
    const u8* lo = base + S6_LO_OFF;
    const u8* hi = base + S6_HI_OFF;
    const u8* ub = base + S6_U_OFF;
    const half_t* db = (const half_t*)(base + S6_D_OFF);
    bool tok = g < T;
    const float* xr = x + (size_t)(tok ? g : 0) * D + 16 * q;
    float c[8] = {};
    for (int k = wp * 64; k < D; k += 512) {
        int gi = k >> 6, sb = k >> 8;
        uint2 l[4];
        unsigned h[4];
        float s[4];
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            int r = g + 8 * i;
            l[i] = __ldg((const uint2*)(lo + (size_t)r * (D / 2) + (k + 16 * q) / 2));
            h[i] = __ldg((const unsigned*)(hi + (size_t)r * (D / 4) + (k + 16 * q) / 4));
            s[i] = h2f(__ldg(db + sb * 32 + r)) * (float)__ldg(ub + gi * 32 + r) * (0.5f / 255.f);
        }
        float t[8] = {};
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            float4 v = tok ? __ldg((const float4*)(xr + k) + j) : make_float4(0.f, 0.f, 0.f, 0.f);
            unsigned b0 = h2pack(v.x, v.y), b1 = h2pack(v.z, v.w);
            unsigned A0[4] = {s6x2(l[0], h[0], 4 * j), s6x2(l[1], h[1], 4 * j), s6x2(l[0], h[0], 4 * j + 2), s6x2(l[1], h[1], 4 * j + 2)};
            unsigned A1[4] = {s6x2(l[2], h[2], 4 * j), s6x2(l[3], h[3], 4 * j), s6x2(l[2], h[2], 4 * j + 2), s6x2(l[3], h[3], 4 * j + 2)};
            mma_f16(t, A0, b0, b1);
            mma_f16(t + 4, A1, b0, b1);
        }
        #pragma unroll
        for (int i = 0; i < 8; i++) c[i] += t[i] * s[i / 2];
    }
    if (wp) {
        #pragma unroll
        for (int i = 0; i < 8; i++) red[wp - 1][lane][i] = c[i];
    }
    __syncthreads();
    if (wp) return;
    #pragma unroll
    for (int j = 0; j < 2; j++) {
        int tt = 2 * q + j;
        unsigned long long kb = 0;
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            int r = r0 + g + 8 * i;
            if (r >= rows || tt >= T) continue;
            float v = c[2 * i + j];
            #pragma unroll
            for (int m = 0; m < 7; m++) v += red[m][lane][2 * i + j];
            if (y) y[(size_t)tt * rows + r] = v;
            if (best && r < vocab) {
                unsigned u = __float_as_uint(v);
                u = u & 0x80000000u ? ~u : u | 0x80000000u;
                kb = max(kb, (unsigned long long)u << 32 | (0xffffffffu - (unsigned)r));
            }
        }
        if (best) {
            #pragma unroll
            for (int o = 16; o >= 4; o >>= 1) kb = max(kb, __shfl_xor_sync(0xffffffffu, kb, o));
            if (g == 0 && kb) atomicMax(best + tt, kb);
        }
    }
}

// (DFlash2 専用) S6_K 出力層 + sel_top1 (上位 16 候補と softcap 指数和) を 1 カーネルに融合し、5.6 MB の logits 読み書きを丸ごと消す。
// グリッド nb (= 216 = 6 * 36 SM)、256 スレッド。各ブロックは連続する 32 行タイル群を受け持ち、ワープ 0..6 が 7 トークンを並列に更新する
extern "C" __global__ void __launch_bounds__(256) mv_s6_sel(const u8* __restrict__ w, const float* __restrict__ x, int rows, int vocab,
                                                            float* __restrict__ pv, int* __restrict__ pi, float* __restrict__ pz) {
    __shared__ float red[8][7][33];
    int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5, g = lane >> 2, q = lane & 3;
    int bid = blockIdx.x, nb = gridDim.x, ntiles = rows / 32;
    int t_beg = (bid * ntiles) / nb, t_end = ((bid + 1) * ntiles) / nb;
    if (t_beg < t_end) {
        const u8* base0 = w + (size_t)t_beg * S6_TILE;
        for (int i = tid * 128; i < S6_TILE; i += 256 * 128) asm volatile("prefetch.global.L2 [%0];" :: "l"(base0 + i));
    }
    PDL();
    bool tok = g < 7;
    const float* xr = x + (size_t)(tok ? g : 0) * D + 16 * q;
    // ワープ wp (< 7) がトークン wp の z_acc と上位 16 候補 (レーン 0..15) をレジスタに保持
    float z_acc = 0.f, kv = -INFINITY, min_v = -INFINITY;
    int ki = 0x7fffffff, min_l = 0;
    for (int tile = t_beg; tile < t_end; tile++) {
        const u8* base = w + (size_t)tile * S6_TILE;
        const u8* lo = base + S6_LO_OFF;
        const u8* hi = base + S6_HI_OFF;
        const u8* ub = base + S6_U_OFF;
        const half_t* db = (const half_t*)(base + S6_D_OFF);
        float c[8] = {};
        for (int k = wp * 64; k < D; k += 512) {
            int gi = k >> 6, sb = k >> 8;
            uint2 l[4];
            unsigned h[4];
            float s[4];
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                int r = g + 8 * i;
                l[i] = __ldg((const uint2*)(lo + (size_t)r * (D / 2) + (k + 16 * q) / 2));
                h[i] = __ldg((const unsigned*)(hi + (size_t)r * (D / 4) + (k + 16 * q) / 4));
                s[i] = h2f(__ldg(db + sb * 32 + r)) * (float)__ldg(ub + gi * 32 + r) * (0.5f / 255.f);
            }
            float t[8] = {};
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                float4 v = tok ? __ldg((const float4*)(xr + k) + j) : make_float4(0.f, 0.f, 0.f, 0.f);
                unsigned b0 = h2pack(v.x, v.y), b1 = h2pack(v.z, v.w);
                unsigned A0[4] = {s6x2(l[0], h[0], 4 * j), s6x2(l[1], h[1], 4 * j), s6x2(l[0], h[0], 4 * j + 2), s6x2(l[1], h[1], 4 * j + 2)};
                unsigned A1[4] = {s6x2(l[2], h[2], 4 * j), s6x2(l[3], h[3], 4 * j), s6x2(l[2], h[2], 4 * j + 2), s6x2(l[3], h[3], 4 * j + 2)};
                mma_f16(t, A0, b0, b1);
                mma_f16(t + 4, A1, b0, b1);
            }
            #pragma unroll
            for (int i = 0; i < 8; i++) c[i] += t[i] * s[i / 2];
        }
        #pragma unroll
        for (int i = 0; i < 4; i++)
            #pragma unroll
            for (int j = 0; j < 2; j++) {
                int tt = 2 * q + j;
                if (tt < 7) red[wp][tt][g + 8 * i] = c[2 * i + j];
            }
        __syncthreads();
        if (wp < 7) {
            int r = tile * 32 + lane;
            float v = red[0][wp][lane] + red[1][wp][lane] + red[2][wp][lane] + red[3][wp][lane] +
                      red[4][wp][lane] + red[5][wp][lane] + red[6][wp][lane] + red[7][wp][lane];
            bool valid = r < vocab;
            if (valid) z_acc += __expf(30.f * tanhf(v * (1.f / 30.f)));
            unsigned mask = __ballot_sync(0xffffffffu, valid && v > min_v);
            while (mask) {
                int src = __ffs(mask) - 1;
                mask &= mask - 1;
                float cv = __shfl_sync(0xffffffffu, v, src);
                int ci = tile * 32 + src;
                if (cv > min_v) {
                    if (lane == min_l) kv = cv, ki = ci;
                    float mv = lane < 16 ? kv : INFINITY;
                    int mi = lane < 16 ? ki : -1, ml = lane;
                    #pragma unroll
                    for (int o = 8; o > 0; o >>= 1) {
                        float mv2 = __shfl_xor_sync(0xffffffffu, mv, o);
                        int mi2 = __shfl_xor_sync(0xffffffffu, mi, o);
                        int ml2 = __shfl_xor_sync(0xffffffffu, ml, o);
                        if (mv2 < mv || (mv2 == mv && mi2 > mi)) mv = mv2, mi = mi2, ml = ml2;
                    }
                    min_v = __shfl_sync(0xffffffffu, mv, 0);
                    min_l = __shfl_sync(0xffffffffu, ml, 0);
                }
            }
        } else if (tile + 1 < t_end) {
            const u8* nb_p = w + (size_t)(tile + 1) * S6_TILE;
            for (int i = lane * 128; i < S6_TILE; i += 32 * 128) asm volatile("prefetch.global.L2 [%0];" :: "l"(nb_p + i));
        }
        __syncthreads();
    }
    if (wp < 7) {
        z_acc = warp_sum(z_acc);
        if (lane == 0) pz[(size_t)wp * nb + bid] = z_acc;
        if (lane < 16) {
            size_t o = ((size_t)wp * nb + bid) * 16 + lane;
            pv[o] = kv, pi[o] = ki;
        }
    }
}
// ---- (prefill 用) int8 のテンソルコアで計算する Q8 の行列積 ----
// 活性を 64 要素ごとに int8 に量子化する (Strata と同じ精度)。グリッドは (n, cols / 64 / 8)、256 スレッド (ワープが 64 要素の組 1つ)。
// perm なら 16 要素のブロックの中を pq16 の並びにする (gemm_sk_i8 の入力)
// 16要素のブロックの中の並び (位置 4(j%4) + j/4 に要素 j)。S_K の lo を 2n ビットずらして 0x03030303 で取ると、この並びの位置 4n..4n+3 の4要素になる
__device__ __forceinline__ int pq16(int j) { return (j & ~15) | ((j & 3) << 2) | ((j >> 2) & 3); }
extern "C" __global__ void quant_q8(const float* x, int cols, signed char* q, float* s, int perm) {
    PDL();
    int r = blockIdx.x, gi = blockIdx.y * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31, G = cols / 64;
    if (gi >= G) return;
    float2 v = ((const float2*)(x + (size_t)r * cols + gi * 64))[lane];
    float mx = fmaxf(fabsf(v.x), fabsf(v.y));
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    float sc = mx > 0.f ? mx / 127.f : 1.f;
    signed char c0 = (signed char)__float2int_rn(v.x / sc), c1 = (signed char)__float2int_rn(v.y / sc);
    signed char* o = q + (size_t)r * cols + gi * 64;
    if (perm) o[pq16(2 * lane)] = c0, o[pq16(2 * lane + 1)] = c1;
    else ((char2*)o)[lane] = make_char2(c0, c1);
    if (lane == 0) s[(size_t)r * G + gi] = sc;
}

__device__ __forceinline__ void mma_s8(int c[4], const unsigned a[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Y[t][r] = sc_w[r] * sum_g sc_x[t][g] * sum_{k in g} q_w[r][k] q_x[t][k]。W は Q8、x は quant_q8 で量子化したもの。cols は 64 の倍数。
// グリッドは (rows/64, T/32)、128スレッド。ブロックは 64行 x 32列 (トークン)、K は 64 (活性の量子化の単位) ずつ共有メモリに載せ、m16n8k32 の int8 mma 2 回で積和する
#define Q8ST 20 // 共有メモリの行の長さ (u32)。64 バイト + 16 の詰め物
template <bool QX_GAP>
__device__ __forceinline__ void gemm_q8i_impl(const float* __restrict__ w, const signed char* __restrict__ xq, const float* __restrict__ xs, float* __restrict__ y, int rows, int cols, int T) {
    PDL();
    __shared__ __align__(16) unsigned Ws[64 * Q8ST], Xs[32 * Q8ST];
    __shared__ float sxs[32];
    int r0 = blockIdx.x * 64, t0 = blockIdx.y * 32, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3, G = cols / 64;
    // 重みはスレッドあたり 行 tid/2 の 32 バイト、活性は トークン tid/4 の 16 バイト
    int wr = tid / 2, wc = (tid % 2) * 32, xj = tid / 4, xc = (tid % 4) * 16;
    bool wok = r0 + wr < rows, xok = t0 + xj < T;
    const u8* wq = (const u8*)(w + rows);
    uint4 wv[2], xv;
    auto fetch = [&](int k0) {
        #pragma unroll
        for (int q = 0; q < 2; q++) wv[q] = wok ? __ldg((const uint4*)(wq + (size_t)(r0 + wr) * cols + k0 + wc) + q) : make_uint4(0, 0, 0, 0);
        xv = xok ? *(const uint4*)(xq + (size_t)(t0 + xj) * cols + k0 + xc) : make_uint4(0, 0, 0, 0);
    };
    float acc[4][4] = {};
    fetch(0);
    for (int k0 = 0; k0 < cols; k0 += 64) {
        __syncthreads();
        *(uint4*)(Ws + wr * Q8ST + wc / 4) = wv[0];
        *(uint4*)(Ws + wr * Q8ST + wc / 4 + 4) = wv[1];
        *(uint4*)(Xs + xj * Q8ST + xc / 4) = xv;
        if (tid < 32) sxs[tid] = t0 + tid < T ? xs[(size_t)(t0 + tid) * G + k0 / 64] : 0.f;
        __syncthreads();
        if (k0 + 64 < cols) fetch(k0 + 64);
        int seg[4][4] = {};
        #pragma unroll
        for (int kk = 0; kk < 2; kk++) {
            int r = warp * 16 + g, k = kk * 8 + t;
            unsigned a[4] = {Ws[r * Q8ST + k], Ws[(r + 8) * Q8ST + k], Ws[r * Q8ST + k + 4], Ws[(r + 8) * Q8ST + k + 4]};
            #pragma unroll
            for (int j = 0; j < 4; j++) mma_s8(seg[j], a, Xs[(j * 8 + g) * Q8ST + k], Xs[(j * 8 + g) * Q8ST + k + 4]);
        }
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            float x0 = sxs[j * 8 + 2 * t], x1 = sxs[j * 8 + 2 * t + 1];
            acc[j][0] += (float)seg[j][0] * x0, acc[j][1] += (float)seg[j][1] * x1;
            acc[j][2] += (float)seg[j][2] * x0, acc[j][3] += (float)seg[j][3] * x1;
        }
    }
    store_y(acc, r0, [&](int r, int c, float v) {
        if (r < rows && t0 + c < T) {
            if constexpr (QX_GAP) y[(size_t)(t0 + c) * QX + (r >= 3072 ? r + 384 : r)] = v * w[r];
            else y[(size_t)(t0 + c) * rows + r] = v * w[r];
        }
    });
}

extern "C" __global__ void gemm_q8i(const float* __restrict__ w, const signed char* __restrict__ xq, const float* __restrict__ xs, float* __restrict__ y, int rows, int cols, int T) {
    gemm_q8i_impl<false>(w, xq, xs, y, rows, cols, T);
}
extern "C" __global__ void gemm_q8i_qx(const float* __restrict__ w, const signed char* __restrict__ xq, const float* __restrict__ xs, float* __restrict__ y, int rows, int cols, int T) {
    gemm_q8i_impl<true>(w, xq, xs, y, rows, cols, T);
}

// gemm_q8i の大きいタイル版 (T >= 64 用)。ブロック (256 スレッド) は 128行 x 64列 (トークン) を受け持ち、ワープは 32行 x 32列。
// 重みと活性を L2 から読む回数が gemm_q8i の半分になる。K の 64 ごとの int32 の積和と、それを float で足す順は gemm_q8i と同じなので、結果も同じ
template <bool QX_GAP>
__device__ __forceinline__ void gemm_q8i2_impl(const float* __restrict__ w, const signed char* __restrict__ xq, const float* __restrict__ xs, float* __restrict__ y, int rows, int cols, int T) {
    PDL();
    __shared__ __align__(16) unsigned Ws[128 * Q8ST], Xs[64 * Q8ST];
    __shared__ float sxs[64];
    int r0 = blockIdx.x * 128, t0 = blockIdx.y * 64, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    int wm = warp & 3, wn = warp >> 2;
    // 重みはスレッドあたり 行 tid/2 の 32 バイト、活性は トークン tid/4 の 16 バイト
    int wr = tid / 2, wc = (tid % 2) * 32, xj = tid / 4, xc = (tid % 4) * 16;
    bool wok = r0 + wr < rows, xok = t0 + xj < T;
    const u8* wq = (const u8*)(w + rows);
    uint4 wv[2], xv;
    auto fetch = [&](int k0) {
        #pragma unroll
        for (int q = 0; q < 2; q++) wv[q] = wok ? __ldg((const uint4*)(wq + (size_t)(r0 + wr) * cols + k0 + wc) + q) : make_uint4(0, 0, 0, 0);
        xv = xok ? *(const uint4*)(xq + (size_t)(t0 + xj) * cols + k0 + xc) : make_uint4(0, 0, 0, 0);
    };
    float acc[2][4][4] = {};
    fetch(0);
    for (int k0 = 0; k0 < cols; k0 += 64) {
        __syncthreads();
        *(uint4*)(Ws + wr * Q8ST + wc / 4) = wv[0];
        *(uint4*)(Ws + wr * Q8ST + wc / 4 + 4) = wv[1];
        *(uint4*)(Xs + xj * Q8ST + xc / 4) = xv;
        if (tid < 64) sxs[tid] = t0 + tid < T ? xs[(size_t)(t0 + tid) * (cols / 64) + k0 / 64] : 0.f;
        __syncthreads();
        if (k0 + 64 < cols) fetch(k0 + 64);
        int seg[2][4][4] = {};
        #pragma unroll
        for (int kk = 0; kk < 2; kk++) {
            int k = kk * 8 + t;
            #pragma unroll
            for (int mi = 0; mi < 2; mi++) {
                int r = wm * 32 + mi * 16 + g;
                unsigned a[4] = {Ws[r * Q8ST + k], Ws[(r + 8) * Q8ST + k], Ws[r * Q8ST + k + 4], Ws[(r + 8) * Q8ST + k + 4]};
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    int c = wn * 32 + j * 8 + g;
                    mma_s8(seg[mi][j], a, Xs[c * Q8ST + k], Xs[c * Q8ST + k + 4]);
                }
            }
        }
        #pragma unroll
        for (int mi = 0; mi < 2; mi++)
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                float x0 = sxs[wn * 32 + j * 8 + 2 * t], x1 = sxs[wn * 32 + j * 8 + 2 * t + 1];
                acc[mi][j][0] += (float)seg[mi][j][0] * x0, acc[mi][j][1] += (float)seg[mi][j][1] * x1;
                acc[mi][j][2] += (float)seg[mi][j][2] * x0, acc[mi][j][3] += (float)seg[mi][j][3] * x1;
            }
    }
    // acc[mi][j] は行 32wm + 16mi + g (+8)、列 32wn + 8j + 2t (+1)
    #pragma unroll
    for (int mi = 0; mi < 2; mi++)
        #pragma unroll
        for (int j = 0; j < 4; j++)
            #pragma unroll
            for (int e = 0; e < 4; e++) {
                int r = r0 + wm * 32 + mi * 16 + g + (e >> 1) * 8, c = t0 + wn * 32 + j * 8 + 2 * t + (e & 1);
                if (r < rows && c < T) {
                    if constexpr (QX_GAP) y[(size_t)c * QX + (r >= 3072 ? r + 384 : r)] = acc[mi][j][e] * w[r];
                    else y[(size_t)c * rows + r] = acc[mi][j][e] * w[r];
                }
            }
}

extern "C" __global__ void gemm_q8i2(const float* __restrict__ w, const signed char* __restrict__ xq, const float* __restrict__ xs, float* __restrict__ y, int rows, int cols, int T) {
    gemm_q8i2_impl<false>(w, xq, xs, y, rows, cols, T);
}
extern "C" __global__ void gemm_q8i2_qx(const float* __restrict__ w, const signed char* __restrict__ xq, const float* __restrict__ xs, float* __restrict__ y, int rows, int cols, int T) {
    gemm_q8i2_impl<true>(w, xq, xs, y, rows, cols, T);
}

// 長さ D のベクトル gridDim.x 本をそれぞれ RMS 正規化する。並びは [種類][T][D] で、重みは種類ごとに wstride ずつずれる (0 なら共通)
extern "C" __global__ void rmsnorm(const float* x, const float* w, float* y, int wstride, int T) {
    PDL();
    x += (size_t)blockIdx.x * D;
    y += (size_t)blockIdx.x * D;
    if (w) w += (blockIdx.x / T) * wstride;
    // 256 スレッド。値を先にまとめて読む
    float v[D / 256], ss = 0.f;
    #pragma unroll
    for (int j = 0; j < D / 256; j++) v[j] = x[threadIdx.x + j * 256];
    #pragma unroll
    for (int j = 0; j < D / 256; j++) ss += v[j] * v[j];
    float k = rsqrtf(block_sum(ss) / D + 1e-6f);
    #pragma unroll
    for (int j = 0; j < D / 256; j++) y[threadIdx.x + j * 256] = v[j] * k * (w ? w[threadIdx.x + j * 256] : 1.f);
}

// 深さ方向の注意。状態は blocks[0..nb] と cur (nb + 1 <= MIX_NS)。ブロックは (query, トークン) で 256 スレッド。out は [query][T][D]
// nw が 0 でなければ、続けて rmsnorm (重みは query ごとに nws ずつずれる) をかける。
// 各スレッドは要素 threadIdx.x + 256j を受け持ち、全状態の値を先にまとめて読む (読み込みを1つずつ待つと L2 の待ちが積み重なる)。
// 足す順は、状態ごとに block_sum で足していたときと同じ
#define MIX_NS 5
// MIX_TH はスレッド数 (D/4 = 576 の約数で 32 の倍数: 288 または 192)。float4 で読み書きし、s < ns のみ縮約する
template <int MIX_TH> __device__ __forceinline__ void mix_t(const float* blocks, int nb, const float* cur, const float* queries, float* out, int T, const float* nw, int nws, float* rms) {
    constexpr int F4 = (D / 4) / MIX_TH, NW = MIX_TH / 32;
    int t = blockIdx.y, ns = nb + 1, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const float4* q = (const float4*)(queries + blockIdx.x * D);
    float4 v[F4][MIX_NS], qv[F4];
    #pragma unroll
    for (int j = 0; j < F4; j++) {
        int i = tid + j * MIX_TH;
        qv[j] = __ldg(q + i);
        #pragma unroll
        for (int s = 0; s < MIX_NS; s++) {
            if (s >= ns) break;
            v[j][s] = __ldg((const float4*)(s < nb ? blocks + ((size_t)s * T + t) * D : cur + (size_t)t * D) + i);
        }
    }
    float ss[MIX_NS] = {}, dq[MIX_NS] = {}, sc[MIX_NS], inv[MIX_NS];
    #pragma unroll
    for (int j = 0; j < F4; j++) {
        #pragma unroll
        for (int s = 0; s < MIX_NS; s++) {
            if (s >= ns) break;
            ss[s] += v[j][s].x * v[j][s].x + v[j][s].y * v[j][s].y + v[j][s].z * v[j][s].z + v[j][s].w * v[j][s].w;
            dq[s] += v[j][s].x * qv[j].x + v[j][s].y * qv[j].y + v[j][s].z * qv[j].z + v[j][s].w * qv[j].w;
        }
    }
    __shared__ float red[NW][2 * MIX_NS];
    __shared__ float red2[NW];
    #pragma unroll
    for (int s = 0; s < MIX_NS; s++) {
        if (s >= ns) break;
        float a = warp_sum(ss[s]), b = warp_sum(dq[s]);
        if (lane == 0) red[w][s] = a, red[w][MIX_NS + s] = b;
    }
    __syncthreads();
    #pragma unroll
    for (int s = 0; s < MIX_NS; s++) {
        if (s >= ns) break;
        float a = 0.f, b = 0.f;
        #pragma unroll
        for (int u = 0; u < NW; u++) a += red[u][s], b += red[u][MIX_NS + s];
        inv[s] = rsqrtf(a * (1.f / (float)D) + 1e-6f);
        sc[s] = b * inv[s] * rsqrtf((float)D);
    }
    float m = -INFINITY, z = 0.f;
    #pragma unroll
    for (int s = 0; s < MIX_NS; s++)
        if (s < ns) m = fmaxf(m, sc[s]);
    #pragma unroll
    for (int s = 0; s < MIX_NS; s++)
        if (s < ns) z += sc[s] = __expf(sc[s] - m);
    float iz = 1.f / z;
    float4 o[F4];
    float oss = 0.f;
    #pragma unroll
    for (int j = 0; j < F4; j++) {
        float ox = 0.f, oy = 0.f, oz = 0.f, ow = 0.f;
        #pragma unroll
        for (int s = 0; s < MIX_NS; s++) {
            if (s >= ns) break;
            float f = sc[s] * iz * inv[s];
            ox += f * v[j][s].x, oy += f * v[j][s].y, oz += f * v[j][s].z, ow += f * v[j][s].w;
        }
        o[j] = make_float4(ox, oy, oz, ow);
        oss += ox * ox + oy * oy + oz * oz + ow * ow;
    }
    float k = 1.f;
    if (nw || rms) {
        float ws = warp_sum(oss);
        if (lane == 0) red2[w] = ws;
        __syncthreads();
        float tot = 0.f;
        #pragma unroll
        for (int u = 0; u < NW; u++) tot += red2[u];
        k = rsqrtf(tot * (1.f / (float)D) + 1e-6f);
    }
    if (rms && tid == 0) rms[blockIdx.x * T + t] = k;
    const float4* nwp = nw ? (const float4*)(nw + blockIdx.x * nws) : nullptr;
    float4* dst = (float4*)(out + ((size_t)blockIdx.x * T + t) * D);
    #pragma unroll
    for (int j = 0; j < F4; j++) {
        int i = tid + j * MIX_TH;
        if (nwp) {
            float4 n4 = __ldg(nwp + i);
            dst[i] = make_float4(o[j].x * k * n4.x, o[j].y * k * n4.y, o[j].z * k * n4.z, o[j].w * k * n4.w);
        } else {
            dst[i] = o[j];
        }
    }
}
// 生成と検証 (T <= 8) は 288 スレッド (float4 x 2)、prefill は 192 スレッド (float4 x 3) で高占有率
extern "C" __global__ void __launch_bounds__(288) mix(const float* blocks, int nb, const float* cur, const float* queries, float* out, int T, const float* nw, int nws, float* rms) {
    PDL();
    mix_t<288>(blocks, nb, cur, queries, out, T, nw, nws, rms);
}
extern "C" __global__ void __launch_bounds__(192) mix_p(const float* blocks, int nb, const float* cur, const float* queries, float* out, int T, const float* nw, int nws, float* rms) {
    PDL();
    mix_t<192>(blocks, nb, cur, queries, out, T, nw, nws, rms);
}

// (T = 1) 層の出力側の畳み込み (conv、dyn なし、ch = D) と、続く深さ方向の注意 (mix) を1回の起動で。1 ブロック 576 スレッドで、スレッドは要素 4 個。
// ss と全 query (最大 3 本) の内積をバリア 1 回、oss も別共有配列でバリア 1 回 (合計 2 バリア) に削減。
// qmode: 0=なし、1=GGUF (quant_q8 perm=0)、2=SQ-10 (per-64 pq16 + float2 {sc, qsum})
extern "C" __global__ void __launch_bounds__(576) conv_mix(const float* __restrict__ a, const float* __restrict__ cw, float* __restrict__ hist, float* __restrict__ seq,
                                                           float* __restrict__ x, float* __restrict__ blocks, int nb, int start, float* __restrict__ tap,
                                                           const float* __restrict__ queries, int nq, float* __restrict__ out, const float* __restrict__ nw, int nws,
                                                           float* __restrict__ rms, signed char* __restrict__ xq, float* __restrict__ xs, int qmode) {
    __shared__ float red[18][4 * MIX_NS];
    __shared__ float red2[18][3];
    int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
    float4 w4[4];
    #pragma unroll
    for (int c = 0; c < 4; c++) w4[c] = __ldg((const float4*)cw + tid * 4 + c);
    PDL();
    float4 ax = ((const float4*)a)[tid], ox = ((const float4*)x)[tid];
    float4 hh[3];
    #pragma unroll
    for (int k = 0; k < 3; k++) hh[k] = ((const float4*)hist)[tid * 3 + k];
    const float* hp = (const float*)hh;
    float xv[4] = {ax.x, ax.y, ax.z, ax.w}, yv[4], h[3][4];
    #pragma unroll
    for (int c = 0; c < 4; c++) {
        float h0 = hp[c * 3], h1 = hp[c * 3 + 1], h2 = hp[c * 3 + 2];
        h[0][c] = h0, h[1][c] = h1, h[2][c] = h2;
        float o = w4[c].x * h0 + w4[c].y * h1 + w4[c].z * h2 + w4[c].w * xv[c];
        yv[c] = (xv[c] + o) * rsqrtf(5.f);
    }
    if (seq) {
        #pragma unroll
        for (int k = 0; k < 3; k++) ((float4*)(seq + k * D))[tid] = make_float4(h[k][0], h[k][1], h[k][2], h[k][3]);
        ((float4*)(seq + 3 * D))[tid] = ax;
    }
    float nh[12];
    #pragma unroll
    for (int c = 0; c < 4; c++) nh[c * 3] = h[1][c], nh[c * 3 + 1] = h[2][c], nh[c * 3 + 2] = xv[c];
    #pragma unroll
    for (int k = 0; k < 3; k++) ((float4*)hist)[tid * 3 + k] = make_float4(nh[k * 4], nh[k * 4 + 1], nh[k * 4 + 2], nh[k * 4 + 3]);
    float4 y = make_float4(yv[0], yv[1], yv[2], yv[3]), nx;
    if (start) {
        ((float4*)(blocks + (size_t)nb * D))[tid] = ox;
        nx = y;
    } else {
        nx = make_float4(ox.x + y.x, ox.y + y.y, ox.z + y.z, ox.w + y.w);
    }
    ((float4*)x)[tid] = nx;
    if (tap) ((float4*)tap)[tid] = nx;

    int ns = nb + (start ? 2 : 1);
    float4 v[MIX_NS];
    #pragma unroll
    for (int s = 0; s < MIX_NS; s++) {
        if (s >= ns) break;
        v[s] = s < nb ? ((const float4*)(blocks + (size_t)s * D))[tid] : s == ns - 1 ? nx : ox;
    }
    float4 qs[3];
    #pragma unroll
    for (int qi = 0; qi < 3; qi++)
        if (qi < nq) qs[qi] = __ldg((const float4*)(queries + (size_t)qi * D) + tid);
    #pragma unroll
    for (int s = 0; s < MIX_NS; s++) {
        if (s >= ns) break;
        float a0 = warp_sum(v[s].x * v[s].x + v[s].y * v[s].y + v[s].z * v[s].z + v[s].w * v[s].w);
        if (lane == 0) red[wp][s] = a0;
        #pragma unroll
        for (int qi = 0; qi < 3; qi++) {
            if (qi >= nq) break;
            float b0 = warp_sum(v[s].x * qs[qi].x + v[s].y * qs[qi].y + v[s].z * qs[qi].z + v[s].w * qs[qi].w);
            if (lane == 0) red[wp][(qi + 1) * MIX_NS + s] = b0;
        }
    }
    __syncthreads();
    float inv[MIX_NS], oq[3][4], oss[3] = {};
    #pragma unroll
    for (int s = 0; s < MIX_NS; s++) {
        if (s >= ns) break;
        float sum = warp_sum(lane < 18 ? red[lane][s] : 0.f);
        inv[s] = rsqrtf(sum * (1.f / (float)D) + 1e-6f);
    }
    #pragma unroll
    for (int qi = 0; qi < 3; qi++) {
        if (qi >= nq) break;
        float sc[MIX_NS], m = -INFINITY, z = 0.f;
        #pragma unroll
        for (int s = 0; s < MIX_NS; s++) {
            if (s >= ns) break;
            float d0 = warp_sum(lane < 18 ? red[lane][(qi + 1) * MIX_NS + s] : 0.f);
            sc[s] = d0 * inv[s] * rsqrtf((float)D);
            m = fmaxf(m, sc[s]);
        }
        #pragma unroll
        for (int s = 0; s < MIX_NS; s++) {
            if (s >= ns) break;
            z += sc[s] = __expf(sc[s] - m);
        }
        float iz = 1.f / z;
        float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;
        #pragma unroll
        for (int s = 0; s < MIX_NS; s++) {
            if (s >= ns) break;
            float f = sc[s] * iz * inv[s];
            o0 += f * v[s].x, o1 += f * v[s].y, o2 += f * v[s].z, o3 += f * v[s].w;
        }
        oq[qi][0] = o0, oq[qi][1] = o1, oq[qi][2] = o2, oq[qi][3] = o3;
        oss[qi] = o0 * o0 + o1 * o1 + o2 * o2 + o3 * o3;
    }
    float kk[3] = {1.f, 1.f, 1.f};
    if (nw || rms) {
        #pragma unroll
        for (int qi = 0; qi < 3; qi++) {
            if (qi >= nq) break;
            float ws = warp_sum(oss[qi]);
            if (lane == 0) red2[wp][qi] = ws;
        }
        __syncthreads();
        #pragma unroll
        for (int qi = 0; qi < 3; qi++) {
            if (qi >= nq) break;
            float tot = warp_sum(lane < 18 ? red2[lane][qi] : 0.f);
            kk[qi] = rsqrtf(tot * (1.f / (float)D) + 1e-6f);
            if (rms && tid == 0) rms[qi] = kk[qi];
        }
    }
    #pragma unroll
    for (int qi = 0; qi < 3; qi++) {
        if (qi >= nq) break;
        float o0 = oq[qi][0], o1 = oq[qi][1], o2 = oq[qi][2], o3 = oq[qi][3];
        if (nw) {
            float4 n4 = __ldg((const float4*)(nw + (size_t)qi * nws) + tid);
            o0 = o0 * kk[qi] * n4.x, o1 = o1 * kk[qi] * n4.y, o2 = o2 * kk[qi] * n4.z, o3 = o3 * kk[qi] * n4.w;
        }
        ((float4*)(out + (size_t)qi * D))[tid] = make_float4(o0, o1, o2, o3);
        if (qmode && qi == 0) {
            float mx = fmaxf(fmaxf(fabsf(o0), fabsf(o1)), fmaxf(fabsf(o2), fabsf(o3)));
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
            if (qmode == 1) {
                float sc8 = mx > 0.f ? mx / 127.f : 1.f;
                ((char4*)xq)[tid] = make_char4((signed char)__float2int_rn(o0 / sc8), (signed char)__float2int_rn(o1 / sc8),
                                               (signed char)__float2int_rn(o2 / sc8), (signed char)__float2int_rn(o3 / sc8));
                if ((tid & 15) == 0) xs[tid >> 4] = sc8;
            } else {
                float sc8 = mx > 1e-30f ? mx * (1.f / 127.f) : 0.f;
                float inv8 = mx > 1e-30f ? 127.f / mx : 0.f;
                int q0 = max(-127, min(127, __float2int_rn(o0 * inv8)));
                int q1 = max(-127, min(127, __float2int_rn(o1 * inv8)));
                int q2 = max(-127, min(127, __float2int_rn(o2 * inv8)));
                int q3 = max(-127, min(127, __float2int_rn(o3 * inv8)));
                int qsum = q0 + q1 + q2 + q3;
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, off);
                unsigned u = ((unsigned)q0 & 0xffu) | (((unsigned)q1 & 0xffu) << 8) | (((unsigned)q2 & 0xffu) << 16) | (((unsigned)q3 & 0xffu) << 24);
                int base4 = lane & ~3, s = lane & 3;
                unsigned u0 = __shfl_sync(0xffffffffu, u, base4 + 0);
                unsigned u1 = __shfl_sync(0xffffffffu, u, base4 + 1);
                unsigned u2 = __shfl_sync(0xffffffffu, u, base4 + 2);
                unsigned u3 = __shfl_sync(0xffffffffu, u, base4 + 3);
                unsigned sh = 8 * s;
                unsigned pq = ((u0 >> sh) & 0xffu) | (((u1 >> sh) & 0xffu) << 8) | (((u2 >> sh) & 0xffu) << 16) | (((u3 >> sh) & 0xffu) << 24);
                ((unsigned*)xq)[tid] = pq;
                if ((tid & 15) == 0) ((float2*)xs)[tid >> 4] = make_float2(sc8, (float)qsum);
            }
        }
    }
}

// control の前半: トークンごとに [cur, msg] を繋いだ 2D をまとめて RMS 正規化し out [T][2D] に並べる。ブロックは (1, T)
extern "C" __global__ void norm2(const float* cur, const float* msg, float* out) {
    PDL();
    int t = blockIdx.y;
    const float* c = cur + (size_t)t * D;
    const float* m = msg + (size_t)t * D;
    float ss = 0.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) ss += c[i] * c[i] + m[i] * m[i];
    float k = rsqrtf(block_sum(ss) / (2 * D) + 1e-6f);
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        out[(size_t)t * 2 * D + i] = c[i] * k;
        out[(size_t)t * 2 * D + D + i] = m[i] * k;
    }
}

// control の後半: gf は [T][gain D, forget D]。cur を上書きしてよい。ブロックは (D/256, T)
extern "C" __global__ void control(float* cur, const float* msg, const float* gf) {
    PDL();
    int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (i >= D) return;
    size_t j = (size_t)t * D + i;
    const float* g = gf + (size_t)t * 2 * D;
    float c = cur[j];
    cur[j] = c - tanhf(g[D + i]) * c + tanhf(g[i]) * msg[j];
}

// 因果的な短い畳み込みと残差。w は [ch][4] で k=3 が現在、hist は [ch][3]。グリッドは (ch/256, T/CONV_T) で、ブロックは CONV_T トークンを順に流す
// 入力の行は cs 要素おき、出力の行は os 要素おき。dyn >= 0 なら入力の行の dyn 番目からがヘッドごとの [lag] のタップ
// seq が 0 でなければ、[直前の入力3つ; このバッチの入力 T 個] を seq [3 + T][ch] に残す。投機的デコードで、受け入れた位置までの状態に戻すため
// res が 0 でなければ、出力を res にも足す (残差)。ブロックは前のブロックの入力を読むので、T > CONV_T なら out と cur は別の場所にする
#define CONV_T 16
extern "C" __global__ void conv(const float* cur, int cs, const float* w, int dyn, float* hist, float* out, int os, int ch, int cph, int T, float* seq, float* res) {
    PDL();
    int c = blockIdx.x * blockDim.x + threadIdx.x, t0 = blockIdx.y * CONV_T, t1 = min(T, t0 + CONV_T);
    if (c >= ch) return;
    auto in = [&](int t) { return t < 0 ? hist[c * 3 + 3 + t] : cur[(size_t)t * cs + c]; };
    float h0 = in(t0 - 3), h1 = in(t0 - 2), h2 = in(t0 - 1);
    if (seq && t0 == 0) {
        seq[c] = h0;
        seq[ch + c] = h1;
        seq[2 * ch + c] = h2;
    }
    float w0 = w[c * 4], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    // 入力を先に全部読む (out や res への書き込みの後ろで1トークンずつ読むと、L2 の待ちが積み重なる)
    float xs[CONV_T], ds[CONV_T][4], rs[CONV_T];
    #pragma unroll
    for (int i = 0; i < CONV_T; i++)
        if (t0 + i < t1) {
            const float* row = cur + (size_t)(t0 + i) * cs;
            xs[i] = row[c];
            if (dyn >= 0) {
                float4 d = *(const float4*)(row + dyn + (c / cph) * 4);
                ds[i][0] = d.x, ds[i][1] = d.y, ds[i][2] = d.z, ds[i][3] = d.w;
            }
            if (res) rs[i] = res[(size_t)(t0 + i) * os + c];
        }
    #pragma unroll
    for (int i = 0; i < CONV_T; i++) {
        if (t0 + i >= t1) break;
        int t = t0 + i;
        float x = xs[i];
        if (seq) seq[(size_t)(3 + t) * ch + c] = x;
        float o = w0 * h0 + w1 * h1 + w2 * h2 + w3 * x;
        if (dyn >= 0) o += ds[i][0] * x + ds[i][1] * h2 + ds[i][2] * h1 + ds[i][3] * h0;
        float y = (x + o) * (dyn >= 0 ? 1.f / 3.f : rsqrtf(5.f));
        out[(size_t)t * os + c] = y;
        if (res) res[(size_t)t * os + c] = rs[i] + y;
        h0 = h1;
        h1 = h2;
        h2 = x;
    }
    // hist を読むのは先頭のブロックだけなので、書き換えも先頭のブロックが最後に行う
    if (t0 == 0) {
        if (T > CONV_T) h0 = in(T - 3), h1 = in(T - 2), h2 = in(T - 1);
        hist[c * 3] = h0;
        hist[c * 3 + 1] = h1;
        hist[c * 3 + 2] = h2;
    }
}

// (複数ストリーム同時生成用) T 本の独立したストリームをそれぞれ 1 トークンずつ畳み込む (dyn なし、ch = D)。
// sids[i] がストリーム番号で、hist_base + si * ch * 3 を更新する。グリッドは ((ch + 63) / 64, T)、64 スレッド
extern "C" __global__ void conv_batch(const float* cur, const float* w, float* hist_base, float* out, int ch, const int* sids, float* res) {
    PDL();
    int c = blockIdx.x * blockDim.x + threadIdx.x, i = blockIdx.y;
    if (c >= ch) return;
    int si = sids[i];
    float* hist = hist_base + (size_t)si * ch * 3;
    float h0 = hist[c * 3], h1 = hist[c * 3 + 1], h2 = hist[c * 3 + 2];
    float x = cur[(size_t)i * ch + c];
    float o = w[c * 4] * h0 + w[c * 4 + 1] * h1 + w[c * 4 + 2] * h2 + w[c * 4 + 3] * x;
    float y = (x + o) * rsqrtf(5.f);
    out[(size_t)i * ch + c] = y;
    if (res) res[(size_t)i * ch + c] += y;
    hist[c * 3] = h1;
    hist[c * 3 + 1] = h2;
    hist[c * 3 + 2] = x;
}

__device__ float clip_scale(float v, float threshold) {
    float norm = sqrtf(block_sum(v * v)) + 1e-6f;
    return fminf(threshold / norm, 1.f);
}

// Q, R, K の L2 クリップ、V の正規化、global 層の tau。K と V はキャッシュの行に書く。ブロックは (64, T) x 128スレッド
// 位置はデバイスのメモリから読む (先頭トークンの位置)。CUDA Graph で同じカーネル列を毎トークン再生するため
// ring > 0 なら SWA で、キャッシュは ring 行のリングバッファ
extern "C" __global__ void qkv_post(float* qx, const float* kp, const float* vp, const float* qclip, const float* rclip, const int* posp,
                                    int ring, kv_t* kc, kv_t* vc) {
    PDL();
    int b = blockIdx.x, t = threadIdx.x, pos = *posp + blockIdx.y;
    float* q = qx + (size_t)blockIdx.y * QX;
    float* r = q + R_OFF;
    const float* k = kp + (size_t)blockIdx.y * 1024;
    const float* v = vp + (size_t)blockIdx.y * 1024;
    float tau = ring ? 1.f : 1.f + 0.1f * logf(fmaxf(1.f, (pos + 1.f) / 8192.f));
    size_t row = (size_t)(ring ? pos % ring : pos) * 1024;
    if (b < 24) {
        float x = q[b * HD + t] * qclip[b * HD + t];
        x *= clip_scale(x, 22.627416997969522f);
        q[b * HD + t] = x * tau;
    } else if (b < 48) {
        int h = b - 24;
        float x = t < NREL ? r[h * NREL + t] * rclip[h * NREL + t] : 0.f;
        x *= clip_scale(x, 8.f);
        if (t < NREL) r[h * NREL + t] = x * tau;
    } else if (b < 56) {
        int h = b - 48;
        float x = k[h * HD + t];
        kv_put(kc, row + h * HD + t, x * clip_scale(x, 22.627416997969522f), ring);
    } else {
        int h = b - 56;
        float x = v[h * HD + t];
        kv_put(vc, row + h * HD + t, x * rsqrtf(block_sum(x * x) / HD + 1e-6f), ring);
    }
}

// ---- 注意 ----
// 位置 pos のクエリは、global 層なら 0..=pos、SWA 層 (ring > 0) なら直近 EXTENT 個の位置を見る。SWA の KV はリングバッファ (位置 % ring)。
// スコア = q.k / sqrt(HD) + 相対位置バイアス (距離 d < EXTENT のとき r . rel_proj[:, d])。sink はロジット sinks[h]、値はゼロベクトル。

__device__ __forceinline__ float rel_bias(const float* rh, const float* rel_proj, int d) {
    if (d >= EXTENT) return 0.f;
    float s = 0.f;
    #pragma unroll
    for (int i = 0; i < NREL; i++) s += rh[i] * rel_proj[d * NREL + i];
    return s;
}

__device__ __forceinline__ size_t kv_row(int j, int ring) { return (size_t)(ring ? j % ring : j) * 1024; }

// (T <= 8 用) キーの範囲を nsp 個 (最大 NSPLIT) に分けて、部分ごとの (最大値 m、指数和 z、重み付き和 o[HD]) をクエリのヘッドごとに part に書く。
// GQA で KV ヘッドを共有する 3 つのクエリのヘッドを 1 ブロックでまとめて計算し、KV を一度だけ読む。
// グリッドは (KV ヘッド 8, NSPLIT * T) で固定で、分割の数 nsp はカーネルの中で位置から決める (CUDA Graph でも位置に応じて変わる)。128 スレッド (4 ワープ)
#define NSPLIT 16
// 分割 1 つあたりのキーの数の目安。分割が 1 つなら part を通さずに書く。値は測って決めた: attn_part は 1 ブロックがキーを 4 つずつ順に読むので
// 分割を多くした方が速い (128 だと生成が 1 トークン 130us 遅い)。attn_tc は 32 がカーネル単体では速いが、下書きの受理が減って投機的デコードが遅くなった (64 では減らない)
#define KPS_P 8
#define KPS_TC 64
#define PART (HD + 2)
// 分割の中は SUB 個ずつスコアを共有メモリに置き、オンライン softmax でまとめる (文脈が長くても共有メモリは一定)。
// kc, vc は VRAM でも、GPU から直接読める主記憶 (長い文脈の global 層) でもよい
#define SUB 1024
__device__ void attn_combine(const float* qx, const float* part, float* out, int h, int tt, int nsp);

// 最後に終わった分割のブロックが、その 3 ヘッドの部分結果を合わせて ob [T][3072] に書く。done は KV ヘッドごとの終わった分割の数 [T][24] (最後のブロックが 0 に戻す)
template <bool BATCH, bool QSA>
__device__ __forceinline__ void attn_part_impl(const float* qx, const kv_t* kc, const kv_t* vc, const float* rel_proj, float* part, const int* posp,
                                               const int* sids, int kv_rows, int ring, float* ob, unsigned* done, const int* sel, int k_blk, int T_arg) {
    PDL();
    __shared__ float sc[3][SUB];
    __shared__ float osum[4][3][HD];
    int tt = blockIdx.y / NSPLIT, split = blockIdx.y % NSPLIT, kvh = blockIdx.x;
    const float* q0 = qx + (size_t)tt * QX;
    int pos = BATCH ? posp[tt] : (*posp + tt), first = ring ? max(0, pos + 1 - EXTENT) : 0, n = pos + 1;
    size_t kv_base = BATCH ? (size_t)sids[tt] * kv_rows * 1024 : 0;
    int n_end = BATCH ? n : (*posp + T_arg);
    int n_full_blk = n_end >> 2;
    bool sparse = QSA && !ring && (n_full_blk > k_blk);
    int n_tail = sparse ? (n_end - n_full_blk * 4) : 0;
    const int* sel_row = sparse ? (sel + (size_t)(BATCH ? tt : 0) * k_blk) : nullptr;
    // 分割の数はキー KPS_P 個に 1 つ (最大 NSPLIT)。使わない分割のブロックはすぐ終わる
    int n_keys = sparse ? (k_blk * 4 + n_tail) : (n - first);
    int nsp = min(NSPLIT, max(1, (n_keys + KPS_P - 1) / KPS_P));
    if (split >= nsp) return;
    int chunk = (n_keys + nsp - 1) / nsp, i0 = split * chunk, i1 = min(n_keys, i0 + chunk);
    auto pos_of = [&](int idx) -> int {
        if (!sparse) return first + idx;
        return idx < k_blk * 4 ? sel_row[idx >> 2] * 4 + (idx & 3) : n_full_blk * 4 + (idx - k_blk * 4);
    };
    int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    // レーンは次元 4 * lane..+3 と、相対位置の成分 lane (< NREL) を持つ
    float4 q[3];
    float rl[3];
    #pragma unroll
    for (int h = 0; h < 3; h++) {
        int head = kvh * 3 + h;
        q[h] = ((const float4*)(q0 + head * HD))[lane];
        rl[h] = lane < NREL ? q0[R_OFF + head * NREL + lane] : 0.f;
    }
    float m[3] = {-INFINITY, -INFINITY, -INFINITY}, z[3] = {}, o[3][4] = {};
    for (int s0 = i0; s0 < i1; s0 += SUB) {
        int s1 = min(i1, s0 + SUB);
        // スコア: ワープがキーを 1 つずつ受け持つ。q.k / sqrt(HD) と相対位置バイアスを、ワープの和で一度に求める
        #pragma unroll 4
        for (int idx = s0 + warp; idx < s1; idx += 4) {
            int j = pos_of(idx);
            int d = pos - j;
            if (sparse && d < 0) {
                if (lane == 0)
                    #pragma unroll
                    for (int h = 0; h < 3; h++) sc[h][idx - s0] = -INFINITY;
                continue;
            }
            float4 k = kv4(kc, kv_base + kv_row(j, ring) + kvh * HD + lane * 4, ring);
            float rp = lane < NREL && d < EXTENT ? rel_proj[d * NREL + lane] : 0.f;
            #pragma unroll
            for (int h = 0; h < 3; h++) {
                float p = warp_sum((q[h].x * k.x + q[h].y * k.y + q[h].z * k.z + q[h].w * k.w) * rsqrtf((float)HD) + rl[h] * rp);
                if (lane == 0) sc[h][idx - s0] = p;
            }
        }
        __syncthreads();
        __shared__ float sm_red[4][3];
        float bm[3] = {-INFINITY, -INFINITY, -INFINITY};
        for (int i = t; i < s1 - s0; i += blockDim.x) {
            #pragma unroll
            for (int h = 0; h < 3; h++) bm[h] = fmaxf(bm[h], sc[h][i]);
        }
        #pragma unroll
        for (int h = 0; h < 3; h++) {
            float wm = warp_max(bm[h]);
            if (lane == 0) sm_red[warp][h] = wm;
        }
        __syncthreads();
        float mn[3], f[3], zs[3] = {};
        #pragma unroll
        for (int h = 0; h < 3; h++) {
            float gmx = fmaxf(fmaxf(sm_red[0][h], sm_red[1][h]), fmaxf(sm_red[2][h], sm_red[3][h]));
            mn[h] = fmaxf(m[h], gmx);
            f[h] = (m[h] == -INFINITY || mn[h] == -INFINITY) ? 0.f : __expf(m[h] - mn[h]);
        }
        for (int i = t; i < s1 - s0; i += blockDim.x) {
            #pragma unroll
            for (int h = 0; h < 3; h++) {
                float ev = sc[h][i] == -INFINITY ? 0.f : __expf(sc[h][i] - mn[h]);
                sc[h][i] = ev;
                zs[h] += ev;
            }
        }
        __syncthreads();
        #pragma unroll
        for (int h = 0; h < 3; h++) {
            float ws = warp_sum(zs[h]);
            if (lane == 0) sm_red[warp][h] = ws;
        }
        __syncthreads();
        #pragma unroll
        for (int h = 0; h < 3; h++) {
            z[h] = z[h] * f[h] + (sm_red[0][h] + sm_red[1][h] + sm_red[2][h] + sm_red[3][h]);
            #pragma unroll
            for (int c = 0; c < 4; c++) o[h][c] *= f[h];
            m[h] = mn[h];
        }
        // 値: ワープがキーを分け、レーンが 4 次元ずつ積和する
        #pragma unroll 8
        for (int i = warp; i < s1 - s0; i += 4) {
            int j = pos_of(s0 + i);
            if (sparse && j > pos) continue;
            float4 v = kv4(vc, kv_base + kv_row(j, ring) + kvh * HD + lane * 4, ring);
            #pragma unroll
            for (int h = 0; h < 3; h++) {
                float p = sc[h][i];
                o[h][0] += p * v.x, o[h][1] += p * v.y, o[h][2] += p * v.z, o[h][3] += p * v.w;
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int h = 0; h < 3; h++)
        #pragma unroll
        for (int c = 0; c < 4; c++) osum[warp][h][lane * 4 + c] = o[h][c];
    __syncthreads();
    if (nsp == 1) {
        // 分割が 1 つなら part を通さず、sink と合わせてゲートをかけて直接書く (attn_combine と同じ計算)
        #pragma unroll
        for (int h = 0; h < 3; h++) {
            int head = kvh * 3 + h;
            float ov = osum[0][h][t] + osum[1][h][t] + osum[2][h][t] + osum[3][h][t];
            float sink = q0[SINK_OFF + head], mn = fmaxf(sink, m[h]);
            float f = z[h] > 0.f ? expf(m[h] - mn) : 0.f, zn = expf(sink - mn) + z[h] * f;
            ob[(size_t)tt * 3072 + head * HD + t] = ov * f / zn * sigmoidf(q0[GATE_OFF + head * HD + t]);
        }
        return;
    }
    #pragma unroll
    for (int h = 0; h < 3; h++) {
        float* out = part + ((tt * 24 + kvh * 3 + h) * NSPLIT + split) * PART;
        out[2 + t] = osum[0][h][t] + osum[1][h][t] + osum[2][h][t] + osum[3][h][t];
        if (t == 0) out[0] = m[h], out[1] = z[h];
    }
    __shared__ bool last;
    __threadfence();
    __syncthreads();
    if (t == 0) last = atomicAdd(done + tt * 24 + kvh, 1u) == (unsigned)(nsp - 1);
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (t == 0) done[tt * 24 + kvh] = 0;
    #pragma unroll
    for (int h = 0; h < 3; h++) attn_combine(qx, part, ob, kvh * 3 + h, tt, nsp);
}

extern "C" __global__ void attn_part(const float* qx, const kv_t* kc, const kv_t* vc, const float* rel_proj, float* part, const int* posp, int ring,
                                     float* ob, unsigned* done) {
    attn_part_impl<false, false>(qx, kc, vc, rel_proj, part, posp, nullptr, 0, ring, ob, done, nullptr, 0, 1);
}

// (複数ストリーム同時生成用) 各行 tt が別々のストリーム sids[tt] の KV キャッシュ (位置 posp[tt]) を読む
extern "C" __global__ void attn_part_batch(const float* qx, const kv_t* kc, const kv_t* vc, const float* rel_proj, float* part, const int* posp,
                                           const int* sids, int kv_rows, int ring, float* ob, unsigned* done) {
    attn_part_impl<true, false>(qx, kc, vc, rel_proj, part, posp, sids, kv_rows, ring, ob, done, nullptr, 0, 1);
}

// (QSA 疎注意、T <= 8 単一ストリーム) sel[0..k_blk] の選択ブロック + 末尾 0..3 トークンのみに注意する (予算以下なら自動的に密注意)
extern "C" __global__ void attn_part_qsa(const float* qx, const kv_t* kc, const kv_t* vc, const float* rel_proj, float* part, const int* posp, int ring,
                                         float* ob, unsigned* done, const int* sel, int k_blk, int T) {
    attn_part_impl<false, true>(qx, kc, vc, rel_proj, part, posp, nullptr, 0, ring, ob, done, sel, k_blk, T);
}

// (QSA 疎注意、複数ストリーム同時生成) ストリームごとに sel[tt * k_blk ..] の選択ブロック + 末尾のみに注意する
extern "C" __global__ void attn_part_batch_qsa(const float* qx, const kv_t* kc, const kv_t* vc, const float* rel_proj, float* part, const int* posp,
                                               const int* sids, int kv_rows, int ring, float* ob, unsigned* done, const int* sel, int k_blk) {
    attn_part_impl<true, true>(qx, kc, vc, rel_proj, part, posp, sids, kv_rows, ring, ob, done, sel, k_blk, 1);
}

// (2 <= T <= 8、VRAM の KV) 検証の注意をテンソルコア (bf16 入力、f32 累積) で計算する。attn_part はトークンとヘッドごとにブロックを分け、
// ワープがキーを1つずつワープの和で計算するので、文脈が長いと KV を T 回読み、待ちが積み重なる。
// ここでは KV を共有する 3 ヘッド x T トークンの行 (8h + tt、24 行) を 16 行のタイル2つにし、キーの範囲を NSPLIT 個に分けて、
// ブロックが KV ヘッド 1つの1つの範囲を全部の行について計算する。キーの範囲は T 個のトークンの範囲を合わせたもの (行ごとに見えないキーは除く)。
// 部分結果 (最大値、指数和、重み付き和) は attn_part と同じ並びで part に書き、最後に終わったブロックが attn_combine で合わせる (done は KV ヘッドごと)。
// グリッドは (KV ヘッド 8, NSPLIT)、128スレッド。ワープ w は行のタイル w%2 を、キーの組 w/2 (TK 個ずつ交互) について計算し、最後に2組を合わせる。
// 相対位置のバイアスは、キーの組ごとに [行][キー] の表を共有メモリに作って足す
#define TK 16
#define TST (HD + 8) // 共有メモリの行の長さ (bf16)
template <bool QSA>
__device__ __forceinline__ void attn_tc_impl(const float* qx, const kv_t* kc, const kv_t* vc, const float* rel_proj, float* part, const int* posp,
                                             int ring, float* ob, unsigned* done, int T, const int* sel, int k_blk) {
    PDL();
    __shared__ __align__(16) kv_t Ks[2][TK * TST], Vs[2][TK * TST];
    __shared__ float rs[24][NREL], bias[2][24][TK];
    __shared__ float mbuf[2][32][68]; // キーの組 1 の状態 (o 64、m 2、z 2) をレーンごとに置き、組 0 が合わせる
    __shared__ int Js[2][TK];
    __shared__ bool last;
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3, mt = warp & 1, grp = warp >> 1, kvh = blockIdx.x, split = blockIdx.y;
    int pos0 = *posp, first = ring ? max(0, pos0 + 1 - EXTENT) : 0, jend = pos0 + T;
    int n_full_blk = jend >> 2;
    bool sparse = QSA && !ring && (n_full_blk > k_blk);
    int n_tail = sparse ? (jend - n_full_blk * 4) : 0;
    int n_keys = sparse ? (k_blk * 4 + n_tail) : (jend - first);
    int nsp = min(NSPLIT, max(1, (n_keys + KPS_TC - 1) / KPS_TC));
    if (split >= nsp) return;
    int chunk = (n_keys + nsp - 1) / nsp, i0 = split * chunk, i1 = min(n_keys, i0 + chunk);
    auto pos_of = [&](int idx) -> int {
        if (!sparse) return first + idx;
        return idx < k_blk * 4 ? sel[idx >> 2] * 4 + (idx & 3) : n_full_blk * 4 + (idx - k_blk * 4);
    };
    // レーンの行は、タイル 0 ならヘッド 0, 1 のトークン g、タイル 1 ならヘッド 2 のトークン g (もう1行は埋め草)
    int hrow[2] = {mt ? 2 : 0, mt ? -1 : 1};
    bool rok[2] = {g < T, g < T && !mt};
    for (int i = tid; i < 24 * NREL; i += blockDim.x) {
        int row = i / NREL, h = row / 8, tt = row % 8;
        rs[row][i % NREL] = tt < T ? qx[(size_t)tt * QX + R_OFF + (kvh * 3 + h) * NREL + i % NREL] : 0.f;
    }
    // q (rsqrt(HD) を掛けておく) の A フラグメント。行 g, g+8、次元 16ks + 2t (+8)
    unsigned qa[8][4];
    const float qs = rsqrtf((float)HD);
    #pragma unroll
    for (int ks = 0; ks < 8; ks++)
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            int r = i & 1, dim = ks * 16 + (i >> 1) * 8 + 2 * t;
            float2 v = rok[r] ? *(const float2*)(qx + (size_t)g * QX + (kvh * 3 + hrow[r]) * HD + dim) : make_float2(0.f, 0.f);
            qa[ks][i] = pack2(v.x * qs, v.y * qs);
        }
    float m[2] = {-INFINITY, -INFINITY}, z[2] = {}, o[16][4] = {};
    // キーの塊 (2組 x TK 個) は、前の塊の積和の前にレジスタへ読んでおく。スレッドは 16 バイト単位 tid + 128q (q < 4) を受け持つ
    uint4 kr[4], vr[4];
    auto fetch = [&](int it) {
        #pragma unroll
        for (int q = 0; q < 4; q++) {
            int i = tid + 128 * q, gi = i / (TK * HD / 8), k = i % (TK * HD / 8) / (HD / 8), c = i % (HD / 8) * 8, idx = it + gi * TK + k;
            kr[q] = vr[q] = make_uint4(0, 0, 0, 0);
            if (idx < i1) {
                int j = pos_of(idx);
                kr[q] = kv8(kc, kv_row(j, ring) + kvh * HD + c, ring);
                vr[q] = kv8(vc, kv_row(j, ring) + kvh * HD + c, ring);
            }
        }
    };
    if (i0 < i1) fetch(i0);
    for (int it = i0; it < i1; it += 2 * TK) {
        __syncthreads();
        #pragma unroll
        for (int q = 0; q < 4; q++) {
            int i = tid + 128 * q, gi = i / (TK * HD / 8), k = i % (TK * HD / 8) / (HD / 8), c = i % (HD / 8) * 8;
            *(uint4*)&Ks[gi][k * TST + c] = kr[q];
            *(uint4*)&Vs[gi][k * TST + c] = vr[q];
        }
        if (tid < 2 * TK) {
            int gi = tid / TK, k = tid % TK, idx = it + tid;
            Js[gi][k] = idx < i1 ? pos_of(idx) : -1;
        }
        // 相対位置のバイアス [組][行][キー]。有効なトークン 0..T のみ計算し、rel_proj[d] を 3 ヘッドで共有する (最大 12x 読み込み削減)
        int n_rel = 2 * T * TK;
        for (int e = tid; e < n_rel; e += blockDim.x) {
            int gi = e / (T * TK), rem = e % (T * TK), tt = rem / TK, k = rem % TK, idx = it + gi * TK + k;
            int j = idx < i1 ? pos_of(idx) : -1;
            int d = j >= 0 ? (pos0 + tt - j) : -1;
            float b0 = 0.f, b1 = 0.f, b2 = 0.f;
            if (d >= 0 && d < EXTENT) {
                const float4* rp = (const float4*)(rel_proj + d * NREL);
                float4 p0 = __ldg(rp), p1 = __ldg(rp + 1), p2 = __ldg(rp + 2), p3 = __ldg(rp + 3);
                auto dot16 = [&](int row) {
                    const float4* r4 = (const float4*)rs[row];
                    float4 a0 = r4[0], a1 = r4[1], a2 = r4[2], a3 = r4[3];
                    return a0.x * p0.x + a0.y * p0.y + a0.z * p0.z + a0.w * p0.w +
                           a1.x * p1.x + a1.y * p1.y + a1.z * p1.z + a1.w * p1.w +
                           a2.x * p2.x + a2.y * p2.y + a2.z * p2.z + a2.w * p2.w +
                           a3.x * p3.x + a3.y * p3.y + a3.z * p3.z + a3.w * p3.w;
                };
                b0 = dot16(tt), b1 = dot16(8 + tt), b2 = dot16(16 + tt);
            }
            bias[gi][tt][k] = b0;
            bias[gi][8 + tt][k] = b1;
            bias[gi][16 + tt][k] = b2;
        }
        __syncthreads();
        if (it + 2 * TK < i1) fetch(it + 2 * TK);
        float s[TK / 8][4] = {};
        #pragma unroll
        for (int ks = 0; ks < 8; ks++) {
            unsigned b[4];
            ldb((const unsigned*)Ks[grp], TST, 0, ks * 16, b);
            mma_bf16(s[0], qa[ks], b[0], b[1]);
            mma_bf16(s[1], qa[ks], b[2], b[3]);
        }
        // 見えないキー (範囲の外、そのトークンより後、SWA の窓の外) は -inf
        float mx[2] = {-INFINITY, -INFINITY};
        #pragma unroll
        for (int nt = 0; nt < TK / 8; nt++)
            #pragma unroll
            for (int c = 0; c < 4; c++) {
                int r = c >> 1, k = nt * 8 + 2 * t + (c & 1), j = Js[grp][k], d = j >= 0 ? (pos0 + g - j) : -1;
                bool ok = rok[r] && j >= 0 && d >= 0 && (!ring || d < EXTENT);
                float v = ok ? s[nt][c] + bias[grp][ok ? 8 * hrow[r] + g : 0][k] : -INFINITY;
                s[nt][c] = v;
                mx[r] = fmaxf(mx[r], v);
            }
        float f[2];
        #pragma unroll
        for (int r = 0; r < 2; r++) {
            mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffffu, mx[r], 1));
            mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffffu, mx[r], 2));
            float mn = fmaxf(m[r], mx[r]);
            f[r] = mn == -INFINITY ? 1.f : __expf(m[r] - mn);
            m[r] = mn;
            z[r] *= f[r];
        }
        #pragma unroll
        for (int nt = 0; nt < TK / 8; nt++)
            #pragma unroll
            for (int c = 0; c < 4; c++) {
                float p = s[nt][c] == -INFINITY ? 0.f : __expf(s[nt][c] - m[c >> 1]);
                s[nt][c] = p;
                z[c >> 1] += p;
            }
        #pragma unroll
        for (int dn = 0; dn < 16; dn++) o[dn][0] *= f[0], o[dn][1] *= f[0], o[dn][2] *= f[1], o[dn][3] *= f[1];
        unsigned pa[4] = {pack2(s[0][0], s[0][1]), pack2(s[0][2], s[0][3]), pack2(s[1][0], s[1][1]), pack2(s[1][2], s[1][3])};
        #pragma unroll
        for (int dn = 0; dn < 16; dn += 2) {
            // V [キー][次元] を転置して読む: 行列 0,1 は次元 8dn のキー 0..7, 8..15、行列 2,3 は次元 8(dn+1)
            const kv_t* a = &Vs[grp][((lane & 7) + ((lane >> 3) & 1) * 8) * TST + (dn + (lane >> 4)) * 8];
            unsigned b0, b1, b2, b3, addr = (unsigned)__cvta_generic_to_shared(a);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(addr));
            mma_bf16(o[dn], pa, b0, b1);
            mma_bf16(o[dn + 1], pa, b2, b3);
        }
    }
    // キーの組 1 の状態を組 0 に渡して合わせる (フラグメントの並びは同じ。m は行の 4 レーンで同じ値)
    if (grp) {
        #pragma unroll
        for (int dn = 0; dn < 16; dn++)
            #pragma unroll
            for (int c = 0; c < 4; c++) mbuf[mt][lane][dn * 4 + c] = o[dn][c];
        mbuf[mt][lane][64] = m[0], mbuf[mt][lane][65] = m[1], mbuf[mt][lane][66] = z[0], mbuf[mt][lane][67] = z[1];
    }
    __syncthreads();
    if (nsp == 1 && grp) return;
    if (!grp) {
        float f0[2], f1[2];
        #pragma unroll
        for (int r = 0; r < 2; r++) {
            float m1 = mbuf[mt][lane][64 + r], mn = fmaxf(m[r], m1);
            f0[r] = m[r] == -INFINITY ? 0.f : __expf(m[r] - mn);
            f1[r] = m1 == -INFINITY ? 0.f : __expf(m1 - mn);
            z[r] = z[r] * f0[r] + mbuf[mt][lane][66 + r] * f1[r];
            m[r] = mn;
            z[r] += __shfl_xor_sync(0xffffffffu, z[r], 1);
            z[r] += __shfl_xor_sync(0xffffffffu, z[r], 2);
        }
        #pragma unroll
        for (int dn = 0; dn < 16; dn++)
            #pragma unroll
            for (int c = 0; c < 4; c++) o[dn][c] = o[dn][c] * f0[c >> 1] + mbuf[mt][lane][dn * 4 + c] * f1[c >> 1];
        if (nsp == 1) {
            // 分割が 1 つなら part を通さず、sink と合わせてゲートをかけて直接書く (attn_combine と同じ計算)
            #pragma unroll
            for (int r = 0; r < 2; r++) {
                if (!rok[r]) continue;
                int head = kvh * 3 + hrow[r];
                float sink = qx[(size_t)g * QX + SINK_OFF + head], mn = fmaxf(sink, m[r]);
                float f = m[r] == -INFINITY ? 0.f : expf(m[r] - mn), zn = expf(sink - mn) + z[r] * f, inv_z = f / zn;
                const float* gate = qx + (size_t)g * QX + GATE_OFF + head * HD;
                float* dst = ob + (size_t)g * 3072 + head * HD;
                #pragma unroll
                for (int dn = 0; dn < 16; dn++) {
                    int dim = dn * 8 + 2 * t;
                    dst[dim] = o[dn][2 * r] * inv_z * sigmoidf(gate[dim]);
                    dst[dim + 1] = o[dn][2 * r + 1] * inv_z * sigmoidf(gate[dim + 1]);
                }
            }
            return;
        }
        #pragma unroll
        for (int r = 0; r < 2; r++) {
            if (!rok[r]) continue;
            float* out = part + ((g * 24 + kvh * 3 + hrow[r]) * NSPLIT + split) * PART;
            if (t == 0) out[0] = m[r], out[1] = z[r];
            #pragma unroll
            for (int dn = 0; dn < 16; dn++) out[2 + dn * 8 + 2 * t] = o[dn][2 * r], out[2 + dn * 8 + 2 * t + 1] = o[dn][2 * r + 1];
        }
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) last = atomicAdd(done + kvh, 1u) == (unsigned)(nsp - 1);
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (tid == 0) done[kvh] = 0;
    for (int tt = 0; tt < T; tt++)
        #pragma unroll
        for (int h = 0; h < 3; h++) attn_combine(qx, part, ob, kvh * 3 + h, tt, nsp);
}

extern "C" __global__ void __launch_bounds__(128) attn_tc(const float* qx, const kv_t* kc, const kv_t* vc, const float* rel_proj, float* part, const int* posp,
                                                          int ring, float* ob, unsigned* done, int T) {
    attn_tc_impl<false>(qx, kc, vc, rel_proj, part, posp, ring, ob, done, T, nullptr, 0);
}

extern "C" __global__ void __launch_bounds__(128) attn_tc_qsa(const float* qx, const kv_t* kc, const kv_t* vc, const float* rel_proj, float* part, const int* posp,
                                                              int ring, float* ob, unsigned* done, int T, const int* sel, int k_blk) {
    attn_tc_impl<true>(qx, kc, vc, rel_proj, part, posp, ring, ob, done, T, sel, k_blk);
}

// (prefill) 注意の共通部分。グリッドは (KV ヘッド 8, T/AQ)、128スレッド。スレッドはトークン tid/AP の、KV を共有する 3 ヘッドの次元 (tid%AP)*AD から AD 個を受け持つ。
// q と o をレジスタに置き、共有メモリから読んだ K, V の AD 次元を 3 ヘッドに使い回す (共有メモリの帯域が律速になるため)
#define AP 4
#define AD (HD / AP)
#define AQ (128 / AP)
#define AK 16

// q と (最大値 m, 指数和 z, 重み付き和 o) を用意する。first なら sink から始め、そうでなければ acc [T][24][HD + 2] の続きから
__device__ __forceinline__ void attn_init(const float* qx, const float* acc, int first, int t0, int nq, int kvh, float qr[3][AD], float o[3][AD], float* m, float* z) {
    int qi = threadIdx.x / AP, part = threadIdx.x % AP;
    bool valid = qi < nq;
    const float* qh = qx + (size_t)(t0 + qi) * QX;
    #pragma unroll
    for (int h = 0; h < 3; h++) {
        int head = kvh * 3 + h;
        const float* a = first ? nullptr : acc + ((size_t)(t0 + qi) * 24 + head) * PART;
        m[h] = !valid ? 0.f : first ? qh[SINK_OFF + head] : a[0];
        z[h] = !valid || first ? 1.f : a[1];
        #pragma unroll
        for (int d = 0; d < AD; d++) {
            qr[h][d] = valid ? qh[head * HD + part * AD + d] : 0.f;
            o[h][d] = !valid || first ? 0.f : a[2 + part * AD + d];
        }
    }
}

// 位置 jlo..=jmax のキーの分を (m, z, o) に足す。行 j の KV は kb, vb の kv_row(j - b0, ring) にある
__device__ __forceinline__ void attn_keys(const float* qx, const kv_t* kb, const kv_t* vb, int b0, int ring, int jlo, int jmax, const float* rel_proj, int t0, int nq,
                                          int p0, int kvh, const float qr[3][AD], float o[3][AD], float* m, float* z) {
    __shared__ __align__(16) float Ks[AK][HD];
    __shared__ __align__(16) float Vs[AK][HD];
    __shared__ float Ps[AQ][3][AK];
    __shared__ float Rs[AQ][3][NREL];
    int tid = threadIdx.x, qi = tid / AP, part = tid % AP, pq = p0 + qi;
    bool valid = qi < nq;
    for (int i = tid; i < AQ * 3 * NREL; i += blockDim.x) {
        int q = i / (3 * NREL), h = i / NREL % 3;
        Rs[q][h][i % NREL] = q < nq ? qx[(size_t)(t0 + q) * QX + R_OFF + (kvh * 3 + h) * NREL + i % NREL] : 0.f;
    }
    for (int j0 = jlo; j0 <= jmax; j0 += AK) {
        __syncthreads();
        for (int i = tid; i < AK * HD; i += blockDim.x) {
            int k = i / HD, j = j0 + k;
            bool in = j <= jmax;
            Ks[k][i % HD] = in ? kv2f(kb[kv_row(j - b0, ring) + kvh * HD + i % HD]) : 0.f;
            Vs[k][i % HD] = in ? kv2f(vb[kv_row(j - b0, ring) + kvh * HD + i % HD]) : 0.f;
        }
        __syncthreads();
        float tmax[3] = {-INFINITY, -INFINITY, -INFINITY};
        for (int k = 0; k < AK; k++) {
            float ac[3] = {};
            #pragma unroll
            for (int e = 0; e < AD; e += 4) {
                float4 y = *(const float4*)&Ks[k][part * AD + e];
                #pragma unroll
                for (int h = 0; h < 3; h++) ac[h] += qr[h][e] * y.x + qr[h][e + 1] * y.y + qr[h][e + 2] * y.z + qr[h][e + 3] * y.w;
            }
            int j = j0 + k, d = pq - j;
            bool ok = valid && j <= jmax && j <= pq && (!ring || d < EXTENT);
            #pragma unroll
            for (int h = 0; h < 3; h++) {
                float x = ac[h] + __shfl_xor_sync(0xffffffffu, ac[h], 1);
                x += __shfl_xor_sync(0xffffffffu, x, 2);
                float s = ok ? x * rsqrtf((float)HD) + rel_bias(Rs[qi][h], rel_proj, d) : -INFINITY;
                tmax[h] = fmaxf(tmax[h], s);
                if (k % AP == part) Ps[qi][h][k] = s;
            }
        }
        #pragma unroll
        for (int h = 0; h < 3; h++) {
            float mn = fmaxf(m[h], tmax[h]), f = expf(m[h] - mn), zs = 0.f;
            for (int k = part; k < AK; k += AP) {
                float p = expf(Ps[qi][h][k] - mn);
                Ps[qi][h][k] = p;
                zs += p;
            }
            zs += __shfl_xor_sync(0xffffffffu, zs, 1);
            zs += __shfl_xor_sync(0xffffffffu, zs, 2);
            z[h] = z[h] * f + zs;
            m[h] = mn;
            #pragma unroll
            for (int d = 0; d < AD; d++) o[h][d] *= f;
        }
        __syncwarp();
        for (int k = 0; k < AK; k++) {
            float p0_ = Ps[qi][0][k], p1 = Ps[qi][1][k], p2 = Ps[qi][2][k];
            #pragma unroll
            for (int e = 0; e < AD; e += 4) {
                float4 v = *(const float4*)&Vs[k][part * AD + e];
                o[0][e] += p0_ * v.x, o[0][e + 1] += p0_ * v.y, o[0][e + 2] += p0_ * v.z, o[0][e + 3] += p0_ * v.w;
                o[1][e] += p1 * v.x, o[1][e + 1] += p1 * v.y, o[1][e + 2] += p1 * v.z, o[1][e + 3] += p1 * v.w;
                o[2][e] += p2 * v.x, o[2][e + 1] += p2 * v.y, o[2][e + 2] += p2 * v.z, o[2][e + 3] += p2 * v.w;
            }
        }
    }
}

// (prefill、長い文脈の global 層) VRAM に送った KV の塊 (位置 b0 から nb 個、kb [nb][1024]、vb 同じ) の分だけ注意を計算し、
// acc [T][24][HD + 2] の (最大値, 指数和, 重み付き和) に足す。first なら sink から始める
extern "C" __global__ void attn_blk(const float* qx, const kv_t* kb, const kv_t* vb, int b0, int nb, const float* rel_proj, float* acc,
                                    const int* posp, int T, int first) {
    PDL();
    int kvh = blockIdx.x, qi = threadIdx.x / AP, part = threadIdx.x % AP;
    int t0 = blockIdx.y * AQ, nq = min(AQ, T - t0), p0 = *posp + t0;
    __align__(16) float qr[3][AD], o[3][AD];
    float m[3], z[3];
    attn_init(qx, acc, first, t0, nq, kvh, qr, o, m, z);
    attn_keys(qx, kb, vb, b0, 0, b0, min(b0 + nb - 1, p0 + nq - 1), rel_proj, t0, nq, p0, kvh, qr, o, m, z);
    if (qi < nq) {
        #pragma unroll
        for (int h = 0; h < 3; h++) {
            float* a = acc + ((size_t)(t0 + qi) * 24 + kvh * 3 + h) * PART;
            if (part == 0) a[0] = m[h], a[1] = z[h];
            #pragma unroll
            for (int d = 0; d < AD; d++) a[2 + part * AD + d] = o[h][d];
        }
    }
}

// attn_blk の結果を正規化し、出力ゲートをかける。グリッドは (ヘッド, T)、128スレッド
extern "C" __global__ void attn_fin(const float* qx, const float* acc, float* out) {
    PDL();
    int h = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    const float* a = acc + ((size_t)t * 24 + h) * PART;
    out[(size_t)t * 3072 + h * HD + d] = a[2 + d] / a[1] * sigmoidf(qx[(size_t)t * QX + GATE_OFF + h * HD + d]);
}

// (T <= 8 用) 部分結果と sink をまとめ、出力ゲートをかける。グリッドは (ヘッド, T)、128スレッド
// attn_part の最後のブロックが呼ぶ。nsp 個の部分結果を sink と合わせて、ゲートをかけて out に書く。part は L1 を通さずに読む
__device__ void attn_combine(const float* qx, const float* part, float* out, int h, int tt, int nsp) {
    int t = threadIdx.x;
    qx += (size_t)tt * QX;
    out += (size_t)tt * 3072;
    const float* p = part + (tt * 24 + h) * NSPLIT * PART;
    float sink = qx[SINK_OFF + h], m = sink;
    // NSPLIT 個分をまず全部レジスタに読む (nsp で回したり分岐で抜けたりすると、読み込みを 1 つずつ待つ)。使わない分割は z = 0
    float ps[NSPLIT], pz[NSPLIT], po[NSPLIT];
    #pragma unroll
    for (int s = 0; s < NSPLIT; s++) {
        bool ok = s < nsp;
        ps[s] = ok ? __ldcg(p + s * PART) : -INFINITY;
        pz[s] = ok ? __ldcg(p + s * PART + 1) : 0.f;
        po[s] = ok ? __ldcg(p + s * PART + 2 + t) : 0.f;
    }
    #pragma unroll
    for (int s = 0; s < NSPLIT; s++) m = fmaxf(m, ps[s]);
    float z = expf(sink - m), o = 0.f;
    #pragma unroll
    for (int s = 0; s < NSPLIT; s++) {
        float f = pz[s] > 0.f ? expf(ps[s] - m) : 0.f;
        z += pz[s] * f;
        o += po[s] * f;
    }
    out[h * HD + t] = o / z * sigmoidf(qx[GATE_OFF + h * HD + t]);
}

// (prefill、VRAM の KV) 相対位置のバイアス rel_proj[:, d] . r を、トークンとヘッドごとに d < EXTENT の全部について relb [T][24][EXTENT] に書く。
// グリッドは (EXTENT / 128, (T * 24 + 31) / 32)、256 スレッド。rel_proj を 128 行ずつ共有メモリへ coalesced に読み込み、32 行の (t, h) で共有する
extern "C" __global__ void rel_table(const float* __restrict__ qx, const float* __restrict__ rel_proj, float* __restrict__ relb, int T) {
    PDL();
    __shared__ float rs[32][NREL];
    __shared__ float ps[128][NREL + 1];
    int tid = threadIdx.x, d0 = blockIdx.x * 128, m0 = blockIdx.y * 32, M = T * 24;
    if (tid < 128) {
        int rm = tid >> 2, c4 = (tid & 3) * 4, m = m0 + rm;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (m < M) {
            int t = m / 24, h = m % 24;
            v = *(const float4*)(qx + (size_t)t * QX + R_OFF + h * NREL + c4);
        }
        *(float4*)&rs[rm][c4] = v;
    }
    #pragma unroll
    for (int k = 0; k < 2; k++) {
        int u = tid + k * 256, d = u >> 2, c4 = (u & 3) * 4;
        float4 v = __ldg((const float4*)(rel_proj + (d0 + d) * NREL + c4));
        ps[d][c4] = v.x, ps[d][c4 + 1] = v.y, ps[d][c4 + 2] = v.z, ps[d][c4 + 3] = v.w;
    }
    __syncthreads();
    int dl = tid & 127, rb = (tid >> 7) * 16;
    float pv[NREL];
    #pragma unroll
    for (int i = 0; i < NREL; i++) pv[i] = ps[dl][i];
    for (int r = 0; r < 16; r++) {
        int m = m0 + rb + r;
        if (m >= M) break;
        float s = 0.f;
        #pragma unroll
        for (int i = 0; i < NREL; i++) s += rs[rb + r][i] * pv[i];
        relb[(size_t)m * EXTENT + d0 + dl] = s;
    }
}

// (prefill、VRAM の KV) 注意をテンソルコア (bf16 入力、f32 累積) で計算し、出力ゲートをかけて out [T][3072] に書く。ring > 0 なら SWA 層で、直近 EXTENT 個の位置を見る。
// グリッドは (KV ヘッド 8, T/32)、192スレッド。ワープ w はヘッド kvh*3 + w%3 の、トークン 16 個 (t0 + (w/3)*16 から) を受け持つ。
// キーを 32 個ずつ共有メモリに載せ、KV を共有する 3 ヘッドで使い回す。相対位置バイアスは L2 常駐の rel_proj からタイル分 (最大 63 行) だけ共有メモリに載せて
// その場で内積する (rel_table と 600 MB の relb 読み書きを省く)
#define FK 32
#define FST (HD + 8) // 共有メモリの行の長さ (bf16)。フラグメントを読むときにバンクが衝突しない
extern "C" __global__ void attn_fa(const float* __restrict__ qx, const kv_t* __restrict__ kc, const kv_t* __restrict__ vc, const float* __restrict__ rel_proj,
                                   float* __restrict__ out, const int* posp, int ring, int T) {
    PDL();
    __shared__ __align__(16) kv_t Ks[FK * FST], Vs[FK * FST];
    __shared__ __align__(16) float Rs[32][3][NREL];
    __shared__ __align__(16) float RP[64][NREL + 4];
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    int kvh = blockIdx.x, wh = warp % 3, wq = warp / 3, head = kvh * 3 + wh, t0 = blockIdx.y * 32, nq = min(32, T - t0);
    int pos = *posp, p0 = pos + t0, jlo = ring ? max(0, p0 + 1 - EXTENT) : 0, jmax = p0 + nq - 1;
    int tq[2] = {t0 + wq * 16 + g, t0 + wq * 16 + g + 8};
    bool qok[2] = {tq[0] < T, tq[1] < T};
    // 相対位置の射影用ベクトル r [32][3][16] を共有メモリへ
    #pragma unroll
    for (int u = 0; u < 2; u++) {
        int idx = tid + u * 192;
        int c4 = (idx & 3) * 4, qh = idx >> 2, qi = qh / 3, h3 = qh % 3;
        float4 rv = qi < nq ? __ldg((const float4*)(qx + (size_t)(t0 + qi) * QX + R_OFF + (kvh * 3 + h3) * NREL + c4)) : make_float4(0.f, 0.f, 0.f, 0.f);
        *(float4*)&Rs[qi][h3][c4] = rv;
    }
    // q (rsqrt(HD) を掛けておく) の A フラグメント。行 g, g+8、次元 16ks + 2t (+8)
    unsigned qa[8][4];
    const float sc = rsqrtf((float)HD);
    #pragma unroll
    for (int ks = 0; ks < 8; ks++) {
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            int r = i & 1, dim = ks * 16 + (i >> 1) * 8 + 2 * t;
            float2 v = qok[r] ? *(const float2*)(qx + (size_t)tq[r] * QX + head * HD + dim) : make_float2(0.f, 0.f);
            qa[ks][i] = pack2(v.x * sc, v.y * sc);
        }
    }
    float sink = qx[(size_t)min(tq[0], T - 1) * QX + SINK_OFF + head], sink1 = qx[(size_t)min(tq[1], T - 1) * QX + SINK_OFF + head];
    float m[2] = {sink, sink1}, z[2] = {t == 0 ? 1.f : 0.f, t == 0 ? 1.f : 0.f}, o[16][4] = {};
    // キーの塊は、前の塊の積和の前にレジスタへ読んでおく。スレッドは塊の 16 バイト単位 tid + 192q (q < FQ) を受け持つ
    constexpr int FQ = (FK * HD / 8 + 191) / 192;
    uint4 kr[FQ], vr[FQ];
    auto fetch = [&](int j0) {
        #pragma unroll
        for (int q = 0; q < FQ; q++) {
            int i = tid + 192 * q, k = i / (HD / 8), c = i % (HD / 8) * 8, j = j0 + k;
            kr[q] = vr[q] = make_uint4(0, 0, 0, 0);
            if (i < FK * HD / 8 && j <= jmax) {
                kr[q] = kv8(kc, kv_row(j, ring) + kvh * HD + c, ring);
                vr[q] = kv8(vc, kv_row(j, ring) + kvh * HD + c, ring);
            }
        }
    };
    fetch(jlo);
    for (int j0 = jlo; j0 <= jmax; j0 += FK) {
        __syncthreads();
        #pragma unroll
        for (int q = 0; q < FQ; q++) {
            int i = tid + 192 * q, k = i / (HD / 8), c = i % (HD / 8) * 8;
            if (i < FK * HD / 8) {
                *(uint4*)&Ks[k * FST + c] = kr[q];
                *(uint4*)&Vs[k * FST + c] = vr[q];
            }
        }
        int d_lo = max(0, p0 - (j0 + FK - 1));
        int d_hi = min(EXTENT - 1, p0 + nq - 1 - j0);
        int d_cnt = d_hi - d_lo + 1;
        if (d_cnt > 0) {
            #pragma unroll
            for (int u = 0; u < 2; u++) {
                int idx = tid + u * 192;
                if (idx < d_cnt * 4) {
                    int dd = idx >> 2, c4 = (idx & 3) * 4;
                    *(float4*)&RP[dd][c4] = __ldg((const float4*)(rel_proj + (size_t)(d_lo + dd) * NREL + c4));
                }
            }
        }
        __syncthreads();
        if (j0 + FK <= jmax) fetch(j0 + FK);
        float s[FK / 8][4] = {};
        #pragma unroll
        for (int ks = 0; ks < 8; ks++) {
            #pragma unroll
            for (int nt = 0; nt < FK / 8; nt += 2) {
                unsigned b[4];
                ldb((const unsigned*)Ks, FST, nt * 8, ks * 16, b);
                mma_bf16(s[nt], qa[ks], b[0], b[1]);
                mma_bf16(s[nt + 1], qa[ks], b[2], b[3]);
            }
        }
        float mx[2] = {-INFINITY, -INFINITY};
        #pragma unroll
        for (int r = 0; r < 2; r++) {
            float4 rv0, rv1, rv2, rv3;
            if (d_cnt > 0 && qok[r]) {
                int qi = wq * 16 + g + 8 * r;
                rv0 = *(const float4*)&Rs[qi][wh][0];
                rv1 = *(const float4*)&Rs[qi][wh][4];
                rv2 = *(const float4*)&Rs[qi][wh][8];
                rv3 = *(const float4*)&Rs[qi][wh][12];
            }
            #pragma unroll
            for (int nt = 0; nt < FK / 8; nt++) {
                #pragma unroll
                for (int p = 0; p < 2; p++) {
                    int c = r * 2 + p;
                    int j = j0 + nt * 8 + 2 * t + p;
                    int d = pos + tq[r] - j;
                    bool ok = qok[r] && j <= jmax && d >= 0 && (!ring || d < EXTENT);
                    float v = -INFINITY;
                    if (ok) {
                        v = s[nt][c];
                        if (d < EXTENT) {
                            const float* rp = RP[d - d_lo];
                            float4 p0_ = *(const float4*)(rp + 0);
                            float4 p1_ = *(const float4*)(rp + 4);
                            float4 p2_ = *(const float4*)(rp + 8);
                            float4 p3_ = *(const float4*)(rp + 12);
                            v += rv0.x * p0_.x + rv0.y * p0_.y + rv0.z * p0_.z + rv0.w * p0_.w +
                                 rv1.x * p1_.x + rv1.y * p1_.y + rv1.z * p1_.z + rv1.w * p1_.w +
                                 rv2.x * p2_.x + rv2.y * p2_.y + rv2.z * p2_.z + rv2.w * p2_.w +
                                 rv3.x * p3_.x + rv3.y * p3_.y + rv3.z * p3_.z + rv3.w * p3_.w;
                        }
                    }
                    s[nt][c] = v;
                    mx[r] = fmaxf(mx[r], v);
                }
            }
        }
        float f[2];
        #pragma unroll
        for (int r = 0; r < 2; r++) {
            mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffffu, mx[r], 1));
            mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffffu, mx[r], 2));
            float mn = fmaxf(m[r], mx[r]);
            f[r] = __expf(m[r] - mn);
            m[r] = mn;
            z[r] *= f[r];
        }
        #pragma unroll
        for (int nt = 0; nt < FK / 8; nt++) {
            #pragma unroll
            for (int c = 0; c < 4; c++) {
                float p = __expf(s[nt][c] - m[c >> 1]);
                s[nt][c] = p;
                z[c >> 1] += p;
            }
        }
        #pragma unroll
        for (int dn = 0; dn < 16; dn++) o[dn][0] *= f[0], o[dn][1] *= f[0], o[dn][2] *= f[1], o[dn][3] *= f[1];
        #pragma unroll
        for (int kk = 0; kk < FK / 16; kk++) {
            unsigned pa[4] = {pack2(s[2 * kk][0], s[2 * kk][1]), pack2(s[2 * kk][2], s[2 * kk][3]), pack2(s[2 * kk + 1][0], s[2 * kk + 1][1]), pack2(s[2 * kk + 1][2], s[2 * kk + 1][3])};
            #pragma unroll
            for (int dn = 0; dn < 16; dn += 2) {
                // V [キー][次元] を転置して読む: 行列 0,1 は次元 8dn のキー 0..7, 8..15、行列 2,3 は次元 8(dn+1)
                const kv_t* a = &Vs[(kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * FST + (dn + (lane >> 4)) * 8];
                unsigned b0, b1, b2, b3, addr = (unsigned)__cvta_generic_to_shared(a);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(addr));
                mma_bf16(o[dn], pa, b0, b1);
                mma_bf16(o[dn + 1], pa, b2, b3);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 2; r++) {
        z[r] += __shfl_xor_sync(0xffffffffu, z[r], 1);
        z[r] += __shfl_xor_sync(0xffffffffu, z[r], 2);
    }
    #pragma unroll
    for (int r = 0; r < 2; r++) {
        if (!qok[r]) continue;
        float inv_z = 1.f / z[r];
        const float* gate = qx + (size_t)tq[r] * QX + GATE_OFF + head * HD;
        float* dst = out + (size_t)tq[r] * 3072 + head * HD;
        #pragma unroll
        for (int dn = 0; dn < 16; dn++) {
            int dim = dn * 8 + 2 * t;
            float2 gv = *(const float2*)(gate + dim);
            float g0 = 1.f / (1.f + __expf(-gv.x)), g1 = 1.f / (1.f + __expf(-gv.y));
            *(float2*)(dst + dim) = make_float2(o[dn][2 * r] * inv_z * g0, o[dn][2 * r + 1] * inv_z * g1);
        }
    }
}

// (prefill、QSA 疎注意の global 層) 16 トークングループごとに選択されたブロック (+ 末尾 0..3 トークン) にのみテンソルコアで注意する。
// グリッドは (KV ヘッド 8, グループ数)、96 スレッド (3 ワープ = GQA の 3 ヘッド)。
// blk_pos == nullptr なら VRAM の KV を直接読み、blk_pos != nullptr なら主記憶から圧縮転送した staging バッファ (sel は staging 内ブロック番号、blk_pos[u] が元のブロック番号) を読む。
extern "C" __global__ void attn_fa_qsa(const float* qx, const kv_t* kc, const kv_t* vc, const float* relb, float* out, const int* posp,
                                       const int* sel, const int* blk_pos, int k_blk, int sel_stride, int g0, int total_T) {
    PDL();
    __shared__ __align__(16) kv_t Ks[FK * FST], Vs[FK * FST];
    __shared__ int Js[FK];
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g_lane = lane >> 2, t = lane & 3;
    int kvh = blockIdx.x, head = kvh * 3 + warp;
    int g = g0 + blockIdx.y, t0 = g * 16, nq = min(16, total_T - t0);
    int pos = *posp, p_last = pos + t0 + nq - 1;
    int n_full_blk = (p_last + 1) >> 2;
    bool compact = blk_pos != nullptr;
    bool sparse = compact || (n_full_blk > k_blk);
    int total_k = compact ? (min((p_last + 4) >> 2, sel_stride) * 4) : (sparse ? (k_blk * 4 + (p_last + 1 - n_full_blk * 4)) : (p_last + 1));
    const int* sel_g = sel + (size_t)blockIdx.y * sel_stride;
    int tq[2] = {t0 + g_lane, t0 + g_lane + 8};
    bool qok[2] = {tq[0] < total_T, tq[1] < total_T};
    unsigned qa[8][4];
    const float sc = rsqrtf((float)HD);
    #pragma unroll
    for (int ks = 0; ks < 8; ks++) {
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            int r = i & 1, dim = ks * 16 + (i >> 1) * 8 + 2 * t;
            float2 v = qok[r] ? *(const float2*)(qx + (size_t)tq[r] * QX + head * HD + dim) : make_float2(0.f, 0.f);
            qa[ks][i] = pack2(v.x * sc, v.y * sc);
        }
    }
    float sink = qx[(size_t)min(tq[0], total_T - 1) * QX + SINK_OFF + head];
    float sink1 = qx[(size_t)min(tq[1], total_T - 1) * QX + SINK_OFF + head];
    float m[2] = {sink, sink1}, z[2] = {t == 0 ? 1.f : 0.f, t == 0 ? 1.f : 0.f}, o[16][4] = {};
    const float* rb[2] = {relb + ((size_t)min(tq[0], total_T - 1) * 24 + head) * EXTENT, relb + ((size_t)min(tq[1], total_T - 1) * 24 + head) * EXTENT};
    constexpr int FQ = (FK * HD / 8 + 95) / 96;
    uint4 kr[FQ], vr[FQ];
    int jr[FQ];
    auto fetch = [&](int k0) {
        #pragma unroll
        for (int q = 0; q < FQ; q++) {
            int i = tid + 96 * q, k = i / (HD / 8), c = i % (HD / 8) * 8, idx = k0 + k;
            kr[q] = vr[q] = make_uint4(0, 0, 0, 0);
            jr[q] = -1;
            if (i < FK * HD / 8 && idx < total_k) {
                int j_st = -1, j_orig = -1;
                if (compact) {
                    int u = sel_g[idx >> 2];
                    if (u >= 0) {
                        j_st = u * 4 + (idx & 3);
                        j_orig = blk_pos[u] * 4 + (idx & 3);
                    }
                } else if (sparse) {
                    if (idx < k_blk * 4) {
                        j_st = j_orig = sel_g[idx >> 2] * 4 + (idx & 3);
                    } else {
                        j_st = j_orig = n_full_blk * 4 + (idx - k_blk * 4);
                    }
                } else {
                    j_st = j_orig = idx;
                }
                if (j_st >= 0) {
                    kr[q] = kv8(kc, (size_t)j_st * 1024 + kvh * HD + c, 0);
                    vr[q] = kv8(vc, (size_t)j_st * 1024 + kvh * HD + c, 0);
                    jr[q] = j_orig;
                }
            }
        }
    };
    if (total_k > 0) fetch(0);
    for (int k0 = 0; k0 < total_k; k0 += FK) {
        __syncthreads();
        #pragma unroll
        for (int q = 0; q < FQ; q++) {
            int i = tid + 96 * q, k = i / (HD / 8), c = i % (HD / 8) * 8;
            if (i < FK * HD / 8) {
                *(uint4*)&Ks[k * FST + c] = kr[q];
                *(uint4*)&Vs[k * FST + c] = vr[q];
                if (c == 0) Js[k] = jr[q];
            }
        }
        __syncthreads();
        if (k0 + FK < total_k) fetch(k0 + FK);
        float s[FK / 8][4] = {};
        #pragma unroll
        for (int ks = 0; ks < 8; ks++) {
            #pragma unroll
            for (int nt = 0; nt < FK / 8; nt += 2) {
                unsigned b[4];
                ldb((const unsigned*)Ks, FST, nt * 8, ks * 16, b);
                mma_bf16(s[nt], qa[ks], b[0], b[1]);
                mma_bf16(s[nt + 1], qa[ks], b[2], b[3]);
            }
        }
        float mx[2] = {-INFINITY, -INFINITY};
        #pragma unroll
        for (int nt = 0; nt < FK / 8; nt++) {
            #pragma unroll
            for (int c = 0; c < 4; c++) {
                int r = c >> 1, kk = nt * 8 + 2 * t + (c & 1), j = Js[kk], d = j >= 0 ? (pos + tq[r] - j) : -1;
                bool ok = qok[r] && j >= 0 && d >= 0;
                float v = ok ? s[nt][c] + (d < EXTENT ? rb[r][d] : 0.f) : -INFINITY;
                s[nt][c] = v;
                mx[r] = fmaxf(mx[r], v);
            }
        }
        float f[2];
        #pragma unroll
        for (int r = 0; r < 2; r++) {
            mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffffu, mx[r], 1));
            mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffffu, mx[r], 2));
            float mn = fmaxf(m[r], mx[r]);
            f[r] = __expf(m[r] - mn);
            m[r] = mn;
            z[r] *= f[r];
        }
        #pragma unroll
        for (int nt = 0; nt < FK / 8; nt++) {
            #pragma unroll
            for (int c = 0; c < 4; c++) {
                float p = s[nt][c] == -INFINITY ? 0.f : __expf(s[nt][c] - m[c >> 1]);
                s[nt][c] = p;
                z[c >> 1] += p;
            }
        }
        #pragma unroll
        for (int dn = 0; dn < 16; dn++) o[dn][0] *= f[0], o[dn][1] *= f[0], o[dn][2] *= f[1], o[dn][3] *= f[1];
        #pragma unroll
        for (int kk = 0; kk < FK / 16; kk++) {
            unsigned pa[4] = {pack2(s[2 * kk][0], s[2 * kk][1]), pack2(s[2 * kk][2], s[2 * kk][3]), pack2(s[2 * kk + 1][0], s[2 * kk + 1][1]), pack2(s[2 * kk + 1][2], s[2 * kk + 1][3])};
            #pragma unroll
            for (int dn = 0; dn < 16; dn += 2) {
                const kv_t* a = &Vs[(kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * FST + (dn + (lane >> 4)) * 8];
                unsigned b0, b1, b2, b3, addr = (unsigned)__cvta_generic_to_shared(a);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(addr));
                mma_bf16(o[dn], pa, b0, b1);
                mma_bf16(o[dn + 1], pa, b2, b3);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 2; r++) {
        z[r] += __shfl_xor_sync(0xffffffffu, z[r], 1);
        z[r] += __shfl_xor_sync(0xffffffffu, z[r], 2);
    }
    #pragma unroll
    for (int r = 0; r < 2; r++) {
        if (!qok[r]) continue;
        const float* gate = qx + (size_t)tq[r] * QX + GATE_OFF + head * HD;
        float* dst = out + (size_t)tq[r] * 3072 + head * HD;
        #pragma unroll
        for (int dn = 0; dn < 16; dn++) {
            int dim = dn * 8 + 2 * t;
            dst[dim] = o[dn][2 * r] / z[r] * sigmoidf(gate[dim]);
            dst[dim + 1] = o[dn][2 * r + 1] / z[r] * sigmoidf(gate[dim + 1]);
        }
    }
}

extern "C" __global__ void add(const float* a, const float* b, float* out, int n) {
    PDL();
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}

// logits に softcap をかけ、最大の位置 (同じ値なら番号の小さい方) を best に残す (先に 0 にしておく)。
// 値の大小がそのまま 64 ビットの大小になるよう、上位 32 ビットを並べ替えた値、下位を 0xffffffff - 位置にして atomicMax をとる
extern "C" __global__ void softcap(float* x, int n, unsigned long long* best, float* host) {
    PDL();
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long key = 0;
    if (i < n) {
        float v = 30.f * tanhf(x[i] / 30.f);
        x[i] = v;
        // 主記憶にも写す (生成)。CPU は done_host の旗を見てから読む (done_host が __threadfence_system で順序を保証する)
        if (host) host[i] = v;
        unsigned u = __float_as_uint(v);
        u = u & 0x80000000u ? ~u : u | 0x80000000u;
        key = (unsigned long long)u << 32 | (0xffffffffu - (unsigned)i);
    }
    for (int o = 16; o > 0; o >>= 1) key = max(key, __shfl_xor_sync(0xffffffffu, key, o));
    if ((threadIdx.x & 31) == 0 && key) atomicMax(best, key);
}

// ルーター: sigmoid、バイアス込みで上位8個を選び、重みを正規化して route_scale (8) を掛ける。ブロックはトークンごとで、先頭の1ワープが計算する。
// レーンは expert lane + 32j (j = 0..3) を持ち、ワープ内で最大を8回求める。同じ値なら番号の小さい方を選ぶ (CPU 版と同じ)
// 1ワープで呼ぶ。logits は同じブロック内または前カーネルが書いたもの
__device__ void topk_warp(const float* logits, const float* bias, int* ids, float* wts, int lane) {
    float p[4], s[4], w_lane = 0.f, sum = 0.f;
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        float lv = logits[lane + 32 * j];
        p[j] = 1.f / (1.f + __expf(-lv));
        s[j] = p[j] + __ldg(bias + lane + 32 * j);
    }
    #pragma unroll
    for (int k = 0; k < TOPK; k++) {
        float bv = s[0];
        int bi = lane;
        #pragma unroll
        for (int j = 1; j < 4; j++)
            if (s[j] > bv) bv = s[j], bi = lane + 32 * j;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
        }
        int blk = bi >> 5;
        float pj = blk == 0 ? p[0] : blk == 1 ? p[1] : blk == 2 ? p[2] : p[3];
        float pw = __shfl_sync(0xffffffffu, pj, bi & 31);
        sum += pw;
        if (lane == (bi & 31)) {
            if (blk == 0) s[0] = -INFINITY;
            else if (blk == 1) s[1] = -INFINITY;
            else if (blk == 2) s[2] = -INFINITY;
            else s[3] = -INFINITY;
        }
        if (lane == k) {
            ids[k] = bi;
            w_lane = pw;
        }
    }
    if (lane < TOPK) wts[lane] = w_lane / (sum + 1e-20f) * 8.f;
}

extern "C" __global__ void topk(const float* logits, const float* bias, int* ids, float* wts) {
    PDL();
    if (threadIdx.x < 32) topk_warp(logits + blockIdx.x * NEXP, bias, ids + blockIdx.x * TOPK, wts + blockIdx.x * TOPK, threadIdx.x);
}

// NVFP4 の 16 要素ブロック1つ (pk) と x[0..16] (xv) の内積。scale は掛けない
__device__ __forceinline__ float fp4_block(uint2 pk, const float4* xv) {
    float b = 0.f;
    #pragma unroll
    for (int half = 0; half < 2; half++) {
        unsigned u = half ? pk.y : pk.x;
        float4 x0 = xv[half * 2], x1 = xv[half * 2 + 1];
        b += e2m1(u) * x0.x + e2m1(u >> 4) * x0.y + e2m1(u >> 8) * x0.z + e2m1(u >> 12) * x0.w;
        b += e2m1(u >> 16) * x1.x + e2m1(u >> 20) * x1.y + e2m1(u >> 24) * x1.z + e2m1(u >> 28) * x1.w;
    }
    return b;
}

// 生成の MoE は、レーンが 16 要素ブロック lane + 32j を受け持ち、ブロックごとに b * scale を足してからワープで和をとる。
// 1ワープが複数の行を受け持ち、読んだ x のブロックを全部の行で使う (行ごとに x を読み直すと L1 の処理が律速になる)。各行の足す順は1行ずつのときと同じ

// (T <= 8 用) 選ばれた8 expert の gate と up を計算して SITU をかける。1ワープが、割り当て a = t*8+k の i0..i0+3 番目
// (gate と up が交互に並んだ連続 8 行) を受け持つ
extern "C" __global__ void moe_up_nvfp4(const u8* w13, const u8* s13, const float* a13, const int* ids, const float* x, float* act, int T) {
    int gw = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (gw >= T * TOPK * FF / 4) return;
    PDL();
    int a = gw / (FF / 4), i0 = gw % (FF / 4) * 4, ex = ids[a];
    const float* xt = x + (size_t)(a / TOPK) * D;
    size_t row0 = (size_t)ex * 2 * FF + 2 * i0;
    const u8* w = w13 + row0 * (D / 2);
    const u8* s = s13 + row0 * (D / 16);
    float acc[8] = {};
    #pragma unroll 1
    for (int j = 0; j < (D / 16 + 31) / 32; j++) {
        int blk = lane + 32 * j;
        if (blk >= D / 16) break;
        const float4* xx = (const float4*)(xt + blk * 16);
        float4 xv[4] = {xx[0], xx[1], xx[2], xx[3]};
        uint2 pk[8];
        unsigned sc[8];
        #pragma unroll
        for (int r = 0; r < 8; r++) pk[r] = __ldg((const uint2*)(w + r * (D / 2) + blk * 8)), sc[r] = __ldg(s + r * (D / 16) + blk);
        #pragma unroll
        for (int r = 0; r < 8; r++) acc[r] += fp4_block(pk[r], xv) * e4m3(sc[r]);
    }
    float sca = a13[ex] / 2688.f;
    #pragma unroll
    for (int r = 0; r < 8; r += 2) {
        float g = warp_sum(acc[r]), u = warp_sum(acc[r + 1]);
        if (lane == 0) act[(size_t)a * FF + i0 + r / 2] = situ(g * sca, u * sca);
    }
}

// (T <= 8 用) down 射影と8 expert の重み付き和。1ワープが、トークン t の出力の連続 2 行 r0, r0+1 を受け持つ
extern "C" __global__ void moe_down_nvfp4(const u8* w2, const u8* s2, const float* a2, const int* ids, const float* wts, const float* act, float* y, int T) {
    int gw = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (gw >= T * D / 2) return;
    int t = gw / (D / 2), r0 = gw % (D / 2) * 2;
    PDL();
    float acc[2] = {};
    #pragma unroll 2
    for (int k = 0; k < TOPK; k++) {
        int a = t * TOPK + k, ex = ids[a];
        const float* xk = act + (size_t)a * FF;
        size_t rr = (size_t)ex * D + r0;
        const u8* w = w2 + rr * (FF / 2);
        const u8* s = s2 + rr * (FF / 16);
        float d[2] = {};
        #pragma unroll
        for (int j = 0; j < (FF / 16 + 31) / 32; j++) {
            int blk = lane + 32 * j;
            if (blk >= FF / 16) break;
            const float4* xx = (const float4*)(xk + blk * 16);
            float4 xv[4] = {xx[0], xx[1], xx[2], xx[3]};
            #pragma unroll
            for (int r = 0; r < 2; r++)
                d[r] += fp4_block(__ldg((const uint2*)(w + r * (FF / 2) + blk * 8)), xv) * e4m3(__ldg(s + r * (FF / 16) + blk));
        }
        #pragma unroll
        for (int r = 0; r < 2; r++) acc[r] += d[r] * wts[a] * a2[ex] / 2688.f;
    }
    #pragma unroll
    for (int r = 0; r < 2; r++) {
        float v = warp_sum(acc[r]);
        if (lane == 0) y[(size_t)t * D + r0 + r] = v;
    }
}

// (T <= 8 用) y[t][r] = sum_c W[r][c] x[t][c]。W は BF16。重みを1回読むあいだに T 本と積和する。
// 1ワープが BF_R 行を計算し、読んだ活性を BF_R 行に使い回す (1行ずつだと、T = 8 では L1 から読む活性が重みの 16 倍になり、VRAM の帯域の半分しか出ない)。
// 行ごとの足す順は、1ワープで1行を計算するときと同じ
#define BF_R 4
template <bool QX_WR = false>
__device__ __forceinline__ void mv_bf16_rows(const bf16* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int rows, int cols, int T, int r0) {
    int lane = threadIdx.x & 31;
    const uint4* wr[BF_R]; // rows を超える行は最後の行を読み、書かない
    #pragma unroll
    for (int r = 0; r < BF_R; r++) wr[r] = (const uint4*)(w + (size_t)min(r0 + r, rows - 1) * cols);
    // 重みは前のカーネルに依存しないので、待つあいだに L2 へ読み込んでおく
    #pragma unroll
    for (int r = 0; r < BF_R; r++)
        for (int i = lane * 8; i < cols / 8; i += 256) asm volatile("prefetch.global.L2 [%0];" :: "l"(wr[r] + i));
    PDL();
    float acc[BF_R][8] = {};
    for (int i = lane; i < cols / 8; i += 32) {
        float wf[BF_R][8];
        #pragma unroll
        for (int r = 0; r < BF_R; r++) {
            uint4 v = __ldg(wr[r] + i);
            float f[8] = {bf(v.x & 0xffffu), bf(v.x >> 16), bf(v.y & 0xffffu), bf(v.y >> 16), bf(v.z & 0xffffu), bf(v.z >> 16), bf(v.w & 0xffffu), bf(v.w >> 16)};
            #pragma unroll
            for (int e = 0; e < 8; e++) wf[r][e] = f[e];
        }
        #pragma unroll
        for (int t = 0; t < 8; t++) {
            if (t >= T) break;
            const float4* xx = (const float4*)(x + (size_t)t * cols + i * 8);
            float4 a = xx[0], b = xx[1];
            #pragma unroll
            for (int r = 0; r < BF_R; r++)
                acc[r][t] += wf[r][0] * a.x + wf[r][1] * a.y + wf[r][2] * a.z + wf[r][3] * a.w + wf[r][4] * b.x + wf[r][5] * b.y + wf[r][6] * b.z + wf[r][7] * b.w;
        }
    }
    int ystride = QX_WR ? QX : rows;
    #pragma unroll
    for (int r = 0; r < BF_R; r++) {
        int rr = r0 + r;
        int dst = QX_WR ? (rr < 384 ? R_OFF + rr : SINK_OFF + (rr - 384)) : rr;
        #pragma unroll
        for (int t = 0; t < 8; t++) {
            if (t >= T) break;
            float s = warp_sum(acc[r][t]);
            if (lane == 0 && rr < rows) y[(size_t)t * ystride + dst] = s;
        }
    }
}
extern "C" __global__ void mv_bf16_t(const bf16* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int rows, int cols, int T) {
    int r0 = ((blockIdx.x * blockDim.x + threadIdx.x) >> 5) * BF_R;
    if (r0 < rows) mv_bf16_rows<false>(w, x, y, rows, cols, T, r0);
}
// Q, K, V の3つの行列 (列は D) を1回の起動で。ワープは行列ごとに rows / BF_R (切り上げ) 個ずつ、Q, K, V の順
extern "C" __global__ void mv3_bf16_t(const bf16* w0, const float* x0, float* y0, int r0, const bf16* w1, const float* x1, float* y1, int r1,
                                      const bf16* w2, const float* x2, float* y2, int r2, int T) {
    int wi = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, n0 = (r0 + BF_R - 1) / BF_R, n1 = (r1 + BF_R - 1) / BF_R, n2 = (r2 + BF_R - 1) / BF_R;
    if (wi < n0) mv_bf16_rows<false>(w0, x0, y0, r0, D, T, wi * BF_R);
    else if (wi < n0 + n1) mv_bf16_rows<false>(w1, x1, y1, r1, D, T, (wi - n0) * BF_R);
    else if (wi < n0 + n1 + n2) mv_bf16_rows<false>(w2, x2, y2, r2, D, T, (wi - n0 - n1) * BF_R);
}
// (2 <= T <= 8 用) global 層の QKV: wq_q8 ([wq 3072; gate 3072] の Q8) と wq_bf ([wr 384; sink 24]), wk, wv (BF16) を 1 回の起動で。256 スレッド
// ブロック 0..rq8/32 が Q8 (32 行/ブロック)、それ以降は BF16 (8 ワープ x 4 行 = 32 行/ブロック、wq_bf, wk, wv の順)
extern "C" __global__ void __launch_bounds__(256) mv3_q8_bf16_t(const float* __restrict__ wq_q8, const float* __restrict__ xq, float* __restrict__ yq, int rq8,
                                                                const bf16* __restrict__ wq_bf, int rqbf,
                                                                const bf16* __restrict__ wk, const float* __restrict__ xk, float* __restrict__ yk, int rk,
                                                                const bf16* __restrict__ wv, const float* __restrict__ xv, float* __restrict__ yv, int rv, int T) {
    int b = blockIdx.x, bq8 = (rq8 + 31) / 32;
    if (b < bq8) {
        mv_tc<true, true>((const u8*)(wq_q8 + rq8), wq_q8, xq, yq, rq8, D, T, b * 32);
        return;
    }
    int wi = (b - bq8) * 8 + (threadIdx.x >> 5);
    int n0 = (rqbf + BF_R - 1) / BF_R, n1 = (rk + BF_R - 1) / BF_R, n2 = (rv + BF_R - 1) / BF_R;
    if (wi < n0) mv_bf16_rows<true>(wq_bf, xq, yq, rqbf, D, T, wi * BF_R);
    else if (wi < n0 + n1) mv_bf16_rows<false>(wk, xk, yk, rk, D, T, (wi - n0) * BF_R);
    else if (wi < n0 + n1 + n2) mv_bf16_rows<false>(wv, xv, yv, rv, D, T, (wi - n0 - n1) * BF_R);
}

// グリッドの y 番目のブロックが受け持つ expert。使われた expert の数より後ろなら -1
__device__ __forceinline__ int moe_gg_expert(const int* off, int y) { return y < off[NEXP + 1] ? off[NEXP + 2 + y] : -1; }

// (prefill 用) T*8 個の割り当て (トークン t の k 番目 = t*8+k) を expert 順に並べる。order[off[e]..off[e+1]] が expert e の割り当て。
// 1ブロック 1024スレッド。expert の中の並びは決まらないが、割り当ての計算はどれも独立なので結果は変わらない
// off[NEXP + 1] に使われた expert の数、off[NEXP + 2 ..] にその番号を書く (moe_gg_expert で読む)
extern "C" __global__ void moe_sort(const int* ids, int n, int* order, int* off) {
    PDL();
    __shared__ int cnt[NEXP], at[NEXP];
    int tid = threadIdx.x;
    for (int e = tid; e < NEXP; e += blockDim.x) cnt[e] = 0;
    __syncthreads();
    for (int a = tid; a < n; a += blockDim.x) atomicAdd(&cnt[ids[a]], 1);
    __syncthreads();
    if (tid == 0) {
        int s = 0;
        for (int e = 0; e < NEXP; e++) off[e] = at[e] = s, s += cnt[e];
        off[NEXP] = s;
        int k = 0;
        for (int e = 0; e < NEXP; e++)
            if (cnt[e]) off[NEXP + 2 + k++] = e;
        off[NEXP + 1] = k;
    }
    __syncthreads();
    for (int a = tid; a < n; a += blockDim.x) order[atomicAdd(&at[ids[a]], 1)] = a;
}

// (prefill 用) expert ごとに、その expert に割り当てられた入力行をまとめて掛ける。重みはバッチにつき1回だけ読む
// Y[a][r] = amax/2688 * sum_c W_e[r][c] X[a / xdiv][c]。グリッドは (rows/64, expert)、128スレッド
// e2m1 x e4m3 は BF16 で誤差なく表せるので、amax/2688 は最後に掛ける
extern "C" __global__ void gemm_nvfp4_grouped(const u8* __restrict__ w, const u8* __restrict__ s, const float* amax, int rows, int cols,
                                              const float* __restrict__ x, int xdiv, const int* order, const int* off, float* y) {
    PDL();
    __shared__ __align__(16) unsigned short Ws[64 * TS], Xs[2 * 32 * TS];
    __shared__ int as[32];
    int e = blockIdx.y, beg = off[e], end = off[e + 1];
    if (beg == end) return;
    int tid = threadIdx.x, r0 = blockIdx.x * 64;
    const u8* we = w + (size_t)e * rows * (cols / 2);
    const u8* se = s + (size_t)e * rows * (cols / 16);
    float g = amax[e] / 2688.f;
    for (int c0 = beg; c0 < end; c0 += 32) {
        if (tid < 32) as[tid] = c0 + tid < end ? order[c0 + tid] : -1;
        float acc[4][4] = {};
        for (int k0 = 0; k0 < cols; k0 += 32) {
            __syncthreads();
            // W のタイル: 64行 x 32列。1スレッドが1行の 16 要素 (8 バイトとスケール1個) を展開する
            {
                int r = tid / 2, c = (tid % 2) * 16;
                uint2 pk = *(const uint2*)(we + (size_t)(r0 + r) * (cols / 2) + (k0 + c) / 2);
                float sc = e4m3(se[(size_t)(r0 + r) * (cols / 16) + (k0 + c) / 16]);
                unsigned v[8];
                for (int i = 0; i < 4; i++) {
                    v[i] = pack2(e2m1(pk.x >> (8 * i)) * sc, e2m1(pk.x >> (8 * i + 4)) * sc);
                    v[i + 4] = pack2(e2m1(pk.y >> (8 * i)) * sc, e2m1(pk.y >> (8 * i + 4)) * sc);
                }
                *(uint4*)&Ws[r * TS + c] = make_uint4(v[0], v[1], v[2], v[3]);
                *(uint4*)&Ws[r * TS + c + 8] = make_uint4(v[4], v[5], v[6], v[7]);
            }
            load_x(Xs, x, cols, k0, [&](int j) { return as[j] >= 0 ? as[j] / xdiv : -1; });
            __syncthreads();
            mma_tile(Ws, Xs, acc);
        }
        store_y(acc, r0, [&](int r, int c, float v) {
            if (as[c] >= 0) y[(size_t)as[c] * rows + r] = v * g;
        });
        __syncthreads();
    }
}

// (prefill 用) MXFP8 の expert を、PCIe で送った置き場から読んで掛ける。置き場には expert e0 から gridDim.y 個が並ぶ
// Y[a][r] = sum_c W_e[r][c] X[a / xdiv][c]。グリッドは (rows/64, expert 数)、128スレッド
// E4M3 x 2^(s-127) は BF16 で誤差なく表せる
extern "C" __global__ void gemm_mxfp8_grouped(const u8* __restrict__ w, const u8* __restrict__ s, int rows, int cols, const float* __restrict__ x, int xdiv,
                                              const int* order, const int* off, int e0, float* y) {
    PDL();
    __shared__ __align__(16) unsigned short Ws[64 * TS], Xs[2 * 32 * TS];
    __shared__ int as[32];
    int e = e0 + blockIdx.y, beg = off[e], end = off[e + 1];
    if (beg == end) return;
    int tid = threadIdx.x, r0 = blockIdx.x * 64;
    const u8* we = w + (size_t)blockIdx.y * rows * cols;
    const u8* se = s + (size_t)blockIdx.y * rows * (cols / 32);
    for (int c0 = beg; c0 < end; c0 += 32) {
        if (tid < 32) as[tid] = c0 + tid < end ? order[c0 + tid] : -1;
        float acc[4][4] = {};
        for (int k0 = 0; k0 < cols; k0 += 32) {
            __syncthreads();
            {
                int r = tid / 2, c = (tid % 2) * 16;
                uint4 pk = *(const uint4*)(we + (size_t)(r0 + r) * cols + k0 + c);
                float sc = __uint_as_float((unsigned)se[(size_t)(r0 + r) * (cols / 32) + (k0 + c) / 32] << 23);
                unsigned u[4] = {pk.x, pk.y, pk.z, pk.w}, v[8];
                for (int i = 0; i < 4; i++) {
                    v[2 * i] = pack2(e4m3(u[i]) * sc, e4m3(u[i] >> 8) * sc);
                    v[2 * i + 1] = pack2(e4m3(u[i] >> 16) * sc, e4m3(u[i] >> 24) * sc);
                }
                *(uint4*)&Ws[r * TS + c] = make_uint4(v[0], v[1], v[2], v[3]);
                *(uint4*)&Ws[r * TS + c + 8] = make_uint4(v[4], v[5], v[6], v[7]);
            }
            load_x(Xs, x, cols, k0, [&](int j) { return as[j] >= 0 ? as[j] / xdiv : -1; });
            __syncthreads();
            mma_tile(Ws, Xs, acc);
        }
        store_y(acc, r0, [&](int r, int c, float v) {
            if (as[c] >= 0) y[(size_t)as[c] * rows + r] = v;
        });
        __syncthreads();
    }
}

// SQ 形式 (Strata の S2_K, S3_K, SF4) の expert。行列1つのレコード (gate/up は1行、down は2行の組) は 2304 要素で、16 要素のブロック 144 個に分ける。
// S_K の平面: lo [レコード][144] (u32。2ビット x 16)、hi [レコード][144] (u16。S3 の3ビット目 x 16)、sc は u [レコード][36] (u8) のあとに D [レコード][9] (f16)。
// 重みは (q - half) * D * u / 255 で、u は 64 要素ごと、D は 256 要素ごと。SF4 の平面: lo [レコード][144] (u64)、sc [レコード][144] (E4M3)
struct SkMat {
    unsigned long long lo, sc;
    unsigned code;
    float g; // SF4 の大域スケール。S_K は 1
};

// 16要素のブロックの中の並び (0, 8, 1, 9, ...) で、要素 j の位置
__device__ __forceinline__ int perm16(int j) { int n = j & 15; return (j & ~15) + (n < 8 ? 2 * n : 2 * n - 15); }

// 平面の並び (strata.rs の split_sk / split_sk_down / split_sf4):
// up/down とも 1 行 1 レコード (nrec = D = 2 * FF = 2304)。lo, hi は [4 ブロックの塊][行][4]、u は [64 要素の組][行]、D は [superblock][行]
__device__ __forceinline__ size_t sk_blk(int nrec, int rec, int blk) { return ((size_t)(blk / 4) * nrec + rec) * 4 + blk % 4; }

// (T <= 8 用、trellis 混在時のフォールバック) SQ 形式の expert の行列とベクトルの積をテンソルコアで計算する。
template <int C> __device__ __forceinline__ void skb(const SkMat& m, int e, int which, int rows, int cols, const unsigned* __restrict__ x, const int* ids, int T, float* y) {
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    constexpr bool fp4 = C == 15, s3 = C == 3;
    int nrec = rows;
    auto asg = [&](int n) {
        int r = -1;
        if (n < T)
            for (int k = 0; k < TOPK; k++)
                if (ids[n * TOPK + k] == e) r = n * TOPK + k;
        return r;
    };
    int ag = asg(g), ac[2] = {asg(2 * t), asg(2 * t + 1)};
    const uint4* xr = ag < 0 ? nullptr : (const uint4*)(x + (size_t)(which ? ag : g) * (cols / 2));
    int r0 = blockIdx.y * 128 + warp * 32;
    int rec[4];
    #pragma unroll
    for (int i = 0; i < 4; i++) rec[i] = r0 + (i >> 1) * 16 + (i & 1) * 8 + g;
    int lrec = r0 + lane;
    const unsigned short* hb = (const unsigned short*)(m.lo + (size_t)nrec * (cols / 4));
    const half_t* db = (const half_t*)((const u8*)m.sc + (size_t)nrec * (cols / 64));
    struct Chunk {
        unsigned w[8], s, d;
        uint4 X[2];
    };
    auto fetch = [&](int k4) {
        Chunk c{};
        if (k4 >= cols / 16) return c;
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            size_t at = sk_blk(nrec, rec[i], k4 + t);
            if constexpr (fp4) {
                uint2 v = __ldg((const uint2*)m.lo + at);
                c.w[2 * i] = v.x, c.w[2 * i + 1] = v.y;
            } else {
                c.w[i] = __ldg((const unsigned*)m.lo + at);
                if constexpr (s3) c.w[4 + i] = __ldg(hb + at);
            }
        }
        if constexpr (fp4) c.s = __ldg((const unsigned*)((const u8*)m.sc + sk_blk(nrec, lrec, k4)));
        else {
            int gi = k4 >> 2;
            int di = which ? ((gi + ((lrec & 1) << 1)) >> 2) : (gi >> 2);
            c.s = __ldg((const u8*)m.sc + (size_t)gi * nrec + lrec);
            c.d = __ldg((const unsigned short*)(db + (size_t)di * nrec + lrec));
        }
        if (xr) c.X[0] = __ldg(xr + (k4 + t) * 2), c.X[1] = __ldg(xr + (k4 + t) * 2 + 1);
        return c;
    };
    Chunk c1 = fetch(0);
    float acc[2][4] = {};
    const unsigned half_off = s3 ? 0x64076407u : 0x64036403u;
    for (int k4 = 0; k4 < cols / 16; k4 += 4) {
        Chunk c0 = c1;
        c1 = fetch(k4 + 4);
        unsigned rs[4], rd[4];
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            int src = (i >> 1) * 16 + (i & 1) * 8 + g;
            rs[i] = __shfl_sync(~0u, c0.s, src);
            if constexpr (!fp4) rd[i] = __shfl_sync(~0u, c0.d, src);
        }
        unsigned fs[4], hs[4];
        if constexpr (fp4) {
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                float f = e4m3((rs[i] >> (8 * t)) & 0xffu) * 16.f;
                fs[i] = h2pack(f, f);
            }
        } else if constexpr (s3) {
            #pragma unroll
            for (int i = 0; i < 4; i++) hs[i] = ((c0.w[4 + i] & 0xffu) | ((c0.w[4 + i] & 0xff00u) << 8)) << 3;
        }
        auto pr = [&](int i, int n) {
            unsigned v;
            if constexpr (fp4) {
                unsigned q = ((c0.w[2 * i] >> (4 * n)) & 0xfu) | (((c0.w[2 * i + 1] >> (4 * n)) & 0xfu) << 16);
                unsigned f = ((q & 0x00070007u) << 9) | ((q & 0x00080008u) << 12);
                asm("mul.f16x2 %0, %1, %2;" : "=r"(v) : "r"(f), "r"(fs[i]));
            } else {
                unsigned lo2 = (n ? (c0.w[i] >> (2 * n - 1)) : (c0.w[i] << 1)) & 0x00060006u;
                v = lo2 | (s3 ? ((hs[i] >> n) & 0x00080008u) : 0u) | 0x64006400u;
                asm("sub.f16x2 %0, %1, %2;" : "=r"(v) : "r"(v), "r"(half_off));
            }
            return v;
        };
        unsigned X[8] = {c0.X[0].x, c0.X[0].y, c0.X[0].z, c0.X[0].w, c0.X[1].x, c0.X[1].y, c0.X[1].z, c0.X[1].w};
        float seg[2][4] = {};
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            unsigned b0 = X[2 * j], b1 = X[2 * j + 1];
            #pragma unroll
            for (int h = 0; h < 2; h++) {
                unsigned A[4] = {pr(2 * h, 2 * j), pr(2 * h + 1, 2 * j), pr(2 * h, 2 * j + 1), pr(2 * h + 1, 2 * j + 1)};
                mma_f16(seg[h], A, b0, b1);
            }
        }
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            float sc[2];
            #pragma unroll
            for (int s = 0; s < 2; s++) {
                int i = 2 * h + s;
                sc[s] = fp4 ? 1024.f : h2f((half_t)rd[i]) * (float)rs[i] * (0.5f / 255.f);
            }
            #pragma unroll
            for (int c = 0; c < 4; c++) acc[h][c] += seg[h][c] * sc[c >> 1];
        }
    }
    #pragma unroll
    for (int h = 0; h < 2; h++)
        #pragma unroll
        for (int c = 0; c < 2; c++)
            if (ac[c] >= 0) {
                y[(size_t)ac[c] * rows + r0 + h * 16 + g] = acc[h][c] * m.g;
                y[(size_t)ac[c] * rows + r0 + h * 16 + g + 8] = acc[h][2 + c] * m.g;
            }
}

extern "C" __global__ void moe_skb(const SkMat* tab, int which, int rows, int cols, const unsigned* __restrict__ x, const int* ids, int T, float* y) {
    PDL();
    int a = blockIdx.x, e = ids[a];
    for (int i = 0; i < a; i++)
        if (ids[i] == e) return;
    const SkMat m = tab[e * 2 + which];
    if (m.code >= 16) return; // トレリスは moe_tqb
    if (m.code == 15) skb<15>(m, e, which, rows, cols, x, ids, T, y);
    else if (m.code == 3) skb<3>(m, e, which, rows, cols, x, ids, T, y);
    else skb<2>(m, e, which, rows, cols, x, ids, T, y);
}

// (T <= 8 用) b.h [T][D] を 64 要素グループごとの int8 (pq16 並びの xq [T][D/4] と xss [T][D/64] = {scale, qsum}) に量子化する。
// グリッド (D / 256, T) = (9, T)、128 スレッド (4 ワープ = 4 グループ = 256 要素)
extern "C" __global__ void quant_sk_x(const float* __restrict__ x, unsigned* __restrict__ xq, float2* __restrict__ xss) {
    PDL();
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int t = blockIdx.y, gi = blockIdx.x * 4 + warp;
    int b = lane >> 3, half_i = (lane >> 2) & 1, n = lane & 3;
    const float* xr = x + (size_t)t * D + gi * 64 + b * 16 + half_i * 8 + n;
    float e0 = __ldg(xr), e1 = __ldg(xr + 4);
    float mx = warp_max(fmaxf(fabsf(e0), fabsf(e1)));
    float sc = mx > 1e-30f ? mx * (1.f / 127.f) : 0.f;
    float inv = mx > 1e-30f ? 127.f / mx : 0.f;
    int q0 = max(-127, min(127, __float2int_rn(e0 * inv)));
    int q1 = max(-127, min(127, __float2int_rn(e1 * inv)));
    int qsum = q0 + q1;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, o);
    unsigned p2 = ((unsigned)q0 & 0xffu) | (((unsigned)q1 & 0xffu) << 8);
    unsigned p2_hi = __shfl_xor_sync(0xffffffffu, p2, 4);
    if (half_i == 0) xq[(size_t)t * (D / 4) + gi * 16 + b * 4 + n] = p2 | (p2_hi << 16);
    if (lane == 0) xss[(size_t)t * (D / 64) + gi] = make_float2(sc, (float)qsum);
}

// 2 * e2m1(q) を符号付き int8 (下位バイト) としてレジスタ LUT で返す: {0, 1, 2, 3, 4, 6, 8, 12} x {+1, -1}
__device__ __forceinline__ unsigned e2m1x2_u8(unsigned q) {
    unsigned mag = __byte_perm(0x03020100u, 0x0c080604u, q & 7u) & 0xffu;
    return ((q & 8u) ? (0u - mag) : mag) & 0xffu;
}

// 1 トークン専用 SQ-10 dp4a ワープ内積: 1 ワープ = 連続 32 行 (r0 + lane)。
// 64 要素グループごとの xss = {scale, qsum} で、1 グループ 16 回の dp4a を単一 int32 に累積 (f32 変換・スケーリングはグループあたり 1 回のみ)。
// lo は uint4 (512B 連続)、hi は uint2 (256B 連続)、u は u8 (32B)、d は half_t (64B) で 100% コアレスド読み込み
template <int C, bool DN>
__device__ __forceinline__ float sk_dot_row_i8(const SkMat& m, int r0, const unsigned* __restrict__ xq_row, const float2* __restrict__ xss_row) {
    constexpr bool fp4 = C == 15, s3 = C == 3;
    constexpr int cols = DN ? FF : D, ng = cols / 64, nrec = D;
    int lane = threadIdx.x & 31, row = r0 + lane;
    const uint4* lob = (const uint4*)m.lo;
    const uint4* xp = (const uint4*)xq_row;
    float acc = 0.f;
    if constexpr (fp4) {
        const unsigned* scb = (const unsigned*)m.sc;
        uint4 a0 = __ldg(lob + (size_t)row * 2), a1 = __ldg(lob + (size_t)row * 2 + 1);
        unsigned sc0 = __ldg(scb + row);
        for (int gi = 0; gi < ng; gi++) {
            uint4 c0 = a0, c1 = a1;
            unsigned sc = sc0;
            if (gi + 1 < ng) {
                size_t nx = (size_t)(gi + 1) * nrec + row;
                a0 = __ldg(lob + nx * 2);
                a1 = __ldg(lob + nx * 2 + 1);
                sc0 = __ldg(scb + nx);
            }
            unsigned ws[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
            float xsc = __ldg(xss_row + gi).x * 0.5f;
            #pragma unroll
            for (int b = 0; b < 4; b++) {
                unsigned wl = ws[2 * b], wh = ws[2 * b + 1];
                uint4 x4 = __ldg(xp + gi * 4 + b);
                unsigned w4[4];
                #pragma unroll
                for (int n = 0; n < 4; n++) {
                    unsigned b0 = e2m1x2_u8(wl >> (4 * n));
                    unsigned b1 = e2m1x2_u8(wl >> (4 * n + 16));
                    unsigned b2 = e2m1x2_u8(wh >> (4 * n));
                    unsigned b3 = e2m1x2_u8(wh >> (4 * n + 16));
                    w4[n] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                }
                int ib = __dp4a((int)w4[0], (int)x4.x, 0);
                ib = __dp4a((int)w4[1], (int)x4.y, ib);
                ib = __dp4a((int)w4[2], (int)x4.z, ib);
                ib = __dp4a((int)w4[3], (int)x4.w, ib);
                acc += (float)ib * (e4m3((sc >> (8 * b)) & 0xffu) * xsc);
            }
        }
        return acc * m.g;
    } else {
        const uint2* hib = (const uint2*)(m.lo + (size_t)nrec * (cols / 4));
        const u8* ub = (const u8*)m.sc;
        const half_t* db = (const half_t*)((const u8*)m.sc + (size_t)nrec * ng);
        constexpr float half_f = s3 ? 3.5f : 1.5f;
        auto s_di = [&](int gi) { return DN ? ((gi + ((row & 1) << 1)) >> 2) : (gi >> 2); };
        uint4 lo0 = __ldg(lob + row);
        uint2 hi0 = s3 ? __ldg(hib + row) : make_uint2(0, 0);
        unsigned u0 = __ldg(ub + row);
        half_t d0 = __ldg(db + row);
        int di_cur = 0;
        for (int gi = 0; gi < ng; gi++) {
            uint4 clo = lo0;
            uint2 chi = hi0;
            unsigned cu = u0;
            half_t cd = d0;
            if (gi + 1 < ng) {
                size_t nx = (size_t)(gi + 1) * nrec + row;
                lo0 = __ldg(lob + nx);
                if constexpr (s3) hi0 = __ldg(hib + nx);
                u0 = __ldg(ub + nx);
                int di_nx = s_di(gi + 1);
                if (di_nx != di_cur) {
                    di_cur = di_nx;
                    d0 = __ldg(db + (size_t)di_nx * nrec + row);
                }
            }
            unsigned los[4] = {clo.x, clo.y, clo.z, clo.w};
            unsigned his[4] = {chi.x & 0xffffu, chi.x >> 16, chi.y & 0xffffu, chi.y >> 16};
            int ig = 0;
            #pragma unroll
            for (int b = 0; b < 4; b++) {
                unsigned lo = los[b];
                unsigned hb4 = s3 ? __byte_perm(his[b], his[b] >> 4, 0x5140) : 0u;
                uint4 x4 = __ldg(xp + gi * 4 + b);
                unsigned xv[4] = {x4.x, x4.y, x4.z, x4.w};
                #pragma unroll
                for (int n = 0; n < 4; n++) {
                    unsigned lo2 = (lo >> (2 * n)) & 0x03030303u;
                    unsigned q4;
                    if constexpr (s3) {
                        unsigned hs = (n < 2) ? (hb4 << (2 - n)) : (hb4 >> (n - 2));
                        q4 = lo2 | (hs & 0x04040404u);
                    } else {
                        q4 = lo2;
                    }
                    ig = __dp4a((int)q4, (int)xv[n], ig);
                }
            }
            float2 xs = __ldg(xss_row + gi);
            acc += ((float)ig - half_f * xs.y) * (h2f(cd) * (float)cu * (1.f / 255.f) * xs.x);
        }
        return acc;
    }
}

// 4 ワープ (128 行 = 64 個の (gate, up) 組 = 1 グループ gi = blockIdx.x) に situ * ixd を掛け、
// per-64 int8 (pq16) 化して aq と ass に書く (sh_mx と sh_sum を分けて共有メモリ競合を防ぐ)
__device__ __forceinline__ void sk_situ_quant64_store(float val, float id, int asg, int gi, int warp, int lane,
                                                      float sh_mx[4], float sh_sum[4], unsigned* aq, float2* ass) {
    float other = __shfl_xor_sync(0xffffffffu, val, 1);
    float v = (lane & 1) == 0 ? situ(val, other) * id : 0.f;
    float mx = fabsf(v);
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
    if (lane == 0) sh_mx[warp] = mx;
    __syncthreads();
    mx = fmaxf(fmaxf(sh_mx[0], sh_mx[1]), fmaxf(sh_mx[2], sh_mx[3]));
    float sc = mx > 1e-30f ? mx * (1.f / 127.f) : 0.f;
    float inv = mx > 1e-30f ? 127.f / mx : 0.f;
    int q = (lane & 1) == 0 ? max(-127, min(127, __float2int_rn(v * inv))) : 0;
    int qsum = q;
    qsum += __shfl_xor_sync(0xffffffffu, qsum, 2);
    qsum += __shfl_xor_sync(0xffffffffu, qsum, 4);
    qsum += __shfl_xor_sync(0xffffffffu, qsum, 8);
    qsum += __shfl_xor_sync(0xffffffffu, qsum, 16);
    if (lane == 0) sh_sum[warp] = (float)qsum;
    __syncthreads();
    if (warp == 0 && lane == 0)
        ass[(size_t)asg * (FF / 64) + gi] = make_float2(sc, sh_sum[0] + sh_sum[1] + sh_sum[2] + sh_sum[3]);
    unsigned b0 = (unsigned)q & 0xffu;
    unsigned b1 = __shfl_xor_sync(0xffffffffu, b0, 8);
    unsigned p2 = b0 | (b1 << 8);
    unsigned p2_hi = __shfl_xor_sync(0xffffffffu, p2, 16);
    if ((lane & 1) == 0 && lane < 8)
        aq[(size_t)asg * (FF / 4) + (gi * 4 + warp) * 4 + (lane >> 1)] = p2 | (p2_hi << 16);
}

// (T = 1 専用、トレリスなし) SQ-10 gate/up + situ * ixd + per-64 int8 量子化融合カーネル。
// グリッド (2*FF/128, TOPK) = (18, 8) = 144 ブロック (36 SM に 4 ブロックずつ)、128 スレッド
extern "C" __global__ void __launch_bounds__(128, 6) moe_sk_up_t1(const SkMat* tab, const unsigned* __restrict__ xq, const float2* __restrict__ xss,
                                                                  const int* ids, const float* ixd, unsigned* aq, float2* ass) {
    PDL();
    __shared__ float sh_mx[4], sh_sum[4];
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int gi = blockIdx.x, a = blockIdx.y, e = ids[a], r0 = gi * 128 + warp * 32;
    const SkMat m = tab[e * 2];
    float val;
    if (m.code == 15) val = sk_dot_row_i8<15, false>(m, r0, xq, xss);
    else if (m.code == 3) val = sk_dot_row_i8<3, false>(m, r0, xq, xss);
    else val = sk_dot_row_i8<2, false>(m, r0, xq, xss);
    float id = (lane & 1) == 0 ? __ldg(ixd + (size_t)e * FF + ((r0 + lane) >> 1)) : 0.f;
    sk_situ_quant64_store(val, id, a, gi, warp, lane, sh_mx, sh_sum, aq, ass);
}

// (T = 1 専用、トレリスなし) SQ-10 down + 重み付き和融合カーネル。expert ごとに独立ブロック (S2/S3 間の待ちゼロ) で yd に書き、
// 行タイルごとに最後に終わったブロックが 8 個を L2 から足して b.y へ書く (moe_sum 不要)。
// グリッド (D/128, TOPK) = (18, 8) = 144 ブロック、128 スレッド
extern "C" __global__ void __launch_bounds__(128, 6) moe_sk_down_t1(const SkMat* tab, const unsigned* __restrict__ aq, const float2* __restrict__ ass,
                                                                    const int* ids, const float* wts, float* yd, unsigned* done, float* y) {
    PDL();
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int rt = blockIdx.x, a = blockIdx.y, e = ids[a], r0 = rt * 128 + warp * 32;
    const SkMat m = tab[e * 2 + 1];
    const unsigned* aqr = aq + (size_t)a * (FF / 4);
    const float2* assr = ass + (size_t)a * (FF / 64);
    float val;
    if (m.code == 15) val = sk_dot_row_i8<15, true>(m, r0, aqr, assr);
    else if (m.code == 3) val = sk_dot_row_i8<3, true>(m, r0, aqr, assr);
    else val = sk_dot_row_i8<2, true>(m, r0, aqr, assr);
    yd[(size_t)a * D + r0 + lane] = val * wts[a];
    __shared__ bool last;
    __threadfence();
    __syncthreads();
    if (tid == 0) last = atomicAdd(done + rt, 1u) == TOPK - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (tid == 0) done[rt] = 0;
    int row = rt * 128 + tid;
    float s = 0.f;
    #pragma unroll
    for (int k = 0; k < TOPK; k++) s += __ldcg(yd + (size_t)k * D + row);
    y[row] = s;
}

// (2 <= T <= 8, cnt >= 2, S2_K / S3_K 用) INT8 テンソルコア mma_s8 (m16n8k32) カーネル。
// 64 要素グループを Tile0 (quad 0, 1) + Tile1 (quad 2, 3) の 2 回 (合計 4 mma_s8) で計算。
// up (!DN) はレーン (g=2n, t) が既に pq16 の 4 要素 {n, n+4, n+8, n+12} を持つためパッキングシャッフル不要で per-64 int8 量子化を融合
template <int C, bool DN>
__device__ __forceinline__ void skb_s8(const SkMat& m, int e, const unsigned* __restrict__ xq, const float2* __restrict__ xss,
                                       const int* order, int beg, int cnt, float* y, unsigned* aq, float2* ass, const float* ixd) {
    constexpr bool s3 = C == 3;
    constexpr int cols = DN ? FF : D, ng = cols / 64, nrec = D;
    constexpr float half_f = s3 ? 3.5f : 1.5f;
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    int gi_out = blockIdx.x, r0 = gi_out * 128 + warp * 32;
    int ag = g < cnt ? order[beg + g] : -1;
    int ac[2] = {2 * t < cnt ? order[beg + 2 * t] : -1, 2 * t + 1 < cnt ? order[beg + 2 * t + 1] : -1};
    int xg_idx = ag < 0 ? 0 : (DN ? ag : ag / TOPK);
    const uint4* xr = ag < 0 ? nullptr : (const uint4*)xq + (size_t)xg_idx * (cols / 16);
    const float2* sp = ag < 0 ? nullptr : xss + (size_t)xg_idx * ng;
    int rec[4];
    #pragma unroll
    for (int i = 0; i < 4; i++) rec[i] = r0 + (i >> 1) * 16 + (i & 1) * 8 + g;
    int lrec = r0 + lane;
    const unsigned short* hb = (const unsigned short*)(m.lo + (size_t)nrec * (cols / 4));
    const half_t* db = (const half_t*)((const u8*)m.sc + (size_t)nrec * ng);
    struct Chunk {
        unsigned w[s3 ? 8 : 4], s, d;
        uint4 X;
        float2 xs;
    };
    auto fetch = [&](int gi) {
        Chunk c{};
        if (gi >= ng) return c;
        int k4 = gi * 4;
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            size_t at = sk_blk(nrec, rec[i], k4 + t);
            c.w[i] = __ldg((const unsigned*)m.lo + at);
            if constexpr (s3) c.w[4 + i] = __ldg(hb + at);
        }
        int di = DN ? ((gi + ((lrec & 1) << 1)) >> 2) : (gi >> 2);
        c.s = __ldg((const u8*)m.sc + (size_t)gi * nrec + lrec);
        c.d = __ldg((const unsigned short*)(db + (size_t)di * nrec + lrec));
        if (xr) {
            c.X = __ldg(xr + k4 + t);
            c.xs = __ldg(sp + gi);
        }
        return c;
    };
    Chunk c1 = fetch(0);
    float acc[2][4] = {};
    for (int gi = 0; gi < ng; gi++) {
        Chunk c0 = c1;
        c1 = fetch(gi + 1);
        unsigned rs[4], rd[4];
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            int src = (i >> 1) * 16 + (i & 1) * 8 + g;
            rs[i] = __shfl_sync(~0u, c0.s, src);
            rd[i] = __shfl_sync(~0u, c0.d, src);
        }
        float sc_x[2], sum_x[2];
        #pragma unroll
        for (int q = 0; q < 2; q++) {
            int src = (2 * t + q) * 4;
            sc_x[q] = __shfl_sync(~0u, c0.xs.x, src);
            sum_x[q] = __shfl_sync(~0u, c0.xs.y, src);
        }
        unsigned hb4[4];
        if constexpr (s3) {
            #pragma unroll
            for (int i = 0; i < 4; i++) hb4[i] = __byte_perm(c0.w[4 + i], c0.w[4 + i] >> 4, 0x5140);
        }
        auto q4 = [&](int i, int n) {
            unsigned lo2 = (c0.w[i] >> (2 * n)) & 0x03030303u;
            if constexpr (s3) {
                unsigned hs = (n < 2) ? (hb4[i] << (2 - n)) : (hb4[i] >> (n - 2));
                return lo2 | (hs & 0x04040404u);
            } else {
                return lo2;
            }
        };
        int seg[2][4] = {};
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            unsigned A[4] = {q4(2 * h, 0), q4(2 * h + 1, 0), q4(2 * h, 1), q4(2 * h + 1, 1)};
            mma_s8(seg[h], A, c0.X.x, c0.X.y);
        }
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            unsigned A[4] = {q4(2 * h, 2), q4(2 * h + 1, 2), q4(2 * h, 3), q4(2 * h + 1, 3)};
            mma_s8(seg[h], A, c0.X.z, c0.X.w);
        }
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            #pragma unroll
            for (int s = 0; s < 2; s++) {
                int i = 2 * h + s;
                float wsc = h2f((half_t)rd[i]) * (float)rs[i] * (1.f / 255.f);
                #pragma unroll
                for (int q = 0; q < 2; q++)
                    acc[h][2 * s + q] += ((float)seg[h][2 * s + q] - half_f * sum_x[q]) * (wsc * sc_x[q]);
            }
        }
    }
    if constexpr (!DN) {
        __shared__ float sh_mx[4][8], sh_sum[4][8];
        // g = 2*n のレーンが {n, n+4, n+8, n+12} の 4 要素をそのまま保持する
        float ids4[4];
        if ((g & 1) == 0) {
            int j0 = (r0 + g) >> 1;
            const float* ip = ixd + (size_t)e * FF + j0;
            ids4[0] = __ldg(ip);
            ids4[1] = __ldg(ip + 4);
            ids4[2] = __ldg(ip + 8);
            ids4[3] = __ldg(ip + 12);
        }
        float vv[2][4];
        #pragma unroll
        for (int q = 0; q < 2; q++) {
            float mx = 0.f;
            #pragma unroll
            for (int h = 0; h < 2; h++)
                #pragma unroll
                for (int s = 0; s < 2; s++) {
                    float a = acc[h][2 * s + q];
                    float b = __shfl_xor_sync(0xffffffffu, a, 4);
                    float v = (g & 1) == 0 ? situ(a, b) * ids4[h * 2 + s] : 0.f;
                    vv[q][h * 2 + s] = v;
                    mx = fmaxf(mx, fabsf(v));
                }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
            if (g == 0) sh_mx[warp][2 * t + q] = mx;
        }
        __syncthreads();
        float sc_c[2];
        #pragma unroll
        for (int q = 0; q < 2; q++) {
            int col = 2 * t + q;
            float mx = fmaxf(fmaxf(sh_mx[0][col], sh_mx[1][col]), fmaxf(sh_mx[2][col], sh_mx[3][col]));
            sc_c[q] = mx > 1e-30f ? mx * (1.f / 127.f) : 0.f;
            float inv = mx > 1e-30f ? 127.f / mx : 0.f;
            int qsum = 0;
            if ((g & 1) == 0 && ac[q] >= 0) {
                int q0 = max(-127, min(127, __float2int_rn(vv[q][0] * inv)));
                int q1 = max(-127, min(127, __float2int_rn(vv[q][1] * inv)));
                int q2 = max(-127, min(127, __float2int_rn(vv[q][2] * inv)));
                int q3 = max(-127, min(127, __float2int_rn(vv[q][3] * inv)));
                qsum = q0 + q1 + q2 + q3;
                unsigned pq = ((unsigned)q0 & 0xffu) | (((unsigned)q1 & 0xffu) << 8) | (((unsigned)q2 & 0xffu) << 16) | (((unsigned)q3 & 0xffu) << 24);
                aq[(size_t)ac[q] * (FF / 4) + (gi_out * 4 + warp) * 4 + (g >> 1)] = pq;
            }
            qsum += __shfl_xor_sync(0xffffffffu, qsum, 8);
            qsum += __shfl_xor_sync(0xffffffffu, qsum, 16);
            if (g == 0) sh_sum[warp][col] = (float)qsum;
        }
        __syncthreads();
        if (warp == 0 && g == 0) {
            #pragma unroll
            for (int q = 0; q < 2; q++)
                if (ac[q] >= 0) {
                    int col = 2 * t + q;
                    ass[(size_t)ac[q] * (FF / 64) + gi_out] = make_float2(sc_c[q], sh_sum[0][col] + sh_sum[1][col] + sh_sum[2][col] + sh_sum[3][col]);
                }
        }
    } else {
        #pragma unroll
        for (int h = 0; h < 2; h++)
            #pragma unroll
            for (int c = 0; c < 2; c++)
                if (ac[c] >= 0) {
                    y[(size_t)ac[c] * D + r0 + h * 16 + g] = acc[h][c];
                    y[(size_t)ac[c] * D + r0 + h * 16 + g + 8] = acc[h][2 + c];
                }
    }
}

// (2 <= T <= 8, cnt >= 2, まれな SF4 expert (0.5%) 用) 動的ループ dp4a。レジスタ消費を抑える
template <bool DN>
__device__ __forceinline__ void sk_dot_sf4_t(const SkMat& m, int e, const unsigned* __restrict__ xq, const float2* __restrict__ xss,
                                             const int* order, int beg, int cnt, float* y, unsigned* aq, float2* ass, const float* ixd) {
    constexpr int cols = DN ? FF : D, ng = cols / 64, nrec = D, nblk = cols / 16;
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int gi_out = blockIdx.x, r0 = gi_out * 128 + warp * 32, row = r0 + lane;
    const uint4* lob = (const uint4*)m.lo;
    const unsigned* scb = (const unsigned*)m.sc;
    float acc[8] = {};
    int idx[8];
    for (int c = 0; c < cnt; c++) {
        int a = order[beg + c];
        idx[c] = DN ? a : a / TOPK;
    }
    for (int gi = 0; gi < ng; gi++) {
        size_t off_g = (size_t)gi * nrec + row;
        uint4 c0 = __ldg(lob + off_g * 2), c1 = __ldg(lob + off_g * 2 + 1);
        unsigned sc = __ldg(scb + off_g);
        unsigned ws[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
        #pragma unroll
        for (int b = 0; b < 4; b++) {
            unsigned wl = ws[2 * b], wh = ws[2 * b + 1];
            unsigned w4[4];
            #pragma unroll
            for (int n = 0; n < 4; n++) {
                unsigned b0 = e2m1x2_u8(wl >> (4 * n));
                unsigned b1 = e2m1x2_u8(wl >> (4 * n + 16));
                unsigned b2 = e2m1x2_u8(wh >> (4 * n));
                unsigned b3 = e2m1x2_u8(wh >> (4 * n + 16));
                w4[n] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            }
            float bsc = 0.5f * e4m3((sc >> (8 * b)) & 0xffu);
            for (int c = 0; c < cnt; c++) {
                uint4 x4 = __ldg((const uint4*)xq + (size_t)idx[c] * nblk + gi * 4 + b);
                int ib = __dp4a((int)w4[0], (int)x4.x, 0);
                ib = __dp4a((int)w4[1], (int)x4.y, ib);
                ib = __dp4a((int)w4[2], (int)x4.z, ib);
                ib = __dp4a((int)w4[3], (int)x4.w, ib);
                acc[c] += (float)ib * (bsc * __ldg(xss + (size_t)idx[c] * ng + gi).x);
            }
        }
    }
    if constexpr (!DN) {
        __shared__ float sh_mx[4], sh_sum[4];
        float id = (lane & 1) == 0 ? __ldg(ixd + (size_t)e * FF + ((r0 + lane) >> 1)) : 0.f;
        for (int c = 0; c < cnt; c++) {
            sk_situ_quant64_store(acc[c] * m.g, id, order[beg + c], gi_out, warp, lane, sh_mx, sh_sum, aq, ass);
            __syncthreads();
        }
    } else {
        for (int c = 0; c < cnt; c++) y[(size_t)order[beg + c] * D + row] = acc[c] * m.g;
    }
}

// (2 <= T <= 8 用、ソート済み) SQ-10 gate/up + situ * ixd + per-64 int8 量子化融合カーネル。
// cnt == 1 はフルレート dp4a、cnt >= 2 は mma_s8 (INT8 テンソルコア) で処理。グリッド (2*FF/128, ne) = (18, T*TOPK)、128 スレッド
extern "C" __global__ void __launch_bounds__(128, 6) moe_sk_up_t(const SkMat* tab, const unsigned* __restrict__ xq, const float2* __restrict__ xss,
                                                                 const int* order, const int* off, unsigned* aq, float2* ass, const float* ixd) {
    PDL();
    int e = moe_gg_expert(off, blockIdx.y);
    if (e < 0) return;
    int beg = off[e], cnt = off[e + 1] - beg;
    const SkMat m = tab[e * 2];
    if (cnt == 1) {
        __shared__ float sh_mx[4], sh_sum[4];
        int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
        int gi = blockIdx.x, a0 = order[beg], tok = a0 / TOPK, r0 = gi * 128 + warp * 32;
        const unsigned* xqr = xq + (size_t)tok * (D / 4);
        const float2* xssr = xss + (size_t)tok * (D / 64);
        float val;
        if (m.code == 15) val = sk_dot_row_i8<15, false>(m, r0, xqr, xssr);
        else if (m.code == 3) val = sk_dot_row_i8<3, false>(m, r0, xqr, xssr);
        else val = sk_dot_row_i8<2, false>(m, r0, xqr, xssr);
        float id = (lane & 1) == 0 ? __ldg(ixd + (size_t)e * FF + ((r0 + lane) >> 1)) : 0.f;
        sk_situ_quant64_store(val, id, a0, gi, warp, lane, sh_mx, sh_sum, aq, ass);
        return;
    }
    if (m.code == 15) sk_dot_sf4_t<false>(m, e, xq, xss, order, beg, cnt, nullptr, aq, ass, ixd);
    else if (m.code == 3) skb_s8<3, false>(m, e, xq, xss, order, beg, cnt, nullptr, aq, ass, ixd);
    else skb_s8<2, false>(m, e, xq, xss, order, beg, cnt, nullptr, aq, ass, ixd);
}

// (2 <= T <= 8 用、ソート済み) SQ-10 down カーネル。
// cnt == 1 はフルレート dp4a、cnt >= 2 は mma_s8 (INT8 テンソルコア) で処理。グリッド (D/128, ne) = (18, T*TOPK)、128 スレッド
extern "C" __global__ void __launch_bounds__(128, 6) moe_sk_down_t(const SkMat* tab, const unsigned* __restrict__ aq, const float2* __restrict__ ass,
                                                                   const int* order, const int* off, float* y) {
    PDL();
    int e = moe_gg_expert(off, blockIdx.y);
    if (e < 0) return;
    int beg = off[e], cnt = off[e + 1] - beg;
    const SkMat m = tab[e * 2 + 1];
    if (cnt == 1) {
        int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
        int a0 = order[beg], r0 = blockIdx.x * 128 + warp * 32;
        const unsigned* aqr = aq + (size_t)a0 * (FF / 4);
        const float2* assr = ass + (size_t)a0 * (FF / 64);
        float val;
        if (m.code == 15) val = sk_dot_row_i8<15, true>(m, r0, aqr, assr);
        else if (m.code == 3) val = sk_dot_row_i8<3, true>(m, r0, aqr, assr);
        else val = sk_dot_row_i8<2, true>(m, r0, aqr, assr);
        y[(size_t)a0 * D + r0 + lane] = val;
        return;
    }
    if (m.code == 15) sk_dot_sf4_t<true>(m, e, aq, ass, order, beg, cnt, y, nullptr, nullptr, nullptr);
    else if (m.code == 3) skb_s8<3, true>(m, e, aq, ass, order, beg, cnt, y, nullptr, nullptr, nullptr);
    else skb_s8<2, true>(m, e, aq, ass, order, beg, cnt, y, nullptr, nullptr, nullptr);
}

// (prefill 用) SQ 形式の SF4 とトレリスの expert の行列積 (S_K は gemm_sk_i8)。y[a] = W_e x[a / xdiv] (x は f16_perm で並べ替えた f16) を、expert e に割り当てた a (order[off[e]..off[e+1]]) について求める。
// トレリスの expert は回転した入力 xr を読み、重みは共有メモリに載せるときに状態から計算する
// グリッドは (rows/64, 128 * SKP)、128スレッド。ブロックは 64行 x 割り当て 32 個ずつを受け持ち (expert の割り当ての 32 個の組を SKP 個のブロックで分ける)、K は 64 ずつ共有メモリに載せる。
// テンソルコアは f16 入力、f32 累積。16要素のブロックの中の並びを、重みと活性の両方で (0, 8, 1, 9, ...) に入れ替えてある (積和は変わらない)。
// 次の K の分は、今の分の積和の前にレジスタへ読んでおく
#define SKP 8

// ---- トレリスの expert (tq.rs) ----
// SkMat の code = 16 | K << 8 | V << 12 | 語数 << 16、lo はビット列 [行][語数]、sc は行のスケール [行] (f32、/ 147.8 の前)。状態は 12 ビット。
// 状態 i はビット列の [K i, K i + 12) の窓で、行の終わりを越えたら行の先頭に戻る。値 = 4 バイトの和 (A_q 状態 + B_q mod 2^32) - 510
__device__ __forceinline__ unsigned tq_state(const unsigned* w, int ws, int pos) {
    int wi = pos >> 5, wn = wi + 1 == ws ? 0 : wi + 1;
    return (unsigned)(((unsigned long long)__ldg(w + wn) << 32 | __ldg(w + wi)) >> (pos & 31)) & 4095u;
}
__device__ __forceinline__ float tq_code(unsigned s, int q) {
    unsigned h = (q == 0 ? 34038481u : q == 1 ? 2654435761u : 3266489917u) * s + (q == 0 ? 76625530u : q == 1 ? 40503u : 668265263u);
    return (float)((int)__dp4a(h, 0x01010101u, 0u) - 510);
}
// 行の要素 j の値 (スケールを掛ける前)
__device__ __forceinline__ float tq_w(const unsigned* w, int ws, int K, int V, int j) {
    int i = j / V;
    return tq_code(tq_state(w, ws, K * i), j - i * V);
}

// 状態 s の値 q の 4 バイト (和が値 + 510) と、int8 を 4 つ並べた x の積和 (dp4a。a は符号なし、b は符号付き)
__device__ __forceinline__ int tq_dot(unsigned s, int q, unsigned x4, int acc) {
    unsigned h = (q == 0 ? 34038481u : q == 1 ? 2654435761u : 3266489917u) * s + (q == 0 ? 76625530u : q == 1 ? 40503u : 668265263u);
    int d;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(h), "r"(x4), "r"(acc));
    return d;
}

// 行の要素 [j0, j0 + 32) (j0 は 32 の倍数) を out に展開する (スケール f を掛ける)。V が 32 を割り切れば、読む語をレジスタに置き、
// 状態の位置を定数にして読む。それ以外は 1 要素ずつ読む
template <int K, int V> __device__ __forceinline__ void tq_dec32(const unsigned* w, int ws, int j0, float f, float* out) {
    constexpr int NS = 32 / V, NW = (K * (NS - 1) + 12 + 31) / 32 + 1;
    int P = K * (j0 / V), wi = P >> 5, off = P & 31;
    unsigned wr[NW + 1];
    #pragma unroll
    for (int u = 0; u <= NW; u++) {
        int i = wi + u;
        wr[u] = __ldg(w + (i >= ws ? i - ws : i));
    }
    #pragma unroll
    for (int u = 0; u < NW; u++) wr[u] = __funnelshift_r(wr[u], wr[u + 1], off);
    #pragma unroll
    for (int t = 0; t < NS; t++) {
        unsigned s = __funnelshift_r(wr[K * t >> 5], wr[(K * t >> 5) + 1], K * t & 31) & 4095u;
        #pragma unroll
        for (int q = 0; q < V; q++) out[t * V + q] = tq_code(s, q) * f;
    }
}
__device__ __forceinline__ void tq_dec(int K, int V, const unsigned* w, int ws, int j0, float f, float* out) {
#define TQ_DEC(k, v) \
    if (K == k && V == v) { \
        tq_dec32<k, v>(w, ws, j0, f, out); \
        return; \
    }
    TQ_DEC(2, 1) TQ_DEC(3, 1) TQ_DEC(4, 1) TQ_DEC(5, 1) TQ_DEC(2, 2) TQ_DEC(3, 2) TQ_DEC(4, 2) TQ_DEC(5, 2)
#undef TQ_DEC
    #pragma unroll
    for (int n = 0; n < 32; n++) out[n] = tq_w(w, ws, K, V, j0 + n) * f;
}

// (T <= 8 用) moe_skb のトレリスの expert の分。グリッドと x, y の意味は moe_skb と同じで、x はトレリスなら回転した入力 (rot_tq)。
// ブロック (256 スレッド) はこの expert を選んだ割り当ての入力を共有メモリに置き、ワープが 1 行ずつ計算する。
// レーン l は行の段 [l N, (l+1) N) (N = 段の数 / 32) を受け持つ。受け持ちのビット列 (K (N-1) + 12 ビット) をレジスタに読み、
// 先頭のずれを funnel shift で除くと、各段の状態の位置は定数になる (K, V, 列の数ごとに展開する)。次の行の分は計算の前に読んでおく。
// 受け持ちの要素は [l cols/32, (l+1) cols/32) で、入力はレーンの受け持ちごとに int8 にし、同じ値を 4 バイトに並べて [受け持ちの中の位置 t][レーン] に置く。
// 値の 4 バイトとの dp4a 1 回で (値 + 510) x を整数で足せる。510 の分は、受け持ちの入力の和から引く。
// 割り当ては NT 個 (1, 2) ずつまとめて掛け、3 個以上なら重みを読み直す
#define TQT 2
struct TqSmem {
    unsigned xs[TQT][D];
    float xsc[TQT][32]; // レーンの受け持ちの int8 のスケール
    int xo[TQT][32];    // 510 * 受け持ちの int8 の和
    float red[TQT][8][32];
    int as[8], na;
};
template <int K, int V, int COLS, int NT> __device__ __forceinline__ void tqb_rows(TqSmem& sm, const SkMat& m, int g0, int rows, float* y) {
    constexpr int N = COLS / V / 32, NW = (K * (N - 1) + 12 + 31) / 32 + 1;
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int ws = m.code >> 16, P = K * lane * N, wi = P >> 5, off = P & 31, r1 = blockIdx.y * 128 + 128;
    const unsigned* bits = (const unsigned*)m.lo;
    auto load = [&](int r, unsigned* wr) {
        #pragma unroll
        for (int u = 0; u <= NW; u++) {
            int i = wi + u;
            wr[u] = __ldg(bits + (size_t)r * ws + (i >= ws ? i - ws : i));
        }
    };
    unsigned nx[NW + 1];
    load(blockIdx.y * 128 + warp, nx);
    for (int r = blockIdx.y * 128 + warp; r < r1; r += 8) {
        unsigned wr[NW];
        #pragma unroll
        for (int u = 0; u < NW; u++) wr[u] = __funnelshift_r(nx[u], nx[u + 1], off);
        if (r + 8 < r1) load(r + 8, nx);
        int acc[NT];
        #pragma unroll
        for (int k = 0; k < NT; k++) acc[k] = -sm.xo[k][lane];
        #pragma unroll
        for (int t = 0; t < N; t++) {
            unsigned s = ((K * t & 31) + 12 <= 32 ? wr[K * t >> 5] >> (K * t & 31) : __funnelshift_r(wr[K * t >> 5], wr[(K * t >> 5) + 1], K * t & 31)) & 4095u;
            #pragma unroll
            for (int q = 0; q < V; q++)
                #pragma unroll
                for (int k = 0; k < NT; k++) acc[k] = tq_dot(s, q, sm.xs[k][(t * V + q) * 32 + lane], acc[k]);
        }
        float f = ((const float*)m.sc)[r] * (1.f / 147.8f);
        #pragma unroll
        for (int k = 0; k < NT; k++) {
            float v = warp_sum((float)acc[k] * sm.xsc[k][lane]);
            if (lane == 0 && g0 + k < sm.na) y[(size_t)sm.as[g0 + k] * rows + r] = v * f;
        }
    }
}
template <int NT> __device__ __forceinline__ void tqb_dispatch(TqSmem& sm, const SkMat& m, int g0, int rows, int cols, float* y) {
    const int K = m.code >> 8 & 15, V = m.code >> 12 & 15;
#define TQ_ROWS(k, v) \
    if (K == k && V == v) { \
        if (cols == D) tqb_rows<k, v, D, NT>(sm, m, g0, rows, y); \
        else tqb_rows<k, v, FF, NT>(sm, m, g0, rows, y); \
        return; \
    }
    TQ_ROWS(2, 1) TQ_ROWS(3, 1) TQ_ROWS(4, 1) TQ_ROWS(5, 1) TQ_ROWS(2, 2) TQ_ROWS(3, 2) TQ_ROWS(4, 2) TQ_ROWS(5, 2) TQ_ROWS(3, 3) TQ_ROWS(4, 3) TQ_ROWS(5, 3)
#undef TQ_ROWS
}
// 1 SM に 4 ブロック入るようレジスタを抑える (展開した段の読み込みを先に出しすぎると 255 本使い、1 ブロックしか入らない)
extern "C" __global__ void __launch_bounds__(256, 4) moe_tqb(const SkMat* tab, int which, int rows, int cols, const half_t* __restrict__ x, const int* ids, int T, float* y) {
    PDL();
    int a = blockIdx.x, e = ids[a];
    for (int i = 0; i < a; i++)
        if (ids[i] == e) return;
    const SkMat m = tab[e * 2 + which];
    if (m.code < 16) return;
    __shared__ TqSmem sm;
    int tid = threadIdx.x, l = tid & 31, w8 = tid >> 5;
    if (tid == 0) {
        int c = 0;
        for (int n = 0; n < T; n++)
            for (int k = 0; k < TOPK; k++)
                if (ids[n * TOPK + k] == e) sm.as[c++] = n * TOPK + k;
        sm.na = c;
    }
    __syncthreads();
    const int seg = cols / 32;
    for (int g0 = 0; g0 < sm.na; g0 += TQT) {
        int nt = min(sm.na - g0, TQT);
        // スレッド (w8, l) は、レーン l の受け持ちの位置 t = w8 + 8u (要素 l cols/32 + t) を読む
        float v[TQT][D / 256];
        #pragma unroll
        for (int k = 0; k < TQT; k++) {
            const half_t* xr = x + (size_t)(k < nt ? (which ? sm.as[g0 + k] : sm.as[g0 + k] / TOPK) : 0) * cols;
            float mx = 0.f;
            #pragma unroll
            for (int u = 0; u < D / 256; u++) {
                int t = w8 + 8 * u;
                v[k][u] = k < nt && t < seg ? h2f(xr[perm16(l * seg + t)]) : 0.f;
                mx = fmaxf(mx, fabsf(v[k][u]));
            }
            sm.red[k][w8][l] = mx;
        }
        __syncthreads();
        if (tid < TQT * 32) {
            float mx = 0.f;
            for (int i = 0; i < 8; i++) mx = fmaxf(mx, sm.red[tid >> 5][i][tid & 31]);
            sm.xsc[tid >> 5][tid & 31] = mx > 0.f ? mx / 127.f : 1.f;
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < TQT; k++) {
            float inv = 1.f / sm.xsc[k][l];
            int sum = 0;
            #pragma unroll
            for (int u = 0; u < D / 256; u++) {
                int t = w8 + 8 * u;
                if (t >= seg) continue;
                int qv = __float2int_rn(v[k][u] * inv);
                sum += qv;
                sm.xs[k][t * 32 + l] = (unsigned)(qv & 255) * 0x01010101u;
            }
            sm.red[k][w8][l] = __int_as_float(sum);
        }
        __syncthreads();
        if (tid < TQT * 32) {
            int sum = 0;
            for (int i = 0; i < 8; i++) sum += __float_as_int(sm.red[tid >> 5][i][tid & 31]);
            sm.xo[tid >> 5][tid & 31] = 510 * sum;
        }
        __syncthreads();
        if (nt == 1) tqb_dispatch<1>(sm, m, g0, rows, cols, y);
        else tqb_dispatch<2>(sm, m, g0, rows, cols, y);
        __syncthreads();
    }
}

// トレリスの expert の入力側の回転 y = R^T x (tq.rs の Rot: R = diag(sg) (q ⊗ H128))。x, y は f16_perm の並びの f16 [行][c] で、同じ場所でもよい。
// tab があれば、割り当て a (行) の expert の down がトレリスの行だけ回す (down の入力 act)。グリッドは行の数、256 スレッド
extern "C" __global__ void rot_tq(const half_t* x, half_t* y, int c, const float* __restrict__ sg, const float* __restrict__ q, const SkMat* tab, const int* ids) {
    PDL();
    int a = blockIdx.x, tid = threadIdx.x;
    if (tab && tab[ids[a] * 2 + 1].code < 16) return;
    __shared__ float z[D];
    for (int j = tid; j < c; j += blockDim.x) z[j] = h2f(x[(size_t)a * c + perm16(j)]) * sg[j];
    __syncthreads();
    // 128 ごとの高速アダマール変換
    for (int h = 1; h < 128; h <<= 1) {
        for (int p = tid; p < c / 2; p += blockDim.x) {
            int i = p & 63, at = (p >> 6) * 128 + (i / h) * 2 * h + i % h;
            float u = z[at], v = z[at + h];
            z[at] = u + v, z[at + h] = u - v;
        }
        __syncthreads();
    }
    int nb = c / 128;
    for (int j = tid; j < c; j += blockDim.x) {
        float s = 0.f;
        for (int b = 0; b < nb; b++) s += q[b * nb + j / 128] * z[b * 128 + j % 128];
        y[(size_t)a * c + perm16(j)] = f2h(s * 0.08838834764831845f);
    }
}


// which = 0 (gate/up) では、出力にそのまま SITU と ixd をかけ、down の入力 act [割り当て][FF] (f16_perm の並びの f16) に書く (situ_sk と同じ値)
// elist が非 NULL なら、対象 expert の番号を elist[blockIdx.y / SKP] から引く (SF4 expert のみ起動する用)
extern "C" __global__ void gemm_sk_grouped(const SkMat* tab, int which, int rows, int cols, const uint4* __restrict__ x, const uint4* __restrict__ xr_, int xdiv, const int* order, const int* off, float* y, half_t* act, const float* ixd, const int* elist) {
    PDL();
    __shared__ __align__(16) unsigned Ws[64 * WST / 2], Xs[32 * WST / 2];
    __shared__ int as[32];
    int e = elist ? elist[blockIdx.y / SKP] : (blockIdx.y / SKP);
    int beg = off[e] + blockIdx.y % SKP * 32, end = off[e + 1]; // 同じ expert のブロックを並べ、重みを L2 で共有する
    if (beg >= end) return;
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    int r0 = blockIdx.x * 64, nrec = rows;
    const SkMat m = tab[e * 2 + which];
    const bool tq = m.code >= 16;
    if (m.code != 15 && !tq) return; // S_K は gemm_sk_i8
    if (tq) x = xr_;
    const int tk = m.code >> 8 & 15, tv = m.code >> 12 & 15, tws = m.code >> 16;
    // 重みはスレッドあたり 16要素のブロック2つ (行 tid/2、ブロック (tid%2)*2 + i)、活性は割り当て tid/4 の 16要素 (ブロック tid%4)
    int wr = tid / 2, xj = tid / 4, xb = tid % 4;
    int rrow = r0 + wr;
    for (int c0 = beg; c0 < end; c0 += 32 * SKP) {
        __syncthreads();
        if (tid < 32) as[tid] = c0 + tid < end ? order[c0 + tid] : -1;
        __syncthreads();
        int nj = (min(end - c0, 32) + 7) / 8; // 割り当てのある 8列の組の数
        int xr = as[xj] >= 0 ? as[xj] / xdiv : -1;
        float acc[4][4] = {};
        uint2 wl[2];
        unsigned wh[2];
        uint4 xv[2];
        auto fetch = [&](int k0) {
            #pragma unroll
            for (int i = 0; i < 2; i++) {
                if (tq) break;
                int blk = k0 / 16 + (tid % 2) * 2 + i;
                wl[i] = ((const uint2*)m.lo)[sk_blk(nrec, rrow, blk)];
                wh[i] = ((const u8*)m.sc)[sk_blk(nrec, rrow, blk)];
            }
            #pragma unroll
            for (int q = 0; q < 2; q++) xv[q] = xr >= 0 ? x[((size_t)xr * cols + k0 + xb * 16) / 8 + q] : make_uint4(0, 0, 0, 0);
        };
        fetch(0);
        for (int k0 = 0; k0 < cols; k0 += 64) {
            __syncthreads();
            float tvals[32];
            if (tq) tq_dec(tk, tv, (const unsigned*)m.lo + (size_t)rrow * tws, tws, k0 + (tid % 2) * 32, ((const float*)m.sc)[rrow] * (1.f / 147.8f), tvals);
            #pragma unroll
            for (int i = 0; i < 2; i++) {
                unsigned v[8];
                if (tq) {
                    // 16 要素のブロックの要素 n と n+8 を組にする (SF4 の並びと同じ)
                    #pragma unroll
                    for (int n = 0; n < 8; n++) v[n] = h2pack(tvals[i * 16 + n], tvals[i * 16 + n + 8]);
                } else {
                float sc = e4m3(wh[i]);
                #pragma unroll
                for (int n = 0; n < 8; n++) v[n] = h2pack(e2m1(wl[i].x >> (4 * n)) * sc, e2m1(wl[i].y >> (4 * n)) * sc);
                }
                unsigned* dst = Ws + wr * (WST / 2) + ((tid % 2) * 2 + i) * 8;
                *(uint4*)dst = make_uint4(v[0], v[1], v[2], v[3]);
                *(uint4*)(dst + 4) = make_uint4(v[4], v[5], v[6], v[7]);
            }
            *(uint4*)(Xs + xj * (WST / 2) + xb * 8) = xv[0];
            *(uint4*)(Xs + xj * (WST / 2) + xb * 8 + 4) = xv[1];
            __syncthreads();
            int kn = k0 + 64;
            if (kn < cols) fetch(kn);
            #pragma unroll
            for (int ks = 0; ks < 4; ks++) {
                int r = warp * 16 + g, k = ks * 8 + t;
                unsigned a[4] = {Ws[r * (WST / 2) + k], Ws[(r + 8) * (WST / 2) + k], Ws[r * (WST / 2) + k + 4], Ws[(r + 8) * (WST / 2) + k + 4]};
                #pragma unroll
                for (int j = 0; j < 4; j++)
                    if (j < nj) mma_f16(acc[j], a, Xs[(j * 8 + g) * (WST / 2) + k], Xs[(j * 8 + g) * (WST / 2) + k + 4]);
            }
        }
        if (which == 0) {
            // 行 2i (gate) と 2i+1 (up) は、g が隣り合うレーン (lane ^ 4) にある
            #pragma unroll
            for (int j = 0; j < 4; j++)
                #pragma unroll
                for (int h = 0; h < 2; h++) {
                    float a[2] = {acc[j][2 * h] * m.g, acc[j][2 * h + 1] * m.g}, b[2];
                    #pragma unroll
                    for (int q = 0; q < 2; q++) b[q] = __shfl_xor_sync(0xffffffffu, a[q], 4);
                    if (g & 1) continue;
                    int jj = (r0 + warp * 16 + g + 8 * h) / 2;
                    #pragma unroll
                    for (int q = 0; q < 2; q++) {
                        int c = j * 8 + 2 * t + q;
                        if (as[c] >= 0) act[(size_t)as[c] * FF + perm16(jj)] = f2h(situ(a[q], b[q]) * ixd[(size_t)e * FF + jj]);
                    }
                }
        } else {
            store_y(acc, r0, [&](int r, int c, float v) {
                if (as[c] >= 0) y[(size_t)as[c] * rows + r] = v * m.g;
            });
        }
    }
}

// S_K の16要素のブロックを、pq16 の並びの int8 の 2(q - half) (S2 は -3..3、S3 は -7..7 の奇数) 16個にする。
// 2q+1 は 1..15 なので、2q+1 - 4 (S2) / 2q+1 - 8 (S3) は、q の最上位ビットが 0 なら下位ビットに 0xfc / 0xf8 を重ね、1 なら最上位ビットを落とした値
__device__ __forceinline__ void sk_i8(unsigned lo, unsigned hi, bool s3, unsigned v[4]) {
    // S3 の最上位ビット: 要素 n + 4i は hi のビット n + 4i。バイト i に hi のバイト (0, hi>>4 の 0, 1, hi>>4 の 1) を置くと、どれもビット n になる
    unsigned nh = ~(s3 ? __byte_perm(hi, hi >> 4, 0x5140) : lo >> 1);
    #pragma unroll
    for (int n = 0; n < 4; n++) {
        unsigned r2 = (n ? lo >> (2 * n - 1) : lo << 1) & (s3 ? 0x06060606u : 0x02020202u);
        unsigned neg = ((nh >> (s3 ? n : 2 * n)) & 0x01010101u) * (s3 ? 0xf8u : 0xfcu);
        v[n] = r2 | 0x01010101u | neg;
    }
}

// (prefill 用) gemm_sk_grouped の S_K (S2_K, S3_K) の expert の分を、重みと活性を int8 にして int8 のテンソルコア (m16n8k32) で計算する。
// x は pq16 の並びの int8 で、which = 0 (gate/up) は quant_q8 の出力 (行はトークン、64 要素ごとのスケール)、which = 1 (down) は which = 0 が書いた aq (行は割り当て、32 要素ごとのスケール)。
// which = 0 は出力に SITU と ixd をかけ、割り当てごとに 32 要素 (このブロックの分) ずつ int8 にして aq と as_ に書く。
// グリッドは (rows/64, 128 * SKI)、128スレッド。ブロックは 64行 x 割り当て SKN 個を受け持ち、K は 64 ずつ共有メモリに載せる。重みを int8 にする手間を SKN 個の割り当てで分け合う。
// ワープは 32行 x 64列 (割り当て) を計算する。活性は cp.async で2段に分けて読む
#define SKN 128
#define SKI 4
struct SkI8Smem {
    unsigned Ws[64 * Q8ST], Xs[2][SKN * Q8ST];
    float sxs[2][2][SKN], sws[64], red[2][SKN];
    int as[SKN];
};
// 共有メモリへ n バイト (4, 8, 16) を直接読む。ok でなければ 0 で埋める
template <int N>
__device__ __forceinline__ void cp_async(void* dst, const void* src, bool ok) {
    unsigned d = (unsigned)__cvta_generic_to_shared(dst);
    if (N == 16) asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(d), "l"(src), "r"(ok ? 16 : 0));
    else asm volatile("cp.async.ca.shared.global [%0], [%1], %2, %3;" :: "r"(d), "l"(src), "n"(N), "r"(ok ? N : 0));
}
template <bool DN>
__device__ __forceinline__ void sk_i8_body(SkI8Smem& sm, const SkMat& m, int e, int rows, int cols, const signed char* __restrict__ xq, const float* __restrict__ xs, int xdiv, const int* order, const int* off, float* y, signed char* aq, float* as_, const float* ixd) {
    constexpr int xg = DN ? 32 : 64;
    unsigned* Ws = sm.Ws;
    auto& red = sm.red;
    float* sws = sm.sws;
    int* as = sm.as;
    int beg = off[e] + blockIdx.y % SKI * SKN, end = off[e + 1];
    bool s3 = m.code == 3;
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3, wm = warp & 1, wn = warp >> 1;
    int r0 = blockIdx.x * 64, nrec = rows, G = cols / xg;
    // 重みはスレッドあたり 16要素のブロック2つ (行 tid/2、ブロック (tid%2)*2 + i)、活性は割り当て tid の 64 要素。
    // K が 64 進むと、lo, hi はブロック 4つ分 (nrec * 4 個)、u は nrec 個進む。D は 256 要素ごと
    int wr = tid / 2, rrow = r0 + wr;
    const unsigned* lo0 = (const unsigned*)m.lo + sk_blk(nrec, rrow, (tid % 2) * 2);
    const unsigned short* hi0 = (const unsigned short*)(m.lo + (size_t)nrec * (cols / 4)) + sk_blk(nrec, rrow, (tid % 2) * 2);
    const u8* uu = (const u8*)m.sc + rrow;
    const half_t* dd = (const half_t*)((const u8*)m.sc + (size_t)nrec * (cols / 64)) + rrow;
    for (int c0 = beg; c0 < end; c0 += SKN * SKI) {
        __syncthreads();
        as[tid] = c0 + tid < end ? order[c0 + tid] : -1;
        __syncthreads();
        int nj = min(max((min(end - c0, SKN) - 64 * wn + 7) / 8, 0), 8); // このワープの、割り当てのある 8列の組の数
        bool xok = as[tid] >= 0;
        const signed char* xp = xq + (size_t)(xok ? as[tid] / xdiv : 0) * cols;
        const float* sp = xs + (size_t)(xok ? as[tid] / xdiv : 0) * G;
        float acc[2][8][4] = {};
        unsigned wl[2], wh[2], wu = 0;
        half_t wd = 0; // 次の K の分の u と D。使うのは書き込むとき (読み込みを待たない)
        auto fetch_w = [&](int k0) {
            int gi = k0 / 64;
            size_t o = (size_t)gi * nrec * 4;
            #pragma unroll
            for (int i = 0; i < 2; i++) wl[i] = __ldg(lo0 + o + i), wh[i] = s3 ? __ldg(hi0 + o + i) : 0u;
            if (tid % 2 == 0) {
                int di = DN ? ((gi + ((rrow & 1) << 1)) >> 2) : (gi >> 2);
                wd = __ldg(dd + (size_t)di * nrec), wu = __ldg(uu + (size_t)gi * nrec);
            }
        };
        auto fetch_x = [&](int k0, int buf) {
            #pragma unroll
            for (int q = 0; q < 4; q++) cp_async<16>(&sm.Xs[buf][tid * Q8ST + q * 4], xp + k0 + q * 16, xok);
            #pragma unroll
            for (int s = 0; s < 2; s++) cp_async<4>(&sm.sxs[buf][s][tid], sp + (k0 + 32 * s) / xg, xok);
            asm volatile("cp.async.commit_group;");
        };
        fetch_w(0);
        fetch_x(0, 0);
        for (int k0 = 0, buf = 0; k0 < cols; k0 += 64, buf ^= 1) {
            __syncthreads();
            #pragma unroll
            for (int i = 0; i < 2; i++) {
                unsigned v[4];
                sk_i8(wl[i], wh[i], s3, v);
                *(uint4*)(Ws + wr * Q8ST + ((tid % 2) * 2 + i) * 4) = make_uint4(v[0], v[1], v[2], v[3]);
            }
            if (tid % 2 == 0) sws[wr] = h2f(wd) * (float)wu * (0.5f / 255.f);
            if (k0 + 64 < cols) {
                fetch_x(k0 + 64, buf ^ 1);
                asm volatile("cp.async.wait_group 1;");
            } else {
                asm volatile("cp.async.wait_group 0;");
            }
            __syncthreads();
            if (k0 + 64 < cols) fetch_w(k0 + 64);
            const unsigned* Xs = sm.Xs[buf];
            unsigned a[2][2][4];
            float ws[2][2];
            #pragma unroll
            for (int rt = 0; rt < 2; rt++) {
                int r = wm * 32 + rt * 16 + g;
                // ldmatrix で読む (asm volatile なので、コンパイラが列の組ごとに読み直すことはない)
                #pragma unroll
                for (int kk = 0; kk < 2; kk++) ldsm4(Ws + (wm * 32 + rt * 16 + (lane & 8) + (lane & 7)) * Q8ST + kk * 8 + (lane >> 4) * 4, a[rt][kk]);
                ws[rt][0] = sws[r], ws[rt][1] = sws[r + 8];
            }
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                if (j >= nj) break;
                int c = wn * 64 + j * 8;
                unsigned b[2][2];
                ldsm4(Xs + (c + (lane & 7)) * Q8ST + (lane >> 3) * 4, &b[0][0]);
                float2 x0 = *(const float2*)&sm.sxs[buf][0][c + 2 * t], x1 = DN ? *(const float2*)&sm.sxs[buf][1][c + 2 * t] : x0;
                #pragma unroll
                for (int rt = 0; rt < 2; rt++) {
                    int s0[4] = {}, s1[4] = {};
                    mma_s8(s0, a[rt][0], b[0][0], b[0][1]);
                    mma_s8(DN ? s1 : s0, a[rt][1], b[1][0], b[1][1]);
                    #pragma unroll
                    for (int q = 0; q < 4; q++) {
                        float xa = q & 1 ? x0.y : x0.x, xb = q & 1 ? x1.y : x1.x;
                        float p = DN ? (float)s0[q] * xa + (float)s1[q] * xb : (float)s0[q] * xa;
                        acc[rt][j][q] += p * ws[rt][q >> 1];
                    }
                }
            }
        }
        // acc[rt][j][q] は 行 32wm + 16rt + g + 8(q/2)、列 64wn + 8j + 2t + q%2
        if (!DN) {
            // 行 2i (gate) と 2i+1 (up) は、g が隣り合うレーン (lane ^ 4) にある。値は g が偶数のレーンに置く
            float mx[8][2] = {};
            #pragma unroll
            for (int rt = 0; rt < 2; rt++)
                #pragma unroll
                for (int h = 0; h < 2; h++) {
                    float d = ixd[(size_t)e * FF + (r0 + wm * 32 + rt * 16 + (g & ~1) + 8 * h) / 2];
                    #pragma unroll
                    for (int j = 0; j < 8; j++)
                        #pragma unroll
                        for (int q = 0; q < 2; q++) {
                            float& v = acc[rt][j][2 * h + q];
                            float u = __shfl_xor_sync(0xffffffffu, v, 4);
                            v = g & 1 ? 0.f : situ(v, u) * d;
                            mx[j][q] = fmaxf(mx[j][q], fabsf(v));
                        }
                }
            #pragma unroll
            for (int j = 0; j < 8; j++)
                #pragma unroll
                for (int q = 0; q < 2; q++) {
                    #pragma unroll
                    for (int o = 4; o < 32; o <<= 1) mx[j][q] = fmaxf(mx[j][q], __shfl_xor_sync(0xffffffffu, mx[j][q], o));
                    if (g == 0) red[wm][wn * 64 + j * 8 + 2 * t + q] = mx[j][q];
                }
            __syncthreads();
            #pragma unroll
            for (int j = 0; j < 8; j++)
                #pragma unroll
                for (int q = 0; q < 2; q++) {
                    int c = wn * 64 + j * 8 + 2 * t + q;
                    if (as[c] < 0) continue;
                    float M = fmaxf(red[0][c], red[1][c]), s = M > 0.f ? M / 127.f : 1.f, inv = 1.f / s;
                    if (wm == 0 && g == 0) as_[(size_t)as[c] * (FF / 32) + blockIdx.x] = s;
                    if (g & 1) continue;
                    #pragma unroll
                    for (int rt = 0; rt < 2; rt++)
                        #pragma unroll
                        for (int h = 0; h < 2; h++)
                            aq[(size_t)as[c] * FF + pq16((r0 + wm * 32 + rt * 16 + g + 8 * h) / 2)] = (signed char)__float2int_rn(acc[rt][j][2 * h + q] * inv);
                }
        } else {
            #pragma unroll
            for (int rt = 0; rt < 2; rt++)
                #pragma unroll
                for (int j = 0; j < 8; j++)
                    #pragma unroll
                    for (int q = 0; q < 4; q++) {
                        int c = wn * 64 + j * 8 + 2 * t + (q & 1);
                        if (as[c] >= 0) y[(size_t)as[c] * rows + r0 + wm * 32 + rt * 16 + g + 8 * (q >> 1)] = acc[rt][j][q];
                    }
        }
    }
}

extern "C" __global__ void gemm_sk_i8(const SkMat* tab, int which, int rows, int cols, const signed char* __restrict__ xq, const float* __restrict__ xs, int xdiv, const int* order, const int* off, float* y, signed char* aq, float* as_, const float* ixd) {
    PDL();
    int e = blockIdx.y / SKI;
    if (off[e] + blockIdx.y % SKI * SKN >= off[e + 1]) return;
    const SkMat m = tab[e * 2 + which];
    if (m.code == 15 || m.code >= 16) return;
    __shared__ __align__(16) SkI8Smem sm;
    if (which) sk_i8_body<true>(sm, m, e, rows, cols, xq, xs, xdiv, order, off, y, aq, as_, ixd);
    else sk_i8_body<false>(sm, m, e, rows, cols, xq, xs, xdiv, order, off, y, aq, as_, ixd);
}

// (prefill 用) x [n] を f16 にして、16要素のブロックの中を perm16 の並びにする (gemm_sk_grouped の入力)
extern "C" __global__ void f16_perm(const float* x, half_t* out, int n) {
    PDL();
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[perm16(i)] = f2h(x[i]);
}

// (prefill 用) situ_rows の SQ 版。活性を expert の列ごとの逆スケールで割る
// 出力は f16_perm と同じ並びの f16
extern "C" __global__ void situ_sk(const float* gu, half_t* act, const int* ids, const float* ixd, int n) {
    PDL();
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * FF) return;
    int a = i / FF, j = i % FF;
    act[perm16(i)] = f2h(situ(gu[(size_t)a * 2 * FF + 2 * j], gu[(size_t)a * 2 * FF + 2 * j + 1]) * ixd[(size_t)ids[a] * FF + j]);
}

// (prefill 用) order[base..base+n] の割り当てだけ SITU をかける
extern "C" __global__ void situ_sel(const float* gu, float* act, const int* order, int base, int n) {
    PDL();
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * FF) return;
    int a = order[base + i / FF], j = i % FF;
    act[(size_t)a * FF + j] = situ(gu[(size_t)a * 2 * FF + 2 * j], gu[(size_t)a * 2 * FF + 2 * j + 1]);
}

// (prefill 用) gate/up が交互に並ぶ [n][2FF] に SITU をかけて [n][FF] にする
extern "C" __global__ void situ_rows(const float* gu, float* act, int n) {
    PDL();
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * FF) return;
    int a = i / FF, j = i % FF;
    act[i] = situ(gu[(size_t)a * 2 * FF + 2 * j], gu[(size_t)a * 2 * FF + 2 * j + 1]);
}

// (prefill 用) y[t] = sum_k wts[t][k] yd[t*8+k]
extern "C" __global__ void moe_sum(const float* __restrict__ yd, const float* __restrict__ wts, float* __restrict__ y, int T) {
    PDL();
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * (D / 4)) return;
    int t = i / (D / 4), d4 = i % (D / 4);
    float4 w0 = __ldg((const float4*)(wts + t * TOPK));
    float4 w1 = __ldg((const float4*)(wts + t * TOPK + 4));
    float ws[TOPK] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
    const float4* yb = (const float4*)yd + (size_t)t * TOPK * (D / 4) + d4;
    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
    #pragma unroll
    for (int k = 0; k < TOPK; k++) {
        float4 v = __ldg(yb + (size_t)k * (D / 4));
        float wk = ws[k];
        s0 += wk * v.x, s1 += wk * v.y, s2 += wk * v.z, s3 += wk * v.w;
    }
    ((float4*)y)[i] = make_float4(s0, s1, s2, s3);
}

// ---- 投機的デコードの検証 ----

// 畳み込みの状態を、検証したバッチのうち先頭 a 個の入力を受け入れた時点に戻す。
// tab[3e .. 3e+2] = (seq, hist, ch)。新しい状態は seq の行 a, a+1, a+2。グリッドは (ch/256, 項目の数)
extern "C" __global__ void conv_rewind(const unsigned long long* tab, int a) {
    PDL();
    const float* seq = (const float*)tab[3 * blockIdx.y];
    float* hist = (float*)tab[3 * blockIdx.y + 1];
    int ch = (int)tab[3 * blockIdx.y + 2], c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;
    for (int k = 0; k < 3; k++) hist[c * 3 + k] = seq[(size_t)(a + k) * ch + c];
}

// 行ごとの、先頭 n 個のうち最大の値の位置 (同じ値なら小さい位置)。行は stride 個おき。ブロックは行ごと、1024スレッド
extern "C" __global__ void argmax_rows(const float* x, int stride, int n, int* out) {
    PDL();
    __shared__ float bv[32];
    __shared__ int bi[32];
    const float* r = x + (size_t)blockIdx.x * stride;
    float v = -INFINITY;
    int i = 0;
    for (int j = threadIdx.x; j < n; j += blockDim.x)
        if (r[j] > v) v = r[j], i = j;
    for (int o = 16; o > 0; o >>= 1) {
        float v2 = __shfl_xor_sync(0xffffffffu, v, o);
        int i2 = __shfl_xor_sync(0xffffffffu, i, o);
        if (v2 > v || (v2 == v && i2 < i)) v = v2, i = i2;
    }
    if ((threadIdx.x & 31) == 0) bv[threadIdx.x >> 5] = v, bi[threadIdx.x >> 5] = i;
    __syncthreads();
    if (threadIdx.x < 32) {
        v = threadIdx.x < (blockDim.x >> 5) ? bv[threadIdx.x] : -INFINITY;
        i = threadIdx.x < (blockDim.x >> 5) ? bi[threadIdx.x] : 0;
        for (int o = 16; o > 0; o >>= 1) {
            float v2 = __shfl_xor_sync(0xffffffffu, v, o);
            int i2 = __shfl_xor_sync(0xffffffffu, i, o);
            if (v2 > v || (v2 == v && i2 < i)) v = v2, i = i2;
        }
        if (threadIdx.x == 0) out[blockIdx.x] = i;
    }
}

// ---- 下書きモデル (DSpark の mtp.safetensors と DFlash2 の dflash2.safetensors) ----
// 重みは読み込み時に行ごとのスケール付き FP8 (E4M3) にする。下書きは本体が必ず確かめるので、精度は受け入れ率にしか効かない。
// 注意のカーネルは KV ヘッド 8 個で、KV ヘッドあたりの q のヘッド数 G (DSpark 3、DFlash2 4) を引数にとる。
// qkv の行は [q 8G x HD][k 1024][v 1024]

#define DRAFT_CTX 8192 // 下書きモデルが扱う文脈の長さ (global 層の KV を VRAM に置く)
#define DQKV(G) ((G) * 8 * HD + 2048)

// BF16 の行を、行の最大の絶対値が 448 になるスケールで FP8 にする。ブロックは行ごと、256スレッド
extern "C" __global__ void quant_rows_bf16(const bf16* src, int cols, u8* dst, float* scale) {
    PDL();
    const bf16* r = src + (size_t)blockIdx.x * cols;
    float m = 0.f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) m = fmaxf(m, fabsf(bf(r[c])));
    m = block_max(m);
    float s = m > 0.f ? m / 448.f : 1.f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) dst[(size_t)blockIdx.x * cols + c] = f2e4m3(bf(r[c]) / s);
    if (threadIdx.x == 0) scale[blockIdx.x] = s;
}

// y [k][ld] の列 v (長さ k) を FP8 の行 v にする。ブロックは列ごと、k (= 256) スレッド
extern "C" __global__ void quant_cols_f32(const float* y, int ld, int k, u8* dst, float* scale) {
    PDL();
    int v = blockIdx.x, j = threadIdx.x;
    float x = j < k ? y[(size_t)j * ld + v] : 0.f;
    float m = block_max(fabsf(x));
    float s = m > 0.f ? m / 448.f : 1.f;
    if (j < k) dst[(size_t)v * k + j] = f2e4m3(x / s);
    if (j == 0) scale[v] = s;
}

// (下書き) y[t][r] = scale[r] * sum_c W[r][c] x[t][c] (t < T <= 8)。W は FP8 の [rows, cols]。グリッドは rows / 32 (切り上げ)
extern "C" __global__ void __launch_bounds__(256) mv_fp8(const u8* __restrict__ w, const float* __restrict__ sc, const float* __restrict__ x,
                                                         float* __restrict__ y, int rows, int cols, int T) {
    mv_tc<false>(w, sc, x, y, rows, cols, T, blockIdx.x * 32);
}
// out[t] = sum_j a_j taps[j][t] (taps の種類は tstride 要素おき)
extern "C" __global__ void tapmix(const float* taps, int tstride, float a0, float a1, float a2, float a3, int n, float* out) {
    PDL();
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * D) return;
    out[i] = a0 * taps[i] + a1 * taps[tstride + i] + a2 * taps[2 * tstride + i] + a3 * taps[3 * tstride + i];
}

// 128 次元のヘッド x をヘッドごとの RMS 正規化 (重み w) してから、位置 pos の NeoX 式の RoPE (base theta) をかける。128スレッド
__device__ float head_norm_rope(float x, const float* w, int pos, float theta) {
    __shared__ float sh[HD];
    int d = threadIdx.x;
    x *= rsqrtf(block_sum(x * x) / HD + 1e-6f) * w[d];
    sh[d] = x;
    __syncthreads();
    int i = d % 64;
    float s, c;
    sincosf((float)pos * powf(theta, -2.f * i / HD), &s, &c);
    float r = d < 64 ? sh[d] * c - sh[d + 64] * s : sh[d - 64] * s + sh[d] * c;
    __syncthreads();
    return r;
}

// 文脈の K/V: kv [n][2048] (k 1024, v 1024) の K を正規化と RoPE、位置 pos0+t の行に f16 で書く。ring > 0 ならリングバッファ。
// posp が 0 でなければ pos0 は *posp (CUDA Graph で再生するとき)。グリッドは (KV ヘッド 8, n)、128スレッド
extern "C" __global__ void dr_ctx_store(const float* kv, const float* knorm, int pos0, int ring, half_t* kc, half_t* vc, float theta, const int* posp) {
    PDL();
    if (posp) pos0 = *posp;
    int h = blockIdx.x, t = blockIdx.y, d = threadIdx.x, pos = pos0 + t;
    float k = head_norm_rope(kv[(size_t)t * 2048 + h * HD + d], knorm, pos, theta);
    size_t at = (size_t)(ring ? pos % ring : pos) * 1024 + h * HD + d;
    kc[at] = f2h(k);
    vc[at] = f2h(kv[(size_t)t * 2048 + 1024 + h * HD + d]);
}

// ブロック 8 行の q と k を正規化と RoPE (位置 pos0+行)。posp が 0 でなければ pos0 は *posp (CUDA Graph で再生するとき)。グリッドは (q 8G + k 8, 8)、128スレッド
extern "C" __global__ void dr_qk(float* qkv, const float* qn, const float* kn, int pos0, int G, float theta, const int* posp) {
    PDL();
    if (posp) pos0 = *posp;
    int hh = blockIdx.x, t = blockIdx.y, d = threadIdx.x, nq = 8 * G;
    float* p = qkv + (size_t)t * DQKV(G) + hh * HD; // k は q の直後に並ぶ
    float r = head_norm_rope(p[d], hh < nq ? qn : kn, pos0 + t, theta);
    p[d] = r;
}

// ブロック 8 行の注意。キーは文脈の位置 lo..hi (キャッシュ) とブロックの 8 行で、ブロックの中はマスクなし。
// win > 0 なら、行 t (位置 hi+t) は文脈のうち位置が hi+t-win より後のキーだけを見る (DFlash2 の sliding window)。
// グリッドは (KV ヘッド 8, 分割数 x G / RH)、128スレッド。ブロックは KV ヘッド 1つの q のヘッド RH 個 (8RH 行) を、キーの DR_SPLIT 個ずつの区間について計算し、
// 部分結果 (最大値, 指数和, 重み付き和) を part [分割][KV ヘッド][8G][HD + 2] に書く。dr_fin がまとめる。
// ワープ w は行 2RH w..2RH w + 2RH - 1 を受け持ち、スコアはレーン = キー、重み付き和はレーン = 次元 4 個。
// RH は共有メモリが 48 KB に入るように決める (DSpark は G = RH = 3、DFlash2 は G = 4 を RH = 2 ずつ)
#define DR_SPLIT 64
#define DR_K 32
template <int RH>
__device__ void dr_attn_t(const float* qkv, const half_t* kc, const half_t* vc, int ring, int lo, int hi, float* part, int G, int win) {
    constexpr int NR = 8 * RH, WR = 2 * RH;
    __shared__ float Qs[NR][HD], Ks[DR_K][HD + 1], Vs[DR_K][HD], Ps[NR][DR_K];
    int nz = G / RH, kvh = blockIdx.x, s = blockIdx.y / nz, h0 = blockIdx.y % nz * RH, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int nc = hi - lo, n = nc + 8, j0 = s * DR_SPLIT, j1 = min(n, j0 + DR_SPLIT), dq = DQKV(G);
    if (j0 >= n) return;
    for (int i = tid; i < NR * HD; i += blockDim.x) {
        int r = i / HD, d = i % HD; // 行 r = ヘッド h0 + r/8 の、ブロックの行 r%8
        Qs[r][d] = qkv[(size_t)(r % 8) * dq + (kvh * G + h0 + r / 8) * HD + d] * rsqrtf((float)HD);
    }
    float m[WR], z[WR], o[WR][4];
    #pragma unroll
    for (int i = 0; i < WR; i++) {
        m[i] = -INFINITY, z[i] = 0.f;
        #pragma unroll
        for (int c = 0; c < 4; c++) o[i][c] = 0.f;
    }
    for (int k0 = j0; k0 < j1; k0 += DR_K) {
        __syncthreads();
        for (int i = tid; i < DR_K * HD; i += blockDim.x) {
            int k = i / HD, d = i % HD, j = k0 + k;
            float kv = 0.f, vv = 0.f;
            if (j < j1) {
                if (j < nc) {
                    size_t at = kv_row(lo + j, ring) + kvh * HD + d;
                    kv = h2f(kc[at]), vv = h2f(vc[at]);
                } else {
                    const float* b = qkv + (size_t)(j - nc) * dq + G * 8 * HD;
                    kv = b[kvh * HD + d], vv = b[1024 + kvh * HD + d];
                }
            }
            Ks[k][d] = kv, Vs[k][d] = vv;
        }
        __syncthreads();
        int j = k0 + lane;
        #pragma unroll
        for (int i = 0; i < WR; i++) {
            int r = warp * WR + i;
            bool ok = j < j1 && (win == 0 || j >= nc || lo + j > hi + r % 8 - win);
            float sc = 0.f;
            #pragma unroll 8
            for (int d = 0; d < HD; d++) sc += Qs[r][d] * Ks[lane][d];
            sc = ok ? sc : -INFINITY;
            float mx = sc;
            for (int x = 16; x > 0; x >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, x));
            float mn = fmaxf(m[i], mx), f = mn == -INFINITY ? 1.f : __expf(m[i] - mn), p = ok ? __expf(sc - mn) : 0.f;
            float ps = p;
            for (int x = 16; x > 0; x >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, x);
            z[i] = z[i] * f + ps, m[i] = mn;
            #pragma unroll
            for (int c = 0; c < 4; c++) o[i][c] *= f;
            Ps[r][lane] = p;
        }
        __syncwarp();
        #pragma unroll
        for (int i = 0; i < WR; i++) {
            int r = warp * WR + i;
            for (int k = 0; k < DR_K; k++) {
                float p = Ps[r][k];
                float4 v = *(const float4*)&Vs[k][lane * 4];
                o[i][0] += p * v.x, o[i][1] += p * v.y, o[i][2] += p * v.z, o[i][3] += p * v.w;
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < WR; i++) {
        float* out = part + (((size_t)s * 8 + kvh) * 8 * G + h0 * 8 + warp * WR + i) * (HD + 2);
        if (lane == 0) out[0] = m[i], out[1] = z[i];
        #pragma unroll
        for (int c = 0; c < 4; c++) out[2 + lane * 4 + c] = o[i][c];
    }
}

extern "C" __global__ void dr_attn(const float* qkv, const half_t* kc, const half_t* vc, int ring, int lo, int hi, float* part) {
    PDL();
    dr_attn_t<3>(qkv, kc, vc, ring, lo, hi, part, 3, 0);
}

// (DFlash2 専用、G = 4) 4 Q ヘッド x 8 行 = 32 行を 1 ブロックでまとめて mma_f16 テンソルコアで計算する (KV 読み込み 1/2)。
// グリッドは (KV ヘッド 8, 分割数 ns)、128 スレッド (4 ワープ)
#define DR_S (HD + 8)
extern "C" __global__ void __launch_bounds__(128) dr_attn2(const float* __restrict__ qkv, const half_t* __restrict__ kc, const half_t* __restrict__ vc,
                                                           int ring, const int* st, float* part, int G, int win) {
    PDL();
    int kvh = blockIdx.x, s = blockIdx.y;
    int hi = st[0], lo = st[1];
    int nc = hi - lo, n = nc + 8, j0 = s * DR_SPLIT, j1 = min(n, j0 + DR_SPLIT);
    if (j0 >= n) return;
    __shared__ __align__(16) half_t Qs[32][DR_S], Ks[DR_K][DR_S], Vs[DR_K][DR_S], Ps[32][40];
    __shared__ float Ss[32][33], ms[32], zs[32], fs[32];
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    int wm = warp >> 1, wn = warp & 1;
    int dq = DQKV(G);
    float qscale = rsqrtf((float)HD);
    // Qs [32][128] を float4 -> f16x2 でロード (行 r = ヘッド r/8 のトークン r%8)
    for (int i = tid; i < 32 * (HD / 4); i += 128) {
        int r = i / (HD / 4), d4 = (i % (HD / 4)) * 4;
        float4 v = *(const float4*)(qkv + (size_t)(r & 7) * dq + (kvh * G + (r >> 3)) * HD + d4);
        *(uint2*)&Qs[r][d4] = make_uint2(h2pack(v.x * qscale, v.y * qscale), h2pack(v.z * qscale, v.w * qscale));
    }
    if (tid < 32) ms[tid] = -INFINITY, zs[tid] = 0.f;
    float o[8][4] = {};
    const unsigned* Qu = (const unsigned*)&Qs[0][0];
    const unsigned* Ku = (const unsigned*)&Ks[0][0];
    const unsigned* Pu = (const unsigned*)&Ps[0][0];
    constexpr int QU_S = DR_S / 2, PU_S = 20;
    for (int k0 = j0; k0 < j1; k0 += DR_K) {
        __syncthreads();
        // Ks, Vs [32][128] を uint4 (8 half_t) 単位でロード
        #pragma unroll
        for (int iter = 0; iter < 4; iter++) {
            int i = iter * 128 + tid;
            int k = i >> 4, d = (i & 15) * 8, j = k0 + k;
            uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
            if (j < j1) {
                if (j < nc) {
                    size_t at = kv_row(lo + j, ring) + kvh * HD + d;
                    kv = __ldg((const uint4*)(kc + at));
                    vv = __ldg((const uint4*)(vc + at));
                } else {
                    const float* b = qkv + (size_t)(j - nc) * dq + G * 8 * HD + kvh * HD + d;
                    float4 k0v = *(const float4*)b, k1v = *(const float4*)(b + 4);
                    float4 v0v = *(const float4*)(b + 1024), v1v = *(const float4*)(b + 1028);
                    kv = make_uint4(h2pack(k0v.x, k0v.y), h2pack(k0v.z, k0v.w), h2pack(k1v.x, k1v.y), h2pack(k1v.z, k1v.w));
                    vv = make_uint4(h2pack(v0v.x, v0v.y), h2pack(v0v.z, v0v.w), h2pack(v1v.x, v1v.y), h2pack(v1v.z, v1v.w));
                }
            }
            *(uint4*)&Ks[k][d] = kv;
            *(uint4*)&Vs[k][d] = vv;
        }
        __syncthreads();
        // QK^T: 4 ワープ = (2 M タイル 0..15/16..31) x (2 K タイル 0..15/16..31)
        float sc[2][4] = {};
        #pragma unroll
        for (int d = 0; d < HD; d += 16) {
            int r = wm * 16 + g, dk = d / 2 + t;
            unsigned a[4] = {Qu[r * QU_S + dk], Qu[(r + 8) * QU_S + dk], Qu[r * QU_S + dk + 4], Qu[(r + 8) * QU_S + dk + 4]};
            #pragma unroll
            for (int kn = 0; kn < 2; kn++) {
                int kr = wn * 16 + kn * 8 + g;
                mma_f16(sc[kn], a, Ku[kr * QU_S + dk], Ku[kr * QU_S + dk + 4]);
            }
        }
        #pragma unroll
        for (int kn = 0; kn < 2; kn++) {
            int c0 = wn * 16 + kn * 8 + 2 * t;
            Ss[wm * 16 + g][c0] = sc[kn][0];
            Ss[wm * 16 + g][c0 + 1] = sc[kn][1];
            Ss[wm * 16 + g + 8][c0] = sc[kn][2];
            Ss[wm * 16 + g + 8][c0 + 1] = sc[kn][3];
        }
        __syncthreads();
        // オンライン softmax: 4 ワープ x 8 行 = 32 行
        int j = k0 + lane;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            int r = warp * 8 + i;
            bool ok = j < j1 && (win == 0 || j >= nc || lo + j > hi + (r & 7) - win);
            float v = ok ? Ss[r][lane] : -INFINITY;
            float mx = warp_max(v);
            float m_old = ms[r], mn = fmaxf(m_old, mx);
            float f = mn == -INFINITY ? 1.f : __expf(m_old - mn);
            float p = ok ? __expf(v - mn) : 0.f;
            float ps = warp_sum(p);
            if (lane == 0) ms[r] = mn, zs[r] = zs[r] * f + ps, fs[r] = f;
            Ps[r][lane] = f2h(p);
        }
        __syncthreads();
        // O をスケーリングして P @ V を mma_f16 で累積
        float f0 = fs[wm * 16 + g], f1 = fs[wm * 16 + g + 8];
        #pragma unroll
        for (int dn = 0; dn < 8; dn++) o[dn][0] *= f0, o[dn][1] *= f0, o[dn][2] *= f1, o[dn][3] *= f1;
        #pragma unroll
        for (int ks = 0; ks < 2; ks++) {
            int r = wm * 16 + g, pk = ks * 8 + t;
            unsigned a[4] = {Pu[r * PU_S + pk], Pu[(r + 8) * PU_S + pk], Pu[r * PU_S + pk + 4], Pu[(r + 8) * PU_S + pk + 4]};
            int k0_t = ks * 16 + 2 * t;
            #pragma unroll
            for (int dn = 0; dn < 8; dn++) {
                int dc = wn * 64 + dn * 8 + g;
                unsigned b0 = (unsigned)Vs[k0_t][dc] | ((unsigned)Vs[k0_t + 1][dc] << 16);
                unsigned b1 = (unsigned)Vs[k0_t + 8][dc] | ((unsigned)Vs[k0_t + 9][dc] << 16);
                mma_f16(o[dn], a, b0, b1);
            }
        }
    }
    #pragma unroll
    for (int ro = 0; ro < 2; ro++) {
        int r = wm * 16 + g + ro * 8;
        float* out = part + (((size_t)s * 8 + kvh) * 32 + r) * (HD + 2);
        if (wn == 0 && t == 0) out[0] = ms[r], out[1] = zs[r];
        #pragma unroll
        for (int dn = 0; dn < 8; dn++) {
            out[2 + wn * 64 + dn * 8 + 2 * t] = o[dn][ro * 2];
            out[2 + wn * 64 + dn * 8 + 2 * t + 1] = o[dn][ro * 2 + 1];
        }
    }
}

// dr_attn の部分結果をまとめて out [8][8G x HD] に書く。グリッドは (q のヘッド 8G, 行 8)、128スレッド
extern "C" __global__ void dr_fin(const float* part, int ns, float* out, int G, const int* st) {
    PDL();
    if (st) ns = (st[0] - st[1] + 8 + DR_SPLIT - 1) / DR_SPLIT;
    int h = blockIdx.x, t = blockIdx.y, d = threadIdx.x, r = (h % G) * 8 + t, nr = 8 * G;
    float m = -INFINITY;
    for (int s = 0; s < ns; s++) m = fmaxf(m, part[(((size_t)s * 8 + h / G) * nr + r) * (HD + 2)]);
    float z = 0.f, o = 0.f;
    for (int s = 0; s < ns; s++) {
        const float* p = part + (((size_t)s * 8 + h / G) * nr + r) * (HD + 2);
        float f = p[1] > 0.f ? __expf(p[0] - m) : 0.f;
        z += p[1] * f, o += p[2 + d] * f;
    }
    out[(size_t)t * nr * HD + h * HD + d] = o / z;
}

// act[t][j] = silu(gu[t][j]) * gu[t][ff + j]
extern "C" __global__ void silu_mul(const float* gu, float* act, int T, int ff) {
    PDL();
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * ff) return;
    int t = i / ff, j = i % ff;
    float g = gu[(size_t)t * 2 * ff + j];
    act[i] = g / (1.f + expf(-g)) * gu[(size_t)t * 2 * ff + ff + j];
}

// ---- DFlash2 だけで使うもの ----

// taps [4][...][D] (種類は tstride 要素おき) の n 行を、行ごとに4つ並べて out [n][4D] にする (fc の入力)
extern "C" __global__ void tapcat(const float* taps, int tstride, int n, float* out) {
    PDL();
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * 4 * D) return;
    int t = i / (4 * D), j = i % (4 * D) / D, c = i % D;
    out[i] = taps[(size_t)j * tstride + (size_t)t * D + c];
}

// ブロック 8 行の、2タップの動的畳み込み (group 16 チャンネルで係数を共有)。y[t] = k0[t] x[t] + k1[t] x[t-1] (行 0 は x[-1] = 0)。
// 係数 k_tap[t][c] = base[side][tap][c] + dyn[t][side][tap][c / 16]。dyn は [8][2][2][D / 16] (kernel_projection の出力)、base は [2][2][D]
#define CONV_G (D / 16)
extern "C" __global__ void dconv(const float* x, const float* dyn, const float* base, int side, float* y) {
    PDL();
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 8 * D) return;
    int t = i / D, c = i % D;
    const float* dk = dyn + (size_t)t * 4 * CONV_G + side * 2 * CONV_G + c / 16;
    const float* bk = base + side * 2 * D + c;
    float r = (bk[0] + dk[0]) * x[i];
    if (t > 0) r += (bk[D] + dk[CONV_G]) * x[i - D];
    y[i] = r;
}

// DFlash2 の dconv(side=1) + 残差加算 (x += oc) + rmsnorm(x, w -> y) を 1 カーネルに融合。グリッド B = 8、256 スレッド
extern "C" __global__ void dconv_add_rms(const float* __restrict__ o, const float* __restrict__ dyn, const float* __restrict__ base,
                                         float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y) {
    PDL();
    int t = blockIdx.x, tid = threadIdx.x;
    const float* dk0 = dyn + (size_t)t * 4 * CONV_G + 2 * CONV_G;
    const float* dk1 = dk0 + CONV_G;
    const float* bk0 = base + 2 * D;
    const float* bk1 = bk0 + D;
    const float* ot = o + (size_t)t * D;
    const float* op = o + (size_t)(t - 1) * D;
    float* xt = x + (size_t)t * D;
    float* yt = y + (size_t)t * D;
    float vals[D / 256];
    float ss = 0.f;
    #pragma unroll
    for (int k = 0; k < D / 256; k++) {
        int c = k * 256 + tid;
        int cg = c >> 4;
        float oc = (bk0[c] + dk0[cg]) * ot[c];
        if (t > 0) oc += (bk1[c] + dk1[cg]) * op[c];
        float xn = xt[c] + oc;
        xt[c] = xn;
        vals[k] = xn;
        ss += xn * xn;
    }
    float inv = rsqrtf(block_sum(ss) * (1.f / (float)D) + 1e-6f);
    #pragma unroll
    for (int k = 0; k < D / 256; k++) {
        int c = k * 256 + tid;
        yt[c] = vals[k] * inv * w[c];
    }
}

#define SEL_K 16  // 候補の数 (selector_top_k)
#define SEL_CH 1024 // sel_top1 の1ブロックが受け持つ語彙の数
#define SEL_CAP 30.f // softcap (final_logit_softcapping)
__device__ __forceinline__ float sel_cap(float x) { return SEL_CAP * tanhf(x / SEL_CAP); }

// 256 スレッドのブロックで、各スレッドの候補 (v[0..n], id[0..n]) から上位 SEL_K 個を選び、スレッド 0 が ov, oi に書く。
// 同じ値なら id の小さい方を先にする
template <int N>
__device__ void block_topk(float (&v)[N], int (&id)[N], float* ov, int* oi) {
    __shared__ float sv[8];
    __shared__ int si[8];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int k = 0; k < SEL_K; k++) {
        float bv = -INFINITY;
        int bi = 0x7fffffff;
        #pragma unroll
        for (int j = 0; j < N; j++)
            if (v[j] > bv || (v[j] == bv && id[j] < bi)) bv = v[j], bi = id[j];
        for (int x = 16; x > 0; x >>= 1) {
            float ov2 = __shfl_xor_sync(0xffffffffu, bv, x);
            int oi2 = __shfl_xor_sync(0xffffffffu, bi, x);
            if (ov2 > bv || (ov2 == bv && oi2 < bi)) bv = ov2, bi = oi2;
        }
        if (lane == 0) sv[warp] = bv, si[warp] = bi;
        __syncthreads();
        bv = sv[0], bi = si[0];
        for (int w = 1; w < 8; w++)
            if (sv[w] > bv || (sv[w] == bv && si[w] < bi)) bv = sv[w], bi = si[w];
        __syncthreads();
        if (threadIdx.x == 0) ov[k] = bv, oi[k] = bi;
        #pragma unroll
        for (int j = 0; j < N; j++)
            if (id[j] == bi) v[j] = -INFINITY;
    }
}

// 下書きの各行の logits (lg [R][stride] の先頭 n 個) を SEL_CH 個ずつに分け、区間ごとの上位 SEL_K 個と、softcap した値の指数和を pv, pi, pz に書く。
// グリッドは (区間の数, 行 R)、256スレッド
extern "C" __global__ void sel_top1(const float* lg, int stride, int n, float* pv, int* pi, float* pz) {
    PDL();
    int b = blockIdx.x, r = blockIdx.y, nb = gridDim.x;
    float v[SEL_CH / 256], z = 0.f;
    int id[SEL_CH / 256];
    #pragma unroll
    for (int j = 0; j < SEL_CH / 256; j++) {
        int k = b * SEL_CH + j * 256 + threadIdx.x;
        bool in = k < n;
        v[j] = in ? lg[(size_t)r * stride + k] : -INFINITY, id[j] = in ? k : 0x7fffffff;
        z += in ? __expf(sel_cap(v[j])) : 0.f;
    }
    z = block_sum(z);
    size_t o = ((size_t)r * nb + b) * SEL_K;
    block_topk(v, id, pv + o, pi + o);
    if (threadIdx.x == 0) pz[r * nb + b] = z;
}

// sel_top1 の区間ごとの結果 (nb 個) をまとめ、行ごとの上位 SEL_K 個 (cv, ci) と、候補以外の語彙の softcap した値の指数和 zr を書く。
// グリッドは行 R、256スレッド。nb * SEL_K <= 256 * 16
extern "C" __global__ void sel_top2(const float* pv, const int* pi, const float* pz, int nb, float* cv, int* ci, float* zr) {
    PDL();
    int r = blockIdx.x, m = nb * SEL_K;
    float v[16], z = 0.f;
    int id[16];
    #pragma unroll
    for (int j = 0; j < 16; j++) {
        int k = j * 256 + threadIdx.x;
        bool in = k < m;
        v[j] = in ? pv[(size_t)r * m + k] : -INFINITY, id[j] = in ? pi[(size_t)r * m + k] : 0x7fffffff;
    }
    for (int k = threadIdx.x; k < nb; k += 256) z += pz[r * nb + k];
    z = block_sum(z);
    __shared__ float tv[SEL_K];
    __shared__ int ti[SEL_K];
    block_topk(v, id, tv, ti);
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.f;
        for (int k = 0; k < SEL_K; k++) s += __expf(sel_cap(tv[k]));
        zr[r] = fmaxf(z - s, 0.f);
    }
    if (threadIdx.x < SEL_K) cv[r * SEL_K + threadIdx.x] = tv[threadIdx.x], ci[r * SEL_K + threadIdx.x] = ti[threadIdx.x];
}

// 候補の経路選択 (DFlash2 の candidate selector、貪欲法)。行 r の候補 c の点数は
//   s[r][c] = cv[r][c] + sum_k pred[前のトークン][k] hp[r][k] succ[ci[r][c]][k]
// で、前のトークンは行 0 では *anchor、以降は1つ前の行で選んだもの。最大の候補を選ぶ。
// 確信度は、softcap した点数の softmax (候補以外の語彙は zr) での選んだ候補の確率。res[r] = (トークン, 確率) を R 行書く。
// 1ブロック、256スレッド (ワープ w が候補 2w, 2w+1 を受け持つ)
#define SEL_R 256 // selector_rank
extern "C" __global__ void sel_walk(const float* cv, const int* ci, const float* zr, const float* hp, const bf16* pred, const bf16* succ, const int* anchor, int R, unsigned* res) {
    PDL();
    __shared__ float w[SEL_R], sc[SEL_K];
    __shared__ int prev;
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (threadIdx.x == 0) prev = *anchor;
    __syncthreads();
    for (int r = 0; r < R; r++) {
        w[threadIdx.x] = bf(pred[(size_t)prev * SEL_R + threadIdx.x]) * hp[r * SEL_R + threadIdx.x];
        __syncthreads();
        for (int c = warp * 2; c < warp * 2 + 2; c++) {
            const bf16* s = succ + (size_t)ci[r * SEL_K + c] * SEL_R;
            float d = 0.f;
            for (int k = lane; k < SEL_R; k += 32) d += w[k] * bf(s[k]);
            for (int x = 16; x > 0; x >>= 1) d += __shfl_xor_sync(0xffffffffu, d, x);
            if (lane == 0) sc[c] = cv[r * SEL_K + c] + d;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int best = 0;
            float z = zr[r];
            for (int c = 0; c < SEL_K; c++) {
                if (sc[c] > sc[best]) best = c;
                z += __expf(sel_cap(sc[c]));
            }
            prev = ci[r * SEL_K + best];
            res[2 * r] = prev;
            res[2 * r + 1] = __float_as_uint(__expf(sel_cap(sc[best])) / z);
        }
        __syncthreads();
    }
}

// x2[t] = [hidden[t], frnn] (8 行)
extern "C" __global__ void concat_frnn(const float* hidden, const float* frnn, float* x2) {
    PDL();
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 8 * 2 * D) return;
    int t = i / (2 * D), j = i % (2 * D);
    x2[i] = j < D ? hidden[(size_t)t * D + j] : frnn[j - D];
}

extern "C" __global__ void add_bias_rows(float* y, const float* b, int cols, int n) {
    PDL();
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += b[i % cols];
}

// DSpark の Markov ヘッドの1手の前半: raw = ctxm + J01 [state; w1[prev]] (prev は prevp[0])。グリッドは 96、256 スレッド。ワープが raw の 1 行を受け持つ
extern "C" __global__ void markov_raw(const float* ctxm, const float* j01, const bf16* w1, const float* state, const int* prevp, float* raw, const float* cum) {
    PDL();
    if (*cum < 0.f) return;
    __shared__ float in[512];
    int t = threadIdx.x, lane = t & 31, o = blockIdx.x * 8 + (t >> 5);
    in[t] = state[t];
    in[256 + t] = bf(w1[(size_t)*prevp * 256 + t]);
    __syncthreads();
    const float* j = j01 + (size_t)o * 512;
    float s = 0.f;
    #pragma unroll 4
    for (int k = lane; k < 512; k += 32) s += j[k] * in[k];
    s = warp_sum(s);
    if (lane == 0) raw[o] = s + ctxm[o];
}

// 後半: ゲートで state を更新し、latent = tanh(raw[512..768]) を lat に書く。1ブロック 256 スレッド
extern "C" __global__ void markov_step(const float* raw, float* state, float* lat, const float* cum) {
    PDL();
    if (*cum < 0.f) return;
    int t = threadIdx.x;
    float gate = 1.f / (1.f + expf(-raw[t]));
    state[t] = gate * state[t] + (1.f - gate) * tanhf(raw[256 + t]);
    lat[t] = tanhf(raw[512 + t]);
}

// Markov ヘッドの1手: lg = fold x (fold は FP8 の [n][256]、行のスケール sc)、logits = softcap(lg + fb + base) の、ブロックごとの
// (最大値, その位置, sum exp(logits - 最大値)) を part [ブロック][3] に書く (fold_fin がまとめる)。
// 1行を 4 レーン (64 列ずつ) で計算し、ワープは連続する 8 行を読む。グリッドは n/64、256 スレッド
extern "C" __global__ void fold_mv(const u8* __restrict__ w, const float* __restrict__ sc, const float* __restrict__ x, const float* fb, const float* base, int n, float* part, const float* cum) {
    PDL();
    if (*cum < 0.f) return;
    __shared__ float bv[8], bz[8];
    __shared__ int bi[8];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, q = lane & 3, r = (blockIdx.x * 8 + warp) * 8 + (lane >> 2);
    float s = 0.f;
    if (r < n) {
        const uint4* wr = (const uint4*)(w + (size_t)r * 256 + q * 64);
        const float4* xx = (const float4*)(x + q * 64);
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            uint4 v = __ldg(wr + i);
            unsigned u[4] = {v.x, v.y, v.z, v.w};
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                float4 a = xx[i * 4 + j];
                s += e4m3(u[j]) * a.x + e4m3(u[j] >> 8) * a.y + e4m3(u[j] >> 16) * a.z + e4m3(u[j] >> 24) * a.w;
            }
        }
    }
    s += __shfl_xor_sync(0xffffffffu, s, 1);
    s += __shfl_xor_sync(0xffffffffu, s, 2);
    float v = r < n && q == 0 ? 30.f * tanhf((s * sc[r] + fb[r] + base[r]) / 30.f) : -INFINITY;
    float m = v;
    int mi = r;
    for (int o = 16; o > 0; o >>= 1) {
        float v2 = __shfl_xor_sync(0xffffffffu, m, o);
        int i2 = __shfl_xor_sync(0xffffffffu, mi, o);
        if (v2 > m || (v2 == m && i2 < mi)) m = v2, mi = i2;
    }
    if (lane == 0) bv[warp] = m, bi[warp] = mi;
    __syncthreads();
    m = bv[0], mi = bi[0];
    for (int k = 1; k < 8; k++)
        if (bv[k] > m || (bv[k] == m && bi[k] < mi)) m = bv[k], mi = bi[k];
    float z = v == -INFINITY ? 0.f : expf(v - m);
    z = warp_sum(z);
    if (lane == 0) bz[warp] = z;
    __syncthreads();
    if (threadIdx.x == 0) {
        float zs = 0.f;
        for (int k = 0; k < 8; k++) zs += bz[k];
        part[blockIdx.x * 3] = m, part[blockIdx.x * 3 + 1] = __int_as_float(mi), part[blockIdx.x * 3 + 2] = zs;
    }
}

// fold_part の nb 個の結果をまとめ、最大の位置 (同じ値なら小さい位置) と sum exp(logits - 最大値) を書く。1ブロック 256 スレッド。
// cum は top-1 確率の積で、tau を下回るか last なら -1 にして、以降の行のカーネル (markov_raw, markov_step, fold_mv, fold_fin) を止める
extern "C" __global__ void fold_fin(const float* part, int nb, int* best, float* sumexp, float* cum, float tau, int last) {
    PDL();
    if (*cum < 0.f) return;
    float v = -INFINITY;
    int i = 0x7fffffff;
    for (int b = threadIdx.x; b < nb; b += blockDim.x) {
        float v2 = part[b * 3];
        int i2 = __float_as_int(part[b * 3 + 1]);
        if (v2 > v || (v2 == v && i2 < i)) v = v2, i = i2;
    }
    for (int o = 16; o > 0; o >>= 1) {
        float v2 = __shfl_xor_sync(0xffffffffu, v, o);
        int i2 = __shfl_xor_sync(0xffffffffu, i, o);
        if (v2 > v || (v2 == v && i2 < i)) v = v2, i = i2;
    }
    __shared__ float bv[8];
    __shared__ int bi[8];
    if ((threadIdx.x & 31) == 0) bv[threadIdx.x >> 5] = v, bi[threadIdx.x >> 5] = i;
    __syncthreads();
    v = bv[0], i = bi[0];
    for (int w = 1; w < 8; w++)
        if (bv[w] > v || (bv[w] == v && bi[w] < i)) v = bv[w], i = bi[w];
    float z = 0.f;
    for (int b = threadIdx.x; b < nb; b += blockDim.x) z += part[b * 3 + 2] * expf(part[b * 3] - v);
    z = block_sum(z);
    if (threadIdx.x == 0) {
        float c = *cum / fmaxf(z, 1.f);
        *best = i, *sumexp = z, *cum = c < tau || last ? -1.f : c;
    }
}

// ---- 生成時の 20〜23層 (MXFP8) の expert の VRAM キャッシュ ----
// よく選ばれる expert を VRAM の枠に置いておき、選ばれたら GPU で計算する (残りは CPU が同時に計算する)。
// 枠は1つの expert 分 [w13 | s13 | w2 | s2] で、枠 j は cache + j * XSLOT。slots は使う枠の番号を 8 ビットずつ並べたもの (最大 8 個)
#define XW13 (2 * FF * D)
#define XS13 (XW13 / 32)
#define XW2 (D * FF)
#define XSLOT (XW13 + XS13 + XW2 + XW2 / 32)

// MXFP8 の1行 (n 要素、32 要素ごとに UE8M0 の scale) と x の内積の部分和。レーンは 16 要素ずつ分担する
__device__ __forceinline__ float mx_row(const u8* w, const u8* s, const float* x, int n, int lane) {
    float acc = 0.f;
    for (int c = lane; c < n / 16; c += 32) {
        uint4 pk = __ldg((const uint4*)(w + c * 16));
        const float4* xx = (const float4*)(x + c * 16);
        unsigned u[4] = {pk.x, pk.y, pk.z, pk.w};
        float b = 0.f;
        #pragma unroll
        for (int q = 0; q < 4; q++) {
            float4 v = xx[q];
            b += e4m3(u[q]) * v.x + e4m3(u[q] >> 8) * v.y + e4m3(u[q] >> 16) * v.z + e4m3(u[q] >> 24) * v.w;
        }
        acc += b * __uint_as_float((unsigned)s[c / 2] << 23);
    }
    return acc;
}

// 枠の expert の gate と up に SITU をかけ、act [n][FF] に書く。使う枠の数 n、枠の番号 (8 ビットずつ)、重みは route にある
// (route: n u32、+8 に slots u64、+16 に重み f32 x 8。CPU が主記憶に書き、wait_host が VRAM に写したもの)。1ワープが j 番目の expert の行 2i (gate) と 2i+1 (up) を受け持つ
extern "C" __global__ void moe_up_mx(const u8* cache, const u8* route, const float* x, float* act) {
    PDL();
    int gw = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    int n = *(const int*)route;
    if (gw >= n * FF) return;
    unsigned long long slots = *(const unsigned long long*)(route + 8);
    int j = gw / FF, i = gw % FF;
    const u8* w13 = cache + (size_t)((slots >> (8 * j)) & 255) * XSLOT;
    const u8* s13 = w13 + XW13;
    size_t row = 2 * (size_t)i;
    float g = warp_sum(mx_row(w13 + row * D, s13 + row * (D / 32), x, D, lane));
    float u = warp_sum(mx_row(w13 + (row + 1) * D, s13 + (row + 1) * (D / 32), x, D, lane));
    if (lane == 0) act[gw] = situ(g, u);
}

// 枠の expert の down 射影の、重みつきの和。1ワープが出力の1行を受け持つ
extern "C" __global__ void moe_down_mx(const u8* cache, const u8* route, const float* act, float* y) {
    PDL();
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (row >= D) return;
    int n = *(const int*)route;
    unsigned long long slots = *(const unsigned long long*)(route + 8);
    float acc = 0.f;
    for (int j = 0; j < n; j++) {
        const u8* w2 = cache + (size_t)((slots >> (8 * j)) & 255) * XSLOT + XW13 + XS13;
        const u8* s2 = w2 + XW2;
        acc += mx_row(w2 + (size_t)row * FF, s2 + (size_t)row * (FF / 32), act + j * FF, FF, lane) * ((const float*)(route + 16))[j];
    }
    acc = warp_sum(acc);
    if (lane == 0) y[row] = acc;
}

// (2 <= T <= 8、検証) MXFP8 の1行と cnt 本の入力 xp[t] の内積の部分和を acc[t] に足す。レーンは 16 要素ずつ分担し、重みは1回だけ読む
__device__ __forceinline__ void mx_row_t(const u8* w, const u8* s, const float* const* xp, int cnt, int n, int lane, float* acc) {
    for (int c = lane; c < n / 16; c += 32) {
        uint4 pk = __ldg((const uint4*)(w + c * 16));
        float sc = __uint_as_float((unsigned)s[c / 2] << 23);
        unsigned u[4] = {pk.x, pk.y, pk.z, pk.w};
        float wf[16];
        #pragma unroll
        for (int q = 0; q < 4; q++) wf[q * 4] = e4m3(u[q]), wf[q * 4 + 1] = e4m3(u[q] >> 8), wf[q * 4 + 2] = e4m3(u[q] >> 16), wf[q * 4 + 3] = e4m3(u[q] >> 24);
        #pragma unroll
        for (int t = 0; t < 8; t++) {
            if (t >= cnt) break;
            const float4* xx = (const float4*)(xp[t] + c * 16);
            float b = 0.f;
            #pragma unroll
            for (int q = 0; q < 4; q++) {
                float4 v = xx[q];
                b += wf[q * 4] * v.x + wf[q * 4 + 1] * v.y + wf[q * 4 + 2] * v.z + wf[q * 4 + 3] * v.w;
            }
            acc[t] += b * sc;
        }
    }
}

// (検証) 枠にある expert の gate と up に SITU をかける。off[u]..off[u+1] が u 番目の expert の割り当て (order)、off[65 + u] がその枠。
// 1ワープが1つの expert の行 2i (gate) と 2i+1 (up) を、その expert を選んだ全トークンについて計算する
extern "C" __global__ void moe_up_mx_g(const u8* cache, const int* order, const int* off, const float* x, float* act) {
    PDL();
    int gw = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    int u = gw / FF, i = gw % FF;
    if (u >= 64) return;
    int slot = off[65 + u];
    if (slot < 0) return;
    int beg = off[u], cnt = off[u + 1] - beg, as[8];
    const float* xp[8];
    #pragma unroll
    for (int c = 0; c < 8; c++) {
        as[c] = c < cnt ? order[beg + c] : 0;
        xp[c] = x + (size_t)(as[c] / TOPK) * D;
    }
    const u8* w13 = cache + (size_t)slot * XSLOT;
    const u8* s13 = w13 + XW13;
    size_t row = 2 * (size_t)i;
    float g[8] = {}, up[8] = {};
    mx_row_t(w13 + row * D, s13 + row * (D / 32), xp, cnt, D, lane, g);
    mx_row_t(w13 + (row + 1) * D, s13 + (row + 1) * (D / 32), xp, cnt, D, lane, up);
    #pragma unroll
    for (int c = 0; c < 8; c++) {
        if (c >= cnt) break;
        float gv = warp_sum(g[c]), uv = warp_sum(up[c]);
        if (lane == 0) act[(size_t)as[c] * FF + i] = situ(gv, uv);
    }
}

// (検証) 枠にある expert の down 射影を yd [T * 8][D] に書く (重みは moe_sum が掛ける)。1ワープが1つの expert の1行を受け持つ
extern "C" __global__ void moe_down_mx_g(const u8* cache, const int* order, const int* off, const float* act, float* yd) {
    PDL();
    int gw = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    int u = gw / D, row = gw % D;
    if (u >= 64) return;
    int slot = off[65 + u];
    if (slot < 0) return;
    int beg = off[u], cnt = off[u + 1] - beg, as[8];
    const float* xp[8];
    #pragma unroll
    for (int c = 0; c < 8; c++) {
        as[c] = c < cnt ? order[beg + c] : 0;
        xp[c] = act + (size_t)as[c] * FF;
    }
    const u8* w2 = cache + (size_t)slot * XSLOT + XW13 + XS13;
    const u8* s2 = w2 + XW2;
    float acc[8] = {};
    mx_row_t(w2 + (size_t)row * FF, s2 + (size_t)row * (FF / 32), xp, cnt, FF, lane, acc);
    #pragma unroll
    for (int c = 0; c < 8; c++) {
        if (c >= cnt) break;
        float v = warp_sum(acc[c]);
        if (lane == 0) yd[(size_t)as[c] * D + row] = v;
    }
}

// ---- 生成時の CPU との受け渡し ----
// 20〜23層の MoE は、1トークン分の CUDA Graph の中で CPU と受け渡す。場所は GPU から直接読み書きできる主記憶で、
// 旗 (u32) で待ち合わせる。旗は書いた側が 1 にし、待っていた側が 0 に戻す。主記憶の値はキャッシュを通さずに読む

// x [D] を主記憶の out に写し、旗を立てる。1 ブロック
extern "C" __global__ void to_host(const float* x, float* out, unsigned* flag) {
    PDL();
    for (int i = threadIdx.x; i < D; i += blockDim.x) out[i] = x[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) *(volatile unsigned*)flag = 1;
}

// 旗が立つまで待ち、0 に戻す。n (<= 32) が 0 でなければ、続けて主記憶の src から u32 を n 個 dst (VRAM) に写す。1 ワープ
// (主記憶を多くのスレッドが直接読むと、PCIe の小さい読み出しが大量に出て遅い)
extern "C" __global__ void wait_host(unsigned* flag, const unsigned* src, unsigned* dst, int n) {
    PDL();
    if (threadIdx.x == 0) {
        while (*(volatile unsigned*)flag == 0) __nanosleep(200);
        *(volatile unsigned*)flag = 0;
        __threadfence_system();
    }
    __syncwarp();
    if (threadIdx.x < n) dst[threadIdx.x] = __ldcv(src + threadIdx.x);
}

// out = a + 主記憶の b
extern "C" __global__ void add_host(const float* a, const float* b, float* out) {
    PDL();
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < D) out[i] = a[i] + __ldcv(b + i);
}

// (生成、主記憶に KV がある global 層) 注意は CPU で計算する。[q 3072, r 384, sink 24] を主記憶の out に写し、旗を立てる。1 ブロック
extern "C" __global__ void attn_to_host(const float* qx, float* out, unsigned* flag) {
    PDL();
    for (int i = threadIdx.x; i < R_OFF + 384; i += blockDim.x) out[i] = qx[i];
    if (threadIdx.x < 24) out[R_OFF + 384 + threadIdx.x] = qx[SINK_OFF + threadIdx.x];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) *(volatile unsigned*)flag = 1;
}

// QSA 有効時の主記憶 KV 注意用: q, r, sink に加えて、予算超えなら選択ブロック sel[0..k_blk] も主記憶へ渡す
extern "C" __global__ void attn_to_host_qsa(const float* qx, float* out, unsigned* flag, const int* sel, int k_blk, const int* posp, int* nsel_out, int* sel_out) {
    PDL();
    for (int i = threadIdx.x; i < R_OFF + 384; i += blockDim.x) out[i] = qx[i];
    if (threadIdx.x < 24) out[R_OFF + 384 + threadIdx.x] = qx[SINK_OFF + threadIdx.x];
    int n_full = (*posp + 1) >> 2;
    if (n_full > k_blk) {
        for (int i = threadIdx.x; i < k_blk; i += blockDim.x) sel_out[i] = sel[i];
        if (threadIdx.x == 0) *nsel_out = k_blk;
    } else {
        if (threadIdx.x == 0) *nsel_out = 0;
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) *(volatile unsigned*)flag = 1;
}

// CPU が主記憶に書いた注意の結果 ho [3072] に出力ゲートをかけて out に書く。12 ブロック
extern "C" __global__ void attn_from_host(const float* qx, const float* ho, float* out) {
    PDL();
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    out[i] = __ldcv(ho + i) * sigmoidf(qx[GATE_OFF + i]);
}

// (2 <= T <= 8 用) ctrl_down と ctrl_up の、T トークンをまとめて計算する版。control j の入力は cur + j * cs (cs = 0 なら共通)、
// メッセージは msg + j * T * D、出力は out + j * T * D で、どれも [T][D]。g は [j][T][64]。重みは1回読んで T 本と積和する

// g[j][t][r] = down_j[r] . rmsnorm([cur_j[t], msg_j[t]]) (r < 64)。グリッドは (16, n)、256 スレッド。ブロックは 4 行を受け持ち、
// ワープ 2r が行 r の入力側、2r+1 がメッセージ側を計算する
extern "C" __global__ void ctrl_down_t(const float* cur, int cs, const float* msg, const bf16* w0, const bf16* w1, const bf16* w2, float* g, int T) {
    PDL();
    __shared__ float kc[8], part[8][8], hs[4][8];
    int jc = blockIdx.y, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    cur += (size_t)jc * cs;
    msg += (size_t)jc * T * D;
    const bf16* w = jc == 0 ? w0 : jc == 1 ? w1 : w2;
    // 正規化の係数: cur と msg を繋いだ 2D の二乗和を1回の走査で求める
    float ss[8] = {};
    for (int i = threadIdx.x; i < D; i += blockDim.x)
        #pragma unroll
        for (int t = 0; t < 8; t++)
            if (t < T) {
                float a = cur[(size_t)t * D + i], b = msg[(size_t)t * D + i];
                ss[t] += a * a + b * b;
            }
    #pragma unroll
    for (int q = 0; q < 8; q++) {
        float v = warp_sum(ss[q]);
        if (lane == 0) part[warp][q] = v;
    }
    __syncthreads();
    if (threadIdx.x < T) {
        float v = 0.f;
        for (int w = 0; w < 8; w++) v += part[w][threadIdx.x];
        kc[threadIdx.x] = CTRL_SCALE * rsqrtf(v / (2 * D) + 1e-6f);
    }
    __syncthreads();
    int row = blockIdx.x * 4 + (warp >> 1), h = warp & 1;
    const uint4* wr = (const uint4*)(w + (size_t)row * 2 * D + h * D);
    const float* xs = h ? msg : cur;
    float acc[8] = {};
    for (int i = lane; i < D / 8; i += 32) {
        uint4 v = __ldg(wr + i);
        float wf[8] = {bf(v.x & 0xffffu), bf(v.x >> 16), bf(v.y & 0xffffu), bf(v.y >> 16), bf(v.z & 0xffffu), bf(v.z >> 16), bf(v.w & 0xffffu), bf(v.w >> 16)};
        #pragma unroll
        for (int t = 0; t < 8; t++) {
            if (t >= T) break;
            const float4* xx = (const float4*)(xs + (size_t)t * D + i * 8);
            float4 a = xx[0], b = xx[1];
            float k = kc[t];
            acc[t] += k * (wf[0] * a.x + wf[1] * a.y + wf[2] * a.z + wf[3] * a.w + wf[4] * b.x + wf[5] * b.y + wf[6] * b.z + wf[7] * b.w);
        }
    }
    #pragma unroll
    for (int t = 0; t < 8; t++) {
        if (t >= T) break;
        acc[t] = warp_sum(acc[t]);
        if (h && lane == 0) hs[warp >> 1][t] = acc[t];
    }
    __syncthreads();
    #pragma unroll
    for (int t = 0; t < 8; t++)
        if (!h && lane == 0 && t < T) g[((size_t)jc * T + t) * 64 + row] = acc[t] + hs[warp >> 1][t];
}

// 1ワープが要素 i について、control j の gain と forget をレーン 8j..8j+7 で、トークンごとに求めて out_j[t][i] を書く。
// 重みの行は1回だけ読む。入力を読んでから書くので、out が cur と重なってよい
extern "C" __global__ void ctrl_up_t(const float* cur, int cs, float* out, const float* msg, const bf16* w0, const bf16* w1, const bf16* w2, const float* g, int n, int T) {
    PDL();
    int i = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31, jc = lane >> 3, l8 = lane & 7;
    if (i >= D) return;
    const bf16* w = jc == 0 ? w0 : jc == 1 ? w1 : w2;
    float wf[2][8] = {};
    if (jc < n)
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            uint4 u = __ldg((const uint4*)(w + (size_t)(h * D + i) * 64) + l8);
            float f[8] = {bf(u.x & 0xffffu), bf(u.x >> 16), bf(u.y & 0xffffu), bf(u.y >> 16), bf(u.z & 0xffffu), bf(u.z >> 16), bf(u.w & 0xffffu), bf(u.w >> 16)};
            #pragma unroll
            for (int e = 0; e < 8; e++) wf[h][e] = f[e];
        }
    for (int t = 0; t < T; t++) {
        float c = jc < n ? cur[(size_t)jc * cs + (size_t)t * D + i] : 0.f, s[2];
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            float v = 0.f;
            if (jc < n) {
                const float4* gg = (const float4*)(g + ((size_t)jc * T + t) * 64) + l8 * 2;
                float4 a = gg[0], b = gg[1];
                v = wf[h][0] * a.x + wf[h][1] * a.y + wf[h][2] * a.z + wf[h][3] * a.w + wf[h][4] * b.x + wf[h][5] * b.y + wf[h][6] * b.z + wf[h][7] * b.w;
            }
            for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            s[h] = v;
        }
        __syncwarp();
        if (l8 == 0 && jc < n) out[((size_t)jc * T + t) * D + i] = c - tanhf(s[1]) * c + tanhf(s[0]) * msg[((size_t)jc * T + t) * D + i];
    }
}

// ---- control (T = 1 用) ----
// norm2、down の行列×ベクトル、gf の行列×ベクトル、control の4カーネルを2つにまとめ、さらに n (<= 3) 本の control を1回の起動で計算する。
// control j の入力は cur + j * cs (cs = 0 なら共通)、メッセージは msg + j * D、出力は out + j * D。足す順はまとめる前と同じ

// g[j][r] = down_j[r] . rmsnorm([cur_j, msg_j]) (r < 64)。グリッドは (8, n)、256 スレッド。cur と msg をまとめて正規化する
extern "C" __global__ void ctrl_down(const float* cur, int cs, const float* msg, const bf16* w0, const bf16* w1, const bf16* w2, float* g,
                                     const float* cur_rms, const float* msg_rms) {
    PDL();
    __shared__ float part[8], k;
    int jc = blockIdx.y, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    cur += jc * cs;
    msg += jc * D;
    g += jc * 64;
    const bf16* w = jc == 0 ? w0 : jc == 1 ? w1 : w2;
    // cur と msg を繋いだ 2D の二乗和。mix が書いた個別の rms は使わない。8 ワープで D を分ける
    float ss = 0.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) ss += cur[i] * cur[i] + msg[i] * msg[i];
    ss = warp_sum(ss);
    if (lane == 0) part[warp] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
        float v = 0.f;
        for (int w = 0; w < 8; w++) v += part[w];
        k = rsqrtf(v / (2 * D) + 1e-6f);
    }
    __syncthreads();
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (row >= 64) return;
    const uint4* wr = (const uint4*)(w + (size_t)row * 2 * D);
    float s = 0.f;
    #pragma unroll
    for (int i = lane; i < 2 * D / 8; i += 32) {
        uint4 v = __ldg(wr + i);
        int h = i >= D / 8;
        const float* xs = (h ? msg : cur) + (i * 8 - h * D);
        float4 a0 = ((const float4*)xs)[0], b0 = ((const float4*)xs)[1];
        float4 a = make_float4(a0.x * k, a0.y * k, a0.z * k, a0.w * k), b = make_float4(b0.x * k, b0.y * k, b0.z * k, b0.w * k);
        s += bf(v.x & 0xffffu) * a.x + bf(v.x >> 16) * a.y + bf(v.y & 0xffffu) * a.z + bf(v.y >> 16) * a.w;
        s += bf(v.z & 0xffffu) * b.x + bf(v.z >> 16) * b.y + bf(v.w & 0xffffu) * b.z + bf(v.w >> 16) * b.w;
    }
    s = warp_sum(s);
    if (lane == 0) g[row] = s;
}

// 1ワープが要素 i について、control j の gain (gf_j の行 i) と forget (行 D + i) をレーン 8j..8j+7 で求め、out_j[i] を書く。gf は [2D][64]。
// 8 レーンで足す順は、1ワープで足していたとき (ほかのレーンは 0) と同じ。入力を全部読んでから書くので、out が cur と重なってよい
extern "C" __global__ void ctrl_up(const float* cur, int cs, float* out, const float* msg, const bf16* w0, const bf16* w1, const bf16* w2, const float* g, int n) {
    PDL();
    int i = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31, jc = lane >> 3, l8 = lane & 7;
    if (i >= D) return;
    float c = jc < n ? cur[jc * cs + i] : 0.f;
    const bf16* w = jc == 0 ? w0 : jc == 1 ? w1 : w2;
    float s[2];
    for (int h = 0; h < 2; h++) {
        float v = 0.f;
        if (jc < n) {
            uint4 u = __ldg((const uint4*)(w + (size_t)(h * D + i) * 64) + l8);
            float4 a = ((const float4*)(g + jc * 64))[l8 * 2], b = ((const float4*)(g + jc * 64))[l8 * 2 + 1];
            v += bf(u.x & 0xffffu) * a.x + bf(u.x >> 16) * a.y + bf(u.y & 0xffffu) * a.z + bf(u.y >> 16) * a.w;
            v += bf(u.z & 0xffffu) * b.x + bf(u.z >> 16) * b.y + bf(u.w & 0xffffu) * b.z + bf(u.w >> 16) * b.w;
        }
        for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        s[h] = v;
    }
    if (l8 == 0 && jc < n) out[jc * D + i] = c - tanhf(s[1]) * c + tanhf(s[0]) * msg[jc * D + i];
}

// ---- control の Q8 版 (GGUF。重みは行ごとに Q8: [rows] の f32 スケールのあとに int8 [rows][cols]) ----
// down は [64][2D]、gf は [2D][64]。正規化の係数は mix が書いた cur と msg の RMS の逆数から求めるので、入力をもう一度走査しない。
// ctrl_up_q8 / ctrl_up_q8_t は、最後に終わったブロックが出力の rmsnorm (重み nw、control j で wstride ずれる) までかける。
// part は [ブロック][3 * SPEC_T] の二乗和の部分和 (足す順を固定する)、done は使い終わると 0 に戻す

// int8 16 個を f32 にする
__device__ __forceinline__ void q8unpack16(uint4 v, float f[16]) {
    unsigned w[4] = {v.x ^ 0x80808080u, v.y ^ 0x80808080u, v.z ^ 0x80808080u, v.w ^ 0x80808080u};
    #pragma unroll
    for (int j = 0; j < 16; j++) f[j] = q8f(w[j >> 2], j & 3);
}

// (T = 1) g[j][r] = k_j * down_j[r] . [cur_j, msg_j]。グリッドは (32, n)、128 スレッド。ブロックは 2 行で、ワープ 2r が行 r の入力側、2r+1 がメッセージ側
extern "C" __global__ void __launch_bounds__(128) ctrl_down_q8(const float* __restrict__ cur, int cs, const float* __restrict__ msg, const float* w0, const float* w1, const float* w2,
                                                                 float* __restrict__ g, const float* __restrict__ cur_rms, const float* __restrict__ msg_rms) {
    __shared__ float hs[2];
    int jc = blockIdx.y, lane = threadIdx.x & 31, warp = threadIdx.x >> 5, h = warp & 1, row = blockIdx.x * 2 + (warp >> 1);
    const float* w = jc == 0 ? w0 : jc == 1 ? w1 : w2;
    const uint4* wr = q8row(w, 64, 2 * D, row) + h * (D / 16);
    uint4 wv[(D / 16 + 31) / 32];
    #pragma unroll
    for (int u = 0; u < (D / 16 + 31) / 32; u++)
        if (lane + u * 32 < D / 16) wv[u] = __ldg(wr + lane + u * 32);
    PDL();
    const float* xs = h ? msg + jc * D : cur + jc * cs;
    float s = 0.f;
    #pragma unroll
    for (int u = 0; u < (D / 16 + 31) / 32; u++)
        if (lane + u * 32 < D / 16) s += q8dot16(wv[u], (const float4*)(xs + (lane + u * 32) * 16));
    s = warp_sum(s);
    if (h && lane == 0) hs[warp >> 1] = s;
    __syncthreads();
    if (!h && lane == 0) {
        float ic = cur_rms[cs ? jc : 0], im = msg_rms[jc];
        float k = CTRL_SCALE * rsqrtf(0.5f * (1.f / (ic * ic) + 1.f / (im * im)));
        g[jc * 64 + row] = (s + hs[warp >> 1]) * (k * w[row]);
    }
}

// (2 <= T <= 8) ctrl_down_q8 のテンソルコア版。グリッドは (4 * 6 = 24, n)、128 スレッド (4 ワープ)。
// 行 64 を 16 行 x 4 タイル、K 4608 (cur 2304 + msg 2304) を 768 列 x 6 分割にし、各ブロックは 4 ワープ x 3 反復の mma_f16 で
// 部分和を gp[((jc * 6 + ks) * T + t) * 64 + row] に書く (k * w[row] を掛けた状態で書く。ctrl_up_q8_t が 6 個を合算する)
extern "C" __global__ void __launch_bounds__(128) ctrl_down_q8_t(const float* __restrict__ cur, int cs, const float* __restrict__ msg, const float* w0, const float* w1, const float* w2,
                                                                   float* __restrict__ gp, const float* __restrict__ cur_rms, const float* __restrict__ msg_rms, int T) {
    __shared__ float red[3][32][4];
    int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5, g = lane >> 2, q = lane & 3;
    int jc = blockIdx.y, r0 = (blockIdx.x & 3) * 16, ks = blockIdx.x >> 2;
    const float* w = jc == 0 ? w0 : jc == 1 ? w1 : w2;
    const u8* wq = (const u8*)(w + 64);
    for (int i = tid; i < 16 * 768 / 128; i += 128) {
        int r = i / 6, c = (i % 6) * 128;
        asm volatile("prefetch.global.L2 [%0];" :: "l"(wq + (size_t)(r0 + r) * (2 * D) + ks * 768 + c));
    }
    PDL();
    const u8* wr0 = wq + (size_t)(r0 + g) * (2 * D) + ks * 768 + 16 * q;
    const u8* wr1 = wq + (size_t)(r0 + g + 8) * (2 * D) + ks * 768 + 16 * q;
    bool tok = g < T;
    const float* xb = ks < 3 ? (cur + (size_t)jc * cs + ks * 768) : (msg + (size_t)jc * T * D + (ks - 3) * 768);
    const float* xr = xb + (size_t)(tok ? g : 0) * D + 16 * q;
    float c[4] = {};
    for (int k = wp * 64; k < 768; k += 256) {
        uint4 a0 = __ldg((const uint4*)(wr0 + k));
        uint4 a1 = __ldg((const uint4*)(wr1 + k));
        #pragma unroll
        for (int s = 0; s < 4; s++) {
            float4 v = tok ? __ldg((const float4*)(xr + k) + s) : make_float4(0.f, 0.f, 0.f, 0.f);
            unsigned b0 = h2pack(v.x, v.y), b1 = h2pack(v.z, v.w);
            unsigned u0 = (&a0.x)[s], u1 = (&a1.x)[s];
            unsigned A[4] = {cvt8x2<true>(u0, 0), cvt8x2<true>(u1, 0), cvt8x2<true>(u0, 1), cvt8x2<true>(u1, 1)};
            mma_f16(c, A, b0, b1);
        }
    }
    if (wp) {
        #pragma unroll
        for (int i = 0; i < 4; i++) red[wp - 1][lane][i] = c[i];
    }
    __syncthreads();
    if (wp) return;
    #pragma unroll
    for (int i = 0; i < 2; i++) {
        int r = r0 + g + 8 * i;
        float sw = w[r];
        #pragma unroll
        for (int j = 0; j < 2; j++) {
            int tt = 2 * q + j;
            if (tt >= T) continue;
            float v = c[2 * i + j];
            #pragma unroll
            for (int m = 0; m < 3; m++) v += red[m][lane][2 * i + j];
            float ic = cur_rms[(cs ? jc * T : 0) + tt], im = msg_rms[jc * T + tt];
            float kf = CTRL_SCALE * rsqrtf(0.5f * (1.f / (ic * ic) + 1.f / (im * im)));
            gp[((size_t)(jc * 6 + ks) * T + tt) * 64 + r] = v * (kf * sw);
        }
    }
}

// ctrl_up_q8 / ctrl_up_q8_t の最後: 各ブロックの二乗和の部分和 ss (ワープ w のレーン 8j が行 j の分を持つ) を part に書き、
// 最後に終わったブロックなら true を返して inv[r] (r < nr) に RMS の逆数を置く
__device__ __forceinline__ bool ctrl_last(const float* ss, int nr, int T, float* part, unsigned* done, float* inv) {
    __shared__ float red[8][3 * 8];
    __shared__ bool last;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if ((lane & 7) == 0 && (lane >> 3) * T < nr)
        for (int t = 0; t < T; t++) red[warp][(lane >> 3) * T + t] = ss[t];
    __syncthreads();
    if (tid < nr) {
        float v = 0.f;
        for (int w = 0; w < 8; w++) v += red[w][tid];
        part[blockIdx.x * (3 * 8) + tid] = v;
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) last = atomicAdd(done, 1u) == gridDim.x - 1;
    __syncthreads();
    if (!last) return false;
    __threadfence();
    if (tid < nr) { // グリッドは D / 64 ブロック。部分和をまとめて読んでから順に足す
        float p[D / 64], v = 0.f;
        #pragma unroll
        for (int b = 0; b < D / 64; b++) p[b] = __ldcg(part + b * (3 * 8) + tid);
        #pragma unroll
        for (int b = 0; b < D / 64; b++) v += p[b];
        inv[tid] = rsqrtf(v / D + 1e-6f);
    }
    if (tid == 0) *done = 0;
    __syncthreads();
    return true;
}

// (256 スレッド) 行 y [D] (ほかのブロックが書いたもの) に k と重み w をかける。先にまとめて読む
__device__ __forceinline__ void ctrl_norm_row(float* y, float k, const float* __restrict__ w) {
    constexpr int U = (D + 255) / 256;
    int tid = threadIdx.x;
    float v[U];
    #pragma unroll
    for (int u = 0; u < U; u++)
        if (tid + u * 256 < D) v[u] = __ldcg(y + tid + u * 256);
    #pragma unroll
    for (int u = 0; u < U; u++)
        if (tid + u * 256 < D) y[tid + u * 256] = v[u] * k * w[tid + u * 256];
}

// (T = 1) ctrl_up の Q8 版。グリッドは D / 64 = 36、256 スレッド。ワープは要素 i を 8 回受け持ち、control j をレーン 8j..8j+7 で求める。
// 続けて rmsnorm をかける。qmode: 0=なし、1=GGUF (quant_q8 perm=0)、2=SQ-10 (per-64 pq16 + float2 {sc, qsum})
extern "C" __global__ void __launch_bounds__(256) ctrl_up_q8(const float* cur, int cs, float* out, const float* __restrict__ msg, const float* w0, const float* w1, const float* w2,
                                                               const float* __restrict__ g, int n, const float* __restrict__ nw, int wstride, float* part, unsigned* done,
                                                               signed char* __restrict__ xq, float* __restrict__ xs, int qmode) {
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, jc = lane >> 3, l8 = lane & 7;
    bool on = jc < n;
    const float* w = jc == 0 ? w0 : jc == 1 ? w1 : w2;
    uint2 wu[8][2];
    float sw[8][2];
    #pragma unroll
    for (int it = 0; it < 8; it++) {
        int i = blockIdx.x * 64 + it * 8 + warp;
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            wu[it][h] = on ? __ldg((const uint2*)((const u8*)(w + 2 * D) + (size_t)(h * D + i) * 64) + l8) : make_uint2(0, 0);
            sw[it][h] = on ? __ldg(w + h * D + i) : 0.f;
        }
    }
    PDL();
    float gv[8] = {};
    if (on) {
        float4 a = ((const float4*)(g + jc * 64))[l8 * 2], b = ((const float4*)(g + jc * 64))[l8 * 2 + 1];
        gv[0] = a.x, gv[1] = a.y, gv[2] = a.z, gv[3] = a.w, gv[4] = b.x, gv[5] = b.y, gv[6] = b.z, gv[7] = b.w;
    }
    // 入力を先に全部読む (共通の入力 cs = 0 では、jc = 0 の出力が cur に重なる。書く前に読み終える)
    float cv[8], mv[8];
    #pragma unroll
    for (int it = 0; it < 8; it++) {
        int i = blockIdx.x * 64 + it * 8 + warp;
        cv[it] = on && l8 == 0 ? cur[jc * cs + i] : 0.f;
        mv[it] = on && l8 == 0 ? msg[jc * D + i] : 0.f;
    }
    __syncwarp();
    float ss = 0.f;
    #pragma unroll
    for (int it = 0; it < 8; it++) {
        int i = blockIdx.x * 64 + it * 8 + warp;
        float s[2];
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            unsigned a = wu[it][h].x ^ 0x80808080u, b = wu[it][h].y ^ 0x80808080u;
            float v = q8f(a, 0) * gv[0] + q8f(a, 1) * gv[1] + q8f(a, 2) * gv[2] + q8f(a, 3) * gv[3] + q8f(b, 0) * gv[4] + q8f(b, 1) * gv[5] + q8f(b, 2) * gv[6] + q8f(b, 3) * gv[7];
            for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            s[h] = v * sw[it][h];
        }
        if (on && l8 == 0) {
            float c = cv[it], yv = c - tanhf(s[1]) * c + tanhf(s[0]) * mv[it];
            out[jc * D + i] = yv;
            ss += yv * yv;
        }
    }
    __shared__ float inv[3];
    if (!ctrl_last(&ss, n, 1, part, done, inv)) return;
    if (!qmode) {
        for (int j = 0; j < n; j++) ctrl_norm_row(out + j * D, inv[j], nw + j * wstride);
        return;
    }
    #pragma unroll
    for (int gq = warp; gq < D / 64; gq += 8) {
        int i0 = gq * 64 + lane, i1 = i0 + 32;
        float v0 = __ldcg(out + i0) * inv[0] * nw[i0], v1 = __ldcg(out + i1) * inv[0] * nw[i1];
        out[i0] = v0, out[i1] = v1;
        float mx = warp_max(fmaxf(fabsf(v0), fabsf(v1)));
        if (qmode == 1) {
            float sc = mx > 0.f ? mx / 127.f : 1.f;
            xq[i0] = (signed char)__float2int_rn(v0 / sc), xq[i1] = (signed char)__float2int_rn(v1 / sc);
            if (lane == 0) xs[gq] = sc;
        } else {
            float sc = mx > 1e-30f ? mx * (1.f / 127.f) : 0.f;
            float inv8 = mx > 1e-30f ? 127.f / mx : 0.f;
            int q0 = max(-127, min(127, __float2int_rn(v0 * inv8)));
            int q1 = max(-127, min(127, __float2int_rn(v1 * inv8)));
            int qsum = q0 + q1;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, o);
            auto pack_half = [&](int q, int blk_base) {
                unsigned b0 = (unsigned)q & 0xffu;
                unsigned b1 = __shfl_xor_sync(0xffffffffu, b0, 4);
                unsigned p2 = b0 | (b1 << 8);
                unsigned p2_hi = __shfl_xor_sync(0xffffffffu, p2, 8);
                if ((lane & 15) < 4) ((unsigned*)xq)[gq * 16 + (blk_base + (lane >> 4)) * 4 + (lane & 3)] = p2 | (p2_hi << 16);
            };
            pack_half(q0, 0);
            pack_half(q1, 2);
            if (lane == 0) ((float2*)xs)[gq] = make_float2(sc, (float)qsum);
        }
    }
}

// (2 <= T <= 8) ctrl_up_q8 のテンソルコア版。グリッドは D / 64 = 36、128 スレッド (4 ワープ)。
// 各ワープは 16 要素を受け持ち、gain/forget (各 16x64 の Q8) と 6 分割部分和 gp を合算した g [T][64] を mma_f16 で掛ける。
// 共通入力 (cs == 0) では全トークンの cur を先に読んでから out に書く。各ブロックは二乗和の部分和を part [block][3 * 8] に書き、
// 続く ctrl_norm_t (グリッド n * T 並列) が 1 パスで rmsnorm をかける
extern "C" __global__ void __launch_bounds__(128) ctrl_up_q8_t(const float* cur, int cs, float* out, const float* __restrict__ msg, const float* w0, const float* w1, const float* w2,
                                                                 const float* __restrict__ gp, int n, int T, float* part) {
    __shared__ unsigned gs[3][8][32];
    __shared__ float red[4][3 * 8];
    int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
    int r0 = blockIdx.x * 64 + wp * 16;
    PDL();
    // 6 分割の部分和を合算して f16x2 にして共有メモリに置く (全制御 n 本分)
    for (int idx = tid; idx < n * T * 32; idx += 128) {
        int jc = idx / (T * 32), rem = idx % (T * 32), t = rem >> 5, c2 = rem & 31;
        float s0 = 0.f, s1 = 0.f;
        #pragma unroll
        for (int ks = 0; ks < 6; ks++) {
            float2 v = ((const float2*)(gp + ((size_t)(jc * 6 + ks) * T + t) * 64))[c2];
            s0 += v.x, s1 += v.y;
        }
        gs[jc][t][c2] = h2pack(s0, s1);
    }
    // 共通入力 (cs == 0) では、jc = 0 が cur を上書きする前に読む
    float csh[2][2] = {};
    if (cs == 0) {
        #pragma unroll
        for (int i = 0; i < 2; i++)
            #pragma unroll
            for (int j = 0; j < 2; j++) {
                int tt = 2 * q + j;
                if (tt < T) csh[i][j] = cur[(size_t)tt * D + r0 + g + 8 * i];
            }
    }
    __syncthreads();
    bool tok = g < T;
    for (int jc = 0; jc < n; jc++) {
        const float* w = jc == 0 ? w0 : jc == 1 ? w1 : w2;
        const u8* wq = (const u8*)(w + 2 * D);
        uint4 ag0 = __ldg((const uint4*)(wq + (size_t)(r0 + g) * 64 + 16 * q));
        uint4 ag1 = __ldg((const uint4*)(wq + (size_t)(r0 + g + 8) * 64 + 16 * q));
        uint4 af0 = __ldg((const uint4*)(wq + (size_t)(D + r0 + g) * 64 + 16 * q));
        uint4 af1 = __ldg((const uint4*)(wq + (size_t)(D + r0 + g + 8) * 64 + 16 * q));
        float cg[4] = {}, cf[4] = {};
        #pragma unroll
        for (int s = 0; s < 4; s++) {
            unsigned b0 = tok ? gs[jc][g][8 * q + 2 * s] : 0u;
            unsigned b1 = tok ? gs[jc][g][8 * q + 2 * s + 1] : 0u;
            unsigned ug0 = (&ag0.x)[s], ug1 = (&ag1.x)[s], uf0 = (&af0.x)[s], uf1 = (&af1.x)[s];
            unsigned Ag[4] = {cvt8x2<true>(ug0, 0), cvt8x2<true>(ug1, 0), cvt8x2<true>(ug0, 1), cvt8x2<true>(ug1, 1)};
            unsigned Af[4] = {cvt8x2<true>(uf0, 0), cvt8x2<true>(uf1, 0), cvt8x2<true>(uf0, 1), cvt8x2<true>(uf1, 1)};
            mma_f16(cg, Ag, b0, b1);
            mma_f16(cf, Af, b0, b1);
        }
        float sg[2] = {__ldg(w + r0 + g), __ldg(w + r0 + g + 8)};
        float sf[2] = {__ldg(w + D + r0 + g), __ldg(w + D + r0 + g + 8)};
        float ss[2] = {};
        #pragma unroll
        for (int j = 0; j < 2; j++) {
            int tt = 2 * q + j;
            if (tt < T) {
                #pragma unroll
                for (int i = 0; i < 2; i++) {
                    int r = r0 + g + 8 * i;
                    size_t o = ((size_t)jc * T + tt) * D + r;
                    float c = cs == 0 ? csh[i][j] : cur[(size_t)jc * cs + (size_t)tt * D + r];
                    float yv = c - tanhf(cf[2 * i + j] * sf[i]) * c + tanhf(cg[2 * i + j] * sg[i]) * msg[o];
                    out[o] = yv;
                    ss[j] += yv * yv;
                }
            }
            // 同じ q (同じトークン tt = 2q + j) の 8 レーン (g = 0..7) の和
            #pragma unroll
            for (int off = 16; off >= 4; off >>= 1) ss[j] += __shfl_xor_sync(0xffffffffu, ss[j], off);
            if (g == 0 && tt < T) red[wp][jc * T + tt] = ss[j];
        }
    }
    __syncthreads();
    if (tid < n * T) {
        part[blockIdx.x * (3 * 8) + tid] = red[0][tid] + red[1][tid] + red[2][tid] + red[3][tid];
    }
}

// ctrl_up_q8_t の直後に呼ぶ 1 パス rmsnorm。part [36][24] から二乗和を集めて out[blockIdx.x] に掛ける。グリッドは n * T、256 スレッド
extern "C" __global__ void __launch_bounds__(256) ctrl_norm_t(float* out, const float* __restrict__ nw, int wstride, int T, const float* __restrict__ part) {
    PDL();
    __shared__ float ks;
    int r = blockIdx.x, tid = threadIdx.x;
    if (tid < 32) {
        float v = part[tid * (3 * 8) + r];
        if (tid < D / 64 - 32) v += part[(tid + 32) * (3 * 8) + r];
        v = warp_sum(v);
        if (tid == 0) ks = rsqrtf(v / D + 1e-6f);
    }
    __syncthreads();
    float k = ks;
    float* y = out + (size_t)r * D;
    const float* w = nw + (size_t)(r / T) * wstride;
    #pragma unroll
    for (int j = 0; j < D / 256; j++) {
        int i = tid + j * 256;
        y[i] = y[i] * k * w[i];
    }
}

// (T = 1 用) Q, K, V の3つの行列×ベクトルを1回の起動で。行 r < r0 は (w0, x0, y0)、r < r0 + r1 は (w1, x1, y1)、残りは (w2, x2, y2)。列は D
extern "C" __global__ void mv3_bf16(const bf16* w0, const float* x0, float* y0, int r0, const bf16* w1, const float* x1, float* y1, int r1,
                                    const bf16* w2, const float* x2, float* y2, int r2) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (row >= r0 + r1 + r2) return;
    const bf16* w = w0;
    const float* x = x0;
    float* y = y0;
    if (row >= r0 + r1) w = w2, x = x2, y = y2, row -= r0 + r1;
    else if (row >= r0) w = w1, x = x1, y = y1, row -= r0;
    const uint4* wr = (const uint4*)(w + (size_t)row * D);
    for (int i = lane * 8; i < D / 8; i += 256) asm volatile("prefetch.global.L2 [%0];" :: "l"(wr + i));
    PDL();
    float s = 0.f;
    #pragma unroll 4
    for (int i = lane; i < D / 8; i += 32) {
        uint4 v = __ldg(wr + i);
        const float4* xx = (const float4*)(x + i * 8);
        float4 a = xx[0], b = xx[1];
        s += bf(v.x & 0xffffu) * a.x + bf(v.x >> 16) * a.y + bf(v.y & 0xffffu) * a.z + bf(v.y >> 16) * a.w;
        s += bf(v.z & 0xffffu) * b.x + bf(v.z >> 16) * b.y + bf(v.w & 0xffffu) * b.z + bf(v.w >> 16) * b.w;
    }
    s = warp_sum(s);
    if (lane == 0) y[row] = s;
}

// (T = 1 用) K と V の畳み込み (conv) と qkv_post を1回の起動で。ブロックは 64 個 x 128 スレッドで、qkv_post と同じく
// 0..23 が Q のヘッド、24..47 が R、48..55 が K、56..63 が V。K と V のブロックは、ヘッドの 128 チャンネルの畳み込みを計算してから正規化する。
// 畳み込みの式と足す順は conv と同じ (dyn は 1024、cph は 128)。hk, hv は K, V の hist、sk, sv は seq
extern "C" __global__ void qkv_conv_post(float* qx, const float* kx, const float* vx, const float* kw, const float* vw, int dyn,
                                         float* hk, float* hv, float* sk, float* sv, const float* qclip, const float* rclip, const int* posp,
                                         int ring, kv_t* kc, kv_t* vc, int host) {
    PDL();
    int b = blockIdx.x, t = threadIdx.x, pos = *posp;
    float* q = qx;
    float* r = q + R_OFF;
    float tau = ring ? 1.f : 1.f + 0.1f * logf(fmaxf(1.f, (pos + 1.f) / 8192.f));
    size_t row = (size_t)(ring ? pos % ring : pos) * 1024;
    if (b < 24) {
        float x = q[b * HD + t] * qclip[b * HD + t];
        x *= clip_scale(x, 22.627416997969522f);
        q[b * HD + t] = x * tau;
        return;
    }
    if (b < 48) {
        int h = b - 24;
        float x = t < NREL ? r[h * NREL + t] * rclip[h * NREL + t] : 0.f;
        x *= clip_scale(x, 8.f);
        if (t < NREL) r[h * NREL + t] = x * tau;
        return;
    }
    bool isk = b < 56;
    int h = isk ? b - 48 : b - 56, c = h * HD + t;
    const float* cur = isk ? kx : vx;
    const float* w = isk ? kw : vw;
    float* hist = isk ? hk : hv;
    float* seq = isk ? sk : sv;
    // conv (T = 1、ch = 1024)
    float h0 = hist[c * 3], h1 = hist[c * 3 + 1], h2 = hist[c * 3 + 2];
    float w0 = w[c * 4], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    float x = cur[c];
    if (seq) {
        seq[c] = h0;
        seq[1024 + c] = h1;
        seq[2048 + c] = h2;
        seq[3 * 1024 + c] = x;
    }
    float o = w0 * h0 + w1 * h1 + w2 * h2 + w3 * x;
    if (dyn >= 0) {
        const float* d = cur + dyn + h * 4;
        o += d[0] * x + d[1] * h2 + d[2] * h1 + d[3] * h0;
    }
    float y = (x + o) * (dyn >= 0 ? 1.f / 3.f : rsqrtf(5.f));
    hist[c * 3] = h1;
    hist[c * 3 + 1] = h2;
    hist[c * 3 + 2] = x;
    // qkv_post
    if (isk) kv_put(kc, row + c, y * clip_scale(y, 22.627416997969522f), ring);
    else kv_put(vc, row + c, y * rsqrtf(block_sum(y * y) / HD + 1e-6f), ring);
    // KV が主記憶にあれば、CPU が読む前に書き終える
    if (host) __threadfence_system();
}

// (2 <= T <= 8 用) qkv_conv_post の T トークン版。K と V の畳み込みと qkv_post を 1 回の起動でまとめて行い、
// 中間バッファ kp/vp を省く。ブロックは 64 個 x 128 スレッド
extern "C" __global__ void qkv_conv_post_t(float* qx, const float* kx, const float* vx, const float* kw, const float* vw, int dyn,
                                           float* hk, float* hv, float* sk, float* sv, const float* qclip, const float* rclip, const int* posp,
                                           int ring, kv_t* kc, kv_t* vc, int T) {
    PDL();
    int b = blockIdx.x, t = threadIdx.x, pos0 = *posp;
    if (b < 24) {
        float qc = qclip[b * HD + t];
        for (int i = 0; i < T; i++) {
            int pos = pos0 + i;
            float tau = ring ? 1.f : 1.f + 0.1f * logf(fmaxf(1.f, (pos + 1.f) / 8192.f));
            float* q = qx + (size_t)i * QX;
            float x = q[b * HD + t] * qc;
            x *= clip_scale(x, 22.627416997969522f);
            q[b * HD + t] = x * tau;
        }
        return;
    }
    if (b < 48) {
        int h = b - 24;
        float rc = t < NREL ? rclip[h * NREL + t] : 0.f;
        for (int i = 0; i < T; i++) {
            int pos = pos0 + i;
            float tau = ring ? 1.f : 1.f + 0.1f * logf(fmaxf(1.f, (pos + 1.f) / 8192.f));
            float* r = qx + (size_t)i * QX + R_OFF;
            float x = t < NREL ? r[h * NREL + t] * rc : 0.f;
            x *= clip_scale(x, 8.f);
            if (t < NREL) r[h * NREL + t] = x * tau;
        }
        return;
    }
    bool isk = b < 56;
    int h = isk ? b - 48 : b - 56, c = h * HD + t, cs = dyn >= 0 ? 1056 : 1024;
    const float* cur0 = isk ? kx : vx;
    const float* w = isk ? kw : vw;
    float* hist = isk ? hk : hv;
    float* seq = isk ? sk : sv;
    float h0 = hist[c * 3], h1 = hist[c * 3 + 1], h2 = hist[c * 3 + 2];
    if (seq) {
        seq[c] = h0;
        seq[1024 + c] = h1;
        seq[2048 + c] = h2;
    }
    float w0 = w[c * 4], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    float sc = dyn >= 0 ? 1.f / 3.f : rsqrtf(5.f);
    for (int i = 0; i < T; i++) {
        const float* cur = cur0 + (size_t)i * cs;
        float x = cur[c];
        if (seq) seq[(size_t)(3 + i) * 1024 + c] = x;
        float o = w0 * h0 + w1 * h1 + w2 * h2 + w3 * x;
        if (dyn >= 0) {
            const float* d = cur + dyn + h * 4;
            o += d[0] * x + d[1] * h2 + d[2] * h1 + d[3] * h0;
        }
        float y = (x + o) * sc;
        h0 = h1, h1 = h2, h2 = x;
        int pos = pos0 + i;
        size_t row = (size_t)(ring ? pos % ring : pos) * 1024;
        if (isk) kv_put(kc, row + c, y * clip_scale(y, 22.627416997969522f), ring);
        else kv_put(vc, row + c, y * rsqrtf(block_sum(y * y) / HD + 1e-6f), ring);
    }
    hist[c * 3] = h0;
    hist[c * 3 + 1] = h1;
    hist[c * 3 + 2] = h2;
}

// (複数ストリーム同時生成用) T 本の独立したストリームについて、K/V 畳み込みと qkv_post を 1 回の起動で行う。
// グリッドは (64, T)、128 スレッド。行 i はストリーム sids[i] の hist と KV キャッシュの位置 posp[i] を更新する
extern "C" __global__ void qkv_conv_post_batch(float* qx, const float* kx, const float* vx, const float* kw, const float* vw, int dyn,
                                               float* hk, float* hv, const float* qclip, const float* rclip, const int* posp, const int* sids,
                                               int kv_rows, int ring, kv_t* kc, kv_t* vc) {
    PDL();
    int b = blockIdx.x, i = blockIdx.y, t = threadIdx.x, pos = posp[i], si = sids[i];
    float tau = ring ? 1.f : 1.f + 0.1f * logf(fmaxf(1.f, (pos + 1.f) / 8192.f));
    if (b < 24) {
        float* q = qx + (size_t)i * QX;
        float x = q[b * HD + t] * qclip[b * HD + t];
        x *= clip_scale(x, 22.627416997969522f);
        q[b * HD + t] = x * tau;
        return;
    }
    if (b < 48) {
        int h = b - 24;
        float* r = qx + (size_t)i * QX + R_OFF;
        float x = t < NREL ? r[h * NREL + t] * rclip[h * NREL + t] : 0.f;
        x *= clip_scale(x, 8.f);
        if (t < NREL) r[h * NREL + t] = x * tau;
        return;
    }
    bool isk = b < 56;
    int h = isk ? b - 48 : b - 56, c = h * HD + t, cs = dyn >= 0 ? 1056 : 1024;
    const float* cur = (isk ? kx : vx) + (size_t)i * cs;
    const float* w = isk ? kw : vw;
    float* hist = (isk ? hk : hv) + (size_t)si * 1024 * 3;
    float h0 = hist[c * 3], h1 = hist[c * 3 + 1], h2 = hist[c * 3 + 2];
    float x = cur[c];
    float o = w[c * 4] * h0 + w[c * 4 + 1] * h1 + w[c * 4 + 2] * h2 + w[c * 4 + 3] * x;
    if (dyn >= 0) {
        const float* d = cur + dyn + h * 4;
        o += d[0] * x + d[1] * h2 + d[2] * h1 + d[3] * h0;
    }
    float y = (x + o) * (dyn >= 0 ? 1.f / 3.f : rsqrtf(5.f));
    hist[c * 3] = h1;
    hist[c * 3 + 1] = h2;
    hist[c * 3 + 2] = x;
    size_t row = (size_t)si * kv_rows * 1024 + (size_t)(ring ? pos % ring : pos) * 1024;
    if (isk) kv_put(kc, row + c, y * clip_scale(y, 22.627416997969522f), ring);
    else kv_put(vc, row + c, y * rsqrtf(block_sum(y * y) / HD + 1e-6f), ring);
}

// (2 <= T <= 8 用) ルーター (128 x 2304 BF16) の 36 ブロック (4 M タイル x 9 K 分割) mma_bf16 テンソルコア版。
// 8 ワープ (2 M=16 タイル x 4 K=64 分割) で split2 の f32 精度を保ちつつ 8 mma_bf16/ワープで計算し、部分和を part [9][T][128] (b.gf を流用) へ書く。
// 最後に終わったブロックが 256 スレッドで共有メモリ rls へ合算し、全 T <= 8 トークンの topk_warp を 1 パス並列で実行して 1 ワープスキャンで moe_sort を終える。
// グリッド 36、256 スレッド
extern "C" __global__ void __launch_bounds__(256) router_topk_t(const bf16* __restrict__ w, const float* __restrict__ x, float* rl, const float* bias,
                                                                int* ids, float* wts, unsigned* done, int T, int* order, int* off, float* part) {
    __shared__ float red[2][3][32][4];
    __shared__ float rls[8][NEXP];
    __shared__ bool last;
    __shared__ int cnt[NEXP], at[NEXP];
    int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5, g = lane >> 2, q = lane & 3;
    int bid = blockIdx.x, r0 = (bid & 3) * 32, ks = bid >> 2, k0 = ks * 256;
    if (tid < 128) {
        int pr = tid >> 2, pc = (tid & 3) * 64;
        asm volatile("prefetch.global.L2 [%0];" :: "l"(w + (size_t)(r0 + pr) * D + k0 + pc));
    }
    PDL();
    int wm = wp >> 2, wk = wp & 3, rm = r0 + wm * 16, kb = k0 + wk * 64;
    bool tok = g < T;
    const float* xr = x + (size_t)(tok ? g : 0) * D + kb + 16 * q;
    float c[4] = {};
    #pragma unroll
    for (int hs = 0; hs < 2; hs++) {
        uint4 aw0 = __ldg((const uint4*)(w + (size_t)(rm + g) * D + kb + 16 * q + hs * 8));
        uint4 aw1 = __ldg((const uint4*)(w + (size_t)(rm + g + 8) * D + kb + 16 * q + hs * 8));
        #pragma unroll
        for (int p = 0; p < 2; p++) {
            float4 xv = tok ? __ldg((const float4*)(xr + hs * 8 + 4 * p)) : make_float4(0.f, 0.f, 0.f, 0.f);
            unsigned hi0, lo0, hi1, lo1;
            split2(xv.x, xv.y, hi0, lo0);
            split2(xv.z, xv.w, hi1, lo1);
            unsigned A[4] = {(&aw0.x)[2 * p], (&aw1.x)[2 * p], (&aw0.x)[2 * p + 1], (&aw1.x)[2 * p + 1]};
            mma_bf16(c, A, hi0, hi1);
            mma_bf16(c, A, lo0, lo1);
        }
    }
    if (wk) {
        #pragma unroll
        for (int i = 0; i < 4; i++) red[wm][wk - 1][lane][i] = c[i];
    }
    __syncthreads();
    if (!wk) {
        #pragma unroll
        for (int i = 0; i < 2; i++)
            #pragma unroll
            for (int j = 0; j < 2; j++) {
                int tt = 2 * q + j;
                if (tt < T) {
                    float v = c[2 * i + j] + red[wm][0][lane][2 * i + j] + red[wm][1][lane][2 * i + j] + red[wm][2][lane][2 * i + j];
                    part[(ks * T + tt) * NEXP + rm + g + 8 * i] = v;
                }
            }
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) last = atomicAdd(done, 1u) == 35u;
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (tid == 0) *done = 0;
    int eid = tid & 127, toff = tid >> 7;
    for (int t = toff; t < T; t += 2) {
        float s = 0.f;
        #pragma unroll
        for (int k = 0; k < 9; k++) s += __ldcg(part + (k * T + t) * NEXP + eid);
        rls[t][eid] = s;
    }
    if (order && tid < NEXP) cnt[tid] = 0;
    __syncthreads();
    if (wp < T) topk_warp(rls[wp], bias, ids + wp * TOPK, wts + wp * TOPK, lane);
    if (!order) return;
    int n = T * TOPK;
    __syncthreads();
    if (tid < n) atomicAdd(&cnt[ids[tid]], 1);
    __syncthreads();
    // 1 ワープ (レーンあたり 4 expert) の並列 prefix sum
    if (wp == 0) {
        int e0 = lane * 4;
        int c0 = cnt[e0], c1 = cnt[e0 + 1], c2 = cnt[e0 + 2], c3 = cnt[e0 + 3];
        int cs = c0 + c1 + c2 + c3;
        int ks_ = (c0 > 0) + (c1 > 0) + (c2 > 0) + (c3 > 0);
        int ss = cs, sk = ks_;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            int ps = __shfl_up_sync(0xffffffffu, ss, o);
            int pk = __shfl_up_sync(0xffffffffu, sk, o);
            if (lane >= o) ss += ps, sk += pk;
        }
        int bs = ss - cs, bk = sk - ks_;
        int cv[4] = {c0, c1, c2, c3};
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            off[e0 + j] = at[e0 + j] = bs;
            bs += cv[j];
            if (cv[j]) off[NEXP + 2 + bk++] = e0 + j;
        }
        if (lane == 31) off[NEXP] = ss, off[NEXP + 1] = sk;
    }
    __syncthreads();
    if (tid < n) order[atomicAdd(&at[ids[tid]], 1)] = tid;
}

// (T = 1 用) ルーターの 36 ブロック (4 M タイル x 9 K 分割) 版。全 36 SM を隙間なく使い、
// 8 ワープが各 4 行 x 256 列を 1 反復 (空きレーン 0、x は 4 行で共有) で計算する。グリッド 36、256 スレッド
extern "C" __global__ void __launch_bounds__(256) router_topk(const bf16* __restrict__ w, const float* __restrict__ x, float* rl, const float* bias,
                                                              int* ids, float* wts, unsigned* done, float* part) {
    __shared__ float rls[NEXP];
    __shared__ bool last;
    int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
    int bid = blockIdx.x, r0 = (bid & 3) * 32, ks = bid >> 2, k0 = ks * 256;
    if (tid < 128) {
        int pr = tid >> 2, pc = (tid & 3) * 64;
        asm volatile("prefetch.global.L2 [%0];" :: "l"(w + (size_t)(r0 + pr) * D + k0 + pc));
    }
    PDL();
    const float4* xp = (const float4*)(x + k0 + lane * 8);
    float4 a = __ldg(xp), b = __ldg(xp + 1);
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        int row = r0 + wp * 4 + i;
        uint4 v = __ldg((const uint4*)(w + (size_t)row * D + k0) + lane);
        float s = bf(v.x & 0xffffu) * a.x + bf(v.x >> 16) * a.y + bf(v.y & 0xffffu) * a.z + bf(v.y >> 16) * a.w +
                  bf(v.z & 0xffffu) * b.x + bf(v.z >> 16) * b.y + bf(v.w & 0xffffu) * b.z + bf(v.w >> 16) * b.w;
        s = warp_sum(s);
        if (lane == 0) part[ks * NEXP + row] = s;
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) last = atomicAdd(done, 1u) == 35u;
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (tid == 0) *done = 0;
    if (tid < NEXP) {
        float s = 0.f;
        #pragma unroll
        for (int k = 0; k < 9; k++) s += __ldcg(part + k * NEXP + tid);
        rls[tid] = s;
    }
    __syncthreads();
    if (tid < 32) topk_warp(rls, bias, ids, wts, lane);
}

// (測定用) 前のカーネルの終わりを待って、GPU の時刻 (ns) を t[i] に書く
extern "C" __global__ void stamp(unsigned long long* t, int i) {
    PDL();
    unsigned long long g;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g));
    t[i] = g;
}

// (生成) 主記憶に CPU が書いた入力 x [D] と位置を VRAM に写す。1トークン分の CUDA Graph の最初のカーネル
extern "C" __global__ void from_host(const float* xh, const int* posh, float* x, int* pos) {
    PDL();
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < D) x[i] = __ldcv(xh + i);
    if (i == 0) *pos = __ldcv(posh);
}

// (生成) 最大の logits の (値, 位置) を主記憶に写し、終わりの旗を立てる。CUDA Graph の最後のカーネル
extern "C" __global__ void done_host(const unsigned long long* best, unsigned long long* out, unsigned* flag) {
    PDL();
    *(volatile unsigned long long*)out = *best;
    __threadfence_system();
    *(volatile unsigned*)flag = 1;
}

// 入力 nf 個の float と ni 個の int を主記憶から VRAM に写す
extern "C" __global__ void from_host_n(const float* xh, const int* posh, float* x, int* pos, int nf, int ni) {
    PDL();
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nf) x[i] = __ldcv(xh + i);
    if (i < ni) pos[i] = __ldcv(posh + i);
}

// 1 ブロック 32 スレッド (n <= 32): n 個の u32 を主記憶に写し、終わりの旗を立てる
extern "C" __global__ void done_host_u32(const unsigned* src, unsigned* dst, unsigned* flag, int n) {
    PDL();
    for (int i = threadIdx.x; i < n; i += blockDim.x) ((volatile unsigned*)dst)[i] = src[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) *(volatile unsigned*)flag = 1;
}

// ---- GGUF の IQ 量子化重みを GPU で直接読む ----
// 格子表は Rust (gguf.rs) が作って1回だけアップロードする。オフセットは gguf::gpu_tables と同じ。
#define GG_IQ2XXS 0
#define GG_KSIGNS_P 1024
#define GG_IQ2XS 1536
#define GG_IQ2S 3584
#define GG_IQ1S 7680
#define GG_KSIGNS 15872
#define GG_IQ3XXS 16000
#define GG_IQ3S 17024
#define GG_IQ4NL 19072

__device__ __forceinline__ unsigned gg_u8(const u8* __restrict__ p) { return __ldg(p); }
__device__ __forceinline__ unsigned gg_u16(const u8* p) { return (unsigned)p[0] | ((unsigned)p[1] << 8); }
// p が偶数番地と分かっているときの版。1 バイトずつではなく 2 バイトずつ読み、読み込みの命令を減らす
__device__ __forceinline__ unsigned gg_a16(const u8* __restrict__ p) { return __ldg((const unsigned short*)p); }
__device__ __forceinline__ unsigned gg_a32(const u8* __restrict__ p) { return gg_a16(p) | (gg_a16(p + 2) << 16); }
__device__ __forceinline__ unsigned gg_spread4(unsigned s) { return (((s & 5u) * 0x104u) | ((s & 10u) * 0x820u)) & 0x4444u; }

// 256 要素あたりの量子化ブロックのバイト数 (gguf.rs の tests::cuda_group_bytes と同期させる)
__device__ constexpr int gg_group_bytes(unsigned ty) {
    if (ty == 19) return 50;
    if (ty == 29) return 56; // IQ1_M は qs[32] + qh[16] + scales[8] = 56 バイト (IQ1_S の 50 ではない)
    if (ty == 16) return 66;
    if (ty == 17) return 74;
    if (ty == 22) return 82;
    if (ty == 18) return 98;
    if (ty == 21) return 110;
    if (ty == 42) return 72;
    return 144; // IQ4_NL
}

__device__ __forceinline__ int dp4a(unsigned a, unsigned b, int c) {
    int r;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

// 格子の 4 要素 g (各バイトは 1..127) のうち、符号のビット s (下位 4 ビット) が立つバイトを負にする。
// 立つバイトを 0xff の m にして (g ^ m) + 1 = -g。g が 0 でないので桁上がりは起きない (IQ3 系用)
__device__ __forceinline__ unsigned gg_neg4(unsigned g, unsigned s) {
    unsigned b = (((s & 15) * 0x01010101u) & 0x08040201u) + 0x7f7f7f7fu; // ビットが立つバイトだけ 0x80 以上
    unsigned one = (b >> 7) & 0x01010101u;
    return (g ^ (one * 0xffu)) + one;
}

// 全 9 形式を厳密な int8 の 2 語 q[2] と係数 dl に展開する (値は dl * q)
template <unsigned TY> __device__ __forceinline__ void gg_lane8_i8(const u8* __restrict__ p, const u8* __restrict__ tab, int i, unsigned q[2], float& dl) {
    if constexpr (TY == 42) { // Q2_0: 2bit 値 {0,1,2,3} - 1 = {-1,0,1,2}
        const unsigned short* b = (const unsigned short*)(p + (i >> 3) * 18);
        dl = h2f((half_t)__ldg(b));
        unsigned w = __ldg(b + 1 + (i & 7));
        unsigned w0 = (w & 3u) | ((w & 12u) << 6) | ((w & 48u) << 12) | ((w & 192u) << 18);
        unsigned wh = w >> 8;
        unsigned w1 = (wh & 3u) | ((wh & 12u) << 6) | ((wh & 48u) << 12) | ((wh & 192u) << 18);
        q[0] = ((w0 ^ 0x80808080u) - 0x01010101u) ^ 0x80808080u;
        q[1] = ((w1 ^ 0x80808080u) - 0x01010101u) ^ 0x80808080u;
        return;
    } else if constexpr (TY == 20) { // IQ4_NL: kvalues はコンパイル時定数でレジスタから __byte_perm で引く
        constexpr unsigned k0 = 0xbfad9881u, k1 = 0xf6eaddcfu, k2 = 0x26190d01u, k3 = 0x71594535u;
        const unsigned short* b = (const unsigned short*)(p + (i >> 2) * 18);
        dl = h2f((half_t)__ldg(b));
        unsigned sh = (i & 2) * 2;
        const unsigned short* qs = b + 1 + (i & 1) * 4;
        auto iq4 = [&](unsigned nib) -> unsigned {
            return ((nib & 8) ? __byte_perm(k2, k3, nib & 7) : __byte_perm(k0, k1, nib & 7)) & 255u;
        };
        unsigned w0 = __ldg(qs), w1 = __ldg(qs + 1), w2 = __ldg(qs + 2), w3 = __ldg(qs + 3);
        q[0] = iq4((w0 >> sh) & 15) | (iq4((w0 >> (8 + sh)) & 15) << 8) | (iq4((w1 >> sh) & 15) << 16) | (iq4((w1 >> (8 + sh)) & 15) << 24);
        q[1] = iq4((w2 >> sh) & 15) | (iq4((w2 >> (8 + sh)) & 15) << 8) | (iq4((w3 >> sh) & 15) << 16) | (iq4((w3 >> (8 + sh)) & 15) << 24);
        return;
    }
    int ib = i >> 2, l = i & 3;
    if constexpr (TY == 19) { // IQ1_S
        unsigned qh = gg_a16(p + 34 + 2 * ib);
        dl = h2f((half_t)gg_a16(p)) * (2.f * (float)((qh >> 12) & 7) + 1.f) * 0.125f;
        unsigned v = (qh & 0x8000) ? 0x0007fff7u : 0x000901f9u;
        unsigned g = ((const unsigned*)(tab + GG_IQ1S))[gg_u8(p + 2 + 4 * ib + l) | (((qh >> (3 * l)) & 7) << 8)];
        q[0] = __byte_perm(v, 0u, g);
        q[1] = __byte_perm(v, 0u, g >> 16);
    } else if constexpr (TY == 29) { // IQ1_M
        unsigned sh0 = gg_a16(p + 48), sh1 = gg_a16(p + 50), sh2 = gg_a16(p + 52), sh3 = gg_a16(p + 54);
        unsigned bits = (sh0 >> 12) | ((sh1 >> 8) & 0x00f0) | ((sh2 >> 4) & 0x0f00) | (sh3 & 0xf000);
        unsigned sv = (ib < 2) ? sh0 : (ib < 4) ? sh1 : (ib < 6) ? sh2 : sh3;
        dl = h2f((half_t)bits) * (2.f * (float)((sv >> (6 * (ib & 1) + 3 * (l >> 1))) & 7) + 1.f) * 0.125f;
        unsigned qn = gg_u8(p + 32 + 2 * ib + (l >> 1)) >> (4 * (l & 1));
        unsigned v = (qn & 0x08) ? 0x0007fff7u : 0x000901f9u;
        unsigned g = ((const unsigned*)(tab + GG_IQ1S))[gg_u8(p + 4 * ib + l) | ((qn << 8) & 0x700)];
        q[0] = __byte_perm(v, 0u, g);
        q[1] = __byte_perm(v, 0u, g >> 16);
    } else if constexpr (TY == 18) { // IQ3_XXS
        unsigned a = gg_a32(p + 66 + 4 * ib);
        dl = h2f((half_t)gg_a16(p)) * (0.5f + (float)(a >> 28)) * 0.5f;
        unsigned g1 = ((const unsigned*)(tab + GG_IQ3XXS))[gg_u8(p + 2 + 8 * ib + 2 * l)];
        unsigned g2 = ((const unsigned*)(tab + GG_IQ3XXS))[gg_u8(p + 2 + 8 * ib + 2 * l + 1)];
        unsigned sg = tab[GG_KSIGNS + ((a >> (7 * l)) & 127)];
        q[0] = gg_neg4(g1, sg);
        q[1] = gg_neg4(g2, sg >> 4);
    } else if constexpr (TY == 21) { // IQ3_S
        unsigned h = gg_u8(p + 66 + ib);
        int at = 8 * ib + 2 * l;
        unsigned i1 = gg_u8(p + 2 + at) | ((h << (8 - 2 * l)) & 256);
        unsigned i2 = gg_u8(p + 2 + at + 1) | ((h << (7 - 2 * l)) & 256);
        unsigned g1 = ((const unsigned*)(tab + GG_IQ3S))[i1];
        unsigned g2 = ((const unsigned*)(tab + GG_IQ3S))[i2];
        unsigned sg = gg_u8(p + 74 + 4 * ib + l);
        dl = h2f((half_t)gg_a16(p)) * (1.f + 2.f * (float)((gg_u8(p + 106 + (ib >> 1)) >> (4 * (ib & 1))) & 15));
        q[0] = gg_neg4(g1, sg);
        q[1] = gg_neg4(g2, sg >> 4);
    } else if constexpr (TY == 16) { // IQ2_XXS
        unsigned a0 = gg_a32(p + 2 + 8 * ib), a1 = gg_a32(p + 6 + 8 * ib);
        dl = h2f((half_t)gg_a16(p)) * (0.5f + (float)(a1 >> 28)) * 0.25f;
        unsigned sm = ((const unsigned*)(tab + GG_KSIGNS_P))[(a1 >> (7 * l)) & 127];
        unsigned g = ((const unsigned*)(tab + GG_IQ2XXS))[(a0 >> (8 * l)) & 255] | sm;
        q[0] = __byte_perm(0x002b1908u, 0x00d5e7f8u, g);
        q[1] = __byte_perm(0x002b1908u, 0x00d5e7f8u, g >> 16);
    } else if constexpr (TY == 17) { // IQ2_XS
        unsigned sc = gg_u8(p + 66 + ib);
        dl = h2f((half_t)gg_a16(p)) * (0.5f + (float)((sc >> (4 * (l >> 1))) & 15)) * 0.25f;
        unsigned sv = gg_a16(p + 2 + 2 * (4 * ib + l));
        unsigned sm = ((const unsigned*)(tab + GG_KSIGNS_P))[sv >> 9];
        unsigned g = ((const unsigned*)(tab + GG_IQ2XS))[sv & 511] | sm;
        q[0] = __byte_perm(0x002b1908u, 0x00d5e7f8u, g);
        q[1] = __byte_perm(0x002b1908u, 0x00d5e7f8u, g >> 16);
    } else { // IQ2_S
        unsigned sc = gg_u8(p + 74 + ib);
        dl = h2f((half_t)gg_a16(p)) * (0.5f + (float)((sc >> (4 * (l >> 1))) & 15)) * 0.25f;
        unsigned idx = gg_u8(p + 2 + 4 * ib + l) | ((gg_u8(p + 66 + ib) << (8 - 2 * l)) & 0x300);
        unsigned sg = gg_u8(p + 34 + 4 * ib + l);
        unsigned g = ((const unsigned*)(tab + GG_IQ2S))[idx];
        q[0] = __byte_perm(0x002b1908u, 0x00d5e7f8u, g | gg_spread4(sg));
        q[1] = __byte_perm(0x002b1908u, 0x00d5e7f8u, (g >> 16) | gg_spread4(sg >> 4));
    }
}

// 1 行の重み w (N 要素) と int8 活性 x (スケール s) の内積 (NC >= 3 用: ポインタ配列を置かずレジスタ退避をゼロにする)
template <unsigned TY, int N, int NC>
__device__ __forceinline__ void gg_row_i8_n(const u8* __restrict__ w, const u8* __restrict__ tab,
                                            const signed char* __restrict__ xq, const float* __restrict__ xs, const int* __restrict__ toks,
                                            int lane, float acc[NC]) {
    constexpr int GB = gg_group_bytes(TY), GROUPS = N / 256;
    #pragma unroll
    for (int j = 0; j < NC; j++) acc[j] = 0.f;
    #pragma unroll 1
    for (int g = 0; g < GROUPS; g++) {
        unsigned q[2];
        float dl;
        gg_lane8_i8<TY>(w + g * GB, tab, lane, q, dl);
        int xoff = g * 256 + lane * 8, soff = g * 4 + (lane >> 3);
        #pragma unroll
        for (int j = 0; j < NC; j++) {
            int tok = toks[j];
            uint2 xv = __ldg((const uint2*)(xq + (size_t)tok * D + xoff));
            int s = dp4a(q[1], xv.y, dp4a(q[0], xv.x, 0));
            acc[j] += dl * __ldg(xs + (size_t)tok * (D / 64) + soff) * (float)s;
        }
    }
}

// 2 行同時版 (NC <= 2 用: 活性 x の読み込みを 2 行で共有する)
template <unsigned TY, int N, int NC>
__device__ __forceinline__ void gg_row_i8_n2(const u8* __restrict__ w0, const u8* __restrict__ w1, const u8* __restrict__ tab,
                                             const signed char* const __restrict__ xp[NC], const float* const __restrict__ sp[NC],
                                             int lane, float acc0[NC], float acc1[NC]) {
    constexpr int GB = gg_group_bytes(TY), GROUPS = N / 256;
    #pragma unroll
    for (int j = 0; j < NC; j++) acc0[j] = 0.f, acc1[j] = 0.f;
    #pragma unroll 3
    for (int g = 0; g < GROUPS; g++) {
        unsigned q0[2], q1[2];
        float dl0, dl1;
        gg_lane8_i8<TY>(w0 + g * GB, tab, lane, q0, dl0);
        gg_lane8_i8<TY>(w1 + g * GB, tab, lane, q1, dl1);
        int xoff = g * 256 + lane * 8, soff = g * 4 + (lane >> 3);
        #pragma unroll
        for (int j = 0; j < NC; j++) {
            uint2 xv = __ldg((const uint2*)(xp[j] + xoff));
            float sx = __ldg(sp[j] + soff);
            int s0 = dp4a(q0[1], xv.y, dp4a(q0[0], xv.x, 0));
            int s1 = dp4a(q1[1], xv.y, dp4a(q1[0], xv.x, 0));
            acc0[j] += dl0 * sx * (float)s0;
            acc1[j] += dl1 * sx * (float)s1;
        }
    }
}

// 共有メモリ上の単一活性 xsm / ssm に対する 2 行同時の高速内積 (moe_up_gg 用)
template <unsigned TY, int N>
__device__ __forceinline__ void gg_row_i8_sm1_2(const u8* __restrict__ w0, const u8* __restrict__ w1, const u8* __restrict__ tab,
                                                const signed char* __restrict__ xsm, const float* __restrict__ ssm,
                                                int lane, float acc[2]) {
    constexpr int GB = gg_group_bytes(TY), GROUPS = N / 256;
    acc[0] = 0.f;
    acc[1] = 0.f;
    #pragma unroll 3
    for (int g = 0; g < GROUPS; g++) {
        uint2 xv = *(const uint2*)(xsm + g * 256 + lane * 8);
        float sx = ssm[g * 4 + (lane >> 3)];
        unsigned q0[2], q1[2];
        float dl0, dl1;
        gg_lane8_i8<TY>(w0 + g * GB, tab, lane, q0, dl0);
        gg_lane8_i8<TY>(w1 + g * GB, tab, lane, q1, dl1);
        int s0 = dp4a(q0[1], xv.y, dp4a(q0[0], xv.x, 0));
        int s1 = dp4a(q1[1], xv.y, dp4a(q1[0], xv.x, 0));
        acc[0] += dl0 * sx * (float)s0;
        acc[1] += dl1 * sx * (float)s1;
    }
}

// IQ4_NL (20) の planar 配置から k (8 の倍数) 以降の 8 要素を int8 2 語に展開する
template <unsigned TY>
__device__ __forceinline__ void gg_lane8_i8_planar(const u8* __restrict__ qs_row, const half_t* __restrict__ d_row, int k, unsigned q[2], float& dl) {
    { // planar は IQ4_NL (20) のみ
        constexpr unsigned k0 = 0xbfad9881u, k1 = 0xf6eaddcfu, k2 = 0x26190d01u, k3 = 0x71594535u;
        unsigned w = __ldg((const unsigned*)qs_row + (k >> 3));
        auto iq4 = [&](unsigned nib) -> unsigned {
            return ((nib & 8) ? __byte_perm(k2, k3, nib & 7) : __byte_perm(k0, k1, nib & 7)) & 255u;
        };
        q[0] = iq4(w & 15) | (iq4((w >> 4) & 15) << 8) | (iq4((w >> 8) & 15) << 16) | (iq4((w >> 12) & 15) << 24);
        q[1] = iq4((w >> 16) & 15) | (iq4((w >> 20) & 15) << 8) | (iq4((w >> 24) & 15) << 16) | (iq4((w >> 28) & 15) << 24);
        dl = h2f(__ldg(d_row + (k >> 5)));
    }
}

template <unsigned TY, int N>
__device__ __forceinline__ float gg_row_i8_sm1_planar(const u8* __restrict__ qs_row, const half_t* __restrict__ d_row,
                                                      const signed char* __restrict__ xsm, const float* __restrict__ ssm, int lane) {
    float acc = 0.f;
    #pragma unroll 1
    for (int g = 0; g < N / 256; g++) {
        int k = g * 256 + lane * 8;
        uint2 xv = *(const uint2*)(xsm + k);
        float sx = ssm[g * 4 + (lane >> 3)];
        unsigned q[2];
        float dl;
        gg_lane8_i8_planar<TY>(qs_row, d_row, k, q, dl);
        acc += dl * sx * (float)dp4a(q[1], xv.y, dp4a(q[0], xv.x, 0));
    }
    return acc;
}

template <unsigned TY, int N, int NC>
__device__ __forceinline__ void gg_row_i8_n_planar(const u8* __restrict__ qs_row, const half_t* __restrict__ d_row,
                                                   const signed char* __restrict__ xq, const float* __restrict__ xs, const int* __restrict__ toks,
                                                   int cnt, int lane, float acc[NC]) {
    #pragma unroll
    for (int j = 0; j < NC; j++) acc[j] = 0.f;
    #pragma unroll 1
    for (int g = 0; g < N / 256; g++) {
        int k = g * 256 + lane * 8, soff = g * 4 + (lane >> 3);
        unsigned q[2];
        float dl;
        gg_lane8_i8_planar<TY>(qs_row, d_row, k, q, dl);
        #pragma unroll
        for (int j = 0; j < NC; j++) {
            if (j >= cnt) break;
            int tok = toks[j];
            uint2 xv = __ldg((const uint2*)(xq + (size_t)tok * D + k));
            acc[j] += dl * __ldg(xs + (size_t)tok * (D / 64) + soff) * (float)dp4a(q[1], xv.y, dp4a(q[0], xv.x, 0));
        }
    }
}

// 共有メモリ版の高速内積 (moe_down_gg / moe_down_gg_sorted 用: xsm は [NC][N] 連続)
template <unsigned TY, int N, int NC>
__device__ __forceinline__ void gg_row_i8_sm(const u8* __restrict__ w, const u8* __restrict__ tab,
                                             const signed char* __restrict__ xsm, const float* __restrict__ ssm,
                                             int lane, float acc[NC]) {
    constexpr int GB = gg_group_bytes(TY), GROUPS = N / 256, TAIL = N - GROUPS * 256;
    constexpr bool HAS_TAIL = TAIL > 0 && (TY == 42 || TY == 20);
    constexpr int SPG = (N == D) ? 4 : 8;
    constexpr int LSH = (N == D) ? 3 : 2;
    constexpr int NS = 36;
    #pragma unroll
    for (int j = 0; j < NC; j++) acc[j] = 0.f;
    #pragma unroll
    for (int g = 0; g < GROUPS; g++) {
        unsigned q[2];
        float dl;
        gg_lane8_i8<TY>(w + g * GB, tab, lane, q, dl);
        int sidx = g * SPG + (lane >> LSH);
        #pragma unroll
        for (int j = 0; j < NC; j++) {
            uint2 xv = *(const uint2*)(xsm + j * N + g * 256 + lane * 8);
            int s = dp4a(q[1], xv.y, dp4a(q[0], xv.x, 0));
            acc[j] += dl * ssm[j * NS + sidx] * (float)s;
        }
    }
    if constexpr (HAS_TAIL) {
        if (lane * 8 < TAIL) {
            unsigned q[2];
            float dl;
            gg_lane8_i8<TY>(w + GROUPS * GB, tab, lane, q, dl);
            int sidx = GROUPS * SPG + (lane >> LSH);
            #pragma unroll
            for (int j = 0; j < NC; j++) {
                uint2 xv = *(const uint2*)(xsm + j * N + GROUPS * 256 + lane * 8);
                int s = dp4a(q[1], xv.y, dp4a(q[0], xv.x, 0));
                acc[j] += dl * ssm[j * NS + sidx] * (float)s;
            }
        }
    }
}

// 共有メモリ上の単一活性に対する 2 行同時版 (moe_down_gg 用)
template <unsigned TY, int N>
__device__ __forceinline__ void gg_row_i8_sm_2row(const u8* __restrict__ w0, const u8* __restrict__ w1, const u8* __restrict__ tab,
                                                  const signed char* __restrict__ xsm, const float* __restrict__ ssm,
                                                  int lane, float acc[2]) {
    constexpr int GB = gg_group_bytes(TY), GROUPS = N / 256, TAIL = N - GROUPS * 256;
    constexpr bool HAS_TAIL = TAIL > 0 && (TY == 42 || TY == 20);
    constexpr int SPG = (N == D) ? 4 : 8;
    constexpr int LSH = (N == D) ? 3 : 2;
    acc[0] = 0.f;
    acc[1] = 0.f;
    #pragma unroll
    for (int g = 0; g < GROUPS; g++) {
        uint2 xv = *(const uint2*)(xsm + g * 256 + lane * 8);
        float sx = ssm[g * SPG + (lane >> LSH)];
        unsigned q0[2], q1[2];
        float dl0, dl1;
        gg_lane8_i8<TY>(w0 + g * GB, tab, lane, q0, dl0);
        gg_lane8_i8<TY>(w1 + g * GB, tab, lane, q1, dl1);
        int s0 = dp4a(q0[1], xv.y, dp4a(q0[0], xv.x, 0));
        int s1 = dp4a(q1[1], xv.y, dp4a(q1[0], xv.x, 0));
        acc[0] += dl0 * sx * (float)s0;
        acc[1] += dl1 * sx * (float)s1;
    }
    if constexpr (HAS_TAIL) {
        if (lane * 8 < TAIL) {
            uint2 xv = *(const uint2*)(xsm + GROUPS * 256 + lane * 8);
            float sx = ssm[GROUPS * SPG + (lane >> LSH)];
            unsigned q0[2], q1[2];
            float dl0, dl1;
            gg_lane8_i8<TY>(w0 + GROUPS * GB, tab, lane, q0, dl0);
            gg_lane8_i8<TY>(w1 + GROUPS * GB, tab, lane, q1, dl1);
            int s0 = dp4a(q0[1], xv.y, dp4a(q0[0], xv.x, 0));
            int s1 = dp4a(q1[1], xv.y, dp4a(q1[0], xv.x, 0));
            acc[0] += dl0 * sx * (float)s0;
            acc[1] += dl1 * sx * (float)s1;
        }
    }
}

template <unsigned TY, int N>
__device__ __forceinline__ void gg_row_i8_sm8(const u8* __restrict__ w, const u8* __restrict__ tab,
                                              const signed char* __restrict__ xsm, const float* __restrict__ ssm,
                                              int cnt, int lane, float acc[8]) {
    constexpr int GB = gg_group_bytes(TY), GROUPS = N / 256, TAIL = N - GROUPS * 256;
    constexpr bool HAS_TAIL = TAIL > 0 && (TY == 42 || TY == 20);
    constexpr int SPG = (N == D) ? 4 : 8;
    constexpr int LSH = (N == D) ? 3 : 2;
    constexpr int NS = 36;
    #pragma unroll
    for (int j = 0; j < 8; j++) acc[j] = 0.f;
    #pragma unroll 1
    for (int g = 0; g < GROUPS; g++) {
        unsigned q[2];
        float dl;
        gg_lane8_i8<TY>(w + g * GB, tab, lane, q, dl);
        int sidx = g * SPG + (lane >> LSH);
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            if (j >= cnt) break;
            uint2 xv = *(const uint2*)(xsm + j * N + g * 256 + lane * 8);
            int s = dp4a(q[1], xv.y, dp4a(q[0], xv.x, 0));
            acc[j] += dl * ssm[j * NS + sidx] * (float)s;
        }
    }
    if constexpr (HAS_TAIL) {
        if (lane * 8 < TAIL) {
            unsigned q[2];
            float dl;
            gg_lane8_i8<TY>(w + GROUPS * GB, tab, lane, q, dl);
            int sidx = GROUPS * SPG + (lane >> LSH);
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                if (j >= cnt) break;
                uint2 xv = *(const uint2*)(xsm + j * N + GROUPS * 256 + lane * 8);
                int s = dp4a(q[1], xv.y, dp4a(q[0], xv.x, 0));
                acc[j] += dl * ssm[j * NS + sidx] * (float)s;
            }
        }
    }
}

// 格子表のうち形式 ty が引く範囲 [gg_lo, gg_hi)。動的共有メモリに写す範囲で、空なら写さない。
__device__ constexpr int gg_lo(unsigned ty) {
    return (ty == 19 || ty == 29) ? GG_IQ1S : ty == 22 ? GG_IQ2S : ty == 17 ? GG_KSIGNS_P : ty == 18 ? GG_KSIGNS : ty == 21 ? GG_IQ3S : 0;
}
__device__ constexpr int gg_hi(unsigned ty) {
    return (ty == 19 || ty == 29) ? GG_KSIGNS : ty == 22 ? GG_IQ1S : ty == 16 ? GG_IQ2XS : ty == 17 ? GG_IQ2S : ty == 18 ? GG_IQ3S : ty == 21 ? GG_IQ4NL : 0;
}
#define UP_ROWS 8 // 1 ワープが受け持つ行数 (8 ワープ = 64 行 = 32 要素量子化グループ 2 つ)

// 共有メモリ上の 64 要素 out_s[0..63] を 32 要素ごとに int8 量子化して aq / as_ に書く。
__device__ __forceinline__ void gg_store_aq(const float* __restrict__ out_s, int i_blk, int a, signed char* __restrict__ aq, float* __restrict__ as_, int half, int lane) {
    float v = out_s[half * 32 + lane];
    float mx = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    float sc = mx > 0.f ? mx / 127.f : 1.f;
    aq[(size_t)a * FF + i_blk + half * 32 + lane] = (signed char)__float2int_rn(v / sc);
    if (lane == 0) as_[(size_t)a * (FF / 32) + i_blk / 32 + half] = sc;
}

// (GGUF, T = 1) 選ばれた 8 expert の gate/up を dp4a で計算し、SITU + 32 要素ごとの int8 量子化までまとめて aq / as_ に書く。
// 活性 xq / xs を共有メモリに 1 回写し、gate の UP_ROWS 行を連続で読んで out_s に置き、続けて up の UP_ROWS 行を連続で読んで situ をかける。
// グリッドは TOPK * (FF / 64) = 144、256 スレッド。動的共有メモリは (HI - LO) + D + (D/64)*4 + 256 バイト
template <unsigned TY>
__device__ __forceinline__ void moe_up_gg_t(u8* __restrict__ smem, const u8* __restrict__ w13, const u8* __restrict__ tab, int row13, const int* __restrict__ ids,
                                            const signed char* __restrict__ xq, const float* __restrict__ xs, signed char* __restrict__ aq, float* __restrict__ as_) {
    constexpr int LO = gg_lo(TY), HI = gg_hi(TY), TBYTES = HI - LO;
    u8* st = smem;
    signed char* xsm = (signed char*)(smem + TBYTES);
    float* ssm = (float*)(xsm + D);
    float* out_s = ssm + (D / 64);
    const u8* tb = tab;
    if constexpr (TBYTES > 0) {
        for (int k = threadIdx.x; k < TBYTES / 16; k += blockDim.x) ((uint4*)st)[k] = __ldg((const uint4*)(tab + LO) + k);
        tb = st - LO;
    }
    PDL();
    if (threadIdx.x < D / 16) ((uint4*)xsm)[threadIdx.x] = __ldg((const uint4*)xq + threadIdx.x);
    if (threadIdx.x < D / 64) ssm[threadIdx.x] = __ldg(xs + threadIdx.x);
    __syncthreads();
    int a = blockIdx.x / (FF / 64), i_blk = (blockIdx.x % (FF / 64)) * 64;
    int ex = ids[a], warp = threadIdx.x >> 5, lane = threadIdx.x & 31, i0 = i_blk + warp * UP_ROWS;
    if constexpr (TY == 20) {
        int nb = row13 / 18;
        const u8* w_exp = w13 + (size_t)ex * (2 * FF) * row13;
        const u8* qs_g = w_exp + (size_t)i0 * nb * 16;
        const u8* qs_u = qs_g + (size_t)FF * nb * 16;
        const half_t* d_g = (const half_t*)(w_exp + (size_t)(2 * FF) * nb * 16) + (size_t)i0 * nb;
        const half_t* d_u = d_g + (size_t)FF * nb;
        #pragma unroll
        for (int r = 0; r < UP_ROWS; r++) {
            float g = warp_sum(gg_row_i8_sm1_planar<TY, D>(qs_g + (size_t)r * nb * 16, d_g + (size_t)r * nb, xsm, ssm, lane));
            if (lane == 0) out_s[warp * UP_ROWS + r] = g;
        }
        #pragma unroll
        for (int r = 0; r < UP_ROWS; r++) {
            float u = warp_sum(gg_row_i8_sm1_planar<TY, D>(qs_u + (size_t)r * nb * 16, d_u + (size_t)r * nb, xsm, ssm, lane));
            if (lane == 0) {
                int p = warp * UP_ROWS + r;
                out_s[p] = situ(out_s[p], u);
            }
        }
    } else {
        const u8* wg0 = w13 + ((size_t)ex * 2 * FF + i0) * row13;
        const u8* wu0 = wg0 + (size_t)FF * row13;
        #pragma unroll
        for (int r = 0; r < UP_ROWS; r += 2) {
            float acc[2];
            gg_row_i8_sm1_2<TY, D>(wg0 + (size_t)r * row13, wg0 + (size_t)(r + 1) * row13, tb, xsm, ssm, lane, acc);
            float g0 = warp_sum(acc[0]), g1 = warp_sum(acc[1]);
            if (lane == 0) out_s[warp * UP_ROWS + r] = g0, out_s[warp * UP_ROWS + r + 1] = g1;
        }
        #pragma unroll
        for (int r = 0; r < UP_ROWS; r += 2) {
            float acc[2];
            gg_row_i8_sm1_2<TY, D>(wu0 + (size_t)r * row13, wu0 + (size_t)(r + 1) * row13, tb, xsm, ssm, lane, acc);
            float u0 = warp_sum(acc[0]), u1 = warp_sum(acc[1]);
            if (lane == 0) {
                int p = warp * UP_ROWS + r;
                out_s[p] = situ(out_s[p], u0);
                out_s[p + 1] = situ(out_s[p + 1], u1);
            }
        }
    }
    __syncthreads();
    if (warp < 2) gg_store_aq(out_s, i_blk, a, aq, as_, warp, lane);
}

// (GGUF, T = 1) down 射影と 8 expert の重み付き和。8 expert の int8 活性 aq / as_ を共有メモリに 1 回読み込み、
// 各ワープが DN1_ROWS 行を dp4a で計算する。グリッドは D / (8 * DN1_ROWS)、256 スレッド
#define DN1_ROWS 2
__device__ __forceinline__ void moe_down_gg_20_t(u8* __restrict__ smem, const u8* __restrict__ w2, const u8* __restrict__ tab, const int* __restrict__ ids, const float* __restrict__ wts,
                                                 const signed char* __restrict__ aq, const float* __restrict__ as_, float* __restrict__ y) {
    __shared__ unsigned short iq4_pair[256];
    signed char* xsm = (signed char*)smem;
    float* ssm = (float*)(xsm + TOPK * FF);
    iq4_pair[threadIdx.x] = (unsigned short)((unsigned)tab[GG_IQ4NL + (threadIdx.x & 15)] | ((unsigned)tab[GG_IQ4NL + (threadIdx.x >> 4)] << 8));
    PDL();
    for (int k = threadIdx.x; k < TOPK * (FF / 16); k += blockDim.x) ((uint4*)xsm)[k] = __ldg((const uint4*)aq + k);
    for (int k = threadIdx.x; k < TOPK * (FF / 32); k += blockDim.x) ssm[k] = __ldg(as_ + k);
    __syncthreads();
    int r0 = (blockIdx.x * 8 + (threadIdx.x >> 5)) * DN1_ROWS, lane = threadIdx.x & 31;
    if (r0 >= D) return;
    auto pair_dot = [&](unsigned w, unsigned xv0, unsigned xv1) -> int {
        unsigned q0 = (unsigned)iq4_pair[w & 255u] | ((unsigned)iq4_pair[(w >> 8) & 255u] << 16);
        unsigned q1 = (unsigned)iq4_pair[(w >> 16) & 255u] | ((unsigned)iq4_pair[w >> 24] << 16);
        return dp4a(q1, xv1, dp4a(q0, xv0, 0));
    };
    float acc[DN1_ROWS] = {};
    #pragma unroll 1
    for (int k = 0; k < TOPK; k++) {
        int ex = ids[k];
        if (k + 1 < TOPK) {
            const u8* qn = w2 + (size_t)ids[k + 1] * D * 648;
            if (lane < 5) {
                asm volatile("prefetch.global.L2 [%0];" :: "l"(qn + (size_t)r0 * 576 + lane * 128));
                asm volatile("prefetch.global.L2 [%0];" :: "l"(qn + (size_t)(r0 + 1) * 576 + lane * 128));
            }
            if (lane == 0) asm volatile("prefetch.global.L2 [%0];" :: "l"(qn + (size_t)D * 576 + r0 * 72));
        }
        float wt = wts[k];
        const u8* qs_exp = w2 + (size_t)ex * D * 648;
        const half_t* d_exp = (const half_t*)(qs_exp + (size_t)D * 576);
        for (int g = 0; g < 2; g++) {
            int s = g * 32 + lane;
            if (s >= 36) break;
            const uint4* xp = (const uint4*)(xsm + k * FF + s * 32);
            uint4 a = xp[0], b = xp[1];
            float sx = ssm[k * 36 + s] * wt;
            #pragma unroll
            for (int ri = 0; ri < DN1_ROWS; ri++) {
                uint4 w = __ldg((const uint4*)(qs_exp + (size_t)(r0 + ri) * 576) + s);
                float dl = h2f(__ldg(d_exp + (size_t)(r0 + ri) * 36 + s));
                int d = pair_dot(w.x, a.x, a.y) + pair_dot(w.y, a.z, a.w) + pair_dot(w.z, b.x, b.y) + pair_dot(w.w, b.z, b.w);
                acc[ri] += dl * sx * (float)d;
            }
        }
    }
    #pragma unroll
    for (int ri = 0; ri < DN1_ROWS; ri++) {
        float s = warp_sum(acc[ri]);
        if (lane == 0) y[r0 + ri] = s;
    }
}

template <unsigned TY>
__device__ __forceinline__ void moe_down_gg_t(u8* __restrict__ smem, const u8* __restrict__ w2, const u8* __restrict__ tab, int row2, const int* __restrict__ ids, const float* __restrict__ wts,
                                              const signed char* __restrict__ aq, const float* __restrict__ as_, float* __restrict__ y) {
    if constexpr (TY == 20) {
        moe_down_gg_20_t(smem, w2, tab, ids, wts, aq, as_, y);
        return;
    }
    constexpr int LO = gg_lo(TY), HI = gg_hi(TY), TBYTES = HI - LO;
    u8* st = smem;
    signed char* xsm = (signed char*)(smem + TBYTES);
    float* ssm = (float*)(xsm + TOPK * FF);
    const u8* tb = tab;
    if constexpr (TBYTES > 0) {
        for (int k = threadIdx.x; k < TBYTES / 16; k += blockDim.x) ((uint4*)st)[k] = __ldg((const uint4*)(tab + LO) + k);
        tb = st - LO;
    }
    PDL();
    for (int k = threadIdx.x; k < TOPK * (FF / 16); k += blockDim.x) ((uint4*)xsm)[k] = __ldg((const uint4*)aq + k);
    for (int k = threadIdx.x; k < TOPK * (FF / 32); k += blockDim.x) ssm[k] = __ldg(as_ + k);
    __syncthreads();
    int r0 = (blockIdx.x * 8 + (threadIdx.x >> 5)) * DN1_ROWS, lane = threadIdx.x & 31;
    if (r0 >= D) return;
    float acc[DN1_ROWS] = {};
    #pragma unroll 1
    for (int k = 0; k < TOPK; k++) {
        int ex = ids[k];
        if (k + 1 < TOPK) {
            const u8* wn = w2 + ((size_t)ids[k + 1] * D + r0) * row2;
            for (int b = lane * 128; b < row2; b += 32 * 128) {
                asm volatile("prefetch.global.L2 [%0];" :: "l"(wn + b));
                asm volatile("prefetch.global.L2 [%0];" :: "l"(wn + row2 + b));
            }
        }
        float wt = wts[k];
        const signed char* xk = xsm + k * FF;
        const float* sk = ssm + k * (FF / 32);
        const u8* wk = w2 + ((size_t)ex * D + r0) * row2;
        float v[2];
        gg_row_i8_sm_2row<TY, FF>(wk, wk + row2, tb, xk, sk, lane, v);
        acc[0] += v[0] * wt;
        acc[1] += v[1] * wt;
    }
    #pragma unroll
    for (int ri = 0; ri < DN1_ROWS; ri++) {
        float s = warp_sum(acc[ri]);
        if (lane == 0) y[r0 + ri] = s;
    }
}

// (GGUF, 検証と小バッチ prefill) 同じ expert を選んだトークンで dequant を再利用する。
// 活性 xq (全トークン合計 <= 19 KB) は L1 キャッシュに収まるので共有メモリへ写さず __ldg で直接読み、
// gate の UP_ROWS 行と up の UP_ROWS 行を別パスで連続走査してキャッシュ局所性を高めつつレジスタ退避をゼロにする。
// グリッドは (FF / 64, ne)、256 スレッド。動的共有メモリは (HI - LO) + 8*256 バイト
#define UP_CAP 4
#define DN_CAP 8
template <unsigned TY, int NC>
__device__ __forceinline__ void moe_up_gg_sorted_nc(const u8* __restrict__ wg0, const u8* __restrict__ wu0, const u8* __restrict__ tb, int row13,
                                                    const signed char* __restrict__ xq, const float* __restrict__ xs, const int* __restrict__ toks,
                                                    float* __restrict__ out_s, int warp, int lane) {
    if constexpr (NC <= 2) {
        const signed char* xp[NC];
        const float* sp[NC];
        #pragma unroll
        for (int j = 0; j < NC; j++) {
            int tok = toks[j];
            xp[j] = xq + (size_t)tok * D;
            sp[j] = xs + (size_t)tok * (D / 64);
        }
        for (int r = 0; r < UP_ROWS; r += 2) {
            float ag0[NC], ag1[NC];
            gg_row_i8_n2<TY, D, NC>(wg0 + (size_t)r * row13, wg0 + (size_t)(r + 1) * row13, tb, xp, sp, lane, ag0, ag1);
            #pragma unroll
            for (int j = 0; j < NC; j++) {
                float g0 = warp_sum(ag0[j]), g1 = warp_sum(ag1[j]);
                if (lane == 0) out_s[j * 64 + warp * UP_ROWS + r] = g0, out_s[j * 64 + warp * UP_ROWS + r + 1] = g1;
            }
        }
        for (int r = 0; r < UP_ROWS; r += 2) {
            float au0[NC], au1[NC];
            gg_row_i8_n2<TY, D, NC>(wu0 + (size_t)r * row13, wu0 + (size_t)(r + 1) * row13, tb, xp, sp, lane, au0, au1);
            #pragma unroll
            for (int j = 0; j < NC; j++) {
                float u0 = warp_sum(au0[j]), u1 = warp_sum(au1[j]);
                if (lane == 0) {
                    int idx = j * 64 + warp * UP_ROWS + r;
                    out_s[idx] = situ(out_s[idx], u0);
                    out_s[idx + 1] = situ(out_s[idx + 1], u1);
                }
            }
        }
    } else {
        for (int r = 0; r < UP_ROWS; r++) {
            float ag[NC];
            gg_row_i8_n<TY, D, NC>(wg0 + (size_t)r * row13, tb, xq, xs, toks, lane, ag);
            #pragma unroll
            for (int j = 0; j < NC; j++) {
                float g = warp_sum(ag[j]);
                if (lane == 0) out_s[j * 64 + warp * UP_ROWS + r] = g;
            }
        }
        for (int r = 0; r < UP_ROWS; r++) {
            float au[NC];
            gg_row_i8_n<TY, D, NC>(wu0 + (size_t)r * row13, tb, xq, xs, toks, lane, au);
            #pragma unroll
            for (int j = 0; j < NC; j++) {
                float u = warp_sum(au[j]);
                if (lane == 0) {
                    int idx = j * 64 + warp * UP_ROWS + r;
                    out_s[idx] = situ(out_s[idx], u);
                }
            }
        }
    }
}

template <unsigned TY>
__device__ __forceinline__ void moe_up_gg_sorted_t(u8* __restrict__ smem, const u8* __restrict__ w13, const u8* __restrict__ tab, int row13,
                                                   const int* __restrict__ order, const int* __restrict__ off, const signed char* __restrict__ xq, const float* __restrict__ xs, signed char* __restrict__ aq, float* __restrict__ as_) {
    constexpr int LO = gg_lo(TY), HI = gg_hi(TY), TBYTES = HI - LO;
    __shared__ int toks[UP_CAP];
    u8* st = smem;
    float* out_s = (float*)(smem + TBYTES);
    const u8* tb = tab;
    PDL();
    int e = moe_gg_expert(off, blockIdx.y);
    if (e < 0) return;
    if constexpr (TBYTES > 0) {
        for (int k = threadIdx.x; k < TBYTES / 16; k += blockDim.x) ((uint4*)st)[k] = __ldg((const uint4*)(tab + LO) + k);
        tb = st - LO;
    }
    int beg = off[e], end = off[e + 1];
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, i_blk = blockIdx.x * 64, i0 = i_blk + warp * UP_ROWS;
    if constexpr (TY == 20) {
        int nb = row13 / 18;
        const u8* w_exp = w13 + (size_t)e * (2 * FF) * row13;
        const u8* qs_g = w_exp + (size_t)i0 * nb * 16;
        const u8* qs_u = qs_g + (size_t)FF * nb * 16;
        const half_t* d_g = (const half_t*)(w_exp + (size_t)(2 * FF) * nb * 16) + (size_t)i0 * nb;
        const half_t* d_u = d_g + (size_t)FF * nb;
        for (int c0 = beg; c0 < end; c0 += UP_CAP) {
            int cnt = min(UP_CAP, end - c0);
            if (c0 > beg) __syncthreads();
            if (tid < cnt) toks[tid] = order[c0 + tid] / TOPK;
            __syncthreads();
            for (int r = 0; r < UP_ROWS; r++) {
                float ag[UP_CAP];
                gg_row_i8_n_planar<TY, D, UP_CAP>(qs_g + (size_t)r * nb * 16, d_g + (size_t)r * nb, xq, xs, toks, cnt, lane, ag);
                #pragma unroll
                for (int j = 0; j < UP_CAP; j++) {
                    if (j >= cnt) break;
                    float g = warp_sum(ag[j]);
                    if (lane == 0) out_s[j * 64 + warp * UP_ROWS + r] = g;
                }
            }
            for (int r = 0; r < UP_ROWS; r++) {
                float au[UP_CAP];
                gg_row_i8_n_planar<TY, D, UP_CAP>(qs_u + (size_t)r * nb * 16, d_u + (size_t)r * nb, xq, xs, toks, cnt, lane, au);
                #pragma unroll
                for (int j = 0; j < UP_CAP; j++) {
                    if (j >= cnt) break;
                    float u = warp_sum(au[j]);
                    if (lane == 0) {
                        int idx = j * 64 + warp * UP_ROWS + r;
                        out_s[idx] = situ(out_s[idx], u);
                    }
                }
            }
            __syncthreads();
            for (int w = warp; w < cnt * 2; w += 8) gg_store_aq(out_s + (w >> 1) * 64, i_blk, order[c0 + (w >> 1)], aq, as_, w & 1, lane);
        }
        return;
    }
    const u8* wg0 = w13 + ((size_t)e * 2 * FF + i0) * row13;
    const u8* wu0 = wg0 + (size_t)FF * row13;
    for (int c0 = beg; c0 < end; c0 += UP_CAP) {
        int cnt = min(UP_CAP, end - c0);
        if (c0 > beg) __syncthreads();
        if (tid < cnt) toks[tid] = order[c0 + tid] / TOPK;
        __syncthreads();
        if (cnt == 1) moe_up_gg_sorted_nc<TY, 1>(wg0, wu0, tb, row13, xq, xs, toks, out_s, warp, lane);
        else if (cnt == 2) moe_up_gg_sorted_nc<TY, 2>(wg0, wu0, tb, row13, xq, xs, toks, out_s, warp, lane);
        else if (cnt == 3) moe_up_gg_sorted_nc<TY, 3>(wg0, wu0, tb, row13, xq, xs, toks, out_s, warp, lane);
        else moe_up_gg_sorted_nc<TY, 4>(wg0, wu0, tb, row13, xq, xs, toks, out_s, warp, lane);
        __syncthreads();
        for (int w = warp; w < cnt * 2; w += 8) gg_store_aq(out_s + (w >> 1) * 64, i_blk, order[c0 + (w >> 1)], aq, as_, w & 1, lane);
    }
}

// (GGUF, 検証と小バッチ prefill) down も int8 活性 aq / as_ を共有メモリに載せて dp4a で計算する。
// 1 ブロック 256 スレッド (8 ワープ x DN_ROWS = 32 行) で活性読み込みを 32 行で共有する。
// グリッドは (D / 32, ne)、256 スレッド。動的共有メモリは (HI - LO) + 8*FF + 8*144 バイト
#define DN_ROWS 4
template <unsigned TY, int NC>
__device__ __forceinline__ void moe_down_gg_sorted_nc(const u8* __restrict__ w0, const u8* __restrict__ tb, int row2, const signed char* __restrict__ xsm, const float* __restrict__ ssm,
                                                      const int* __restrict__ as, float* __restrict__ yd, int r0, int lane) {
    for (int ri = 0; ri < DN_ROWS; ri++) {
        float acc[NC];
        gg_row_i8_sm<TY, FF, NC>(w0 + (size_t)ri * row2, tb, xsm, ssm, lane, acc);
        #pragma unroll
        for (int j = 0; j < NC; j++) {
            float s = warp_sum(acc[j]);
            if (lane == 0) yd[(size_t)as[j] * D + r0 + ri] = s;
        }
    }
}

template <int NC>
__device__ __forceinline__ void moe_down_gg_sorted_20_nc(const u8* __restrict__ qs_exp, const half_t* __restrict__ d_exp, const unsigned short* __restrict__ iq4_pair,
                                                          const signed char* __restrict__ xsm, const float* __restrict__ ssm,
                                                          const int* __restrict__ as, float* __restrict__ yd, int r0, int cnt, int lane) {
    for (int ri = 0; ri < DN_ROWS; ri++) {
        float acc[NC] = {};
        const uint4* qp = (const uint4*)(qs_exp + (size_t)(r0 + ri) * 576);
        const half_t* dp = d_exp + (size_t)(r0 + ri) * 36;
        for (int g = 0; g < 2; g++) {
            int s = g * 32 + lane;
            if (s >= 36) break;
            uint4 w = __ldg(qp + s);
            float dl = h2f(__ldg(dp + s));
            unsigned qw0 = (unsigned)iq4_pair[w.x & 255u] | ((unsigned)iq4_pair[(w.x >> 8) & 255u] << 16);
            unsigned qw1 = (unsigned)iq4_pair[(w.x >> 16) & 255u] | ((unsigned)iq4_pair[w.x >> 24] << 16);
            unsigned qw2 = (unsigned)iq4_pair[w.y & 255u] | ((unsigned)iq4_pair[(w.y >> 8) & 255u] << 16);
            unsigned qw3 = (unsigned)iq4_pair[(w.y >> 16) & 255u] | ((unsigned)iq4_pair[w.y >> 24] << 16);
            int d0[NC];
            #pragma unroll
            for (int j = 0; j < NC; j++) {
                if (j >= cnt) break;
                uint4 a = *(const uint4*)(xsm + j * FF + s * 32);
                d0[j] = dp4a(qw0, a.x, dp4a(qw1, a.y, dp4a(qw2, a.z, dp4a(qw3, a.w, 0))));
            }
            qw0 = (unsigned)iq4_pair[w.z & 255u] | ((unsigned)iq4_pair[(w.z >> 8) & 255u] << 16);
            qw1 = (unsigned)iq4_pair[(w.z >> 16) & 255u] | ((unsigned)iq4_pair[w.z >> 24] << 16);
            qw2 = (unsigned)iq4_pair[w.w & 255u] | ((unsigned)iq4_pair[(w.w >> 8) & 255u] << 16);
            qw3 = (unsigned)iq4_pair[(w.w >> 16) & 255u] | ((unsigned)iq4_pair[w.w >> 24] << 16);
            #pragma unroll
            for (int j = 0; j < NC; j++) {
                if (j >= cnt) break;
                uint4 b = *(const uint4*)(xsm + j * FF + s * 32 + 16);
                int d = dp4a(qw0, b.x, dp4a(qw1, b.y, dp4a(qw2, b.z, dp4a(qw3, b.w, d0[j]))));
                acc[j] += dl * ssm[j * 36 + s] * (float)d;
            }
        }
        #pragma unroll
        for (int j = 0; j < NC; j++) {
            if (j >= cnt) break;
            float s = warp_sum(acc[j]);
            if (lane == 0) yd[(size_t)as[j] * D + r0 + ri] = s;
        }
    }
}

__device__ __forceinline__ void moe_down_gg_sorted_20_t(u8* __restrict__ smem, const u8* __restrict__ w2, const u8* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ off,
                                                        const signed char* __restrict__ aq, const float* __restrict__ as_, float* __restrict__ yd) {
    __shared__ int as[DN_CAP];
    __shared__ unsigned short iq4_pair[256];
    signed char* xsm = (signed char*)smem;
    float* ssm = (float*)(xsm + DN_CAP * FF);
    PDL();
    int e = moe_gg_expert(off, blockIdx.y);
    if (e < 0) return;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, r0 = (blockIdx.x * 8 + warp) * DN_ROWS;
    iq4_pair[tid] = (unsigned short)((unsigned)tab[GG_IQ4NL + (tid & 15)] | ((unsigned)tab[GG_IQ4NL + (tid >> 4)] << 8));
    int beg = off[e], end = off[e + 1];
    const u8* qs_exp = w2 + (size_t)e * D * 648;
    const half_t* d_exp = (const half_t*)(qs_exp + (size_t)D * 576);
    for (int c0 = beg; c0 < end; c0 += DN_CAP) {
        int cnt = min(DN_CAP, end - c0);
        __syncthreads();
        if (tid < cnt) as[tid] = order[c0 + tid];
        for (int j = 0; j < cnt; j++) {
            int a = order[c0 + j];
            if (tid < FF / 16) ((uint4*)(xsm + j * FF))[tid] = __ldg((const uint4*)(aq + (size_t)a * FF) + tid);
            if (tid < FF / 32) ssm[j * 36 + tid] = __ldg(as_ + (size_t)a * 36 + tid);
        }
        __syncthreads();
        if (cnt == 1) moe_down_gg_sorted_20_nc<1>(qs_exp, d_exp, iq4_pair, xsm, ssm, as, yd, r0, 1, lane);
        else if (cnt == 2) moe_down_gg_sorted_20_nc<2>(qs_exp, d_exp, iq4_pair, xsm, ssm, as, yd, r0, 2, lane);
        else if (cnt == 3) moe_down_gg_sorted_20_nc<3>(qs_exp, d_exp, iq4_pair, xsm, ssm, as, yd, r0, 3, lane);
        else if (cnt == 4) moe_down_gg_sorted_20_nc<4>(qs_exp, d_exp, iq4_pair, xsm, ssm, as, yd, r0, 4, lane);
        else moe_down_gg_sorted_20_nc<DN_CAP>(qs_exp, d_exp, iq4_pair, xsm, ssm, as, yd, r0, cnt, lane);
    }
}

template <unsigned TY>
__device__ __forceinline__ void moe_down_gg_sorted_t(u8* __restrict__ smem, const u8* __restrict__ w2, const u8* __restrict__ tab, int row2, const int* __restrict__ order, const int* __restrict__ off,
                                                     const signed char* __restrict__ aq, const float* __restrict__ as_, float* __restrict__ yd) {
    if constexpr (TY == 20) {
        moe_down_gg_sorted_20_t(smem, w2, tab, order, off, aq, as_, yd);
        return;
    }
    constexpr int LO = gg_lo(TY), HI = gg_hi(TY), TBYTES = HI - LO;
    __shared__ int as[DN_CAP];
    u8* st = smem;
    signed char* xsm = (signed char*)(smem + TBYTES);
    float* ssm = (float*)(xsm + DN_CAP * FF);
    const u8* tb = tab;
    PDL();
    int e = moe_gg_expert(off, blockIdx.y);
    if (e < 0) return;
    if constexpr (TBYTES > 0) {
        for (int k = threadIdx.x; k < TBYTES / 16; k += blockDim.x) ((uint4*)st)[k] = __ldg((const uint4*)(tab + LO) + k);
        tb = st - LO;
    }
    int beg = off[e], end = off[e + 1];
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, r0 = (blockIdx.x * 8 + warp) * DN_ROWS;
    const u8* w0 = w2 + ((size_t)e * D + r0) * row2;
    for (int c0 = beg; c0 < end; c0 += DN_CAP) {
        int cnt = min(DN_CAP, end - c0);
        __syncthreads();
        if (tid < cnt) as[tid] = order[c0 + tid];
        for (int j = 0; j < cnt; j++) {
            int a = order[c0 + j];
            if (tid < FF / 16) ((uint4*)(xsm + j * FF))[tid] = __ldg((const uint4*)(aq + (size_t)a * FF) + tid);
            if (tid < FF / 32) ssm[j * (FF / 32) + tid] = __ldg(as_ + (size_t)a * (FF / 32) + tid);
        }
        __syncthreads();
        if (cnt == 1) moe_down_gg_sorted_nc<TY, 1>(w0, tb, row2, xsm, ssm, as, yd, r0, lane);
        else if (cnt == 2) moe_down_gg_sorted_nc<TY, 2>(w0, tb, row2, xsm, ssm, as, yd, r0, lane);
        else if (cnt == 3) moe_down_gg_sorted_nc<TY, 3>(w0, tb, row2, xsm, ssm, as, yd, r0, lane);
        else if (cnt == 4) moe_down_gg_sorted_nc<TY, 4>(w0, tb, row2, xsm, ssm, as, yd, r0, lane);
        else {
            for (int ri = 0; ri < DN_ROWS; ri++) {
                float acc[8];
                gg_row_i8_sm8<TY, FF>(w0 + (size_t)ri * row2, tb, xsm, ssm, cnt, lane, acc);
                #pragma unroll
                for (int j = 0; j < 8; j++) {
                    if (j >= cnt) break;
                    float s = warp_sum(acc[j]);
                    if (lane == 0) yd[(size_t)as[j] * D + r0 + ri] = s;
                }
            }
        }
    }
}

// 形式ごとに別々の __global__ カーネルとして実体化する (レジスタ数・占有率の最適化)
#define GG_KERNELS(TY) \
extern "C" __global__ void __launch_bounds__(256, 4) moe_up_gg_##TY(const u8* __restrict__ w13, const u8* __restrict__ tab, int row13, const int* __restrict__ ids, \
                                                                    const signed char* __restrict__ xq, const float* __restrict__ xs, signed char* __restrict__ aq, float* __restrict__ as_) { \
    extern __shared__ __align__(16) u8 smem[]; \
    moe_up_gg_t<TY>(smem, w13, tab, row13, ids, xq, xs, aq, as_); \
} \
extern "C" __global__ void __launch_bounds__(256, 4) moe_down_gg_##TY(const u8* __restrict__ w2, const u8* __restrict__ tab, int row2, const int* __restrict__ ids, const float* __restrict__ wts, \
                                                                      const signed char* __restrict__ aq, const float* __restrict__ as_, float* __restrict__ y) { \
    extern __shared__ __align__(16) u8 smem[]; \
    moe_down_gg_t<TY>(smem, w2, tab, row2, ids, wts, aq, as_, y); \
} \
extern "C" __global__ void __launch_bounds__(256, 4) moe_up_gg_sorted_##TY(const u8* __restrict__ w13, const u8* __restrict__ tab, int row13, const int* __restrict__ order, const int* __restrict__ off, \
                                                                           const signed char* __restrict__ xq, const float* __restrict__ xs, signed char* __restrict__ aq, float* __restrict__ as_) { \
    extern __shared__ __align__(16) u8 smem[]; \
    moe_up_gg_sorted_t<TY>(smem, w13, tab, row13, order, off, xq, xs, aq, as_); \
} \
extern "C" __global__ void __launch_bounds__(256, 4) moe_down_gg_sorted_##TY(const u8* __restrict__ w2, const u8* __restrict__ tab, int row2, const int* __restrict__ order, const int* __restrict__ off, \
                                                                             const signed char* __restrict__ aq, const float* __restrict__ as_, float* __restrict__ yd) { \
    extern __shared__ __align__(16) u8 smem[]; \
    moe_down_gg_sorted_t<TY>(smem, w2, tab, row2, order, off, aq, as_, yd); \
}

GG_KERNELS(19)
GG_KERNELS(29)
GG_KERNELS(16)
GG_KERNELS(17)
GG_KERNELS(22)
GG_KERNELS(18)
GG_KERNELS(21)
GG_KERNELS(42)
GG_KERNELS(20)

#define GG_DISPATCH(ty, CALL) \
    switch (ty) { \
    case 19: CALL(19); break; case 29: CALL(29); break; case 16: CALL(16); break; case 17: CALL(17); break; \
    case 22: CALL(22); break; case 18: CALL(18); break; case 21: CALL(21); break; case 42: CALL(42); break; \
    case 20: CALL(20); break; }

// (prefill 用) gate/up が交互に並ぶ [n][2FF] に SITU をかけ、32 要素ごとに int8 量子化して aq / as_ に書く。
// グリッドは (n * (FF / 32) + 7) / 8、256 スレッド (1 ワープが 1 組の 32 要素)
extern "C" __global__ void situ_q8_32(const float* __restrict__ gu, signed char* __restrict__ aq, float* __restrict__ as_, int n) {
    PDL();
    int gw = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31, G = FF / 32;
    if (gw >= n * G) return;
    int a = gw / G, g = gw % G, j = g * 32 + lane;
    float2 v2 = ((const float2*)(gu + (size_t)a * 2 * FF))[j];
    float v = situ(v2.x, v2.y), mx = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    float sc = mx > 0.f ? mx / 127.f : 1.f;
    aq[(size_t)a * FF + j] = (signed char)__float2int_rn(v / sc);
    if (lane == 0) as_[(size_t)a * G + g] = sc;
}

// 重みのスケール単位が 16 要素の形式 (IQ1_M, IQ2_XS, IQ2_S)
__device__ constexpr bool gg_scale16(unsigned ty) { return ty == 29 || ty == 17 || ty == 22; }

// (GGUF, prefill) 全 9 形式を int8 テンソルコア (mma_s8) で掛ける。
// ブロックは 64 行 x 128 割り当て、256 スレッド (8 ワープ: M 方向 4 x N 方向 2)。格子表は動的共有メモリに 1 回だけ写す。
// 16 要素スケールの形式は mma_s8 の前半 k=0..15 と後半 k=16..31 を分けてスケールを掛ける。
// グリッドは (rows / 64, 使われうる expert の数)、256 スレッド。動的共有メモリは (HI - LO) バイト
#define GG8_N 128
template <unsigned TY> __device__ __forceinline__ void moe_gg_gemm_i8_t(u8* smem, const u8* w, const u8* tab, int rb, int K, int rows,
                                                                        const int* order, const int* off, const signed char* xq, const float* xs,
                                                                        int xdiv, int xgrp, float* y, int inter, unsigned* Ws, unsigned* Xs,
                                                                        float (*sws)[4], float (*sxs)[GG8_N], int* as) {
    constexpr int LO = gg_lo(TY), HI = gg_hi(TY), TBYTES = HI - LO, GB = gg_group_bytes(TY);
    constexpr bool S16 = gg_scale16(TY);
    PDL();
    int e = moe_gg_expert(off, blockIdx.y);
    if (e < 0) return;
    int beg = off[e], end = off[e + 1];
    const u8* tb = tab;
    if constexpr (TBYTES > 0) {
        for (int k = threadIdx.x; k < TBYTES / 16; k += blockDim.x) ((uint4*)smem)[k] = ((const uint4*)(tab + LO))[k];
        tb = smem - LO;
    }
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp & 3, wn = warp >> 2;
    int g = lane >> 2, t = lane & 3, r0 = blockIdx.x * 64, G = K / xgrp;
    const u8* we = w + ((size_t)e * rows + r0) * rb;
    int nb_p = rb / 18;
    const u8* w_exp = w + (size_t)e * rows * rb;
    const u8* qs_base = w_exp + (size_t)r0 * nb_p * 16;
    const half_t* d_base = (const half_t*)(w_exp + (size_t)rows * nb_p * 16) + (size_t)r0 * nb_p;
    for (int c0 = beg; c0 < end; c0 += GG8_N) {
        __syncthreads();
        if (tid < GG8_N) as[tid] = c0 + tid < end ? order[c0 + tid] : -1;
        __syncthreads();
        int nj = min(max(min(end - c0, GG8_N) - 64 * wn, 0), 64);
        int xj0 = tid >> 2, xc0 = (tid & 3) * 4, xa0 = as[xj0];
        int xj1 = (tid + 256) >> 2, xc1 = ((tid + 256) & 3) * 4, xa1 = as[xj1];
        int ss = tid >> 7, sj = tid & 127, sa = as[sj];
        uint4 xv0, xv1;
        float sv;
        auto fetch_x = [&](int k0) {
            xv0 = xa0 >= 0 ? *(const uint4*)(xq + (size_t)(xa0 / xdiv) * K + k0 + xc0 * 4) : make_uint4(0, 0, 0, 0);
            xv1 = xa1 >= 0 ? *(const uint4*)(xq + (size_t)(xa1 / xdiv) * K + k0 + xc1 * 4) : make_uint4(0, 0, 0, 0);
            sv = sa >= 0 ? xs[(size_t)(sa / xdiv) * G + (k0 + 32 * ss) / xgrp] : 0.f;
        };
        float acc[8][4] = {};
        fetch_x(0);
        for (int k0 = 0; k0 < K; k0 += 64) {
            __syncthreads();
            // 重み: 64 行 x 64 要素 = 512 組 (256 スレッドで 1 スレッド 2 組)
            #pragma unroll
            for (int q = 0; q < 2; q++) {
                int u = tid + q * 256, r = u >> 3, kl = u & 7, k = k0 + kl * 8;
                unsigned qv[2];
                float dl;
                if constexpr (TY == 20) {
                    gg_lane8_i8_planar<TY>(qs_base + (size_t)r * nb_p * 16, d_base + (size_t)r * nb_p, k, qv, dl);
                } else {
                    gg_lane8_i8<TY>(we + (size_t)r * rb + (k >> 8) * GB, tb, (k & 255) >> 3, qv, dl);
                }
                *(uint2*)(Ws + r * Q8ST + kl * 2) = make_uint2(qv[0], qv[1]);
                if constexpr (S16) {
                    if ((kl & 1) == 0) sws[r][kl >> 1] = dl;
                } else {
                    if ((kl & 3) == 0) sws[r][kl >> 2] = dl;
                }
            }
            *(uint4*)(Xs + xj0 * Q8ST + xc0) = xv0;
            *(uint4*)(Xs + xj1 * Q8ST + xc1) = xv1;
            sxs[ss][sj] = sv;
            __syncthreads();
            if (k0 + 64 < K) fetch_x(k0 + 64);
            unsigned a[2][4];
            #pragma unroll
            for (int kk = 0; kk < 2; kk++)
                ldsm4(Ws + (wm * 16 + (lane & 8) + (lane & 7)) * Q8ST + kk * 8 + (lane >> 4) * 4, a[kk]);
            int rw = wm * 16 + g;
            if constexpr (S16) {
                float w0[4] = {sws[rw][0], sws[rw][1], sws[rw][2], sws[rw][3]};
                float w1[4] = {sws[rw + 8][0], sws[rw + 8][1], sws[rw + 8][2], sws[rw + 8][3]};
                #pragma unroll
                for (int j = 0; j < 8; j++) {
                    if (j * 8 >= nj) break;
                    int c = wn * 64 + j * 8;
                    unsigned b[2][2];
                    ldsm4(Xs + (c + (lane & 7)) * Q8ST + (lane >> 3) * 4, &b[0][0]);
                    float2 x0 = *(const float2*)&sxs[0][c + 2 * t], x1 = *(const float2*)&sxs[1][c + 2 * t];
                    int s0[4] = {}, s1[4] = {}, s2[4] = {}, s3[4] = {};
                    unsigned a0[4] = {a[0][0], a[0][1], 0u, 0u}, a1[4] = {0u, 0u, a[0][2], a[0][3]};
                    unsigned a2[4] = {a[1][0], a[1][1], 0u, 0u}, a3[4] = {0u, 0u, a[1][2], a[1][3]};
                    mma_s8(s0, a0, b[0][0], 0u);
                    mma_s8(s1, a1, 0u, b[0][1]);
                    mma_s8(s2, a2, b[1][0], 0u);
                    mma_s8(s3, a3, 0u, b[1][1]);
                    acc[j][0] += ((float)s0[0] * w0[0] + (float)s1[0] * w0[1]) * x0.x + ((float)s2[0] * w0[2] + (float)s3[0] * w0[3]) * x1.x;
                    acc[j][1] += ((float)s0[1] * w0[0] + (float)s1[1] * w0[1]) * x0.y + ((float)s2[1] * w0[2] + (float)s3[1] * w0[3]) * x1.y;
                    acc[j][2] += ((float)s0[2] * w1[0] + (float)s1[2] * w1[1]) * x0.x + ((float)s2[2] * w1[2] + (float)s3[2] * w1[3]) * x1.x;
                    acc[j][3] += ((float)s0[3] * w1[0] + (float)s1[3] * w1[1]) * x0.y + ((float)s2[3] * w1[2] + (float)s3[3] * w1[3]) * x1.y;
                }
            } else {
                float w00 = sws[rw][0], w01 = sws[rw + 8][0], w10 = sws[rw][1], w11 = sws[rw + 8][1];
                #pragma unroll
                for (int j = 0; j < 8; j++) {
                    if (j * 8 >= nj) break;
                    int c = wn * 64 + j * 8;
                    unsigned b[2][2];
                    ldsm4(Xs + (c + (lane & 7)) * Q8ST + (lane >> 3) * 4, &b[0][0]);
                    float2 x0 = *(const float2*)&sxs[0][c + 2 * t], x1 = *(const float2*)&sxs[1][c + 2 * t];
                    int s0[4] = {}, s1[4] = {};
                    mma_s8(s0, a[0], b[0][0], b[0][1]);
                    mma_s8(s1, a[1], b[1][0], b[1][1]);
                    acc[j][0] += (float)s0[0] * x0.x * w00 + (float)s1[0] * x1.x * w10;
                    acc[j][1] += (float)s0[1] * x0.y * w00 + (float)s1[1] * x1.y * w10;
                    acc[j][2] += (float)s0[2] * x0.x * w01 + (float)s1[2] * x1.x * w11;
                    acc[j][3] += (float)s0[3] * x0.y * w01 + (float)s1[3] * x1.y * w11;
                }
            }
        }
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            if (j * 8 >= nj) break;
            #pragma unroll
            for (int c = 0; c < 4; c++) {
                int col = wn * 64 + j * 8 + 2 * t + (c & 1), r = r0 + wm * 16 + g + (c >> 1) * 8;
                if (as[col] >= 0) {
                    int o = inter ? (r < rows / 2 ? 2 * r : 2 * (r - rows / 2) + 1) : r;
                    y[(size_t)as[col] * rows + o] = acc[j][c];
                }
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 2) moe_gg_gemm_i8(const u8* w, const u8* tab, unsigned ty, int rb, int K, int rows,
                                                                 const int* order, const int* off, const signed char* xq, const float* xs,
                                                                 int xdiv, int xgrp, float* y, int inter) {
    extern __shared__ __align__(16) u8 smem[];
    __shared__ __align__(16) unsigned Ws[64 * Q8ST], Xs[GG8_N * Q8ST];
    __shared__ float sws[64][4], sxs[2][GG8_N];
    __shared__ int as[GG8_N];
#define GEMM8(TY) moe_gg_gemm_i8_t<TY>(smem, w, tab, rb, K, rows, order, off, xq, xs, xdiv, xgrp, y, inter, Ws, Xs, sws, sxs, as)
    GG_DISPATCH(ty, GEMM8)
#undef GEMM8
}

// ---- (GGUF) 出力層を IQ4_XS のまま読む ----
// 256 要素 136 バイトのブロック: d (f16), scales_h (u16), scales_l[4], qs[128]。32 要素の組 ib の値は
// d * (ls - 32) * kvalues[4bit] で、組の前半 16 要素が qs の下位、後半 16 要素が上位の 4bit。
// レーン i の 8 要素 (i * 8 から) は、組 ib = i / 4 の qs[ib * 16 + (i & 1) * 8 ..] の 8 バイトの、i & 2 なら上位の 4bit
#define IQ4XS_ROW (D / 256 * 136)

// y[t][r] = sum_c W[r][c] x[t][c] (T <= 8)。mv_s6 と同じ tensor core (mma_f16) で 32 行 x 最大 8 トークンを 1 回の重み読み込みで計算する。
// 8 ワープが 72 個の 32 要素サブブロック (D = 2304 = 9 * 256) を 9 個ずつ分ける。グリッドは rows / 32、256 スレッド。
// y が 0 なら書かない。best が 0 でなければ、トークン t の行 r < vocab の最大の (値, 位置) を softcap と同じ鍵で best[t] に atomicMax する
// (softcap は単調なので、最大の位置は変わらない。best は先に 0 にしておく)
extern "C" __global__ void __launch_bounds__(256) mv_iq4xs(const u8* __restrict__ w, const u8* __restrict__ tab, const float* __restrict__ x, float* __restrict__ y, int rows, int T,
                                                           int vocab, unsigned long long* __restrict__ best) {
    __shared__ float red[7][32][8];
    __shared__ unsigned short kvh[16];
    int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5, g = lane >> 2, q = lane & 3, r0 = blockIdx.x * 32;
    if (tid < 16) kvh[tid] = f2h((float)(signed char)tab[GG_IQ4NL + tid]);
    for (int i = tid; i < 32 * IQ4XS_ROW / 128; i += 256) asm volatile("prefetch.global.L2 [%0];" :: "l"(w + (size_t)r0 * IQ4XS_ROW + i * 128));
    __syncthreads();
    PDL();
    bool tok = g < T;
    const float* xr = x + (size_t)(tok ? g : 0) * D + 8 * q;
    int sh = (q & 2) * 2, qoff = (q & 1) * 8;
    auto n2h = [&](unsigned u, int off) -> unsigned {
        unsigned h0 = kvh[(u >> (off + sh)) & 15];
        unsigned h1 = kvh[(u >> (off + 8 + sh)) & 15];
        return h0 | (h1 << 16);
    };
    float c[8] = {};
    for (int sb = wp; sb < D / 32; sb += 8) {
        int blk = sb >> 3, ib = sb & 7, kbase = sb * 32;
        uint2 b[4];
        float s[4];
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            const u8* p = w + (size_t)min(r0 + g + 8 * i, rows - 1) * IQ4XS_ROW + blk * 136;
            int ls = ((p[4 + (ib >> 1)] >> (4 * (ib & 1))) & 15) | (((gg_a16(p + 2) >> (2 * ib)) & 3) << 4);
            s[i] = h2f((half_t)gg_a16(p)) * (float)(ls - 32);
            b[i] = __ldg((const uint2*)(p + 8 + ib * 16 + qoff));
        }
        float t[8] = {};
        #pragma unroll
        for (int j = 0; j < 2; j++) {
            float4 v = tok ? __ldg((const float4*)(xr + kbase) + j) : make_float4(0.f, 0.f, 0.f, 0.f);
            unsigned b0 = h2pack(v.x, v.y), b1 = h2pack(v.z, v.w);
            unsigned u0 = j == 0 ? b[0].x : b[0].y, u1 = j == 0 ? b[1].x : b[1].y;
            unsigned u2 = j == 0 ? b[2].x : b[2].y, u3 = j == 0 ? b[3].x : b[3].y;
            unsigned A0[4] = {n2h(u0, 0), n2h(u1, 0), n2h(u0, 16), n2h(u1, 16)};
            unsigned A1[4] = {n2h(u2, 0), n2h(u3, 0), n2h(u2, 16), n2h(u3, 16)};
            mma_f16(t, A0, b0, b1);
            mma_f16(t + 4, A1, b0, b1);
        }
        #pragma unroll
        for (int i = 0; i < 8; i++) c[i] += t[i] * s[i / 2];
    }
    if (wp) {
        #pragma unroll
        for (int i = 0; i < 8; i++) red[wp - 1][lane][i] = c[i];
    }
    __syncthreads();
    if (wp) return;
    // レーン (g, q) は行 r0 + g + 8i、トークン 2q + j を持つ
    #pragma unroll
    for (int j = 0; j < 2; j++) {
        int tt = 2 * q + j;
        unsigned long long kb = 0;
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            int r = r0 + g + 8 * i;
            if (r >= rows || tt >= T) continue;
            float v = c[2 * i + j];
            #pragma unroll
            for (int m = 0; m < 7; m++) v += red[m][lane][2 * i + j];
            if (y) y[(size_t)tt * rows + r] = v;
            if (best && r < vocab) {
                unsigned u = __float_as_uint(v);
                u = u & 0x80000000u ? ~u : u | 0x80000000u;
                kb = max(kb, (unsigned long long)u << 32 | (0xffffffffu - (unsigned)r));
            }
        }
        if (best) {
            // 同じ q (同じトークン) の 8 レーン (g = 0..7) でまとめる
            #pragma unroll
            for (int o = 16; o >= 4; o >>= 1) kb = max(kb, __shfl_xor_sync(0xffffffffu, kb, o));
            if (g == 0 && kb) atomicMax(best + tt, kb);
        }
    }
}

// 行 r0 + blockIdx.x を BF16 にして out[blockIdx.x] に書く (下書きモデルが出力層を行列積で読むため)
extern "C" __global__ void iq4xs_to_bf16(const u8* w, const u8* tab, int r0, bf16* out) {
    PDL();
    const u8* p0 = w + (size_t)(r0 + blockIdx.x) * IQ4XS_ROW;
    for (int k = threadIdx.x; k < D; k += blockDim.x) {
        const u8* p = p0 + (k >> 8) * 136;
        int e = k & 255, ib = e >> 5, j = e & 15;
        int ls = ((p[4 + (ib >> 1)] >> (4 * (ib & 1))) & 15) | (((gg_u16(p + 2) >> (2 * ib)) & 3) << 4);
        int nib = (p[8 + ib * 16 + j] >> ((e & 16) ? 4 : 0)) & 15;
        out[(size_t)blockIdx.x * D + k] = f2bf(h2f((half_t)gg_u16(p)) * (float)(ls - 32) * (float)(signed char)tab[GG_IQ4NL + nib]);
    }
}

// ---- QSA (Qwen Sparse Attention) Indexer ----

__device__ __forceinline__ void qsa_rope_128(float& v0, float& v1, int i, int pos, float theta) {
    if (theta <= 0.f) return;
    float angle = (float)pos * powf(theta, -(float)i * (1.f / 64.f));
    float s, c;
    __sincosf(angle, &s, &c);
    float a = v0 * c - v1 * s;
    float b = v1 * c + v0 * s;
    v0 = a;
    v1 = b;
}

__device__ __forceinline__ void qsa_emit_k_blk(const float* r0, const float* r1, const float* r2, const float* r3, const half_t* wk, const float* k_norm_w,
                                               half_t* k_comp, int blk, float rope_theta) {
    __shared__ float4 smean[D / 4];
    __shared__ float sx[128];
    __shared__ float sred[4];
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float4 *p0 = (const float4*)r0, *p1 = (const float4*)r1, *p2 = (const float4*)r2, *p3 = (const float4*)r3;
    for (int i = tid; i < D / 4; i += 128) {
        float4 a = p0[i], b = p1[i], c = p2[i], d = p3[i];
        smean[i] = make_float4(0.25f * (a.x + b.x + c.x + d.x), 0.25f * (a.y + b.y + c.y + d.y),
                               0.25f * (a.z + b.z + c.z + d.z), 0.25f * (a.w + b.w + c.w + d.w));
    }
    __syncthreads();
    for (int g = 0; g < 8; g++) {
        int r = warp * 32 + g * 4;
        const uint2* w0 = (const uint2*)(wk + (size_t)(r + 0) * D);
        const uint2* w1 = (const uint2*)(wk + (size_t)(r + 1) * D);
        const uint2* w2 = (const uint2*)(wk + (size_t)(r + 2) * D);
        const uint2* w3 = (const uint2*)(wk + (size_t)(r + 3) * D);
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
        for (int i = lane; i < D / 4; i += 32) {
            float4 xv = smean[i];
            uint2 u0 = w0[i], u1 = w1[i], u2 = w2[i], u3 = w3[i];
            float2 f00 = h2f2(u0.x), f01 = h2f2(u0.y);
            float2 f10 = h2f2(u1.x), f11 = h2f2(u1.y);
            float2 f20 = h2f2(u2.x), f21 = h2f2(u2.y);
            float2 f30 = h2f2(u3.x), f31 = h2f2(u3.y);
            a0 += xv.x * f00.x + xv.y * f00.y + xv.z * f01.x + xv.w * f01.y;
            a1 += xv.x * f10.x + xv.y * f10.y + xv.z * f11.x + xv.w * f11.y;
            a2 += xv.x * f20.x + xv.y * f20.y + xv.z * f21.x + xv.w * f21.y;
            a3 += xv.x * f30.x + xv.y * f30.y + xv.z * f31.x + xv.w * f31.y;
        }
        a0 = warp_sum(a0);
        a1 = warp_sum(a1);
        a2 = warp_sum(a2);
        a3 = warp_sum(a3);
        if (lane == 0) {
            sx[r + 0] = a0;
            sx[r + 1] = a1;
            sx[r + 2] = a2;
            sx[r + 3] = a3;
        }
    }
    __syncthreads();
    float acc = sx[tid];
    float sq = warp_sum(acc * acc);
    if (lane == 0) sred[warp] = sq;
    __syncthreads();
    if (tid == 0) sred[0] = rsqrtf((sred[0] + sred[1] + sred[2] + sred[3]) * (1.f / 128.f) + 1e-6f);
    __syncthreads();
    sx[tid] = acc * sred[0] * k_norm_w[tid];
    __syncthreads();
    if (tid < 64) {
        float v0 = sx[tid], v1 = sx[tid + 64];
        qsa_rope_128(v0, v1, tid, blk * 4, rope_theta);
        half_t* dst = k_comp + (size_t)blk * 128;
        dst[tid] = f2h(v0);
        dst[tid + 64] = f2h(v1);
    }
}

// (T <= SPEC_T、単一ストリーム) 4 トークン塊ごとの平均と wk [128][D] 射影を 32 ブロック並列で k_raw [n_emit][128] に書く。グリッド (32, 1)、128 スレッド
extern "C" __global__ void qsa_k_proj_small(const float* xk, const float* k_tail, const half_t* wk, float* k_raw,
                                            const int* posp, int T) {
    PDL();
    int pos0 = *posp, head = pos0 & 3, total = head + T, n_emit = total >> 2;
    if (n_emit == 0) return;
    __shared__ float4 smean[2][D / 4];
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    for (int e = 0; e < n_emit; e++) {
        int r0 = e * 4;
        const float4* p0 = (const float4*)(r0 + 0 < head ? k_tail + (size_t)(r0 + 0) * D : xk + (size_t)(r0 + 0 - head) * D);
        const float4* p1 = (const float4*)(r0 + 1 < head ? k_tail + (size_t)(r0 + 1) * D : xk + (size_t)(r0 + 1 - head) * D);
        const float4* p2 = (const float4*)(r0 + 2 < head ? k_tail + (size_t)(r0 + 2) * D : xk + (size_t)(r0 + 2 - head) * D);
        const float4* p3 = (const float4*)(r0 + 3 < head ? k_tail + (size_t)(r0 + 3) * D : xk + (size_t)(r0 + 3 - head) * D);
        for (int i = tid; i < D / 4; i += 128) {
            float4 a = p0[i], b = p1[i], c = p2[i], d = p3[i];
            smean[e][i] = make_float4(0.25f * (a.x + b.x + c.x + d.x), 0.25f * (a.y + b.y + c.y + d.y),
                                      0.25f * (a.z + b.z + c.z + d.z), 0.25f * (a.w + b.w + c.w + d.w));
        }
    }
    __syncthreads();
    int row = blockIdx.x * 4 + warp;
    const uint2* w = (const uint2*)(wk + (size_t)row * D);
    float a0 = 0.f, a1 = 0.f;
    if (n_emit == 1) {
        for (int i = lane; i < D / 4; i += 32) {
            float4 x0 = smean[0][i];
            uint2 u = w[i];
            float2 f0 = h2f2(u.x), f1 = h2f2(u.y);
            a0 += x0.x * f0.x + x0.y * f0.y + x0.z * f1.x + x0.w * f1.y;
        }
        a0 = warp_sum(a0);
        if (lane == 0) k_raw[row] = a0;
    } else {
        for (int i = lane; i < D / 4; i += 32) {
            float4 x0 = smean[0][i], x1 = smean[1][i];
            uint2 u = w[i];
            float2 f0 = h2f2(u.x), f1 = h2f2(u.y);
            a0 += x0.x * f0.x + x0.y * f0.y + x0.z * f1.x + x0.w * f1.y;
            a1 += x1.x * f0.x + x1.y * f0.y + x1.z * f1.x + x1.w * f1.y;
        }
        a0 = warp_sum(a0);
        a1 = warp_sum(a1);
        if (lane == 0) {
            k_raw[row] = a0;
            k_raw[128 + row] = a1;
        }
    }
}

// (T <= SPEC_T、単一ストリーム) qsa_k_proj_small の後に k_seq / k_tail を更新し、k_raw [n_emit][128] を正規化して k_comp に書く。グリッド (3, 1)、128 スレッド
extern "C" __global__ void qsa_k_commit_small(const float* xk, float* k_tail, float* k_seq, const float* k_raw,
                                              const float* k_norm_w, half_t* k_comp, const int* posp, int T, float rope_theta) {
    PDL();
    int tid = threadIdx.x, pos0 = *posp, head = pos0 & 3, total = head + T, n_emit = total >> 2;
    if (blockIdx.x == 0) {
        if (!k_seq && T == 1) {
            float4* dst = (float4*)(k_tail + (size_t)head * D);
            const float4* src = (const float4*)xk;
            for (int i = tid; i < D / 4; i += 128) dst[i] = src[i];
            return;
        }
        for (int r = 0; r < head; r++) {
            float4* dst = (float4*)(k_seq + (size_t)r * D);
            const float4* src = (const float4*)(k_tail + (size_t)r * D);
            for (int i = tid; i < D / 4; i += 128) dst[i] = src[i];
        }
        for (int t = 0; t < T; t++) {
            float4* dst = (float4*)(k_seq + (size_t)(head + t) * D);
            const float4* src = (const float4*)(xk + (size_t)t * D);
            for (int i = tid; i < D / 4; i += 128) dst[i] = src[i];
        }
        __syncthreads();
        int new_head = total & 3, off = n_emit * 4;
        for (int r = 0; r < new_head; r++) {
            float4* dst = (float4*)(k_tail + (size_t)r * D);
            const float4* src = (const float4*)(k_seq + (size_t)(off + r) * D);
            for (int i = tid; i < D / 4; i += 128) dst[i] = src[i];
        }
        return;
    }
    int e = blockIdx.x - 1;
    if (e >= n_emit) return;
    __shared__ float sx[128];
    __shared__ float sred[4];
    int warp = tid >> 5, lane = tid & 31, blk = (pos0 >> 2) + e;
    float x = k_raw[(size_t)e * 128 + tid];
    float sq = warp_sum(x * x);
    if (lane == 0) sred[warp] = sq;
    __syncthreads();
    if (tid == 0) sred[0] = rsqrtf((sred[0] + sred[1] + sred[2] + sred[3]) * (1.f / 128.f) + 1e-6f);
    __syncthreads();
    sx[tid] = x * sred[0] * k_norm_w[tid];
    __syncthreads();
    if (tid < 64) {
        float v0 = sx[tid], v1 = sx[tid + 64];
        qsa_rope_128(v0, v1, tid, blk * 4, rope_theta);
        half_t* dst = k_comp + (size_t)blk * 128;
        dst[tid] = f2h(v0);
        dst[tid + 64] = f2h(v1);
    }
}

// (T <= SPEC_T、単一ストリーム) k_tail の更新と 4 トークンごとの圧縮キー書き出し。k_seq != nullptr なら rewind 用に履歴を残す。グリッド (1, 1)、128 スレッド
extern "C" __global__ void qsa_k_update_small(const float* xk, float* k_tail, float* k_seq, const half_t* wk, const float* k_norm_w,
                                              half_t* k_comp, const int* posp, int T, float rope_theta) {
    PDL();
    int tid = threadIdx.x;
    int pos0 = *posp, head = pos0 & 3;
    if (!k_seq && T == 1) {
        float4* dst = (float4*)(k_tail + (size_t)head * D);
        const float4* src = (const float4*)xk;
        for (int i = tid; i < D / 4; i += 128) dst[i] = src[i];
        __syncthreads();
        if (head != 3) return;
        qsa_emit_k_blk(k_tail, k_tail + D, k_tail + 2 * D, k_tail + 3 * D, wk, k_norm_w, k_comp, pos0 >> 2, rope_theta);
        return;
    }
    int total = head + T;
    for (int r = 0; r < head; r++) {
        float4* dst = (float4*)(k_seq + (size_t)r * D);
        const float4* src = (const float4*)(k_tail + (size_t)r * D);
        for (int i = tid; i < D / 4; i += 128) dst[i] = src[i];
    }
    for (int t = 0; t < T; t++) {
        float4* dst = (float4*)(k_seq + (size_t)(head + t) * D);
        const float4* src = (const float4*)(xk + (size_t)t * D);
        for (int i = tid; i < D / 4; i += 128) dst[i] = src[i];
    }
    __syncthreads();
    int n_emit = total >> 2;
    for (int e = 0; e < n_emit; e++) {
        const float* base = k_seq + (size_t)(e * 4) * D;
        qsa_emit_k_blk(base, base + D, base + 2 * D, base + 3 * D, wk, k_norm_w, k_comp, (pos0 >> 2) + e, rope_theta);
        __syncthreads();
    }
    int new_head = total & 3, off = n_emit * 4;
    for (int r = 0; r < new_head; r++) {
        float4* dst = (float4*)(k_tail + (size_t)r * D);
        const float4* src = (const float4*)(k_seq + (size_t)(off + r) * D);
        for (int i = tid; i < D / 4; i += 128) dst[i] = src[i];
    }
}

// (複数ストリーム同時生成) sub == 3 の行だけ 4 トークン平均と wk [128][D] 射影を 32 ブロック並列で k_raw [T][128] に書く。グリッド (32, T)、128 スレッド
extern "C" __global__ void qsa_k_proj_batch(const float* xk, const float* k_tail_base, const half_t* wk, float* k_raw,
                                            const int* posp, const int* sids) {
    PDL();
    int tt = blockIdx.y, s = sids[tt], pos = posp[tt];
    if ((pos & 3) != 3) return;
    __shared__ float4 smean[D / 4];
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float* kt = k_tail_base + (size_t)s * 4 * D;
    const float4 *p0 = (const float4*)kt, *p1 = (const float4*)(kt + D), *p2 = (const float4*)(kt + 2 * D);
    const float4* p3 = (const float4*)(xk + (size_t)tt * D);
    for (int i = tid; i < D / 4; i += 128) {
        float4 a = p0[i], b = p1[i], c = p2[i], d = p3[i];
        smean[i] = make_float4(0.25f * (a.x + b.x + c.x + d.x), 0.25f * (a.y + b.y + c.y + d.y),
                               0.25f * (a.z + b.z + c.z + d.z), 0.25f * (a.w + b.w + c.w + d.w));
    }
    __syncthreads();
    int row = blockIdx.x * 4 + warp;
    const uint2* w = (const uint2*)(wk + (size_t)row * D);
    float acc = 0.f;
    for (int i = lane; i < D / 4; i += 32) {
        float4 xv = smean[i];
        uint2 u = w[i];
        float2 f0 = h2f2(u.x), f1 = h2f2(u.y);
        acc += xv.x * f0.x + xv.y * f0.y + xv.z * f1.x + xv.w * f1.y;
    }
    acc = warp_sum(acc);
    if (lane == 0) k_raw[(size_t)tt * 128 + row] = acc;
}

// (複数ストリーム同時生成) qsa_k_proj_batch の後に k_tail を更新し、sub == 3 の行は k_raw [tt][128] を正規化して k_comp に書く。グリッド (2, T)、128 スレッド
extern "C" __global__ void qsa_k_commit_batch(const float* xk, float* k_tail_base, const float* k_raw, const float* k_norm_w,
                                              half_t* k_comp_base, const int* posp, const int* sids, int max_blocks, float rope_theta) {
    PDL();
    int tt = blockIdx.y, tid = threadIdx.x;
    int s = sids[tt], pos = posp[tt], sub = pos & 3;
    if (blockIdx.x == 0) {
        float4* dst = (float4*)(k_tail_base + ((size_t)s * 4 + sub) * D);
        const float4* src = (const float4*)(xk + (size_t)tt * D);
        for (int i = tid; i < D / 4; i += 128) dst[i] = src[i];
        return;
    }
    if (sub != 3) return;
    __shared__ float sx[128];
    __shared__ float sred[4];
    int warp = tid >> 5, lane = tid & 31, blk = pos >> 2;
    float x = k_raw[(size_t)tt * 128 + tid];
    float sq = warp_sum(x * x);
    if (lane == 0) sred[warp] = sq;
    __syncthreads();
    if (tid == 0) sred[0] = rsqrtf((sred[0] + sred[1] + sred[2] + sred[3]) * (1.f / 128.f) + 1e-6f);
    __syncthreads();
    sx[tid] = x * sred[0] * k_norm_w[tid];
    __syncthreads();
    if (tid < 64) {
        float v0 = sx[tid], v1 = sx[tid + 64];
        qsa_rope_128(v0, v1, tid, blk * 4, rope_theta);
        half_t* dst = k_comp_base + ((size_t)s * max_blocks + blk) * 128;
        dst[tid] = f2h(v0);
        dst[tid + 64] = f2h(v1);
    }
}

// (複数ストリーム同時生成) 各行 tt のストリーム sids[tt] の k_tail 更新と圧縮キー書き出し。グリッド (1, T)、128 スレッド
extern "C" __global__ void qsa_k_update_batch(const float* xk, float* k_tail_base, const half_t* wk, const float* k_norm_w,
                                              half_t* k_comp_base, const int* posp, const int* sids, int max_blocks, float rope_theta) {
    PDL();
    int tt = blockIdx.y, tid = threadIdx.x;
    int s = sids[tt], pos = posp[tt], sub = pos & 3;
    float* k_tail = k_tail_base + (size_t)s * 4 * D;
    float4* dst = (float4*)(k_tail + (size_t)sub * D);
    const float4* src = (const float4*)(xk + (size_t)tt * D);
    for (int i = tid; i < D / 4; i += 128) dst[i] = src[i];
    __syncthreads();
    if (sub != 3) return;
    half_t* k_comp = k_comp_base + (size_t)s * max_blocks * 128;
    qsa_emit_k_blk(k_tail, k_tail + D, k_tail + 2 * D, k_tail + 3 * D, wk, k_norm_w, k_comp, pos >> 2, rope_theta);
}

// (投機的デコードの巻き戻し) k_seq から位置 pos0 + keep に合わせた k_tail [0..new_head] を戻す。tab は層ごとの (k_seq, k_tail)。グリッド (D/256, n_full)、256 スレッド
extern "C" __global__ void qsa_rewind(const unsigned long long* tab, int head, int keep) {
    PDL();
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= D) return;
    int new_head = (head + keep) & 3;
    int off = head + keep - new_head;
    const float* k_seq = (const float*)tab[blockIdx.y * 2];
    float* k_tail = (float*)tab[blockIdx.y * 2 + 1];
    for (int r = 0; r < new_head; r++) k_tail[(size_t)r * D + i] = k_seq[(size_t)(off + r) * D + i];
}

// (prefill) 4 トークンごとの平均を k_mean [n_blk][D] に書く。グリッド (n_blk)、256 スレッド
extern "C" __global__ void qsa_mean4(const float* x, float* out, int n_blk) {
    PDL();
    int b = blockIdx.x;
    if (b >= n_blk) return;
    const float* x0 = x + (size_t)(b * 4 + 0) * D;
    const float* x1 = x + (size_t)(b * 4 + 1) * D;
    const float* x2 = x + (size_t)(b * 4 + 2) * D;
    const float* x3 = x + (size_t)(b * 4 + 3) * D;
    float* dst = out + (size_t)b * D;
    for (int i = threadIdx.x; i < D; i += blockDim.x) dst[i] = 0.25f * (x0[i] + x1[i] + x2[i] + x3[i]);
}

// (prefill) gemm_f16 後の k_raw [n_blk][128] に RMSNorm + optional RoPE をかけて k_comp [b0..][128] (FP16) に書く。グリッド (n_blk)、128 スレッド
extern "C" __global__ void qsa_k_norm_rope(const float* k_raw, const float* k_norm_w, half_t* k_comp, int b0, int n_blk, float rope_theta) {
    PDL();
    __shared__ float sx[128];
    __shared__ float sred[4];
    int bi = blockIdx.x;
    if (bi >= n_blk) return;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    float x = k_raw[(size_t)bi * 128 + tid];
    float sq = warp_sum(x * x);
    if (lane == 0) sred[warp] = sq;
    __syncthreads();
    if (tid == 0) sred[0] = rsqrtf((sred[0] + sred[1] + sred[2] + sred[3]) * (1.f / 128.f) + 1e-6f);
    __syncthreads();
    sx[tid] = x * sred[0] * k_norm_w[tid];
    __syncthreads();
    if (tid < 64) {
        float v0 = sx[tid], v1 = sx[tid + 64];
        qsa_rope_128(v0, v1, tid, (b0 + bi) * 4, rope_theta);
        half_t* dst = k_comp + (size_t)(b0 + bi) * 128;
        dst[tid] = f2h(v0);
        dst[tid + 64] = f2h(v1);
    }
}

// (T <= SPEC_T) Q 射影 wq [512][D] を 32 ブロック並列で q_raw [T][512] に書く。予算以下なら即終了する。グリッド (32, T)、128 スレッド
extern "C" __global__ void qsa_q_raw_small(const float* xq, const half_t* wq, float* q_raw,
                                           const int* posp, int T, int k_blk, int batch) {
    PDL();
    int t = blockIdx.y;
    int pos = batch ? posp[t] : (*posp + t);
    int n_blk = batch ? ((pos + 1) >> 2) : ((*posp + T) >> 2);
    if (n_blk <= k_blk) return;
    __shared__ float4 sx_in[D / 4];
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float4* x4 = (const float4*)(xq + (size_t)t * D);
    for (int i = tid; i < D / 4; i += 128) sx_in[i] = x4[i];
    __syncthreads();
    int r = (blockIdx.x * 4 + warp) * 4;
    const uint2* w0 = (const uint2*)(wq + (size_t)(r + 0) * D);
    const uint2* w1 = (const uint2*)(wq + (size_t)(r + 1) * D);
    const uint2* w2 = (const uint2*)(wq + (size_t)(r + 2) * D);
    const uint2* w3 = (const uint2*)(wq + (size_t)(r + 3) * D);
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    for (int i = lane; i < D / 4; i += 32) {
        float4 xv = sx_in[i];
        uint2 u0 = w0[i], u1 = w1[i], u2 = w2[i], u3 = w3[i];
        float2 f00 = h2f2(u0.x), f01 = h2f2(u0.y);
        float2 f10 = h2f2(u1.x), f11 = h2f2(u1.y);
        float2 f20 = h2f2(u2.x), f21 = h2f2(u2.y);
        float2 f30 = h2f2(u3.x), f31 = h2f2(u3.y);
        a0 += xv.x * f00.x + xv.y * f00.y + xv.z * f01.x + xv.w * f01.y;
        a1 += xv.x * f10.x + xv.y * f10.y + xv.z * f11.x + xv.w * f11.y;
        a2 += xv.x * f20.x + xv.y * f20.y + xv.z * f21.x + xv.w * f21.y;
        a3 += xv.x * f30.x + xv.y * f30.y + xv.z * f31.x + xv.w * f31.y;
    }
    a0 = warp_sum(a0);
    a1 = warp_sum(a1);
    a2 = warp_sum(a2);
    a3 = warp_sum(a3);
    if (lane == 0) {
        float* dst = q_raw + (size_t)t * 512 + r;
        dst[0] = a0;
        dst[1] = a1;
        dst[2] = a2;
        dst[3] = a3;
    }
}

// (T <= SPEC_T) qsa_q_raw_small の後に RMSNorm + optional RoPE をかけて q_out [T, 4, 128] に書く。グリッド (4, T)、128 スレッド
extern "C" __global__ void qsa_q_norm_small(const float* q_raw, const float* q_norm_w, float* q_out,
                                            const int* posp, int T, int k_blk, int batch, float rope_theta) {
    PDL();
    int h = blockIdx.x, t = blockIdx.y;
    int pos = batch ? posp[t] : (*posp + t);
    int n_blk = batch ? ((pos + 1) >> 2) : ((*posp + T) >> 2);
    if (n_blk <= k_blk) return;
    __shared__ float sx[128];
    __shared__ float sred[4];
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    float acc = q_raw[((size_t)t * 4 + h) * 128 + tid];
    float sq = warp_sum(acc * acc);
    if (lane == 0) sred[warp] = sq;
    __syncthreads();
    if (tid == 0) sred[0] = rsqrtf((sred[0] + sred[1] + sred[2] + sred[3]) * (1.f / 128.f) + 1e-6f);
    __syncthreads();
    sx[tid] = acc * sred[0] * q_norm_w[tid];
    __syncthreads();
    if (tid < 64) {
        float v0 = sx[tid], v1 = sx[tid + 64];
        qsa_rope_128(v0, v1, tid, pos, rope_theta);
        float* dst = q_out + ((size_t)t * 4 + h) * 128;
        dst[tid] = v0;
        dst[tid + 64] = v1;
    }
}

// (T <= SPEC_T) Q 射影 + RMSNorm + optional RoPE。予算以下なら即終了する。グリッド (4, T)、128 スレッド
extern "C" __global__ void qsa_q_proj_small(const float* xq, const half_t* wq, const float* q_norm_w, float* q_out,
                                            const int* posp, int T, int k_blk, int batch, float rope_theta) {
    PDL();
    __shared__ float4 sx_in[D / 4];
    __shared__ float sx[128];
    __shared__ float sred[4];
    int h = blockIdx.x, t = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int pos = batch ? posp[t] : (*posp + t);
    int n_blk = batch ? ((pos + 1) >> 2) : ((*posp + T) >> 2);
    if (n_blk <= k_blk) return;
    const float4* x4 = (const float4*)(xq + (size_t)t * D);
    for (int i = tid; i < D / 4; i += 128) sx_in[i] = x4[i];
    __syncthreads();
    for (int g = 0; g < 8; g++) {
        int r = warp * 32 + g * 4;
        const uint2* w0 = (const uint2*)(wq + (size_t)(h * 128 + r + 0) * D);
        const uint2* w1 = (const uint2*)(wq + (size_t)(h * 128 + r + 1) * D);
        const uint2* w2 = (const uint2*)(wq + (size_t)(h * 128 + r + 2) * D);
        const uint2* w3 = (const uint2*)(wq + (size_t)(h * 128 + r + 3) * D);
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
        for (int i = lane; i < D / 4; i += 32) {
            float4 xv = sx_in[i];
            uint2 u0 = w0[i], u1 = w1[i], u2 = w2[i], u3 = w3[i];
            float2 f00 = h2f2(u0.x), f01 = h2f2(u0.y);
            float2 f10 = h2f2(u1.x), f11 = h2f2(u1.y);
            float2 f20 = h2f2(u2.x), f21 = h2f2(u2.y);
            float2 f30 = h2f2(u3.x), f31 = h2f2(u3.y);
            a0 += xv.x * f00.x + xv.y * f00.y + xv.z * f01.x + xv.w * f01.y;
            a1 += xv.x * f10.x + xv.y * f10.y + xv.z * f11.x + xv.w * f11.y;
            a2 += xv.x * f20.x + xv.y * f20.y + xv.z * f21.x + xv.w * f21.y;
            a3 += xv.x * f30.x + xv.y * f30.y + xv.z * f31.x + xv.w * f31.y;
        }
        a0 = warp_sum(a0);
        a1 = warp_sum(a1);
        a2 = warp_sum(a2);
        a3 = warp_sum(a3);
        if (lane == 0) {
            sx[r + 0] = a0;
            sx[r + 1] = a1;
            sx[r + 2] = a2;
            sx[r + 3] = a3;
        }
    }
    __syncthreads();
    float acc = sx[tid];
    float sq = warp_sum(acc * acc);
    if (lane == 0) sred[warp] = sq;
    __syncthreads();
    if (tid == 0) sred[0] = rsqrtf((sred[0] + sred[1] + sred[2] + sred[3]) * (1.f / 128.f) + 1e-6f);
    __syncthreads();
    sx[tid] = acc * sred[0] * q_norm_w[tid];
    __syncthreads();
    if (tid < 64) {
        float v0 = sx[tid], v1 = sx[tid + 64];
        qsa_rope_128(v0, v1, tid, pos, rope_theta);
        float* dst = q_out + ((size_t)t * 4 + h) * 128;
        dst[tid] = v0;
        dst[tid + 64] = v1;
    }
}

// (prefill) gemm_f16 後の q_raw [T, 4, 128] に RMSNorm + optional RoPE をかけて q_out [T, 4, 128] に書く。グリッド (T, 4)、128 スレッド
extern "C" __global__ void qsa_q_norm_rope(const float* q_raw, const float* q_norm_w, float* q_out, const int* posp, int T, float rope_theta) {
    PDL();
    __shared__ float sx[128];
    __shared__ float sred[4];
    int t = blockIdx.x, h = blockIdx.y;
    if (t >= T) return;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    size_t base = ((size_t)t * 4 + h) * 128;
    float x = q_raw[base + tid];
    float sq = warp_sum(x * x);
    if (lane == 0) sred[warp] = sq;
    __syncthreads();
    if (tid == 0) sred[0] = rsqrtf((sred[0] + sred[1] + sred[2] + sred[3]) * (1.f / 128.f) + 1e-6f);
    __syncthreads();
    sx[tid] = x * sred[0] * q_norm_w[tid];
    __syncthreads();
    if (tid < 64) {
        float v0 = sx[tid], v1 = sx[tid + 64];
        qsa_rope_128(v0, v1, tid, *posp + t, rope_theta);
        q_out[base + tid] = v0;
        q_out[base + tid + 64] = v1;
    }
}

// 16 クエリグループごとのブロックスコア計算。グリッド-ストライドなので CUDA Graph でも任意の文脈長で動く。グリッド (bx, n_g)、128 スレッド
extern "C" __global__ void qsa_score_groups(const float* q_idx, const half_t* k_comp, const float* w_head, float* scores,
                                            const int* posp, int T, int g0, int score_stride, int k_blk, int sink_blk, int local_blk) {
    PDL();
    int g_rel = blockIdx.y, g = g0 + g_rel;
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int p0 = *posp, t0 = g * 16, t_last = min(t0 + 15, T - 1);
    int n_blk = (p0 + t_last + 1) >> 2;
    if (n_blk <= k_blk) return;

    float wh0 = w_head[0], wh1 = w_head[1], wh2 = w_head[2], wh3 = w_head[3];
    const float inv_sqrt_128 = 0.08838834764831845f;
    int q_ts[5], n_qt = 0;
    if (T == 1) {
        q_ts[n_qt++] = 0;
    } else {
        for (int dt = 0; dt < 16; dt += 4)
            if (t0 + dt < T) q_ts[n_qt++] = t0 + dt;
        if (n_qt == 0 || q_ts[n_qt - 1] != t_last) q_ts[n_qt++] = t_last;
    }
    float* sc_row = scores + (size_t)g_rel * score_stride;
    for (int b = blockIdx.x * 4 + warp; b < n_blk; b += gridDim.x * 4) {
        if (b < sink_blk || b >= n_blk - local_blk) {
            if (lane == 0) sc_row[b] = 1e30f;
            continue;
        }
        uint2 uk = *(const uint2*)(k_comp + (size_t)b * 128 + lane * 4);
        float2 fk0 = h2f2(uk.x), fk1 = h2f2(uk.y);
        float best_sc = 0.f;
        for (int qi = 0; qi < n_qt; qi++) {
            const float* qb = q_idx + (size_t)q_ts[qi] * 512 + lane * 4;
            float4 q0 = *(const float4*)(qb + 0);
            float4 q1 = *(const float4*)(qb + 128);
            float4 q2 = *(const float4*)(qb + 256);
            float4 q3 = *(const float4*)(qb + 384);
            float d0 = warp_sum(q0.x * fk0.x + q0.y * fk0.y + q0.z * fk1.x + q0.w * fk1.y);
            float d1 = warp_sum(q1.x * fk0.x + q1.y * fk0.y + q1.z * fk1.x + q1.w * fk1.y);
            float d2 = warp_sum(q2.x * fk0.x + q2.y * fk0.y + q2.z * fk1.x + q2.w * fk1.y);
            float d3 = warp_sum(q3.x * fk0.x + q3.y * fk0.y + q3.z * fk1.x + q3.w * fk1.y);
            float sc = (wh0 * fmaxf(0.f, d0) + wh1 * fmaxf(0.f, d1) + wh2 * fmaxf(0.f, d2) + wh3 * fmaxf(0.f, d3)) * inv_sqrt_128;
            best_sc = fmaxf(best_sc, sc);
        }
        if (lane == 0) sc_row[b] = best_sc;
    }
}

// (複数ストリーム同時生成) 各行 tt のストリーム sids[tt] のブロックスコア計算。グリッド (bx, T)、128 スレッド
extern "C" __global__ void qsa_score_batch(const float* q_idx, const half_t* k_comp_base, const float* w_head, float* scores,
                                           const int* posp, const int* sids, int max_blocks, int score_stride, int k_blk, int sink_blk, int local_blk) {
    PDL();
    int tt = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int s = sids[tt], pos = posp[tt];
    int n_blk = (pos + 1) >> 2;
    if (n_blk <= k_blk) return;

    const half_t* k_comp = k_comp_base + (size_t)s * max_blocks * 128;
    const float* qb = q_idx + (size_t)tt * 512 + lane * 4;
    float4 q0 = *(const float4*)(qb + 0);
    float4 q1 = *(const float4*)(qb + 128);
    float4 q2 = *(const float4*)(qb + 256);
    float4 q3 = *(const float4*)(qb + 384);
    float wh0 = w_head[0], wh1 = w_head[1], wh2 = w_head[2], wh3 = w_head[3];
    const float inv_sqrt_128 = 0.08838834764831845f;
    float* sc_row = scores + (size_t)tt * score_stride;
    for (int b = blockIdx.x * 4 + warp; b < n_blk; b += gridDim.x * 4) {
        if (b < sink_blk || b >= n_blk - local_blk) {
            if (lane == 0) sc_row[b] = 1e30f;
            continue;
        }
        uint2 uk = *(const uint2*)(k_comp + (size_t)b * 128 + lane * 4);
        float2 fk0 = h2f2(uk.x), fk1 = h2f2(uk.y);
        float d0 = warp_sum(q0.x * fk0.x + q0.y * fk0.y + q0.z * fk1.x + q0.w * fk1.y);
        float d1 = warp_sum(q1.x * fk0.x + q1.y * fk0.y + q1.z * fk1.x + q1.w * fk1.y);
        float d2 = warp_sum(q2.x * fk0.x + q2.y * fk0.y + q2.z * fk1.x + q2.w * fk1.y);
        float d3 = warp_sum(q3.x * fk0.x + q3.y * fk0.y + q3.z * fk1.x + q3.w * fk1.y);
        float sc = (wh0 * fmaxf(0.f, d0) + wh1 * fmaxf(0.f, d1) + wh2 * fmaxf(0.f, d2) + wh3 * fmaxf(0.f, d3)) * inv_sqrt_128;
        if (lane == 0) sc_row[b] = sc;
    }
}

__device__ __forceinline__ void qsa_topk_impl(const float* sc, int* out, int n_blk, int K) {
    __shared__ unsigned s_hist[256];
    __shared__ unsigned s_hi, s_thresh, s_above_hi, s_ngt;
    __shared__ unsigned s_wgt[9], s_weq[9];
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (n_blk <= K) return;

    // Pass 1: 非負 float の上位 16 ビットのうち上位 8 ビットのヒストグラム
    s_hist[tid] = 0;
    __syncthreads();
    for (int b = tid; b < n_blk; b += 256) {
        float v = fminf(1e30f, fmaxf(0.f, sc[b]));
        unsigned key = __float_as_uint(v) >> 16;
        atomicAdd(&s_hist[key >> 8], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        unsigned acc = 0, hi = 0;
        for (int i = 255; i >= 0; i--) {
            if (acc + s_hist[i] >= (unsigned)K) {
                hi = (unsigned)i;
                break;
            }
            acc += s_hist[i];
        }
        s_hi = hi;
        s_above_hi = acc;
    }
    __syncthreads();
    unsigned hi_bin = s_hi, rem_k = (unsigned)K - s_above_hi;

    // Pass 2: hi_bin 内の下位 8 ビットのヒストグラム
    s_hist[tid] = 0;
    __syncthreads();
    for (int b = tid; b < n_blk; b += 256) {
        float v = fminf(1e30f, fmaxf(0.f, sc[b]));
        unsigned key = __float_as_uint(v) >> 16;
        if ((key >> 8) == hi_bin) atomicAdd(&s_hist[key & 255u], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        unsigned acc = 0, lo = 0;
        for (int i = 255; i >= 0; i--) {
            if (acc + s_hist[i] >= rem_k) {
                lo = (unsigned)i;
                break;
            }
            acc += s_hist[i];
        }
        s_thresh = (hi_bin << 8) | lo;
        s_ngt = s_above_hi + acc;
    }
    __syncthreads();
    unsigned thresh = s_thresh, n_gt = s_ngt, rem_eq = (unsigned)K - n_gt;
    unsigned lane_mask = (1u << lane) - 1u;

    // Pass 3: 256 ブロック単位の決定的な 1 パス収集 (atomic 不要、ブロック番号の昇順で出力)
    unsigned base_gt = 0, base_eq = 0;
    for (int b0 = 0; b0 < n_blk; b0 += 256) {
        int b = b0 + tid;
        unsigned key = 0;
        if (b < n_blk) {
            float v = fminf(1e30f, fmaxf(0.f, sc[b]));
            key = __float_as_uint(v) >> 16;
        }
        bool gt = (b < n_blk) && (key > thresh);
        bool eq = (b < n_blk) && (key == thresh);
        unsigned m_gt = __ballot_sync(0xffffffffu, gt);
        unsigned m_eq = __ballot_sync(0xffffffffu, eq);
        if (lane == 0) {
            s_wgt[warp] = __popc(m_gt);
            s_weq[warp] = __popc(m_eq);
        }
        __syncthreads();
        if (tid == 0) {
            unsigned ag = 0, ae = 0;
            for (int w = 0; w < 8; w++) {
                unsigned cg = s_wgt[w], ce = s_weq[w];
                s_wgt[w] = ag;
                s_weq[w] = ae;
                ag += cg;
                ae += ce;
            }
            s_wgt[8] = ag;
            s_weq[8] = ae;
        }
        __syncthreads();
        if (gt) out[base_gt + s_wgt[warp] + __popc(m_gt & lane_mask)] = b;
        if (eq) {
            unsigned idx = base_eq + s_weq[warp] + __popc(m_eq & lane_mask);
            if (idx < rem_eq) out[n_gt + idx] = b;
        }
        base_gt += s_wgt[8];
        base_eq += s_weq[8];
        __syncthreads();
    }
}

// 2 パス Radix-256 Top-K 選択。グリッド (n_g)、256 スレッド
extern "C" __global__ void qsa_select_topk(const float* scores, int* sel_blocks, const int* posp, int T, int g0, int score_stride, int K) {
    PDL();
    int g_rel = blockIdx.x, g = g0 + g_rel;
    int p0 = *posp, t_last = min(g * 16 + 15, T - 1);
    int n_blk = (p0 + t_last + 1) >> 2;
    qsa_topk_impl(scores + (size_t)g_rel * score_stride, sel_blocks + (size_t)g * K, n_blk, K);
}

// (複数ストリーム同時生成) ストリームごとの Top-K 選択。グリッド (T)、256 スレッド
extern "C" __global__ void qsa_select_topk_batch(const float* scores, int* sel_blocks, const int* posp, int score_stride, int K) {
    PDL();
    int tt = blockIdx.x;
    int n_blk = (posp[tt] + 1) >> 2;
    qsa_topk_impl(scores + (size_t)tt * score_stride, sel_blocks + (size_t)tt * K, n_blk, K);
}
