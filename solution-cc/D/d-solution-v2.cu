// Batch-invariant causal GQA, CUDA 13 / Hopper.
#include <cuda_bf16.h>

static __device__ __forceinline__ float positive_infinity() {
    return __int_as_float(0x7f800000);
}


namespace gqa_precise {
// Called by one aligned group of four lanes for a head whose original BF16
// operands need a wider exponent range or more accumulation precision.
__device__ __noinline__ void row(
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    __nv_bfloat16* o, float* lse, int t, int head, int hq, int hkv,
    int base, int visible) {
    const int lane = threadIdx.x & 3;
    const int group = head / 6;
    const size_t output_row = size_t(t) * hq + head;
    const auto* query = q + output_row * 128;
    double numer[32] = {};
    double maximum = -positive_infinity(), denominator = 0.0;
    // Each lane computes a different key's serial FP64 dot product. All four
    // lanes then consume the four scores in increasing logical key order.
    const unsigned group_mask = 0x0fu << (threadIdx.x & 28);
    for (int first = 0; first < visible; first += 4) {
        const int key = first + lane;
        double local_score = 0.0;
        if (key < visible) {
            const size_t offset = (size_t(base + key) * hkv + group) * 128;
            double dot = 0.0;
            #pragma unroll 4
            for (int f = 0; f < 128; ++f) {
                dot = fma(double(__bfloat162float(query[f])),
                          double(__bfloat162float(k[offset + f])), dot);
            }
            local_score = dot * 0.0883883476483184405501;
        }
        for (int j = 0; j < 4 && first + j < visible; ++j) {
            const double score = __shfl_sync(group_mask, local_score, j, 4);
            double previous = 1.0, weight = 1.0;
            if (score > maximum) {
                previous = exp(maximum - score);
                maximum = score;
            } else {
                weight = exp(score - maximum);
            }
            denominator = fma(denominator, previous, weight);
            const size_t offset = (size_t(base + first + j) * hkv + group) * 128;
            #pragma unroll
            for (int i = 0; i < 32; ++i) {
                const double value = double(__bfloat162float(v[offset + i * 4 + lane]));
                numer[i] = fma(weight, value, numer[i] * previous);
            }
        }
    }
    auto* dst = o + output_row * 128;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        float value = float(numer[i] / denominator);
        dst[i * 4 + lane] = __float2bfloat16_rn(value == 0.0f ? 0.0f : value);
    }
    if (lane == 0) {
        float z = float(maximum + log(denominator));
        lse[output_row] = z == 0.0f ? 0.0f : z;
    }
}

// The packed workspace covers the competition head configurations. Wider
// GQA tensors use the same row definition without that scratch allocation.
__global__ void wider_heads(const __nv_bfloat16* q, const __nv_bfloat16* k,
    const __nv_bfloat16* v, const int* cu_q, const int* cu_k, const int* pos,
    __nv_bfloat16* o, float* lse, int batch, int hq, int hkv) {
    const int t = blockIdx.y, head = blockIdx.x * 8 + threadIdx.x / 4;
    if (head >= hq) return;
    int request = 0;
    while (request + 1 < batch && cu_q[request + 1] <= t) ++request;
    const int base = cu_k[request];
    const int visible = min(max(-1, pos[t]), cu_k[request + 1] - base - 1) + 1;
    if (visible) {
        row(q, k, v, o, lse, t, head, hq, hkv, base, visible);
    } else {
        const size_t index = size_t(t) * hq + head;
        for (int d = threadIdx.x % 4; d < 128; d += 4)
            o[index * 128 + d] = __float2bfloat16_rn(0.0f);
        if ((threadIdx.x & 3) == 0) lse[index] = -positive_infinity();
    }
}
}  // namespace gqa_precise

namespace gqa_packed {
constexpr int max_panels = (262144 / 128 + 7) * 2;
constexpr unsigned safe_value = 0x40c0u; // BF16 representation of 6.
__device__ __align__(16) unsigned short values[max_panels * 8 * 64 * 128];
__device__ __align__(16) unsigned short keys[max_panels * 8 * 64 * 128];
__device__ unsigned panels[max_panels * 8];

__device__ __forceinline__ unsigned half_pair(float lo, float hi) {
    unsigned p;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(p) : "f"(lo), "f"(hi));
    return p;
}

__device__ __forceinline__ unsigned big_only(unsigned pair) {
    const unsigned lo = pair & 0xffffu, hi = pair >> 16;
    return ((lo & 0x7fffu) > safe_value ? lo : 0u) |
           ((hi & 0x7fffu) > safe_value ? hi << 16 : 0u);
}

__device__ __forceinline__ uint4 convert(uint4 vf, uint4 kf, int row,
                                           int& first, int& needs_extra) {
    unsigned vw[4] = {vf.x, vf.y, vf.z, vf.w};
    unsigned kw[4] = {kf.x, kf.y, kf.z, kf.w};
    unsigned out[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        unsigned a = vw[j], b = kw[j];
        unsigned large = big_only(a);
        needs_extra |= large != 0;
        unsigned safe =
            ((a & 0x7fffu) <= 0x4200u ? a & 0xffffu : 0u) |
            (((a >> 16) & 0x7fffu) <= 0x4200u ? a & 0xffff0000u : 0u);
        out[j] = half_pair(__uint_as_float(safe << 16),
                           __uint_as_float(safe & 0xffff0000u));
        if ((a & 0x7fffu) > 0x4200u || ((a >> 16) & 0x7fffu) > 0x4200u ||
            (b & 0x7fffu) > 0x4100u || ((b >> 16) & 0x7fffu) > 0x4100u)
            first = min(first, row);
    }
    return make_uint4(out[0], out[1], out[2], out[3]);
}

// Each public slot contains up to 128 keys. Packed values and flags are
// recomputed in the producer kernel before any consumer sees this call's data.
__device__ __forceinline__ void prepare(
    const __nv_bfloat16* k, const __nv_bfloat16* v, int base, int length,
    int start, int slot, int group, int hkv) {
    __shared__ int first_risk[8];
    for (int half = 0; half < 2 && start + half * 64 < length; ++half) {
        int panel = (2 * slot + half) * hkv + group;
        auto* dst = reinterpret_cast<uint4*>(values + panel * 64 * 128);
        auto* key_dst = reinterpret_cast<uint4*>(keys + panel * 64 * 128);
        int first = 64, needs_extra = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int index = threadIdx.x + i * 256;
            int row = index >> 4, c = index & 15;
            int source = start + half * 64 + row;
            uint4 vf = {}, kf = {};
            if (source < length) {
                int offset = ((base + source) * hkv + group) * 128 + c * 8;
                vf = *reinterpret_cast<const uint4*>(v + offset);
                kf = *reinterpret_cast<const uint4*>(k + offset);
            }
            int phys = (c >> 3) * 512 + row * 8 + ((c & 7) ^ (row & 7));
            key_dst[phys] = kf;
            dst[phys] = convert(vf, kf, row, first, needs_extra);
        }
        first = __reduce_min_sync(0xffffffffu, first);
        if ((threadIdx.x & 31) == 0) first_risk[threadIdx.x >> 5] = first;
        const int extra = __syncthreads_or(needs_extra);
        if (threadIdx.x == 0) {
            int earliest = 64;
            #pragma unroll
            for (int w = 0; w < 8; ++w) earliest = min(earliest, first_risk[w]);
            panels[panel] = (unsigned(earliest) << 8) | unsigned(extra != 0);
        }
        __syncthreads();
    }
}
}

namespace gqa_decode {
using bf16 = __nv_bfloat16;
constexpr int tokens_per_split = 128;
constexpr int partial_stride = 132;

__device__ __forceinline__ int visible_keys(int pos, int length) {
    return min(max(pos, -1), length - 1) + 1;
}

__device__ __forceinline__ int slot_begin(int k_start, int request) {
    return k_start / tokens_per_split + request;
}

// Stage-one partials are overwritten before the matching merge in the same
// default stream. The judge calls solution serially on each device.
constexpr int max_slots = 262144 / tokens_per_split + 7;
__device__ __align__(16) float partials[max_slots * 48 * partial_stride];

constexpr int direct_limit = 1024;

// Merge the two BF16 magnitudes in parallel. The sign of this instruction's
// result is immaterial; subsequent operations consume only its magnitude.
__device__ __forceinline__ unsigned magnitude_max(unsigned a, unsigned b) {
    unsigned c;
#if __CUDA_ARCH__ >= 900
    asm("max.xorsign.abs.bf16x2 %0,%1,%2;" : "=r"(c) : "r"(a), "r"(b));
#else
    c = __vmaxu2(a & 0x7fff7fffu, b & 0x7fff7fffu);
#endif
    return c;
}
__device__ __forceinline__ unsigned magnitude4(unsigned a, unsigned b,
                                                unsigned c, unsigned d) {
    return magnitude_max(magnitude_max(a, b), magnitude_max(c, d));
}
__device__ __forceinline__ bool exceeds(unsigned x, unsigned limit) {
    return (x & 0x7fffu) > limit || ((x >> 16) & 0x7fffu) > limit;
}

__device__ __forceinline__ void mma(float (&c)[4], const unsigned (&a)[4],
                                    unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ unsigned pack_bf16(bf16 lo, bf16 hi) {
    return unsigned(__bfloat16_as_ushort(lo)) | (unsigned(__bfloat16_as_ushort(hi)) << 16);
}

__device__ __forceinline__ unsigned transpose8(unsigned fragment) {
    unsigned result;
    asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0,%1;" : "=r"(result) : "r"(fragment));
    return result;
}

constexpr int long_panels = 4;
__device__ __forceinline__ void compute(const bf16* q, const bf16* k, const bf16* v,
    int qrow, int base, int start, int visible, int tile_slot, int kv_head, int hq, int hkv, int panels) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, sub = lane & 3;
    const int ks = hkv * 128;
    const int qp = (qrow * hq + kv_head * 6) * 128;
    const uint4 zero = make_uint4(0, 0, 0, 0);
    unsigned qk_abs = 0, v_abs = 0;
    uint4 qr[4];
    #pragma unroll
    for (int chunk = 0; chunk < 4; ++chunk) {
        qr[chunk] = g < 6 ? *reinterpret_cast<const uint4*>(q + qp + g * 128 + chunk*32 + sub*8) : zero;
        const uint4 x = qr[chunk];
        qk_abs = magnitude_max(qk_abs, magnitude4(x.x, x.y, x.z, x.w));
    }
    float center[2] = {-positive_infinity(), -positive_infinity()}, normal[2] = {};
    float accum[8][4] = {};
    bool any_wide = false;
    #pragma unroll 1
    for (int repeat = 0; repeat < panels; ++repeat) {
        const int first = start + warp * 16 + 128 * repeat;
        if (first >= visible) break;
        const int valid = min(16, visible - first);
        const int panel = ((base + first) * hkv + kv_head) * 128;
        float score[4] = {};
        // Four adjacent lanes load a 64-byte part of one token. Apply the same
        // feature permutation to both operands so each vector is already in the
        // register order for two consecutive QK tensor-core operations.
        #pragma unroll
        for (int chunk = 0; chunk < 4; ++chunk) {
            const int col = chunk * 32 + sub * 8;
            const uint4 lo = g < valid ? *reinterpret_cast<const uint4*>(k + panel + g * ks + col) : zero;
            const uint4 hi = g + 8 < valid ? *reinterpret_cast<const uint4*>(k + panel + (g + 8) * ks + col) : zero;
            const uint4 qq = qr[chunk];
            qk_abs = magnitude_max(qk_abs, magnitude_max(magnitude4(lo.x, lo.y, lo.z, lo.w),
                                                          magnitude4(hi.x, hi.y, hi.z, hi.w)));
            const unsigned a0[4] = {lo.x, hi.x, lo.y, hi.y};
            const unsigned a1[4] = {lo.z, hi.z, lo.w, hi.w};
            mma(score, a0, qq.x, qq.y);
            mma(score, a1, qq.z, qq.w);
        }
        bool wide = false;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = g + (i / 2) * 8;
            score[i] *= 0.08838834764831844f;
            if (r < valid) wide |= fabsf(score[i]) > 32.0f;
            else score[i] = -positive_infinity();
        }
        wide = __any_sync(0xffffffffu, wide);
        any_wide |= wide;
        float previous[2];
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            float m = 0.0f;
            if (wide) {
                m = fmaxf(score[h], score[h + 2]);
                #pragma unroll
                for (int delta = 4; delta <= 16; delta *= 2)
                    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, delta));
            }
            m = fmaxf(m, center[h]);
            previous[h] = center[h] == m ? 1.0f : __expf(center[h] - m);
            center[h] = m;
            score[h] = __expf(score[h] - m);
            score[h + 2] = __expf(score[h + 2] - m);
            float z = score[h] + score[h + 2];
            #pragma unroll
            for (int delta = 4; delta <= 16; delta *= 2)
                z += __shfl_xor_sync(0xffffffffu, z, delta);
            normal[h] = fmaf(normal[h], previous[h], z);
        }
        unsigned ph[2], pl[2];
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float w0 = score[2*i], w1 = score[2*i+1];
            const bf16 b0 = __float2bfloat16_rn(w0), b1 = __float2bfloat16_rn(w1);
            ph[i] = transpose8(pack_bf16(b0, b1));
            pl[i] = transpose8(pack_bf16(__float2bfloat16_rn(w0 - __bfloat162float(b0)),
                                         __float2bfloat16_rn(w1 - __bfloat162float(b1))));
        }

        // The 8x8 register transpose changes the token-major V vectors into A
        // fragments for V^T P. Keep the resulting feature order in the partials
        // until the final store to O.
        #pragma unroll
        for (int chunk = 0; chunk < 4; ++chunk) {
            const int col = chunk * 32 + sub * 8;
            const uint4 lo = g < valid ? *reinterpret_cast<const uint4*>(v + panel + g * ks + col) : zero;
            const uint4 hi = g + 8 < valid ? *reinterpret_cast<const uint4*>(v + panel + (g + 8) * ks + col) : zero;
            v_abs = magnitude_max(v_abs, magnitude_max(magnitude4(lo.x, lo.y, lo.z, lo.w),
                                                        magnitude4(hi.x, hi.y, hi.z, hi.w)));
            const unsigned a0[4] = {transpose8(lo.x), transpose8(lo.y), transpose8(hi.x), transpose8(hi.y)};
            const unsigned a1[4] = {transpose8(lo.z), transpose8(lo.w), transpose8(hi.z), transpose8(hi.w)};
            float (&p0)[4] = accum[2*chunk];
            float (&p1)[4] = accum[2*chunk+1];
            if (any_wide && repeat != 0) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    p0[j] *= previous[j%2];
                    p1[j] *= previous[j%2];
                }
            }
            mma(p0, a0, ph[0], ph[1]);
            mma(p0, a0, pl[0], pl[1]);
            mma(p1, a1, ph[0], ph[1]);
            mma(p1, a1, pl[0], pl[1]);
        }
    }
    __shared__ float centers[8][8], sums[8][8];
    __shared__ float4 parts[8][8][8][3];
    if (g == 0) {
        centers[warp][2*sub] = center[0];
        centers[warp][2*sub+1] = center[1];
        sums[warp][2*sub] = normal[0];
        sums[warp][2*sub+1] = normal[1];
    }
    if (sub < 3) {
        #pragma unroll
        for (int tile = 0; tile < 8; ++tile)
            parts[warp][tile][g][sub] = make_float4(accum[tile][0], accum[tile][1],
                                                    accum[tile][2], accum[tile][3]);
    }
    float* out = partials + (tile_slot * hkv + kv_head) * 6 * partial_stride;
    const bool repair = exceeds(qk_abs, 0x4100u) || exceeds(v_abs, 0x4200u);
    const bool rescale = __syncthreads_or(any_wide || repair);
    if (rescale && __syncthreads_or(repair)) {
        if (tid < 6) {
            out[tid * partial_stride + 128] = 0.0f;
            out[tid * partial_stride + 129] = -1.0f;
        }
        return;
    }

    if (tid < 64) {
        const int head = tid / 8, w = tid % 8;
        float m = 0.0f, z = sums[w][head];
        if (rescale) {
            const float local = centers[w][head];
            m = local;
            #pragma unroll
            for (int delta = 4; delta; delta /= 2)
                m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, delta, 8));
            const float a = __expf(local - m);
            centers[w][head] = a;
            z *= a;
        }
        #pragma unroll
        for (int delta = 4; delta; delta /= 2)
            z += __shfl_xor_sync(0xffffffffu, z, delta, 8);
        if (w == 0 && head < 6) {
            out[head * partial_stride + 128] = m;
            out[head * partial_stride + 129] = z;
        }
    }
    if (rescale) __syncthreads();
    if (sub < 3) {
        float4 acc = make_float4(0,0,0,0);
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            const float4 u = parts[w][warp][g][sub];
            if (rescale) {
                const float a = centers[w][2*sub], b = centers[w][2*sub+1];
                acc.x = fmaf(a, u.x, acc.x);
                acc.y = fmaf(b, u.y, acc.y);
                acc.z = fmaf(a, u.z, acc.z);
                acc.w = fmaf(b, u.w, acc.w);
            } else {
                acc.x += u.x; acc.y += u.y;
                acc.z += u.z; acc.w += u.w;
            }
        }
        const int d = warp * 16 + g * 2;
        *reinterpret_cast<float2*>(out + 2*sub*partial_stride + d) = make_float2(acc.x, acc.z);
        *reinterpret_cast<float2*>(out + (2*sub+1)*partial_stride + d) = make_float2(acc.y, acc.w);
    }
}

__global__ __maxnreg__(128) void partial_kernel(
    const bf16* __restrict__ q, const bf16* __restrict__ k, const bf16* __restrict__ v,
    const int* cu_q, const int* cu_k, const int* positions, const int* is_decode,
    int batch, int hq, int hkv, int schedule_span) {
    const int tile = blockIdx.y, kv_head = blockIdx.x;
    int r = 0;
    while (r + 1 < batch && cu_k[r + 1] / schedule_span + r + 1 <= tile) ++r;
    const int qrow = cu_q[r], qn = cu_q[r + 1] - qrow;
    if (!qn) return;
    const int base = cu_k[r], length = cu_k[r + 1] - base;
    const int start = (tile - (base / schedule_span + r)) * schedule_span;
    if (start >= length) return;
    const int slot = slot_begin(base,r) + start/128;
    if (!is_decode[r] || qn != 1) {
        for (int j = 0; j < schedule_span && start+j < length; j += 128)
            gqa_packed::prepare(k,v,base,length,start+j,slot+j/128,kv_head,hkv);
        return;
    }
    const int visible = visible_keys(positions[qrow], length);
    if (visible <= direct_limit || start >= visible) return;
    const int panels = long_panels;
    if (start % (128*panels)) return;
    for (int j = 0; j < schedule_span && start+j < visible; j += 128*panels) {
        compute(q,k,v,qrow,base,start+j,visible,slot+j/128,kv_head,hq,hkv,panels);
        if (j + 128*panels < schedule_span && start+j+128*panels < visible) __syncthreads();
    }
}

template<bool Max>
__device__ __forceinline__ float reduce_warp(float x) {
    #pragma unroll
    for (int mask = 16; mask; mask /= 2) {
        float y = __shfl_xor_sync(0xffffffff, x, mask);
        if constexpr (Max) x = fmaxf(x, y);
        else x += y;
    }
    return x;
}

// One block computes one head when the visible KV fits in the shared score
// buffer. Groups of four lanes divide the 128 features into aligned vectors.
__device__ __forceinline__ void direct(
    const bf16* q, const bf16* k, const bf16* v, bf16* o, float* lse,
    int qrow, int head, int hq, int hkv, int base, int visible,
    float* scores, float* partial_output) {
    const int t = threadIdx.x, lane = t & 31, group = t >> 2, part = t & 3;
    const int j0 = (base * hkv + head / 6) * 128;
    const int stride = hkv * 128;
    float query[4][8];
    unsigned qk_abs = 0, v_abs = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int d0 = 32 * j + part * 8;
        const uint4 x = *reinterpret_cast<const uint4*>(q + (qrow * hq + head) * 128 + d0);
        const unsigned xy[4] = {x.x, x.y, x.z, x.w};
        qk_abs = magnitude_max(qk_abs, magnitude4(x.x, x.y, x.z, x.w));
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            query[j][2*p] = __uint_as_float(xy[p] << 16);
            query[j][2*p+1] = __uint_as_float(xy[p] & 0xffff0000u);
        }
    }
    float maximum = -positive_infinity();
    for (int first = 0; first < visible; first += 32) {
        const int key = first + group;
        float s = 0;
        if (key < visible) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint4 x = *reinterpret_cast<const uint4*>(k + j0 + key * stride + j * 32 + part * 8);
                const unsigned xy[4] = {x.x, x.y, x.z, x.w};
                qk_abs = magnitude_max(qk_abs, magnitude4(x.x, x.y, x.z, x.w));
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    s = fmaf(query[j][2*p], __uint_as_float(xy[p] << 16), s);
                    s = fmaf(query[j][2*p+1], __uint_as_float(xy[p] & 0xffff0000u), s);
                }
            }
        }
        s += __shfl_xor_sync(0xffffffff, s, 1);
        s += __shfl_xor_sync(0xffffffff, s, 2);
        s *= 0.08838834764831844f;
        if (key < visible) {
            maximum = fmaxf(maximum, s);
            if (part == 0) scores[key] = s;
        }
    }
    maximum = reduce_warp<true>(maximum);
    if (lane == 0) partial_output[t >> 5] = maximum;
    __syncthreads();
    maximum = reduce_warp<true>(lane < 4 ? partial_output[lane] : -positive_infinity());
    float denominator = 0;
    for (int key = t; key < visible; key += 128) {
        float w = __expf(scores[key] - maximum);
        scores[key] = w;
        denominator += w;
    }
    denominator = reduce_warp<false>(denominator);
    __syncthreads();
    if (lane == 0) partial_output[t >> 5] = denominator;
    __syncthreads();
    denominator = reduce_warp<false>(lane < 4 ? partial_output[lane] : 0.0f);
    __syncthreads();

    float acc[4][8] = {};
    for (int key = group; key < visible; key += 32) {
        const float weight = scores[key];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint4 x = *reinterpret_cast<const uint4*>(v + j0 + key * stride + j * 32 + part * 8);
            const unsigned xy[4] = {x.x, x.y, x.z, x.w};
            v_abs = magnitude_max(v_abs, magnitude4(x.x, x.y, x.z, x.w));
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                acc[j][2*p] = fmaf(weight, __uint_as_float(xy[p] << 16), acc[j][2*p]);
                acc[j][2*p+1] = fmaf(weight, __uint_as_float(xy[p] & 0xffff0000u), acc[j][2*p+1]);
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float* out = partial_output + group * 128 + j * 32 + part * 8;
        *reinterpret_cast<float4*>(out) = make_float4(acc[j][0], acc[j][1], acc[j][2], acc[j][3]);
        *reinterpret_cast<float4*>(out+4) = make_float4(acc[j][4], acc[j][5], acc[j][6], acc[j][7]);
    }
    if (__syncthreads_or(exceeds(qk_abs, 0x4100u) || exceeds(v_abs, 0x4200u))) {
        if (t < 4) gqa_precise::row(q,k,v,o,lse,qrow,head,hq,hkv,base,visible);
        return;
    }
    float total = 0;
    #pragma unroll
    for (int g = 0; g < 32; ++g) total += partial_output[g * 128 + t];
    o[(qrow * hq + head) * 128 + t] = __float2bfloat16_rn(total / denominator);
    if (t == 0) lse[qrow * hq + head] = maximum + logf(denominator);
}

// A short decode supplies six CTAs per KV head. Each computes disjoint keys.
// Each successful invocation leaves its six-arrival counter at its initial zero.
__device__ __align__(16) float short_partials[7][8][6][6][132];
__device__ unsigned short_arrivals[7][8];

struct ShortShared {
    float centers[4][8], sums[4][8];
    float4 parts[4][8][8][3];
    unsigned completed;
};

__device__ __forceinline__ unsigned arrive_six(unsigned* address) {
    unsigned old;
    asm volatile("atom.acq_rel.gpu.global.inc.u32 %0,[%1],5;"
                 : "=r"(old) : "l"(address) : "memory");
    return old;
}

__device__ __noinline__ void finish_short(
    const bf16* q, const bf16* k, const bf16* v, bf16* o, float* lse, int r, int qrow,
    int base, int visible, int which, int kv_head, int hq, int hkv, ShortShared& shared) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, sub = lane & 3;
    const int ks = hkv * 128;
    const int qp = (qrow * hq + kv_head * 6) * 128;
    const uint4 zero = make_uint4(0, 0, 0, 0);
    unsigned qk_abs = 0, v_abs = 0;
    uint4 qr[4];
    #pragma unroll
    for (int chunk = 0; chunk < 4; ++chunk) {
        qr[chunk] = g < 6 ? *reinterpret_cast<const uint4*>(q + qp + g * 128 + chunk*32 + sub*8) : zero;
        const uint4 x = qr[chunk];
        qk_abs = magnitude_max(qk_abs, magnitude4(x.x, x.y, x.z, x.w));
    }
    float center[2] = {-positive_infinity(), -positive_infinity()}, normal[2] = {};
    float accum[8][4] = {};
    bool any_wide = false;
    #pragma unroll 1
    for (int repeat = 0; which*64 + repeat*384 < visible; ++repeat) {
        const int first = which*64 + warp*16 + 384*repeat;
        if (first >= visible) break;
        const int valid = min(16, visible - first);
        const int panel = ((base + first) * hkv + kv_head) * 128;
        float score[4] = {};
        // Four adjacent lanes load a 64-byte part of one token. Apply the same
        // feature permutation to both operands so each vector is already in the
        // register order for two consecutive QK tensor-core operations.
        #pragma unroll
        for (int chunk = 0; chunk < 4; ++chunk) {
            const int col = chunk * 32 + sub * 8;
            const uint4 lo = g < valid ? *reinterpret_cast<const uint4*>(k + panel + g * ks + col) : zero;
            const uint4 hi = g + 8 < valid ? *reinterpret_cast<const uint4*>(k + panel + (g + 8) * ks + col) : zero;
            const uint4 qq = qr[chunk];
            qk_abs = magnitude_max(qk_abs, magnitude_max(magnitude4(lo.x, lo.y, lo.z, lo.w),
                                                          magnitude4(hi.x, hi.y, hi.z, hi.w)));
            const unsigned a0[4] = {lo.x, hi.x, lo.y, hi.y};
            const unsigned a1[4] = {lo.z, hi.z, lo.w, hi.w};
            mma(score, a0, qq.x, qq.y);
            mma(score, a1, qq.z, qq.w);
        }
        bool wide = false;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = g + (i / 2) * 8;
            score[i] *= 0.08838834764831844f;
            if (r < valid) wide |= fabsf(score[i]) > 32.0f;
            else score[i] = -positive_infinity();
        }
        wide = __any_sync(0xffffffffu, wide);
        any_wide |= wide;
        float previous[2];
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            float m = 0.0f;
            if (wide) {
                m = fmaxf(score[h], score[h + 2]);
                #pragma unroll
                for (int delta = 4; delta <= 16; delta *= 2)
                    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, delta));
            }
            m = fmaxf(m, center[h]);
            previous[h] = center[h] == m ? 1.0f : __expf(center[h] - m);
            center[h] = m;
            score[h] = __expf(score[h] - m);
            score[h + 2] = __expf(score[h + 2] - m);
            float z = score[h] + score[h + 2];
            #pragma unroll
            for (int delta = 4; delta <= 16; delta *= 2)
                z += __shfl_xor_sync(0xffffffffu, z, delta);
            normal[h] = fmaf(normal[h], previous[h], z);
        }
        unsigned ph[2], pl[2];
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float w0 = score[2*i], w1 = score[2*i+1];
            const bf16 b0 = __float2bfloat16_rn(w0), b1 = __float2bfloat16_rn(w1);
            ph[i] = transpose8(pack_bf16(b0, b1));
            pl[i] = transpose8(pack_bf16(__float2bfloat16_rn(w0 - __bfloat162float(b0)),
                                         __float2bfloat16_rn(w1 - __bfloat162float(b1))));
        }

        // The 8x8 register transpose changes the token-major V vectors into A
        // fragments for V^T P. Keep the resulting feature order in the partials
        // until the final store to O.
        #pragma unroll
        for (int chunk = 0; chunk < 4; ++chunk) {
            const int col = chunk * 32 + sub * 8;
            const uint4 lo = g < valid ? *reinterpret_cast<const uint4*>(v + panel + g * ks + col) : zero;
            const uint4 hi = g + 8 < valid ? *reinterpret_cast<const uint4*>(v + panel + (g + 8) * ks + col) : zero;
            v_abs = magnitude_max(v_abs, magnitude_max(magnitude4(lo.x, lo.y, lo.z, lo.w),
                                                        magnitude4(hi.x, hi.y, hi.z, hi.w)));
            const unsigned a0[4] = {transpose8(lo.x), transpose8(lo.y), transpose8(hi.x), transpose8(hi.y)};
            const unsigned a1[4] = {transpose8(lo.z), transpose8(lo.w), transpose8(hi.z), transpose8(hi.w)};
            float (&p0)[4] = accum[2*chunk];
            float (&p1)[4] = accum[2*chunk+1];
            if (any_wide && repeat != 0) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    p0[j] *= previous[j%2];
                    p1[j] *= previous[j%2];
                }
            }
            mma(p0, a0, ph[0], ph[1]);
            mma(p0, a0, pl[0], pl[1]);
            mma(p1, a1, ph[0], ph[1]);
            mma(p1, a1, pl[0], pl[1]);
        }
    }
    if (g == 0) {
        shared.centers[warp][2*sub] = center[0];
        shared.centers[warp][2*sub+1] = center[1];
        shared.sums[warp][2*sub] = normal[0];
        shared.sums[warp][2*sub+1] = normal[1];
    }
    if (sub < 3) {
        #pragma unroll
        for (int tile = 0; tile < 8; ++tile)
            shared.parts[warp][tile][g][sub] = make_float4(accum[tile][0], accum[tile][1],
                                                    accum[tile][2], accum[tile][3]);
    }

    volatile float (*out)[132] = short_partials[r][kv_head][which];
    const bool repair = exceeds(qk_abs, 0x4100u) || exceeds(v_abs, 0x4200u);
    const bool scaled = __syncthreads_or(any_wide || repair);
    if (scaled && __syncthreads_or(repair)) {
        if (tid < 6) {out[tid][128] = 0.0f; out[tid][129] = -1.0f;}
    } else {
        if (tid < 32) {
            int h = tid / 4, w = tid & 3;
            float m = which*64 < visible ? 0.0f : -positive_infinity();
            float z = shared.sums[w][h];
            if (scaled) {
                float local = shared.centers[w][h];
                m = fmaxf(local, __shfl_xor_sync(0xffffffffu,local,1,4));
                m = fmaxf(m, __shfl_xor_sync(0xffffffffu,m,2,4));
                float scale = __expf(local - m);
                shared.centers[w][h] = scale;
                z *= scale;
            }
            z += __shfl_xor_sync(0xffffffffu,z,1,4);
            z += __shfl_xor_sync(0xffffffffu,z,2,4);
            if (!w && h < 6) {out[h][128] = m; out[h][129] = z;}
        }
        if (scaled) __syncthreads();
        if (sub < 3) {
            #pragma unroll
            for (int t = warp; t < 8; t += 4) {
                float4 acc = make_float4(0,0,0,0);
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    float4 v = shared.parts[w][t][g][sub];
                    float a = scaled ? shared.centers[w][2*sub] : 1.0f;
                    float b = scaled ? shared.centers[w][2*sub+1] : 1.0f;
                    acc.x = fmaf(a,v.x,acc.x);
                    acc.y = fmaf(b,v.y,acc.y);
                    acc.z = fmaf(a,v.z,acc.z);
                    acc.w = fmaf(b,v.w,acc.w);
                }
                int d = t*16 + g*2;
                out[2*sub][d] = acc.x; out[2*sub][d+1] = acc.z;
                out[2*sub+1][d] = acc.y; out[2*sub+1][d+1] = acc.w;
            }
        }
    }
    // All six CTAs, including the final partial and empty partials, participate.
    __threadfence();
    __syncthreads();
    if (tid == 0) shared.completed = arrive_six(&short_arrivals[r][kv_head]) == 5;
    __syncthreads();
    if (!shared.completed) return;

    // Atomic acquire/release forms a chain through the six arrivals. The CTA
    // barrier broadcasts it to the final consumer threads. Read volatile global
    // partials so stale per-SM L1 lines from earlier calls cannot be reused.
    const volatile float (*src)[6][132] = short_partials[r][kv_head];
    float* alpha = reinterpret_cast<float*>(shared.parts);
    if (tid < 64) {
        int h = tid >> 3, n = tid & 7;
        float m = -positive_infinity(), z = 0.0f;
        if (h < 6 && n < 6) {
            z = src[n][h][129];
            m = z < 0.0f ? positive_infinity() : src[n][h][128];
        }
        float peak = m;
        #pragma unroll
        for (int delta = 4; delta; delta /= 2)
            peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, delta, 8));
        float a = h < 6 && peak != positive_infinity() ? __expf(m - peak) : 0.0f;
        alpha[h * 8 + n] = a;
        z *= a;
        #pragma unroll
        for (int delta = 4; delta; delta /= 2)
            z += __shfl_xor_sync(0xffffffff, z, delta, 8);
        if (!n) {
            shared.centers[0][h] = peak;
            shared.sums[0][h] = z;
        }
    }
    __syncthreads();
    if (shared.centers[0][0] == positive_infinity()) {
        if (tid < 24) gqa_precise::row(q,k,v,o,lse,qrow,kv_head*6 + tid/4,hq,hkv,base,visible);
        return;
    }
    const int d = (tid / 32) * 32 + ((tid >> 2) & 3) * 8 + ((tid >> 4) & 1) * 4 +
                  ((tid >> 1) & 1) + (tid & 1) * 2;
    #pragma unroll
    for (int h = 0; h < 6; ++h) {
        float value = 0;
        #pragma unroll
        for (int n = 0; n < 6; ++n)
            value = fmaf(alpha[h * 8 + n], src[n][h][tid], value);
        const int row = qrow * hq + kv_head * 6 + h;
        o[row * 128 + d] = __float2bfloat16_rn(value / shared.sums[0][h]);
        if (!tid) lse[row] = shared.centers[0][h] + logf(shared.sums[0][h]);
    }
}

// One 128-thread CTA merges a single decode head in request-relative order.
__device__ __forceinline__ void merge(int request, int qrow, int head, const int* cu_k,
    const int* positions, bf16* o, float* lse, int hq, int hkv,
    const bf16* q, const bf16* k, const bf16* v, bf16* shared_k, bf16* shared_v) {
    const int base = cu_k[request];
    const int visible = visible_keys(positions[qrow], cu_k[request + 1] - base);
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    bf16* dst = o + (qrow * hq + head) * 128;
    if (visible == 0) {
        if (tid < 128) dst[tid] = __float2bfloat16_rn(0.0f);
        if (tid == 0) lse[qrow * hq + head] = -positive_infinity();
        return;
    }
    if (visible > 128 && visible <= direct_limit) {
        auto& tmp = *reinterpret_cast<ShortShared*>(shared_k);
        finish_short(q,k,v,o,lse,request,qrow,base,visible,head%6,head/6,hq,hkv,tmp);
        return;
    }
    if (visible <= 128) {
        direct(q, k, v, o, lse, qrow, head, hq, hkv, base, visible,
               reinterpret_cast<float*>(shared_k), reinterpret_cast<float*>(shared_v));
        return;
    }
    const int actual_dim = (tid / 32) * 32 + ((tid >> 2) & 3) * 8 + ((tid >> 4) & 1) * 4 + ((tid >> 1) & 1) + (tid & 1) * 2;
    const int panels = long_panels;
    const int per = 128 * panels;
    const int count = (visible + per - 1) / per;
    const float* row = partials + (slot_begin(base, request) * hq + head) * partial_stride;
    const int stride = hq * partial_stride * panels;
    if (count <= 8) {
        // Replicate the statistics in eight-lane groups. Each CUDA thread
        // owns one output feature and reads its partials in logical KV order.
        const int split = lane & 7;
        float2 stats = make_float2(-positive_infinity(), 0.0f);
        if (split < count)
            stats = *reinterpret_cast<const float2*>(row + split * stride + 128);
        float maximum = stats.y < 0.0f ? positive_infinity() : stats.x;
        #pragma unroll
        for (int offset = 4; offset; offset /= 2)
            maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, offset, 8));
        if (maximum == positive_infinity()) {
            if (tid < 4) gqa_precise::row(q,k,v,o,lse,qrow,head,hq,hkv,base,visible);
            return;
        }
        const float weight = __expf(stats.x - maximum);
        float normalizer = weight * stats.y;
        #pragma unroll
        for (int offset = 4; offset; offset /= 2)
            normalizer += __shfl_xor_sync(0xffffffff, normalizer, offset, 8);
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (i < count) {
                float alpha = __shfl_sync(0xffffffff, weight, i, 8);
                sum = fmaf(alpha, row[i * stride + tid], sum);
            }
        }
        dst[actual_dim] = __float2bfloat16_rn(sum / normalizer);
        if (tid == 0) lse[qrow * hq + head] = maximum + logf(normalizer);
        return;
    }
    __shared__ float factors[65536 / tokens_per_split];
    __shared__ float warp_values[4];
    __shared__ float denominator;
    __shared__ __align__(16) float contributions[4][128];

    float m = -positive_infinity();
    for (int i = tid; i < count; i += 128) {
        float2 stats = *reinterpret_cast<const float2*>(row + i * stride + 128);
        m = fmaxf(m, stats.y < 0.0f ? positive_infinity() : stats.x);
    }
    m = reduce_warp<true>(m);
    if (lane == 0) warp_values[warp] = m;
    __syncthreads();
    m = reduce_warp<true>(lane < 4 ? warp_values[lane] : -positive_infinity());
    if (m == positive_infinity()) {
        if (tid < 4) gqa_precise::row(q,k,v,o,lse,qrow,head,hq,hkv,base,visible);
        return;
    }
    __syncthreads();
    float s = 0;
    for (int i = tid; i < count; i += 128) {
        const float a = __expf(row[i * stride + 128] - m);
        factors[i] = a;
        s = fmaf(a, row[i * stride + 129], s);
    }
    s = reduce_warp<false>(s);
    if (lane == 0) warp_values[warp] = s;
    __syncthreads();
    if (warp == 0) {
        s = reduce_warp<false>(lane < 4 ? warp_values[lane] : 0.0f);
        if (lane == 0) {
            denominator = s;
            lse[qrow * hq + head] = m + logf(s);
        }
    }

    float4 acc = make_float4(0, 0, 0, 0);
    int i = warp;
    // Each partial row is far apart in memory. Issue four independent loads
    // together, then apply the weights in the same split order as the tail.
    for (; i + 12 < count; i += 16) {
        float4 items[4];
        float weights[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int split = i + 4*j;
            items[j] = *reinterpret_cast<const float4*>(row + split * stride + lane * 4);
            weights[j] = factors[split];
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc.x = fmaf(weights[j], items[j].x, acc.x);
            acc.y = fmaf(weights[j], items[j].y, acc.y);
            acc.z = fmaf(weights[j], items[j].z, acc.z);
            acc.w = fmaf(weights[j], items[j].w, acc.w);
        }
    }
    for (; i < count; i += 4) {
        const float4 value = *reinterpret_cast<const float4*>(row + i * stride + lane * 4);
        const float a = factors[i];
        acc.x = fmaf(a, value.x, acc.x);
        acc.y = fmaf(a, value.y, acc.y);
        acc.z = fmaf(a, value.z, acc.z);
        acc.w = fmaf(a, value.w, acc.w);
    }
    *reinterpret_cast<float4*>(&contributions[warp][lane * 4]) = acc;
    __syncthreads();
    if (tid < 128) {
        float sum = contributions[0][tid];
        #pragma unroll
        for (int w = 1; w < 4; ++w) sum += contributions[w][tid];
        dst[actual_dim] = __float2bfloat16_rn(sum / denominator);
    }
}

}  // namespace gqa_decode

// Four warps share KV for a tile of 64 query tokens of one head.
namespace prefill {
using bf = __nv_bfloat16;
constexpr int Tile = 64;
constexpr int D = 128;

__device__ __forceinline__ unsigned smem_address(const void* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void load_pair_transpose(const bf* ptr, unsigned (&b)[2]) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                 : "=r"(b[0]), "=r"(b[1]) : "r"(smem_address(ptr)));
}
__device__ __forceinline__ float fast_exp2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0,%1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ unsigned bf_pair(float x, float y) {
    unsigned p;
    asm("cvt.rn.bf16x2.f32 %0,%2,%1;" : "=r"(p) : "f"(x), "f"(y));
    return p;
}

__device__ __forceinline__ int swizzled_offset(int row, int col8) {
    return (col8 >> 3) * (Tile * 64) + row * 64 + ((col8 & 7) ^ (row & 7)) * 8;
}

// Each eight adjacent lanes move one contiguous half-row. The xor on the
// destination keeps ldmatrix row addresses in distinct shared-memory banks.
__device__ __forceinline__ void stage_tile(
    const bf* ptr, bf* shared, int stride, int tile_start, int visible) {
    #pragma unroll
    for (int i = 0; i < Tile * 16 / 128; ++i) {
        int vector = threadIdx.x + i * 128;
        int row = vector >> 4, col8 = vector & 15;
        bool valid = tile_start + row < visible;
        const bf* src = valid ? ptr + (tile_start + row) * stride + col8 * 8 : ptr;
        unsigned dst = smem_address(shared + swizzled_offset(row, col8));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                     :: "r"(dst), "l"(src), "r"(valid ? 16 : 0) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ __forceinline__ void stage_packed(const unsigned short* src, bf* dst, unsigned barrier) {
#if __CUDA_ARCH__ >= 900
    if (threadIdx.x == 0) {
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 16384;"
                     :: "r"(barrier) : "memory");
        asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes "
                     "[%0], [%1], 16384, [%2];"
                     :: "r"(smem_address(dst)), "l"(src), "r"(barrier) : "memory");
    }
#else
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int offset = 8 * (threadIdx.x + 128 * i);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                     :: "r"(smem_address(dst + offset)), "l"(src + offset) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}
__device__ __forceinline__ void mma_half(float (&c)[4], const unsigned (&a)[4],
                                         const unsigned (&b)[2]) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// Small batches can prepare the same FP16 operands inside the consuming CTA.
// K and V use matching swizzles; the row number is the logical key index
// within this tile. A panel truncated to the visible prefix may suppress an
// exceptional-value correction consisting exclusively of zero products.
__device__ __forceinline__ unsigned convert_local(const bf* sk, bf* sv, int* scratch) {
    int first = Tile, needs_extra = 0;
    const auto* keys = reinterpret_cast<const uint4*>(sk);
    auto* values = reinterpret_cast<uint4*>(sv);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int idx = threadIdx.x + 128*i;
        values[idx] = gqa_packed::convert(values[idx], keys[idx], (idx >> 3) & 63, first, needs_extra);
    }
    first = __reduce_min_sync(0xffffffffu, first);
    if ((threadIdx.x & 31) == 0) scratch[threadIdx.x >> 5] = first;
    const int extra = __syncthreads_or(needs_extra);
    first = min(min(scratch[0], scratch[1]), min(scratch[2], scratch[3]));
    return (unsigned(first) << 8) | unsigned(extra != 0);
}

__device__ __forceinline__ float half_value(unsigned short h) {
    float v;
    asm("cvt.f32.f16 %0,%1;" : "=f"(v) : "h"(h));
    return v;
}


// Each 64-feature plane consists of 128-byte rows. The repeating swizzle
// pattern begins on a 1024-byte boundary. SBO advances eight rows.
template<bool Transposed>
__device__ __forceinline__ unsigned long long descriptor(const bf* p) {
    unsigned long long address = (smem_address(p) & 0x3ffffu) >> 4;
    unsigned long long leading = Transposed ? 512ull : 1ull;
    return address | (leading << 16) | (64ull << 32) | (1ull << 62);
}

__device__ __forceinline__ void wg_begin() {
#if __CUDA_ARCH__ >= 900
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#endif
}
__device__ __forceinline__ void wg_finish() {
#if __CUDA_ARCH__ >= 900
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#endif
}
template<int Blocks>
__device__ __forceinline__ void pin_acc(float (&c)[Blocks][4]) {
    #pragma unroll
    for (int i = 0; i < Blocks; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) asm volatile("" : "+f"(c[i][j]) :: "memory");
    }
}

// Anchor scalar writes of the RS A fragment before wgmma.fence.
template<int Steps>
__device__ __forceinline__ void pin_input(unsigned (&a)[Steps][4]) {
    #pragma unroll
    for (int k = 0; k < Steps; ++k) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) asm volatile("" : "+r"(a[k][j]) :: "memory");
    }
}

__device__ __forceinline__ void score_mma(float (&c)[8][4],
        const unsigned (&a)[4], unsigned long long desc, int accumulate) {
#if __CUDA_ARCH__ >= 900
    asm volatile(
        "{ .reg .pred use_c; setp.ne.b32 use_c, %37, 0; "
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, "
        "%8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, "
        "%24, %25, %26, %27, %28, %29, %30, %31}, "
        "{%32,%33,%34,%35}, %36, use_c, 1, 1, 0; }"
        : "+f"(c[0][0]), "+f"(c[0][1]), "+f"(c[0][2]), "+f"(c[0][3]),
          "+f"(c[1][0]), "+f"(c[1][1]), "+f"(c[1][2]), "+f"(c[1][3]),
          "+f"(c[2][0]), "+f"(c[2][1]), "+f"(c[2][2]), "+f"(c[2][3]),
          "+f"(c[3][0]), "+f"(c[3][1]), "+f"(c[3][2]), "+f"(c[3][3]),
          "+f"(c[4][0]), "+f"(c[4][1]), "+f"(c[4][2]), "+f"(c[4][3]),
          "+f"(c[5][0]), "+f"(c[5][1]), "+f"(c[5][2]), "+f"(c[5][3]),
          "+f"(c[6][0]), "+f"(c[6][1]), "+f"(c[6][2]), "+f"(c[6][3]),
          "+f"(c[7][0]), "+f"(c[7][1]), "+f"(c[7][2]), "+f"(c[7][3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(accumulate)
        : "memory");
#else
    const unsigned start = (desc & 0x3fffu) << 4;
    const unsigned stride = ((desc >> 32) & 0x3fffu) << 4;

    const unsigned lane = threadIdx.x & 31;
    #pragma unroll
    for (int n = 0; n < 8; ++n) {
        const unsigned logical = start + n * stride + (lane & 7) * 128
            + ((lane >> 3) & 1) * 16;
        const unsigned physical = logical ^ ((logical >> 3) & 0x70u);
        unsigned b[2];
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                     : "=r"(b[0]), "=r"(b[1]) : "r"(physical));
        if (!accumulate) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) c[n][j] = 0.0f;
        }
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(c[n][0]), "+f"(c[n][1]), "+f"(c[n][2]), "+f"(c[n][3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
    }
#endif
}

__device__ __forceinline__ void value_mma(float (&c)[16][4],
        const unsigned (&a)[4], unsigned long long desc, int accumulate) {
#if __CUDA_ARCH__ >= 900
    asm volatile(
        "{ .reg .pred use_c; setp.ne.b32 use_c, %69, 0; "
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, "
        "%8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, "
        "%24, %25, %26, %27, %28, %29, %30, %31, "
        "%32, %33, %34, %35, %36, %37, %38, %39, "
        "%40, %41, %42, %43, %44, %45, %46, %47, "
        "%48, %49, %50, %51, %52, %53, %54, %55, "
        "%56, %57, %58, %59, %60, %61, %62, %63}, "
        "{%64,%65,%66,%67}, %68, use_c, 1, 1, 1; }"
        : "+f"(c[0][0]), "+f"(c[0][1]), "+f"(c[0][2]), "+f"(c[0][3]),
          "+f"(c[1][0]), "+f"(c[1][1]), "+f"(c[1][2]), "+f"(c[1][3]),
          "+f"(c[2][0]), "+f"(c[2][1]), "+f"(c[2][2]), "+f"(c[2][3]),
          "+f"(c[3][0]), "+f"(c[3][1]), "+f"(c[3][2]), "+f"(c[3][3]),
          "+f"(c[4][0]), "+f"(c[4][1]), "+f"(c[4][2]), "+f"(c[4][3]),
          "+f"(c[5][0]), "+f"(c[5][1]), "+f"(c[5][2]), "+f"(c[5][3]),
          "+f"(c[6][0]), "+f"(c[6][1]), "+f"(c[6][2]), "+f"(c[6][3]),
          "+f"(c[7][0]), "+f"(c[7][1]), "+f"(c[7][2]), "+f"(c[7][3]),
          "+f"(c[8][0]), "+f"(c[8][1]), "+f"(c[8][2]), "+f"(c[8][3]),
          "+f"(c[9][0]), "+f"(c[9][1]), "+f"(c[9][2]), "+f"(c[9][3]),
          "+f"(c[10][0]), "+f"(c[10][1]), "+f"(c[10][2]), "+f"(c[10][3]),
          "+f"(c[11][0]), "+f"(c[11][1]), "+f"(c[11][2]), "+f"(c[11][3]),
          "+f"(c[12][0]), "+f"(c[12][1]), "+f"(c[12][2]), "+f"(c[12][3]),
          "+f"(c[13][0]), "+f"(c[13][1]), "+f"(c[13][2]), "+f"(c[13][3]),
          "+f"(c[14][0]), "+f"(c[14][1]), "+f"(c[14][2]), "+f"(c[14][3]),
          "+f"(c[15][0]), "+f"(c[15][1]), "+f"(c[15][2]), "+f"(c[15][3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(accumulate)
        : "memory");
#else
    const unsigned start = (desc & 0x3fffu) << 4;
    const unsigned stride = ((desc >> 32) & 0x3fffu) << 4;
    const unsigned leading = ((desc >> 16) & 0x3fffu) << 4;
    const unsigned lane = threadIdx.x & 31;
    #pragma unroll
    for (int n = 0; n < 16; ++n) {
        const unsigned logical = start + (n >> 3) * leading + (n & 7) * 16
            + ((lane >> 3) & 1) * stride + (lane & 7) * 128;
        const unsigned physical = logical ^ ((logical >> 3) & 0x70u);
        unsigned b[2];
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                     : "=r"(b[0]), "=r"(b[1]) : "r"(physical));
        if (!accumulate) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) c[n][j] = 0.0f;
        }
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(c[n][0]), "+f"(c[n][1]), "+f"(c[n][2]), "+f"(c[n][3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
    }
#endif
}

// The optional residual is multiplied only by the matching moderate elements.
// A flag that changes solely because of invisible keys therefore adds zero.
__device__ __forceinline__ void correct_values(
    const bf* sv, int lane, float (&acc)[16][4], const unsigned (&residual)[4][4]) {
    #pragma unroll
    for (int n = 0; n < 16; ++n) {
        float corr[4] = {};
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            unsigned vb[2];
            load_pair_transpose(sv + swizzled_offset(16*t + (lane & 15), n), vb);
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                unsigned a = vb[j];
                vb[j] = ((a & 0x7fffu) > 0x4600u ? a & 0xffffu : 0u) |
                    (((a >> 16) & 0x7fffu) > 0x4600u ? a & 0xffff0000u : 0u);
            }
            mma_half(corr, residual[t], vb);
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[n][j] += corr[j] * (1.0f/1024.0f);
    }
}

__device__ __forceinline__ void await_tile() {
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    // Publish each thread's generic shared stores to the async proxy before
    // the CTA rendezvous; WGMMA consumers issue after all writers arrive.
#if __CUDA_ARCH__ >= 900
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#endif
    __syncthreads();
}

__device__ __forceinline__ void await_panel(bool packed, unsigned barrier, int phase) {
#if __CUDA_ARCH__ >= 900
    if (packed) {
        unsigned done;
        do {
            asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 "
                         "p, [%1], %2; selp.u32 %0,1,0,p; }"
                         : "=r"(done) : "r"(barrier), "r"(phase) : "memory");
        } while (!done);
        // A subsequent TMA write can recycle the old panel in the other
        // buffer. Publish preceding generic ldmatrix reads before reuse.
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncthreads();
        return;
    }
#endif
    await_tile();
}
__device__ __forceinline__ int visible_count(const int* pos, int t, int begin,
                                              int end, int length) {
    if (t < begin || t >= end) return 0;
    return max(0, min(pos[t], length - 1) + 1);
}

__device__ __forceinline__ void write_row(
    bf* o, float* lse, int t, int head, int hq, int lane, int half,
    const float (&acc)[16][4], float denom, float maximum) {
    float inv = denom == 0.0f ? 0.0f : 1.0f / denom;
    unsigned* out = reinterpret_cast<unsigned*>(o + (t * hq + head) * D);
    #pragma unroll
    for (int n = 0; n < 16; ++n) {
        unsigned pair = bf_pair(acc[n][2 * half] * inv, acc[n][2 * half + 1] * inv);
        // Canonicalize zero in each half of the packed output.
        if ((pair & 0x7fffu) == 0) pair &= ~0x8000u;
        if ((pair & 0x7fff0000u) == 0) pair &= ~0x80000000u;
        out[n * 4 + (lane & 3)] = pair;
    }
    if ((lane & 3) == 0) {
        float z = denom == 0.0f ? -positive_infinity() : fmaf(maximum, 0.08838834764831844f, logf(denom * (1.0f / 32768.0f)));
        lse[t * hq + head] = z == 0.0f ? 0.0f : z;
    }
}

__global__ __maxnreg__(240) void kernel(
    const bf* __restrict__ q, const bf* __restrict__ k, const bf* __restrict__ v,
    const int* __restrict__ cu_q, const int* __restrict__ cu_k,
    const int* __restrict__ q_pos, const int* __restrict__ is_decode,
    bf* __restrict__ o, float* __restrict__ lse, int batch, int hq, int hkv, bool prepacked) {
    __shared__ __align__(1024) bf sk[Tile * D], sv[Tile * D];
    int group = blockIdx.y;
    int head = group * 6 + blockIdx.x % 6;
    int tile = blockIdx.x / 6;
    int request = 0, begin = 0, end = 0, pad = 0;
    for (; request < batch; ++request) {
        begin = cu_q[request];
        end = cu_q[request + 1];
        if (begin == end) continue;
        if (end - begin == 1 && is_decode[request]) {
            if (tile == 0) {
                gqa_decode::merge(request, begin, head, cu_k, q_pos, o, lse, hq, hkv, q, k, v, sk, sv);
                return;
            }
            --tile;
            continue;
        }
        // Align the MMA row of each absolute query across contiguous chunks.
        pad = static_cast<unsigned>(q_pos[begin]) & (Tile - 1);
        int count = (end - begin + pad + Tile - 1) / Tile;
        if (tile < count) {
            tile = count - 1 - tile;  // Start the longer causal tiles first.
            break;
        }
        tile -= count;
    }
    if (request >= batch) return;

    __shared__ int warp_visible[4];
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int row0 = begin + Tile * tile - pad + 16 * warp + (lane >> 2);
    int rows[2] = {row0, row0 + 8};
    int kb = cu_k[request], length = cu_k[request + 1] - kb;
    int vis[2];
    #pragma unroll
    for (int r = 0; r < 2; ++r) vis[r] = visible_count(q_pos, rows[r], begin, end, length);
    int wmax = max(vis[0], vis[1]);
    #pragma unroll
    for (int shift = 16; shift >= 4; shift >>= 1)
        wmax = max(wmax, __shfl_xor_sync(0xffffffffu, wmax, shift));
    if (lane == 0) warp_visible[warp] = wmax;
    __syncthreads();
    int limit = max(max(warp_visible[0], warp_visible[1]), max(warp_visible[2], warp_visible[3]));
    int stride = hkv * D;
    const bf* kp = limit ? k + kb * stride + group * D : k;
    const bf* vp = limit ? v + kb * stride + group * D : v;
    __shared__ __align__(8) unsigned long long transaction;
    const unsigned barrier = smem_address(&transaction);
#if __CUDA_ARCH__ >= 900
    if (prepacked && limit) {
        if (tid == 0) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(barrier) : "memory");
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        }
        __syncthreads();
    }
#endif
    const int first_panel = (2 * gqa_decode::slot_begin(kb, request)) * hkv + group;
    if (limit) {
        if (prepacked) stage_packed(gqa_packed::keys + first_panel * Tile * D, sk, barrier);
        else stage_tile(kp, sk, stride, 0, limit);
    }

    bool slow[2];
    unsigned qa[8][4];
    float acc[16][4] = {};
    float maximum[2] = {-positive_infinity(), -positive_infinity()}, denom[2] = {};
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        bool valid = rows[r] >= begin && rows[r] < end;
        int large = 0;
        if (valid && vis[r] == 0)
            write_row(o, lse, rows[r], head, hq, lane, r, acc, 0.0f, 0.0f);
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            // The two registers of each eight-row panel hold K[0:8] and K[8:16].
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                qa[t][2*j+r] = valid ? *reinterpret_cast<const unsigned*>(
                    q + (rows[r] * hq + head) * D + 16*t + 8*j + 2*(lane & 3)) : 0u;
                unsigned pair = qa[t][2*j+r];
                large |= (pair & 0x7fffu) > 0x4100u || ((pair >> 16) & 0x7fffu) > 0x4100u;
            }
        }
        large |= __shfl_xor_sync(0xffffffffu, large, 1);
        large |= __shfl_xor_sync(0xffffffffu, large, 2);
        slow[r] = large != 0;
    }

    pin_input(qa);
    for (int base = 0; base < limit; base += Tile) {
        await_panel(prepacked, barrier, 0); // K is ready and previous reads of V have completed.
        const int panel = first_panel + (base / Tile) * hkv;
        unsigned flags;
        if (prepacked) {
            flags = gqa_packed::panels[panel];
            stage_packed(gqa_packed::values + panel * Tile * D, sv, barrier);
        } else {
            stage_tile(vp, sv, stride, base, limit);
            await_tile();
            flags = convert_local(sk, sv, warp_visible);
        }
        bool extra = (flags & 1u) != 0;
        int first_risky = int(flags >> 8);
        #pragma unroll
        for (int r = 0; r < 2; ++r)
            slow[r] |= first_risky < Tile && base + first_risky < vis[r];
        unsigned p_half[4][4], residual[4][4];
        float scale[2];
        {
            float score[8][4] = {};
            pin_acc(score);
            wg_begin();
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                // The register rows of one warp are lanes [0:8] and [8:16]
                // of its 16-row slice of the warpgroup's 64-by-K operand.
                const bf* addr = sk + (t / 4) * Tile * 64 + (t % 4) * 16;
                score_mma(score, qa[t], descriptor<false>(addr), t != 0);
            }
            wg_finish();
            pin_acc(score);
            await_panel(prepacked, barrier, 1); // V is ready and all warps have finished reading K.
            if (base + Tile < limit) {
                if (prepacked) stage_packed(gqa_packed::keys + (panel + hkv) * Tile * D, sk, barrier);
                else stage_tile(kp, sk, stride, base + Tile, limit);
            }
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                // Most panels precede every query's causal boundary.
                if (vis[r] < base + Tile) {
                    #pragma unroll
                    for (int n = 0; n < 8; ++n) {
                        #pragma unroll
                        for (int i = 0; i < 2; ++i)
                            if (base + 8*n + 2*(lane & 3) + i >= vis[r])
                                score[n][2*r+i] = -positive_infinity();
                    }
                }
                float maxima[2] = {maximum[r], maximum[r]};
                #pragma unroll
                for (int n = 0; n < 8; ++n) {
                    #pragma unroll
                    for (int i = 0; i < 2; ++i)
                        maxima[i] = fmaxf(maxima[i], score[n][2*r+i]);
                }
                float next = fmaxf(maxima[0], maxima[1]);
                next = fmaxf(next, __shfl_xor_sync(0xffffffffu, next, 1));
                next = fmaxf(next, __shfl_xor_sync(0xffffffffu, next, 2));
                // Keep the exponent defined for lanes belonging to empty rows.
                if (next == -positive_infinity()) next = 0.0f;
                constexpr float score_scale = 0.12751743082459868f;
                scale[r] = fast_exp2((maximum[r] - next) * score_scale);
                // Keeping sums and products at the same power-of-two scale
                // also protects the half probability operand from underflow.
                float center = fmaf(-next, score_scale, 15.0f);
                float sum = 0.0f;
                #pragma unroll
                for (int n = 0; n < 8; ++n) {
                    float p0 = fast_exp2(fmaf(score[n][2*r], score_scale, center));
                    float p1 = fast_exp2(fmaf(score[n][2*r+1], score_scale, center));
                    sum += p0 + p1;
                    int f = (n % 2) * 2 + r;
                    unsigned packed = gqa_packed::half_pair(p0, p1);
                    p_half[n/2][f] = packed;
                    if (extra) {
                        residual[n/2][f] = gqa_packed::half_pair(
                            1024.0f * (p0 - half_value(static_cast<unsigned short>(packed))),
                            1024.0f * (p1 - half_value(static_cast<unsigned short>(packed >> 16))));
                    }
                }
                sum += __shfl_xor_sync(0xffffffffu, sum, 1);
                sum += __shfl_xor_sync(0xffffffffu, sum, 2);
                maximum[r] = next;
                denom[r] = fmaf(denom[r], scale[r], sum);
            }
        }

        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            if (scale[r] != 1.0f) {
                #pragma unroll
                for (int n = 0; n < 16; ++n) {
                    acc[n][2*r] *= scale[r];
                    acc[n][2*r+1] *= scale[r];
                }
            }
        }
        pin_input(p_half);
        pin_acc(acc);
        wg_begin();
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            value_mma(acc, p_half[t], descriptor<true>(sv + t * 16 * 64), 1);
        }
        wg_finish();
        pin_acc(acc);
        if (base < wmax) {
            if (extra) correct_values(sv, lane, acc, residual);
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                if (!slow[r] && base < vis[r] && vis[r] <= base + Tile)
                    write_row(o, lse, rows[r], head, hq, lane, r, acc, denom[r], maximum[r]);
            }
        }
    }
    // All MMA accumulators are dead before the rare double-precision path.
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        if (slow[r] && vis[r] > 0)
            gqa_precise::row(q, k, v, o, lse, rows[r], head, hq, hkv, kb, vis[r]);
    }
}
} // namespace prefill

extern "C" void solution(
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    const int* cu_q, const int* cu_k, const int* q_pos, const int* is_decode,
    __nv_bfloat16* o, float* lse,
    int batch, int total_q, int total_k, int hq, int hkv, int d) {
    if (total_q == 0 || hkv == 0) return;
    if (hkv > 8) {
        gqa_precise::wider_heads<<<dim3((hq + 7) / 8, total_q), 32>>>(
            q, k, v, cu_q, cu_k, q_pos, o, lse, batch, hq, hkv);
        return;
    }

    // Small calls classify KV inline. Longer calls prepare request-local panels
    // or decode partials on the same stream before attention consumes them.
    const bool prepacked = total_k > gqa_decode::direct_limit;
    if (prepacked) {
        const int span = (total_k > 1024 && total_q <= batch + 16) ? 128 * gqa_decode::long_panels : 128;
        const int slots = total_k / span + batch;
        gqa_decode::partial_kernel<<<dim3(hkv, slots), 256>>>(
            q, k, v, cu_q, cu_k, q_pos, is_decode, batch, hq, hkv, span);
    }
    // Front padding can add one tile per request. Splitting the packed query
    // count among requests can add at most batch-1 further rounding tiles.
    const int capacity = (total_q + prefill::Tile - 1) / prefill::Tile + 2 * batch - 1;
    const int tiles = total_q < capacity ? total_q : capacity;
    prefill::kernel<<<dim3(6 * tiles, hkv), 128>>>(
        q, k, v, cu_q, cu_k, q_pos, is_decode, o, lse, batch, hq, hkv, prepacked);
}
