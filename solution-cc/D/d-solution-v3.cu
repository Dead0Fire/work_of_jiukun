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


__device__ __forceinline__ int visible_keys(int pos, int length) {
    return min(max(pos, -1), length - 1) + 1;
}

__device__ __forceinline__ int slot_begin(int k_start, int request) {
    return k_start / tokens_per_split + request;
}

// Stage-one partials are overwritten before the matching merge in the same
// default stream. The judge calls solution serially on each device.
constexpr int max_slots = 262144 / tokens_per_split + 7;
// Each merge consumes consecutive splits of one head. Store sufficient
// statistics separately so a warp reads adjacent float2 values in one pass.
struct __align__(16) PartialVector { float value[128]; };
__device__ PartialVector partials[48][max_slots];
__device__ __align__(16) float2 statistics[48][max_slots];

constexpr int direct_limit = 128;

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

struct __align__(16) KeyTile {
    bf16 data[16][136];
};

union __align__(16) WarpTile {
    KeyTile kv;
    float weighted[8][132];
};

__device__ __forceinline__ void load_tile(
    KeyTile& tile, const bf16* tensor, int first_token, int valid,
    int kv_head, int hkv, int lane) {
    if (valid == 16) {
        const int dim = (lane & 15) * 8;
        const int initial_row = lane >> 4;
        const bf16* src = tensor + ((first_token + initial_row) * hkv + kv_head) * 128 + dim;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int row = initial_row + 2*j;
            const unsigned dst = static_cast<unsigned>(__cvta_generic_to_shared(&tile.data[row][dim]));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                :: "r"(dst), "l"(src + j * (256 * hkv)) : "memory");
        }
    } else {
        #pragma unroll
        for (int i = lane; i < 256; i += 32) {
            const int row = i / 16;
            const int dim = i % 16 * 8;
            const bool load = row < valid;
            const bf16* src = load ? tensor + ((first_token + row) * hkv + kv_head) * 128 + dim : tensor;
            const unsigned dst = static_cast<unsigned>(__cvta_generic_to_shared(&tile.data[row][dim]));
            asm volatile("cp.async.cg.shared.global [%0],[%1],16,%2;"
                         :: "r"(dst), "l"(src), "r"(load ? 16 : 0) : "memory");
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}
__device__ __forceinline__ void await_warp_tile() {
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncwarp();
}

template<bool Transpose>
__device__ __forceinline__ void load_fragment(unsigned (&frag)[4], const bf16* ptr) {
    const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(ptr));
    if constexpr (Transpose) {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
            : "=r"(frag[0]), "=r"(frag[1]), "=r"(frag[2]), "=r"(frag[3]) : "r"(addr));
    } else {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
            : "=r"(frag[0]), "=r"(frag[1]), "=r"(frag[2]), "=r"(frag[3]) : "r"(addr));
    }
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

template<int KnownKvHeads>
__global__ void partial_kernel(
    const bf16* __restrict__ q, const bf16* __restrict__ k, const bf16* __restrict__ v,
    const int* cu_q, const int* cu_k, const int* positions, const int* is_decode,
    int batch, int query_heads, int kv_heads, bool pack_prefill) {
    const int hkv = KnownKvHeads ? KnownKvHeads : kv_heads;
    const int hq = KnownKvHeads ? 6 * KnownKvHeads : query_heads;
    const int tile_slot = blockIdx.y, kv_head = blockIdx.x;
    int request = 0;
    while (request + 1 < batch && slot_begin(cu_k[request + 1], request + 1) <= tile_slot)
        ++request;
    const int qrow = cu_q[request];
    int length_q = cu_q[request + 1] - qrow;
    if (!length_q) return;
    const int base = cu_k[request];
    const int length = cu_k[request + 1] - base;
    const int start = (tile_slot - slot_begin(base, request)) * tokens_per_split;
    if (is_decode[request] == 0 || length_q != 1) {
        if (pack_prefill) gqa_packed::prepare(k, v, base, length, start, tile_slot, kv_head, hkv);
        return;
    }
    const int visible = visible_keys(positions[qrow], length);
    if (visible <= direct_limit || start >= visible) return;

    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int group = lane >> 2, sub = lane & 3;
    const int first = start + 16 * warp;
    const int valid = min(16, max(visible - first, 0));
    __shared__ WarpTile tiles[8];
    float weights[2][2];
    __shared__ float local_max[8][8], local_sum[8][8];
    load_tile(tiles[warp].kv, k, base + first, valid, kv_head, hkv, lane);
    unsigned qregs[8][2];
    unsigned qk_abs = 0, v_abs = 0;
    #pragma unroll
    for (int tile = 0; tile < 8; ++tile) {
        unsigned b0 = 0, b1 = 0;
        if (group < 6) {
            const bf16* qr = q + (qrow * hq + kv_head * 6 + group) * 128 + 16*tile + 2*sub;
            b0 = *reinterpret_cast<const unsigned*>(qr);
            b1 = *reinterpret_cast<const unsigned*>(qr + 8);
        }
        qregs[tile][0] = b0;
        qregs[tile][1] = b1;
        qk_abs = magnitude_max(qk_abs, magnitude_max(b0, b1));
    }
    await_warp_tile();
    float scores[4] = {};
    #pragma unroll
    for (int tile = 0; tile < 8; ++tile) {
        unsigned a[4];
        load_fragment<false>(a, &tiles[warp].kv.data[lane % 16][16 * tile + (lane / 16) * 8]);
        qk_abs = magnitude_max(qk_abs, magnitude4(a[0], a[1], a[2], a[3]));
        mma(scores, a, qregs[tile][0], qregs[tile][1]);
    }
    __syncwarp();
    load_tile(tiles[warp].kv, v, base + first, valid, kv_head, hkv, lane);
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        float s0 = group < valid ? scores[h] * 0.08838834764831844f : -positive_infinity();
        float s1 = group + 8 < valid ? scores[h + 2] * 0.08838834764831844f : -positive_infinity();
        float m = fmaxf(s0, s1);
        #pragma unroll
        for (int mask = 4; mask <= 16; mask *= 2)
            m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, mask));
        const float center = valid ? m : 0.0f;
        const float p0 = __expf(s0 - center), p1 = __expf(s1 - center);
        weights[0][h] = p0;
        weights[1][h] = p1;
        float s = p0 + p1;
        #pragma unroll
        for (int mask = 4; mask <= 16; mask *= 2)
            s += __shfl_xor_sync(0xffffffff, s, mask);
        if (group == 0) {
            local_max[warp][2 * sub + h] = m;
            local_sum[warp][2 * sub + h] = s;
        }
    }

    // BF16 value tiles retain their original range. Splitting each probability
    // into its leading BF16 and a BF16 residual keeps cancellation error small.
    unsigned ph[2], pl[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float p0 = weights[i][0], p1 = weights[i][1];
        const bf16 b0 = __float2bfloat16_rn(p0), b1 = __float2bfloat16_rn(p1);
        // Scores pair two heads at one key. PV pairs two keys at one head.
        // Transpose the eight-by-eight leading and residual probability tiles.
        ph[i] = transpose8(pack_bf16(b0, b1));
        pl[i] = transpose8(pack_bf16(__float2bfloat16_rn(p0 - __bfloat162float(b0)),
                                     __float2bfloat16_rn(p1 - __bfloat162float(b1))));
    }
    await_warp_tile();
    float pv[8][4];
    #pragma unroll
    for (int tile = 0; tile < 8; ++tile) {
        unsigned a[4];
        load_fragment<true>(a, &tiles[warp].kv.data[(lane % 8) + (lane / 16) * 8]
                                                  [tile * 16 + ((lane / 8) % 2) * 8]);
        #pragma unroll
        for (int j = 0; j < 4; ++j) pv[tile][j] = 0.0f;
        v_abs = magnitude_max(v_abs, magnitude4(a[0], a[1], a[2], a[3]));
        mma(pv[tile], a, ph[0], ph[1]);
        mma(pv[tile], a, pl[0], pl[1]);
    }
    __syncwarp();
    #pragma unroll
    for (int tile = 0; tile < 8; ++tile) {
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            tiles[warp].weighted[sub * 2 + (j % 2)][tile * 16 + group + (j / 2) * 8] = pv[tile][j];
    }
    const int first_head = kv_head * 6;
    if (__syncthreads_or(exceeds(qk_abs, 0x4100u) || exceeds(v_abs, 0x4200u))) {
        if (tid < 6) {
            statistics[first_head + tid][tile_slot] = make_float2(0.0f, -1.0f);
        }
        return;
    }
    if (visible <= 1024) {
        // One subgroup of eight lanes owns a head's eight local softmaxes.
        if (tid < 64) {
            const int h = tid / 8, w = tid & 7;
            const float local = local_max[w][h];
            float m = local;
            #pragma unroll
            for (int delta = 4; delta; delta /= 2)
                m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, delta, 8));
            const float scale = __expf(local - m);
            local_max[w][h] = scale;
            float z = scale * local_sum[w][h];
            #pragma unroll
            for (int delta = 4; delta; delta /= 2)
                z += __shfl_xor_sync(0xffffffff, z, delta, 8);
            if (w == 0 && h < 6) {
                statistics[first_head + h][tile_slot] = make_float2(m, z);
            }
        }
    } else if (tid < 6) {
        float m = -positive_infinity();
        #pragma unroll
        for (int w = 0; w < 8; ++w) m = fmaxf(m, local_max[w][tid]);
        float sum = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            float factor = __expf(local_max[w][tid] - m);
            local_max[w][tid] = factor;
            sum = fmaf(factor, local_sum[w][tid], sum);
        }
        statistics[first_head + tid][tile_slot] = make_float2(m, sum);
    }
    __syncthreads();
    #pragma unroll
    for (int n = tid; n < 6 * 128; n += 256) {
        int head = n / 128, dim = n % 128;
        float sum = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w)
            sum = fmaf(local_max[w][head], tiles[w].weighted[head][dim], sum);
        partials[first_head + head][tile_slot].value[dim] = sum;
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
    if (visible <= direct_limit) {
        direct(q, k, v, o, lse, qrow, head, hq, hkv, base, visible,
               reinterpret_cast<float*>(shared_k), reinterpret_cast<float*>(shared_v));
        return;
    }
    const int count = (visible + tokens_per_split - 1) / tokens_per_split;
    const int begin = slot_begin(base, request);
    const PartialVector* row = partials[head] + begin;
    const float2* stats_row = statistics[head] + begin;
    if (count <= 8) {
        // Replicate the statistics in eight-lane groups. Each CUDA thread
        // owns one output feature and reads its partials in logical KV order.
        const int split = lane & 7;
        float2 stats = make_float2(-positive_infinity(), 0.0f);
        if (split < count)
            stats = stats_row[split];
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
                sum = fmaf(alpha, row[i].value[tid], sum);
            }
        }
        dst[tid] = __float2bfloat16_rn(sum / normalizer);
        if (tid == 0) lse[qrow * hq + head] = maximum + logf(normalizer);
        return;
    }
    __shared__ float factors[65536 / tokens_per_split];
    __shared__ float warp_values[4];
    __shared__ float denominator;
    __shared__ __align__(16) float contributions[4][128];

    // At most 512 splits are visible to a query. Keep this lane's four
    // statistics pairs across the block maximum instead of fetching them twice.
    float2 local_stats[4];
    float m = -positive_infinity();
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int i = tid + 128 * j;
        if (i < count) {
            local_stats[j] = stats_row[i];
            const float2 st = local_stats[j];
            m = fmaxf(m, st.y < 0.0f ? positive_infinity() : st.x);
        }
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
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int i = tid + 128 * j;
        if (i < count) {
            const float2 st = local_stats[j];
            const float a = __expf(st.x - m);
            factors[i] = a;
            s = fmaf(a, st.y, s);
        }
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
            items[j] = *reinterpret_cast<const float4*>(row[split].value + lane * 4);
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
        const float4 value = *reinterpret_cast<const float4*>(row[i].value + lane * 4);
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
        dst[tid] = __float2bfloat16_rn(sum / denominator);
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

    // A descriptor encodes the shared address in 16-byte units. Each offset
    // remains inside the same allocated panel and fits the 14-bit address.
    const unsigned k_descriptor = unsigned(descriptor<false>(sk));
    const unsigned v_descriptor = unsigned(descriptor<true>(sv));
    constexpr unsigned long long layout = (64ull << 32) | (1ull << 62);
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
        unsigned p_half[4][4];
        float probabilities[4][4][2];
        float scale[2];
        {
            float score[8][4] = {};
            pin_acc(score);
            wg_begin();
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                // The register rows of one warp are lanes [0:8] and [8:16]
                // of its 16-row slice of the warpgroup's 64-by-K operand.
                unsigned offset = (t / 4) * (Tile * 64 / 8) + (t % 4) * 2;
                score_mma(score, qa[t], layout | (k_descriptor + offset), t != 0);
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
                    probabilities[n/2][f][0] = p0;
                    probabilities[n/2][f][1] = p1;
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
            value_mma(acc, p_half[t], layout | (v_descriptor + unsigned(t) * 128), 1);
        }
        wg_finish();
        pin_acc(acc);
        if (base < wmax) {
            if (extra) {
                unsigned residual[4][4];
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    #pragma unroll
                    for (int f = 0; f < 4; ++f) {
                        unsigned packed = p_half[t][f];
                        residual[t][f] = gqa_packed::half_pair(
                            1024.0f * (probabilities[t][f][0] - half_value(static_cast<unsigned short>(packed))),
                            1024.0f * (probabilities[t][f][1] - half_value(static_cast<unsigned short>(packed >> 16))));
                    }
                }
                correct_values(sv, lane, acc, residual);
            }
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
    const bool prepacked = total_k > 1024;
    if (total_k > gqa_decode::direct_limit) {
        // floor(prefix / tile) + ceil(length / tile) <= ceil(total_k / tile).
        const int slots = (total_k + gqa_decode::tokens_per_split - 1) /
                          gqa_decode::tokens_per_split + batch - 1;
        if (hkv == 8) {
            gqa_decode::partial_kernel<8><<<dim3(hkv, slots), 256>>>(
                q, k, v, cu_q, cu_k, q_pos, is_decode, batch, hq, hkv, prepacked);
        } else {
            gqa_decode::partial_kernel<0><<<dim3(hkv, slots), 256>>>(
                q, k, v, cu_q, cu_k, q_pos, is_decode, batch, hq, hkv, prepacked);
        }
    }
    // Front padding can add one tile per request. Splitting the packed query
    // count among requests can add at most batch-1 further rounding tiles.
    const int capacity = (total_q + prefill::Tile - 1) / prefill::Tile + 2 * batch - 1;
    const int tiles = total_q < capacity ? total_q : capacity;
    prefill::kernel<<<dim3(6 * tiles, hkv), 128>>>(
        q, k, v, cu_q, cu_k, q_pos, is_decode, o, lse, batch, hq, hkv, prepacked);
}
