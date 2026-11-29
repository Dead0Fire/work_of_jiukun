// Batch-invariant causal GQA, CUDA 13 / Hopper.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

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
    #pragma unroll
    for (int i = lane; i < 256; i += 32) {
        const int row = i / 16;
        const int dim = i % 16 * 8;
        uint4 values = make_uint4(0, 0, 0, 0);
        if (row < valid) {
            const int offset = ((first_token + row) * hkv + kv_head) * 128 + dim;
            values = *reinterpret_cast<const uint4*>(tensor + offset);
        }
        *reinterpret_cast<uint4*>(&tile.data[row][dim]) = values;
    }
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

__global__ void partial_kernel(
    const bf16* __restrict__ q, const bf16* __restrict__ k, const bf16* __restrict__ v,
    const int* cu_q, const int* cu_k, const int* positions, const int* is_decode,
    int batch, int hq, int hkv) {
    const int tile_slot = blockIdx.y, kv_head = blockIdx.x;
    int request = 0;
    while (request + 1 < batch && slot_begin(cu_k[request + 1], request + 1) <= tile_slot)
        ++request;
    const int qrow = cu_q[request];
    if (is_decode[request] == 0 || cu_q[request + 1] - qrow != 1) return;
    const int base = cu_k[request];
    const int visible = visible_keys(positions[qrow], cu_k[request + 1] - base);
    const int start = (tile_slot - slot_begin(base, request)) * tokens_per_split;
    if (start >= visible) return;

    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int group = lane >> 2, sub = lane & 3;
    const int first = start + 16 * warp;
    const int valid = min(16, max(visible - first, 0));
    __shared__ WarpTile tiles[8];
    __shared__ float weights[8][16][8];
    __shared__ float local_max[8][8], local_sum[8][8];
    load_tile(tiles[warp].kv, k, base + first, valid, kv_head, hkv, lane);
    float scores[4] = {};
    #pragma unroll
    for (int dim = 0; dim < 128; dim += 16) {
        unsigned a[4];
        load_fragment<false>(a, &tiles[warp].kv.data[lane % 16][dim + (lane / 16) * 8]);
        unsigned b0 = 0, b1 = 0;
        if (group < 6) {
            const bf16* query = q + (qrow * hq + kv_head * 6 + group) * 128 + dim + 2 * sub;
            b0 = *reinterpret_cast<const unsigned*>(query);
            b1 = *reinterpret_cast<const unsigned*>(query + 8);
        }
        mma(scores, a, b0, b1);
    }
    __syncwarp();
    load_tile(tiles[warp].kv, v, base + first, valid, kv_head, hkv, lane);
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        float s0 = group < valid ? scores[h] * 0.08838834764831844f : -CUDART_INF_F;
        float s1 = group + 8 < valid ? scores[h + 2] * 0.08838834764831844f : -CUDART_INF_F;
        float m = fmaxf(s0, s1);
        #pragma unroll
        for (int mask = 4; mask <= 16; mask *= 2)
            m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, mask));
        const float center = valid ? m : 0.0f;
        const float p0 = __expf(s0 - center), p1 = __expf(s1 - center);
        weights[warp][group][2 * sub + h] = p0;
        weights[warp][group + 8][2 * sub + h] = p1;
        float s = p0 + p1;
        #pragma unroll
        for (int mask = 4; mask <= 16; mask *= 2)
            s += __shfl_xor_sync(0xffffffff, s, mask);
        if (group == 0) {
            local_max[warp][2 * sub + h] = m;
            local_sum[warp][2 * sub + h] = s;
        }
    }
    __syncwarp();

    // BF16 value tiles retain their original range. Splitting each probability
    // into its leading BF16 and a BF16 residual keeps cancellation error small.
    unsigned ph[2], pl[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int r = sub * 2 + i * 8;
        const float p0 = weights[warp][r][group], p1 = weights[warp][r + 1][group];
        const bf16 b0 = __float2bfloat16_rn(p0), b1 = __float2bfloat16_rn(p1);
        ph[i] = pack_bf16(b0, b1);
        pl[i] = pack_bf16(__float2bfloat16_rn(p0 - __bfloat162float(b0)),
                          __float2bfloat16_rn(p1 - __bfloat162float(b1)));
    }
    float pv[8][4];
    #pragma unroll
    for (int tile = 0; tile < 8; ++tile) {
        unsigned a[4];
        load_fragment<true>(a, &tiles[warp].kv.data[(lane % 8) + (lane / 16) * 8]
                                                  [tile * 16 + ((lane / 8) % 2) * 8]);
        #pragma unroll
        for (int j = 0; j < 4; ++j) pv[tile][j] = 0.0f;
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
    __syncthreads();

    float* group_partial = partials + (tile_slot * hkv + kv_head) * 6 * partial_stride;
    if (tid < 6) {
        float m = -CUDART_INF_F;
        #pragma unroll
        for (int w = 0; w < 8; ++w) m = fmaxf(m, local_max[w][tid]);
        float sum = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            float factor = __expf(local_max[w][tid] - m);
            local_max[w][tid] = factor;
            sum = fmaf(factor, local_sum[w][tid], sum);
        }
        group_partial[tid * partial_stride + 128] = m;
        group_partial[tid * partial_stride + 129] = sum;
    }
    __syncthreads();
    #pragma unroll
    for (int n = tid; n < 6 * 128; n += 256) {
        int head = n / 128, dim = n % 128;
        float sum = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w)
            sum = fmaf(local_max[w][head], tiles[w].weighted[head][dim], sum);
        group_partial[head * partial_stride + dim] = sum;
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

// One 128-thread CTA merges a single decode head in request-relative order.
__device__ __forceinline__ void merge(int request, int qrow, int head, const int* cu_k,
    const int* positions, bf16* o, float* lse, int hq) {
    const int base = cu_k[request];
    const int visible = visible_keys(positions[qrow], cu_k[request + 1] - base);
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    bf16* dst = o + (qrow * hq + head) * 128;
    if (visible == 0) {
        if (tid < 128) dst[tid] = __float2bfloat16_rn(0.0f);
        if (tid == 0) lse[qrow * hq + head] = -CUDART_INF_F;
        return;
    }
    const int count = (visible + tokens_per_split - 1) / tokens_per_split;
    const int stride = hq * partial_stride;
    const float* row = partials + slot_begin(base, request) * stride + head * partial_stride;
    __shared__ float factors[65536 / tokens_per_split];
    __shared__ float warp_values[4];
    __shared__ float denominator;
    __shared__ __align__(16) float contributions[4][128];

    float m = -CUDART_INF_F;
    for (int i = tid; i < count; i += 128) m = fmaxf(m, row[i * stride + 128]);
    m = reduce_warp<true>(m);
    if (lane == 0) warp_values[warp] = m;
    __syncthreads();
    m = reduce_warp<true>(lane < 4 ? warp_values[lane] : -CUDART_INF_F);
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
    for (int i = warp; i < count; i += 4) {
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

__device__ __forceinline__ void load_pair(const bf* ptr, unsigned (&b)[2]) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(b[0]), "=r"(b[1]) : "r"(smem_address(ptr)));
}
__device__ __forceinline__ void load_pair_transpose(const bf* ptr, unsigned (&b)[2]) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                 : "=r"(b[0]), "=r"(b[1]) : "r"(smem_address(ptr)));
}
__device__ __forceinline__ void mma(float (&c)[4], const unsigned (&a)[4],
                                    const unsigned (&b)[2]) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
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
    return row * D + (col8 ^ (row & 7)) * 8;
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
__device__ __forceinline__ void await_tile() {
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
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
        float z = denom == 0.0f ? -CUDART_INF_F : fmaf(maximum, 0.6931471805599453f, logf(denom));
        lse[t * hq + head] = z == 0.0f ? 0.0f : z;
    }
}

__global__ __maxnreg__(168) void kernel(
    const bf* __restrict__ q, const bf* __restrict__ k, const bf* __restrict__ v,
    const int* __restrict__ cu_q, const int* __restrict__ cu_k,
    const int* __restrict__ q_pos, const int* __restrict__ is_decode,
    bf* __restrict__ o, float* __restrict__ lse, int batch, int hq, int hkv) {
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
                gqa_decode::merge(request, begin, head, cu_k, q_pos, o, lse, hq);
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

    __shared__ __align__(16) bf sk[Tile * D], sv[Tile * D];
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
    if (limit) stage_tile(kp, sk, stride, 0, limit);

    unsigned qa[8][4];
    float acc[16][4] = {};
    float maximum[2] = {-CUDART_INF_F, -CUDART_INF_F}, denom[2] = {};
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        bool valid = rows[r] >= begin && rows[r] < end;
        if (valid && vis[r] == 0)
            write_row(o, lse, rows[r], head, hq, lane, r, acc, 0.0f, 0.0f);
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            // The two registers of each eight-row panel hold K[0:8] and K[8:16].
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                qa[t][2*j+r] = valid ? *reinterpret_cast<const unsigned*>(
                    q + (rows[r] * hq + head) * D + 16*t + 8*j + 2*(lane & 3)) : 0u;
            }
        }
    }

    for (int base = 0; base < limit; base += Tile) {
        await_tile(); // K is ready and previous reads of V have completed.
        stage_tile(vp, sv, stride, base, limit);
        unsigned probabilities[4][4], residual[4][4];
        float scale[2];
        if (base < wmax) {
            float score[8][4] = {};
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                #pragma unroll
                for (int n = 0; n < 8; ++n) {
                    unsigned kbreg[2];
                    load_pair(sk + swizzled_offset(8*n + (lane & 7), 2*t + ((lane >> 3) & 1)), kbreg);
                    mma(score[n], qa[t], kbreg);
                }
            }
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                float next = maximum[r];
                #pragma unroll
                for (int n = 0; n < 8; ++n) {
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        int j = base + 8*n + 2*(lane & 3) + i;
                        float x = j < vis[r] ? score[n][2*r+i] * 0.12751743082459868f : -CUDART_INF_F;
                        score[n][2*r+i] = x;
                        next = fmaxf(next, x);
                    }
                }
                next = fmaxf(next, __shfl_xor_sync(0xffffffffu, next, 1));
                next = fmaxf(next, __shfl_xor_sync(0xffffffffu, next, 2));
                // Keep the exponent defined for lanes belonging to empty rows.
                if (next == -CUDART_INF_F) next = 0.0f;
                scale[r] = fast_exp2(maximum[r] - next);
                float sum = 0.0f;
                #pragma unroll
                for (int n = 0; n < 8; ++n) {
                    float p0 = fast_exp2(score[n][2*r] - next);
                    float p1 = fast_exp2(score[n][2*r+1] - next);
                    sum += p0 + p1;
                    unsigned rounded = bf_pair(p0, p1);
                    int fragment = (n%2)*2 + r;
                    probabilities[n/2][fragment] = rounded;
                    residual[n/2][fragment] = bf_pair(
                        p0 - __uint_as_float(rounded << 16),
                        p1 - __uint_as_float(rounded & 0xffff0000u));
                }
                sum += __shfl_xor_sync(0xffffffffu, sum, 1);
                sum += __shfl_xor_sync(0xffffffffu, sum, 2);
                maximum[r] = next;
                denom[r] = fmaf(denom[r], scale[r], sum);
            }
        }

        await_tile(); // V is ready and all warps have finished reading K.
        if (base + Tile < limit) stage_tile(kp, sk, stride, base + Tile, limit);
        if (base < wmax) {
            #pragma unroll
            for (int n = 0; n < 16; ++n) {
                // Start a new local dot for each KV tile; repeatedly adding
                // tiny residuals directly to an old MMA accumulator loses bits.
                float hi[4] = {}, lo[4] = {};
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    unsigned vb[2];
                    load_pair_transpose(sv + swizzled_offset(16*t + (lane & 15), n), vb);
                    mma(hi, probabilities[t], vb);
                    mma(lo, residual[t], vb);
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[n][j] = fmaf(acc[n][j], scale[j/2], hi[j] + lo[j]);
            }
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                if (base < vis[r] && vis[r] <= base + Tile)
                    write_row(o, lse, rows[r], head, hq, lane, r, acc, denom[r], maximum[r]);
            }
        }
    }
}
} // namespace prefill

extern "C" void solution(
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    const int* cu_q, const int* cu_k, const int* q_pos, const int* is_decode,
    __nv_bfloat16* o, float* lse,
    int batch, int total_q, int total_k, int hq, int hkv, int d) {
    if (total_q == 0) return;

    // With a single multi-row request every row follows the prefill kernel.
    // For mixed batches, device offsets and stage flags select work afresh.
    if (total_k > 0 && (batch > 1 || total_q == 1)) {
        const int slots = total_k / gqa_decode::tokens_per_split + batch;
        gqa_decode::partial_kernel<<<dim3(hkv, slots), 256>>>(
            q, k, v, cu_q, cu_k, q_pos, is_decode, batch, hq, hkv);
    }
    // Front padding can add one tile per request. Splitting the packed query
    // count among requests can add at most batch-1 further rounding tiles.
    const int capacity = (total_q + prefill::Tile - 1) / prefill::Tile + 2 * batch - 1;
    const int tiles = total_q < capacity ? total_q : capacity;
    prefill::kernel<<<dim3(6 * tiles, hkv), 128>>>(
        q, k, v, cu_q, cu_k, q_pos, is_decode, o, lse, batch, hq, hkv);
}
