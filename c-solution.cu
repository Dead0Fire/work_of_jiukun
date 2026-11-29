// IQuest C: ISA Block-Mean Indexer
#include <cuda_runtime.h>
#include <cuda_bf16.h>

// BF16 X[M,3072] times BF16 W[N,3072]^T. MMA accumulators and output are FP32.
namespace c_projection_detail {

__device__ __forceinline__ void mma(float (&d)[4], const unsigned (&a)[4],
                                    const unsigned (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ unsigned shared_addr(const void* ptr) {
    return static_cast<unsigned>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void copy16(__nv_bfloat16* dst, const __nv_bfloat16* src,
                                       int valid_bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 :: "r"(shared_addr(dst)), "l"(src), "r"(valid_bytes) : "memory");
}

// Eight 16-byte segments per physical input row. The ninth segment in the
// shared stride rotates each row's starting bank for the warp matrix loads.
template<int TileRows, int TileCols>
struct alignas(16) Stage {
    __nv_bfloat16 x[TileRows][72];
    __nv_bfloat16 w[TileCols][72];
};

template<int TileRows, int TileCols>
__device__ __forceinline__ void fetch(Stage<TileRows, TileCols>& s,
                                      const __nv_bfloat16* x, const __nv_bfloat16* w,
                                       int row, int col, int k, int first_row, int m) {
    constexpr int segments = (TileRows > TileCols ? TileRows : TileCols) * 8;
    #pragma unroll
    for (int offset = 0; offset < segments; offset += 128) {
        const int seg = offset + threadIdx.x;
        const int r = seg / 8, c = (seg % 8) * 8;
        if (offset < TileRows * 8) {
            const bool valid = row + r >= first_row && row + r < m;
            const int src_row = valid ? row + r : 0;
            copy16(&s.x[r][c], x + src_row * 3072 + k + c, valid ? 16 : 0);
        }
        if (offset < TileCols * 8)
            copy16(&s.w[r][c], w + (col + r) * 3072 + k + c, 16);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template<int TileRows, int TileCols>
__device__ __forceinline__ void accumulate_tiled(Stage<TileRows, TileCols> (&stages)[2],
        const __nv_bfloat16* x, const __nv_bfloat16* w,
        int row, int col, int first_row, int m, float (&acc)[2][4][4]) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int wm = (warp / (TileCols / 32)) * 32, wn = (warp % (TileCols / 32)) * 32;
    fetch(stages[0], x, w, row, col, 0, first_row, m);
    #pragma unroll 1
    for (int tile = 0; tile < 48; ++tile) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (tile != 47)
            fetch(stages[(tile + 1) & 1], x, w, row, col, (tile + 1) * 64, first_row, m);
        const auto& s = stages[tile & 1];
        #pragma unroll
        for (int k = 0; k < 64; k += 16) {
            unsigned a[2][4], b[4][2];
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const unsigned addr = shared_addr(
                    &s.x[wm + i * 16 + (lane & 15)][k + (lane / 16) * 8]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(a[i][0]), "=r"(a[i][1]), "=r"(a[i][2]), "=r"(a[i][3])
                             : "r"(addr) : "memory");
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const unsigned addr = shared_addr(
                    &s.w[wn + j * 8 + (lane & 7)][k + ((lane / 8) & 1) * 8]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                             : "=r"(b[j][0]), "=r"(b[j][1]) : "r"(addr) : "memory");
            }
            #pragma unroll
            for (int i = 0; i < 2; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    mma(acc[i][j], a[i], b[j]);
        }
    }
}

__global__ __launch_bounds__(128) void tiled(const __nv_bfloat16* __restrict__ x,
                                              const __nv_bfloat16* __restrict__ w,
                                              float* __restrict__ y, int m, int n) {
    __shared__ Stage<64, 64> stages[2];
    const int row = blockIdx.y * 64, col = blockIdx.x * 64;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int wm = (warp / 2) * 32, wn = (warp % 2) * 32;
    float acc[2][4][4] = {};
    accumulate_tiled(stages, x, w, row, col, 0, m, acc);
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int r = row + wm + i * 16 + lane / 4 + half * 8;
                const int c = col + wn + j * 8 + (lane % 4) * 2;
                if (r < m)
                    *reinterpret_cast<float2*>(y + r * n + c) =
                        make_float2(acc[i][j][2*half], acc[i][j][2*half+1]);
            }
        }
    }
}

template<bool Aligned>
__device__ __forceinline__ unsigned pair(const __nv_bfloat16* ptr) {
    if constexpr (Aligned) return *reinterpret_cast<const unsigned*>(ptr);
    return unsigned(__bfloat16_as_ushort(ptr[0])) |
           (unsigned(__bfloat16_as_ushort(ptr[1])) << 16);
}

// A CTA computes 16x8 outputs. Its eight warps reduce separate slices of K,
// keeping small token batches parallel without allocating a split-K buffer.
template<bool Aligned>
__global__ __launch_bounds__(256) void small(const __nv_bfloat16* __restrict__ x,
                                              const __nv_bfloat16* __restrict__ w,
                                              float* __restrict__ y, int m, int n) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int row = blockIdx.y * 16 + lane / 4;
    const int col = blockIdx.x * 8;
    const int offset = warp * 384 + (lane % 4) * 2;
    const __nv_bfloat16* xa = x + min(row, m - 1) * 3072 + offset;
    const __nv_bfloat16* xb = x + min(row + 8, m - 1) * 3072 + offset;
    const __nv_bfloat16* wt = w + (col + lane / 4) * 3072 + offset;
    float acc[4] = {};
    #pragma unroll 4
    for (int k = 0; k < 384; k += 16) {
        unsigned a[4] = {pair<Aligned>(xa + k), pair<Aligned>(xb + k), pair<Aligned>(xa + k + 8), pair<Aligned>(xb + k + 8)};
        unsigned b[2] = {pair<Aligned>(wt + k), pair<Aligned>(wt + k + 8)};
        mma(acc, a, b);
    }
    __shared__ float parts[8][4][32];
    #pragma unroll
    for (int e = 0; e < 4; ++e)
        parts[warp][e][lane] = acc[e];
    __syncthreads();
    if (warp < 4) {
        float sum = 0.f;
        #pragma unroll
        for (int s = 0; s < 8; ++s)
            sum += parts[s][warp][lane];
        const int r = row + 8 * (warp / 2);
        if (r < m)
            y[r * n + col + 2 * (lane % 4) + (warp % 2)] = sum;
    }
}
} // namespace c_projection_detail

static inline void c_project(const __nv_bfloat16* x, const __nv_bfloat16* w,
                             float* y, int rows, int outputs) {
    const size_t address = reinterpret_cast<size_t>(x) | reinterpret_cast<size_t>(w);
    if (rows <= 256 || (address & 15)) {
        const dim3 grid(outputs / 8, (rows + 15) / 16);
        if (address & 3)
            c_projection_detail::small<false><<<grid, 256>>>(x, w, y, rows, outputs);
        else
            c_projection_detail::small<true><<<grid, 256>>>(x, w, y, rows, outputs);
    } else {
        const dim3 grid(outputs / 64, (rows + 63) / 64);
        c_projection_detail::tiled<<<grid, 128>>>(x, w, y, rows, outputs);
    }
}

// One warp handles one vector. Lane j owns j, j+32, j+64 and j+96,
// so the two components of each rotary pair are in the same thread.
namespace indexer {
constexpr int dim = 128, heads = 8, budget = 2176;

__constant__ float inv_freq[32] = {
    1.0f, 0.7498942018f, 0.5623413324f, 0.4216965139f,
    0.3162277639f, 0.2371373624f, 0.1778279394f, 0.1333521456f,
    0.1000000015f, 0.07498941571f, 0.05623412877f, 0.04216964915f,
    0.03162277862f, 0.02371373586f, 0.01778279431f, 0.01333521493f,
    0.009999999776f, 0.007498942316f, 0.00562341325f, 0.004216964822f,
    0.003162277862f, 0.002371373819f, 0.001778279431f, 0.001333521446f,
    0.001000000047f, 0.000749894185f, 0.0005623413017f, 0.000421696488f,
    0.0003162277862f, 0.0002371373848f, 0.0001778279402f, 0.0001333521504f
};

// Position metadata is independent of batch contents. Key positions occupy
// [0,stride); the following tq entries contain query positions.
__global__ void make_angles(float2* angles, int stride, int tq, int tc) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int row = idx / 32;
    if (row >= stride + tq) return;
    int pos = row < stride ? 4 * row : tc + (row - stride);
    float2 a;
    sincosf(float(pos) * inv_freq[idx % 32], &a.x, &a.y);
    angles[idx] = a;
}

__device__ __forceinline__ void norm_rope_store(float (&v)[4],
        const __nv_bfloat16* weight, const float2* angles, float* dst) {
    int lane = threadIdx.x % 32;
    float sq = 0.f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) sq = fmaf(v[k], v[k], sq);
    #pragma unroll
    for (int mask = 16; mask; mask >>= 1)
        sq += __shfl_xor_sync(0xffffffff, sq, mask);
    float scale = rsqrtf(sq * (1.f / dim) + 1.e-5f);
    #pragma unroll
    for (int k = 0; k < 4; ++k)
        v[k] = (v[k] * scale) * __bfloat162float(weight[lane + k*32]);
    float2 a = angles[lane];
    dst[lane]      = v[0] * a.y - v[1] * a.x;
    dst[lane + 32] = v[1] * a.y + v[0] * a.x;
    dst[lane + 64] = v[2];
    dst[lane + 96] = v[3];
}

__device__ __forceinline__ unsigned score_tf32(float x) {
#if __CUDA_ARCH__ >= 900
    unsigned bits;
    asm("cvt.rn.tf32.f32 %0, %1;" : "=r"(bits) : "f"(x));
    return bits;
#else
    unsigned bits = __float_as_uint(x);
    return (bits + 0xfffu + ((bits >> 13) & 1u)) & 0xffffe000u;
#endif
}

__device__ __forceinline__ void score_mma(float (&c)[4], unsigned a0, unsigned a1,
                                         unsigned a2, unsigned a3, unsigned b0,
                                         unsigned b1) {
    asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// A warp multiplies sixteen block keys by all eight heads of each query.
// Four adjacent lanes own the eight head scores for one block.
__device__ __forceinline__ void store_score(float* dst, int index, float value) {
    dst[index] = value;
}

__device__ __forceinline__ void store_score(unsigned* dst, int index, float value) {
    dst[index] = __float_as_uint(value) & 0x7fffffffU;
}

template<typename Score>
__device__ __forceinline__ void score_write(const float (&c)[4], Score* dst,
                                             int n, int count) {
    int lane = threadIdx.x & 31;
    float lo = fmaxf(c[0], 0.f) + fmaxf(c[1], 0.f);
    float hi = fmaxf(c[2], 0.f) + fmaxf(c[3], 0.f);
    #pragma unroll
    for (int delta = 1; delta <= 2; delta *= 2) {
        lo += __shfl_xor_sync(0xffffffff, lo, delta, 4);
        hi += __shfl_xor_sync(0xffffffff, hi, delta, 4);
    }
    if ((lane & 3) == 0) {
        if (n < count) store_score(dst, n, lo * 0.08838834764831845f);
        if (n + 8 < count) store_score(dst, n+8, hi * 0.08838834764831845f);
    }
}

// Eight warps share a tile of 64 cache blocks. Q already holds the two
// TF32 registers consumed by each MMA lane, in consecutive uint2 entries.
__global__ void decode_block_scores(const __nv_bfloat16* __restrict__ cached,
        const __nv_bfloat16* weight, const float2* angles,
        const float* __restrict__ q, float* __restrict__ scores, int tc, int stride) {
    constexpr int rows = 64, pitch = 132;
    __shared__ __align__(16) unsigned ksh[rows][pitch];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int kb = blockIdx.x * rows, b = blockIdx.y;
    const int limit = (tc + 7)/4 + 1 - 32;
    const int d = lane*4;
    const uint2 weights = reinterpret_cast<const uint2*>(weight)[lane];
    const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&weights.x));
    const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&weights.y));
    for (int r = warp; r < rows; r += 8) {
        const int n = kb + r;
        uint4 kv = {};
        if (n < limit) {
            const auto* src = reinterpret_cast<const uint2*>(
                cached + (size_t(b)*tc + 4*n)*128);
            float v[4] = {};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint2 words = src[j*32 + lane];
                const float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&words.x));
                const float2 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&words.y));
                v[0] += lo.x; v[1] += lo.y;
                v[2] += hi.x; v[3] += hi.y;
            }
            float sq = 0.f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                v[j] = __bfloat162float(__float2bfloat16_rn(v[j]*0.25f));
                sq = fmaf(v[j],v[j],sq);
            }
            #pragma unroll
            for (int mask = 16; mask; mask >>= 1)
                sq += __shfl_xor_sync(0xffffffff, sq, mask);
            const float scale = rsqrtf(sq*(1.f/128) + 1.e-5f);
            v[0] = (v[0]*scale)*w0.x; v[1] = (v[1]*scale)*w0.y;
            v[2] = (v[2]*scale)*w1.x; v[3] = (v[3]*scale)*w1.y;
            if (lane < 16) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float partner = __shfl_xor_sync(0xffff, v[j], 8);
                    const float2 angle = angles[n*32+(d%32)+j];
                    v[j] = v[j]*angle.y + (lane < 8 ? -partner : partner)*angle.x;
                }
            }
            kv = make_uint4(score_tf32(v[0]),score_tf32(v[1]),
                            score_tf32(v[2]),score_tf32(v[3]));
        }
        *reinterpret_cast<uint4*>(&ksh[r][d]) = kv;
    }
    __syncthreads();

    float acc[4][4] = {};
    const int group = lane >> 2, t = lane & 3;
    const int key_row = (warp & 3)*16 + group;
    const int query0 = (warp >> 2)*4;
    const auto* packed_q = reinterpret_cast<const uint2*>(q) + (size_t(b)*8+query0)*512;
    #pragma unroll 4
    for (int s = 0; s < 16; ++s) {
        const int ch = s*8+t;
        const unsigned a0=ksh[key_row][ch],   a1=ksh[key_row+8][ch];
        const unsigned a2=ksh[key_row][ch+4], a3=ksh[key_row+8][ch+4];
        #pragma unroll
        for (int j=0; j<4; ++j) {
            const uint2 frag = packed_q[j*512 + s*32+lane];
            score_mma(acc[j],a0,a1,a2,a3,frag.x,frag.y);
        }
    }
    #pragma unroll
    for (int j=0; j<4; ++j) {
        const int iq=query0+j, count=(tc+iq)/4 + 1 - 32;
        if (count > 512)
            score_write(acc[j],scores+(size_t(b)*8+iq)*stride,kb+key_row,count);
    }
}

inline void c_score_decode(const __nv_bfloat16* cached, const __nv_bfloat16* weight,
                           const float2* angles, const float* q, float* scores,
                           int batch, int tc, int stride) {
    decode_block_scores<<<dim3(stride/64, batch),256>>>(cached,weight,angles,q,scores,tc,stride);
}
} // namespace indexer

namespace indexer {

// Convert into the lane order consumed by mma.sync once per query or key.
// Each CTA finishes reading its complete query before repacking it in place.
__global__ void pack_queries(float* q, const __nv_bfloat16* weight,
                             const float2* angles, int tq, int skip) {
    __shared__ float normalized[8][132];
    const int row = blockIdx.x + (skip & ~15), warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float* data = q + size_t(row)*8*128;
    uint2* packed = reinterpret_cast<uint2*>(data);
    if (row < skip) {
        packed[threadIdx.x] = make_uint2(0,0);
        packed[threadIdx.x+256] = make_uint2(0,0);
        return;
    }
    float v[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = data[warp*128 + 32*i + lane];
    norm_rope_store(v, weight, angles + (row % tq)*32, normalized[warp]);
    __syncthreads();
    #pragma unroll
    for (int step = warp; step < 16; step += 8) {
        const int d = step*8 + (lane & 3), h = lane >> 2;
        packed[step*32 + lane] = make_uint2(score_tf32(normalized[h][d]),
                                             score_tf32(normalized[h][d+4]));
    }
}

// A CTA completes one full query head for 32 tokens. Its FP32 projection
// stays in shared memory until RMSNorm, RoPE and the TF32 packing are done.
__global__ __launch_bounds__(128) void project_packed_queries(
        const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w_q,
        const __nv_bfloat16* __restrict__ norm_weight, const float2* __restrict__ angles,
        uint2* __restrict__ packed_q, int tq, int rows, int skip) {
    constexpr int tile_rows = 32;
    constexpr int warps = 4;
    union Shared {
        c_projection_detail::Stage<tile_rows, dim> stages[2];
        float projected[tile_rows][dim + 4];
    };
    __shared__ Shared shared;

    const int head = blockIdx.x;
    const int row_start = (skip & ~15) + blockIdx.y * tile_rows;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float accumulators[2][4][4] = {};
    c_projection_detail::accumulate_tiled(shared.stages, x, w_q, row_start, head * dim,
                                           skip, rows, accumulators);
    __syncthreads();

    #pragma unroll
    for (int row_fragment = 0; row_fragment < 2; ++row_fragment) {
        #pragma unroll
        for (int col_fragment = 0; col_fragment < 4; ++col_fragment) {
            const int column = warp * 32 + col_fragment * 8 + (lane & 3) * 2;
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int row = row_fragment * 16 + (lane >> 2) + half * 8;
                shared.projected[row][column] = accumulators[row_fragment][col_fragment][2 * half];
                shared.projected[row][column + 1] = accumulators[row_fragment][col_fragment][2 * half + 1];
            }
        }
    }
    __syncthreads();

    for (int local_row = warp; local_row < tile_rows; local_row += warps) {
        const int row = row_start + local_row;
        if (row >= rows) break;
        float* projection = shared.projected[local_row];
        if (row >= skip) {
            float values[4];
            #pragma unroll
            for (int quarter = 0; quarter < 4; ++quarter)
                values[quarter] = projection[quarter * 32 + lane];
            norm_rope_store(values, norm_weight, angles + (row % tq) * 32, projection);
            __syncwarp();
        }
        uint2* output = packed_q + size_t(row) * heads * dim / 2;
        // Each head contributes four lanes to each of the 16 MMA input steps.
        #pragma unroll
        for (int item = lane; item < 64; item += 32) {
            const int step = item / 4, within_head = item & 3;
            const int channel = step * 8 + within_head;
            output[step * 32 + head * 4 + within_head] = row >= skip
                ? make_uint2(score_tf32(projection[channel]), score_tf32(projection[channel + 4]))
                : make_uint2(0, 0);
        }
    }
}

inline bool c_project_packed_queries(const __nv_bfloat16* x, const __nv_bfloat16* w_q,
        const __nv_bfloat16* norm_weight, const float2* angles, float* q,
        int tq, int rows, int skip) {
    const size_t source_addresses = reinterpret_cast<size_t>(x) | reinterpret_cast<size_t>(w_q);
    if (rows - skip <= 256 || (source_addresses & 15)) return false;
    const int blocks = (rows - (skip & ~15) + 31) / 32;
    project_packed_queries<<<dim3(heads, blocks), 128>>>(x, w_q, norm_weight, angles,
            reinterpret_cast<uint2*>(q), tq, rows, skip);
    return true;
}

__global__ void pack_keys(const __nv_bfloat16* cached, const float* fresh,
        const __nv_bfloat16* weight, const float2* angles, uint4* packed,
        int tc, int fresh_pitch, int competitive, int stride) {
    __shared__ float normalized[16][132];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int b = blockIdx.y, group = blockIdx.x;
    #pragma unroll
    for (int r = warp; r < 16; r += 8) {
        const int n = group*16 + r;
        if (n < competitive) {
            float v[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int d = 32*i + lane;
                float sum = 0.f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int t = n*4 + j;
                    sum += (t < tc) ? __bfloat162float(cached[(size_t(b)*tc + t)*128 + d])
                                    : fresh[(size_t(b)*fresh_pitch + t-tc)*128 + d];
                }
                v[i] = __bfloat162float(__float2bfloat16_rn(0.25f * sum));
            }
            norm_rope_store(v, weight, angles + n*32, normalized[r]);
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) normalized[r][i*32+lane] = 0.f;
        }
    }
    __syncthreads();
    uint4* dst = packed + (size_t(b)*(stride/16) + group)*16*32;
    #pragma unroll
    for (int step = warp; step < 16; step += 8) {
        const int d = step*8 + (lane & 3), r = lane >> 2;
        dst[step*32 + lane] = make_uint4(score_tf32(normalized[r][d]),
                score_tf32(normalized[r+8][d]), score_tf32(normalized[r][d+4]),
                score_tf32(normalized[r+8][d+4]));
    }
}

constexpr int packed_steps = 16;
constexpr int packed_entries = packed_steps*32;

// Both scoring paths use the same packed dot products over 32 keys.
template<int Queries>
__device__ __forceinline__ void score_key_tile(
    const uint2* qfrag, const uint4* kfrag, int last_query, float (&acc)[Queries][2][4]) {
    #pragma unroll 2
    for (int step = 0; step < packed_steps; ++step) {
        const uint4 a0 = kfrag[step*32], a1 = kfrag[packed_entries+step*32];
        #pragma unroll
        for (int j = 0; j < Queries; ++j) {
            const uint2 v = qfrag[min(last_query, j)*packed_entries + step*32];
            score_mma(acc[j][0], a0.x, a0.y, a0.z, a0.w, v.x, v.y);
            score_mma(acc[j][1], a1.x, a1.y, a1.z, a1.w, v.x, v.y);
        }
    }
}

// A warp computes an 8-query by 32-key tile.
__global__ void packed_block_scores(const uint2* __restrict__ q,
        const uint4* __restrict__ keys, float* __restrict__ scores,
        int tq, int tc, int stride) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int qb = blockIdx.y*16 + (warp >> 2)*8;
    const int kb = blockIdx.x*128 + (warp & 3)*32;
    const int b = blockIdx.z, last = min(qb+7, tq-1);
    const int limit = (tc + last)/4 + 1 - 32;
    if (qb >= tq || kb >= limit || limit <= 512) return;
    const uint4* kfrag = keys + (size_t(b)*(stride/16) + kb/16)*packed_entries + lane;
    const uint2* qfrag = q + (size_t(b)*tq + qb)*packed_entries + lane;
    // The final warp tile may contain fewer than eight queries. Its padded
    // rows reuse the last valid input, and never write a score.
    const int remain = tq-1-qb;
    float acc[8][2][4] = {};
    score_key_tile(qfrag, kfrag, remain, acc);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int count = (tc + qb+j)/4 + 1 - 32;
        if (qb+j < tq && count > 512) {
            float* row = scores + (size_t(b)*tq + qb+j)*stride;
            score_write(acc[j][0], row, kb + (lane >> 2), count);
            score_write(acc[j][1], row, kb + 16 + (lane >> 2), count);
        }
    }
}

inline void c_prepare_packed_queries(float* q, const __nv_bfloat16* weight,
        const float2* angles, int tq, int rows, int skip) {
    pack_queries<<<rows-(skip & ~15),256>>>(q,weight,angles,tq,skip);
}

inline void c_prepare_packed_keys(const __nv_bfloat16* cached, const float* fresh,
        const __nv_bfloat16* weight, const float2* angles, float* keys,
        int tc, int fresh_pitch, int competitive, int stride, int batch) {
    pack_keys<<<dim3(stride/16,batch),256>>>(cached,fresh,weight,angles,
            reinterpret_cast<uint4*>(keys),tc,fresh_pitch,competitive,stride);
}

inline void c_score_packed(const float* q, const float* keys, float* scores,
        int batch, int tq, int tc, int stride) {
    packed_block_scores<<<dim3((stride+127)/128,(tq+15)/16,batch),256>>>(
            reinterpret_cast<const uint2*>(q),reinterpret_cast<const uint4*>(keys),
            scores,tq,tc,stride);
}
} // namespace indexer

// Non-negative FP32 bit patterns have the same order as their magnitudes.
namespace indexer_selection {
constexpr int threads = 256;
constexpr int warps = threads / 32;

struct Vote {
    unsigned histogram[256];
    unsigned totals[warps], maxBits;
    int digit, rank, population;
};

struct SelectionState {
    Vote vote;
    unsigned small[1024], fill;
    int greater[warps], equal[warps];
};

__device__ __forceinline__ void vote(Vote& v, unsigned digit) {
    const unsigned group = __match_any_sync(__activemask(), digit);
    if ((threadIdx.x & 31) == __ffs(group) - 1)
        atomicAdd(v.histogram + digit, (unsigned)__popc(group));
}

// Locate the bucket containing the requested descending rank (one-based).
__device__ __forceinline__ void narrow(Vote& v) {
    __syncthreads();
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int rank = v.rank;
    const unsigned count = v.histogram[tid];
    unsigned sum = count;
    #pragma unroll
    for (int delta = 1; delta < 32; delta *= 2) {
        const unsigned other = __shfl_down_sync(0xffffffff, sum, delta);
        if (lane + delta < 32) sum += other;
    }
    if (lane == 0) v.totals[warp] = sum;
    __syncthreads();
    unsigned higher = sum - count;
    for (int w = warp + 1; w < warps; ++w) higher += v.totals[w];
    if (higher < rank && rank <= higher + count) {
        v.digit = tid;
        v.rank = rank - higher;
        v.population = count;
    }
    v.histogram[tid] = 0;
    __syncthreads();
}

template<bool Cache>
__device__ __forceinline__ unsigned value(const float* row, const unsigned* cache, int i) {
    if constexpr (Cache) return cache[i];
    return __float_as_uint(row[i]) & 0x7fffffffU;
}

// Keep 512 candidates per tile. Every discarded block already has at least
// 512 blocks ahead of it in the global (score descending, index ascending) order.
constexpr int select_tile = 4096;
enum SelectPass { row_pass, tile_pass, merge_pass };

template<SelectPass Pass>
__device__ __forceinline__ void store_block(int slot, int i, unsigned bits,
        int tileStart, uint2* winners, int* dst) {
    if constexpr (Pass == tile_pass) {
        winners[slot] = make_uint2(bits, tileStart + i);
    } else {
        const int id = Pass == merge_pass ? (int)winners[i].y : i;
        const int t = id*4;
        reinterpret_cast<int4*>(dst)[slot] = make_int4(t,t+1,t+2,t+3);
    }
}

template<bool Cache, SelectPass Pass, bool Staged = false>
__device__ __forceinline__ void select_candidates(
    const float* row, int n, int tileStart, uint2* winners, int* dst,
    unsigned* cache, unsigned* greaterMasks, unsigned* equalMasks, SelectionState& state) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (n <= 512) {
        for (int i = tid; i < n; i += threads) {
            unsigned bits = 0;
            if constexpr (Staged) bits = cache[i];
            else if constexpr (Pass == tile_pass) bits = __float_as_uint(row[i]) & 0x7fffffffU;
            store_block<Pass>(i,i,bits,tileStart,winners,dst);
        }
        return;
    }
    Vote& v = state.vote;
    unsigned* small = state.small;
    unsigned& fill = state.fill;
    if (!tid) { v.maxBits = 0; v.rank = 512; fill = 0; }
    v.histogram[tid] = 0;
    __syncthreads();
    unsigned largest = 0;
    for (int i = tid; i < n; i += threads) {
        unsigned bits;
        if constexpr (Staged) bits = cache[i];
        else if constexpr (Pass == merge_pass) bits = winners[i].x;
        else bits = __float_as_uint(row[i]) & 0x7fffffffU;
        if constexpr (Cache && !Staged) cache[i] = bits;
        largest = max(bits, largest);
    }
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1)
        largest = max(largest, __shfl_xor_sync(0xffffffff, largest, d));
    if (!lane) atomicMax(&v.maxBits, largest);
    __syncthreads();
    const int base = max(0, (int)(v.maxBits >> 16) - 255);
    for (int i = tid; i < n; i += threads) {
        const unsigned bits = value<Cache>(row, cache, i);
        vote(v, max(0, (int)(bits >> 16) - base));
    }
    narrow(v);
    const int coarse = v.digit;
    unsigned prefix = coarse ? (unsigned)(base + coarse) << 16 : 0;
    unsigned mask = coarse ? 0xffff0000U : 0;
    const bool compact = v.population <= 1024;
    int items = n;
    bool packed = false;
    bool takeBucket = v.rank == v.population;
    for (int shift = coarse ? 8 : 24; shift >= 0 && !takeBucket; shift -= 8) {
        for (int i = tid; i < items; i += threads) {
            const unsigned bits = packed ? small[i] : value<Cache>(row, cache, i);
            const bool inBucket = (bits & mask) == prefix &&
                                  (coarse || packed || (bits >> 16) <= (unsigned)base);
            if (inBucket) {
                if (compact && !packed) {
                    const unsigned active = __activemask();
                    const int leader = __ffs(active) - 1;
                    unsigned offset = 0;
                    if (lane == leader) offset = atomicAdd(&fill, (unsigned)__popc(active));
                    offset = __shfl_sync(active, offset, leader);
                    small[offset + __popc(active & ((1u << lane) - 1))] = bits;
                }
                vote(v, (bits >> shift) & 255);
            }
        }
        narrow(v);
        prefix |= (unsigned)v.digit << shift;
        mask |= 255u << shift;
        takeBucket = v.rank == v.population;
        if (compact) { packed = true; items = fill; }
    }
    const unsigned cutoff = prefix;
    const int ties = takeBucket ? 512 : v.rank;
    // Assign contiguous ranges to warps, then prefix-sum the range counts.
    const int perWarp = (n + threads - 1) / threads * 32;
    const int start = warp * perWarp, end = min(n, start + perWarp);
    int greaterCount = 0, equalCount = 0;
    for (int first = start; first < end; first += 32) {
        const int i = first + lane;
        const unsigned bits = i < end ? value<Cache>(row, cache, i) : 0;
        const unsigned above = __ballot_sync(0xffffffff, i < end && bits > cutoff);
        const unsigned same = __ballot_sync(0xffffffff, i < end && bits == cutoff);
        if constexpr (Cache) {
            if (!lane) {
                greaterMasks[first/32] = above;
                equalMasks[first/32] = same;
            }
        }
        greaterCount += __popc(above);
        equalCount += __popc(same);
    }
    int* greater = state.greater;
    int* equal = state.equal;
    if (!lane) { greater[warp] = greaterCount; equal[warp] = equalCount; }
    __syncthreads();
    int gtBase = 0, eqBase = 0;
    for (int w = 0; w < warp; ++w) { gtBase += greater[w]; eqBase += equal[w]; }
    int emitted = gtBase + min(ties, eqBase);
    for (int first = start; first < end; first += 32) {
        const int i = first + lane;
        unsigned above, same;
        if constexpr (Cache) {
            above = greaterMasks[first/32];
            same = equalMasks[first/32];
        } else {
            const unsigned bits = i < end ? value<Cache>(row,cache,i) : 0;
            above = __ballot_sync(0xffffffff, i < end && bits > cutoff);
            same = __ballot_sync(0xffffffff, i < end && bits == cutoff);
        }
        const unsigned prior = (1u << lane) - 1;
        const bool chosen = ((above >> lane) & 1) || (((same >> lane) & 1) &&
                            eqBase + __popc(same & prior) < ties);
        const unsigned ballot = __ballot_sync(0xffffffff, chosen);
        if (chosen) {
            const int slot = emitted + __popc(ballot & prior);
            unsigned bits = 0;
            if constexpr (Pass == tile_pass) bits = cache[i];
            store_block<Pass>(slot,i,bits,tileStart,winners,dst);
        }
        emitted += __popc(ballot);
        eqBase += __popc(same);
    }
}

template<bool Cache, SelectPass Pass = row_pass>
__global__ void select_rows(const float* scores, int* out, int tq, int tc, int stride,
                            int capacity, uint2* scratch) {
    const int tid = threadIdx.x;
    const int query = blockIdx.x, p = tc + query;
    const size_t rowId = (size_t)blockIdx.y * tq + query;
    const int competitive = (p >> 2) + 1 - 32;
    int* dst = Pass == tile_pass ? nullptr : out + rowId * 2176;
    if (competitive <= 512) {
        if constexpr (Pass != tile_pass)
            for (int i = tid; i < 2176; i += threads) dst[i] = i <= p ? i : -1;
        return;
    }
    if constexpr (Pass != tile_pass) {
        if (tid < 128) {
            const int token = competitive * 4 + tid;
            dst[2048 + tid] = token <= p ? token : -1;
        }
    }
    const int tileStart = Pass == tile_pass ? blockIdx.z * select_tile : 0;
    if (tileStart >= competitive) return;
    const int packStride = ((stride + select_tile - 1)/select_tile) * 512;
    uint2* winners = nullptr;
    if constexpr (Pass != row_pass)
        winners = scratch + rowId*packStride + (Pass == tile_pass ? blockIdx.z*512 : 0);
    const float* row = nullptr;
    if constexpr (Pass != merge_pass) row = scores + rowId*stride + tileStart;
    int n = competitive;
    if constexpr (Pass == tile_pass) n = min(select_tile, competitive - tileStart);
    if constexpr (Pass == merge_pass)
        n = competitive/select_tile*512 + min(512, competitive % select_tile);

    extern __shared__ unsigned cache[];
    unsigned* greaterMasks = cache + capacity;
    unsigned* equalMasks = greaterMasks + (capacity+31)/32;
    __shared__ SelectionState state;
    select_candidates<Cache, Pass>(row, n, tileStart, winners, dst, cache,
                                    greaterMasks, equalMasks, state);
}

constexpr int prefill_queries = 4;
constexpr int prefill_masks = select_tile / 32;
constexpr int prefill_smem = prefill_queries * indexer::packed_entries * sizeof(uint2) +
                            (prefill_queries * select_tile + 2 * prefill_masks) * sizeof(unsigned);

// Score one shard for four queries and emit only its winners. The packed
// queries are loaded once, then reused by all eight scoring warps.
__global__ void prefill_tile_winners(const uint2* __restrict__ q,
                                    const uint4* __restrict__ keys,
                                    uint2* __restrict__ winners,
                                    int tq, int tc, int stride, int tiles) {
    const int query0 = blockIdx.y * prefill_queries, b = blockIdx.z;
    const int tileStart = blockIdx.x * select_tile;
    const int queryCount = min(prefill_queries, tq - query0);
    const int limit = (tc + query0 + queryCount - 1) / 4 + 1 - 32;
    if (limit <= 512 || tileStart >= limit) return;

    extern __shared__ uint2 storage[];
    uint2* queries = storage;
    unsigned* tileScores = reinterpret_cast<unsigned*>(queries + prefill_queries * indexer::packed_entries);
    unsigned* greaterMasks = tileScores + prefill_queries * select_tile;
    unsigned* equalMasks = greaterMasks + prefill_masks;
    __shared__ SelectionState state;

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const size_t firstRow = size_t(b) * tq + query0;
    const uint2* querySrc = q + firstRow * indexer::packed_entries;
    for (int i = tid; i < queryCount * indexer::packed_entries; i += threads)
        queries[i] = querySrc[i];
    __syncthreads();

    const int tileEnd = min(tileStart + select_tile, limit);
    for (int kb = tileStart + warp * 32; kb < tileEnd; kb += warps * 32) {
        const uint4* kfrag = keys + (size_t(b) * (stride / 16) + kb / 16) * indexer::packed_entries + lane;
        float acc[prefill_queries][2][4] = {};
        indexer::score_key_tile(queries + lane, kfrag, queryCount - 1, acc);
        #pragma unroll
        for (int i = 0; i < prefill_queries; ++i) {
            const int competitive = (tc + query0 + i) / 4 + 1 - 32;
            const int count = min(select_tile, competitive - tileStart);
            if (i < queryCount && competitive > 512 && count > 0) {
                unsigned* row = tileScores + i * select_tile;
                const int localKey = kb - tileStart + (lane >> 2);
                indexer::score_write(acc[i][0], row, localKey, count);
                indexer::score_write(acc[i][1], row, localKey + 16, count);
            }
        }
    }
    __syncthreads();

    for (int i = 0; i < queryCount; ++i) {
        const int competitive = (tc + query0 + i) / 4 + 1 - 32;
        const int count = min(select_tile, competitive - tileStart);
        if (competitive > 512 && count > 0) {
            uint2* rowWinners = winners + ((firstRow + i) * tiles + blockIdx.x) * 512;
            select_candidates<true, tile_pass, true>(nullptr, count, tileStart, rowWinners, nullptr,
                tileScores + i * select_tile, greaterMasks, equalMasks, state);
            __syncthreads();
        }
    }
}
} // namespace indexer_selection

static bool c_tiled_select(int batch, int tq, int stride) {
    return stride > 8192 && stride <= 65536 && batch*tq <= 1024;
}

// Number of float-sized slots; the caller supplies an 8-byte-aligned slice.
static size_t c_select_storage(int batch, int tq, int stride, bool prefill_tiles) {
    using namespace indexer_selection;
    if (!prefill_tiles && !c_tiled_select(batch,tq,stride)) return 0;
    return size_t(batch)*tq*((stride + select_tile-1)/select_tile)*512*2;
}

static size_t c_select_smem(int capacity) {
    return sizeof(unsigned)*(capacity + 2*((capacity+31)/32));
}

static bool c_use_prefill_tile_winners(int batch, int tq, int stride) {
    using namespace indexer_selection;
    if (batch != 1 || tq < 1024 || stride <= select_tile || stride > 2 * select_tile) return false;
    int device;
    if (cudaGetDevice(&device) != cudaSuccess) return false;
    static thread_local int configured_device = -1;
    static thread_local bool enabled = false;
    if (configured_device != device) {
        int shared_limit;
        enabled = cudaDeviceGetAttribute(&shared_limit, cudaDevAttrMaxSharedMemoryPerBlockOptin,
                                         device) == cudaSuccess &&
                  shared_limit >= prefill_smem + int(sizeof(SelectionState)) &&
                  cudaFuncSetAttribute(prefill_tile_winners, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                       prefill_smem) == cudaSuccess;
        configured_device = device;
    }
    return enabled;
}

static void c_merge_winners(uint2* winners, int* out, int batch, int tq, int tc, int stride) {
    using namespace indexer_selection;
    const int tiles = (stride + select_tile - 1) / select_tile;
    select_rows<true, merge_pass><<<dim3(tq,batch), threads, c_select_smem(tiles*512)>>>(
        nullptr, out, tq, tc, stride, tiles*512, winners);
}

static void c_score_prefill_winners(const float* q, const float* keys, uint2* winners,
                                    int batch, int tq, int tc, int stride) {
    using namespace indexer_selection;
    const int tiles = (stride + select_tile - 1) / select_tile;
    const dim3 grid(tiles, (tq + prefill_queries - 1) / prefill_queries, batch);
    prefill_tile_winners<<<grid, threads, prefill_smem>>>(reinterpret_cast<const uint2*>(q),
        reinterpret_cast<const uint4*>(keys), winners, tq, tc, stride, tiles);
}

static void c_select(const float* scores, int* out, int batch, int tq, int tc, int stride,
                     float* workspace = nullptr) {
    using namespace indexer_selection;
    dim3 grid(tq,batch);
    if (workspace && c_tiled_select(batch,tq,stride)) {
        const int tiles = (stride + select_tile-1)/select_tile;
        uint2* winners = reinterpret_cast<uint2*>(workspace);
        select_rows<true,tile_pass><<<dim3(tq,batch,tiles),256,c_select_smem(select_tile)>>>(
                scores,out,tq,tc,stride,select_tile,winners);
        c_merge_winners(winners,out,batch,tq,tc,stride);
    } else if (stride <= 8192) {
        select_rows<true><<<grid,256,c_select_smem(stride)>>>(
                scores,out,tq,tc,stride,stride,nullptr);
    } else {
        select_rows<false><<<grid,256>>>(scores,out,tq,tc,stride,0,nullptr);
    }
}

namespace indexer {
// The evaluator serializes calls on one CUDA device. The scratch storage is
// reused; every input-dependent value in it is rebuilt before being consumed.
struct Scratch {
    float* base = nullptr;
    size_t capacity = 0;
    int device = -1;
    int angle_stride = -1;
    int angle_tq = -1;
    int angle_tc = -1;

    bool reserve(size_t floats) {
        int current_device;
        if (cudaGetDevice(&current_device) != cudaSuccess) return false;
        if (device == current_device && floats <= capacity) return true;

        if (base) {
            const bool switch_device = device != current_device;
            if (switch_device && cudaSetDevice(device) != cudaSuccess) return false;
            const cudaError_t freed = cudaFree(base);
            if (freed == cudaSuccess) {
                base = nullptr;
                capacity = 0;
                device = -1;
                angle_stride = -1;
            }
            const bool restored = !switch_device || cudaSetDevice(current_device) == cudaSuccess;
            if (freed != cudaSuccess || !restored) return false;
        }

        float* allocation = nullptr;
        if (cudaMalloc(&allocation, floats * sizeof(float)) != cudaSuccess) return false;
        base = allocation;
        capacity = floats;
        device = current_device;
        return true;
    }

    float2* prepare_angles(int stride, int tq, int tc) {
        auto* angles = reinterpret_cast<float2*>(base);
        if (angle_stride != stride || angle_tq != tq || angle_tc != tc) {
            make_angles<<<(stride + tq + 7)/8, 256>>>(angles, stride, tq, tc);
            angle_stride = stride;
            angle_tq = tq;
            angle_tc = tc;
        }
        return angles;
    }
};
} // namespace indexer

extern "C" void solution(const __nv_bfloat16* hidden_new,
                         const __nv_bfloat16* cached_ik,
                         const __nv_bfloat16* w_q,
                         const __nv_bfloat16* w_k,
                         const __nv_bfloat16* q_norm_w,
                         const __nv_bfloat16* k_norm_w, int* out,
                         int batch, int t_q, int t_c, int hidden,
                         int n_heads, int head_dim, int block_size, int topk) {
    using namespace indexer;
    const int rows = batch * t_q;
    if (!rows) return;
    const int competitive = (t_c + t_q - 1) / 4 + 1 - 32;
    if (competitive <= 512) {
        c_select(nullptr, out, batch, t_q, t_c, 0);
        return;
    }

    const int stride = (competitive + 63) / 64 * 64;
    const int skip = batch == 1 && t_c < budget ? budget - t_c : 0;
    // Only complete blocks before the forced suffix enter the competition.
    const int fresh_count = 4*competitive > t_c ? 4*competitive - t_c : 0;
    const int fresh_pitch = batch == 1 ? fresh_count : t_q;
    size_t angle_floats = size_t(stride + t_q) * 64;
    size_t q_floats = size_t(rows)*heads*dim;
    size_t fresh_floats = fresh_count ? size_t(batch)*fresh_pitch*dim : 0;
    const size_t cache_address = reinterpret_cast<size_t>(cached_ik) |
                                 reinterpret_cast<size_t>(k_norm_w);
    const bool cached_decode = t_q == 8 && !fresh_count && !(cache_address & 7);
    const bool prefill_tiles = c_use_prefill_tile_winners(batch, t_q, stride);
    size_t key_floats = cached_decode ? 0 : size_t(batch)*stride*dim;
    size_t score_floats = prefill_tiles ? 0 : size_t(rows)*stride;

    // The ABI requires contiguous INT32 output. A contiguous slice can start
    // between 16-byte boundaries, so stage vector stores only in that case.
    const size_t staged_out = (reinterpret_cast<size_t>(out) & 15) ? size_t(rows)*budget : 0;
    const size_t winners_size = c_select_storage(batch,t_q,stride,prefill_tiles);
    static thread_local Scratch scratch;
    if (!scratch.reserve(angle_floats + q_floats + fresh_floats + key_floats + score_floats + winners_size + staged_out))
        return;
    const float2* angles = scratch.prepare_angles(stride, t_q, t_c);
    const float2* query_angles = angles + size_t(stride)*32;
    float* q = scratch.base + angle_floats;
    float* fresh = q + q_floats;
    float* keys = fresh + fresh_floats;
    float* scores = keys + key_floats;
    float* selection_workspace = scores + score_floats;
    int* aligned_out = staged_out ? reinterpret_cast<int*>(selection_workspace+winners_size) : out;

    if (!c_project_packed_queries(hidden_new, w_q, q_norm_w, query_angles, q, t_q, rows, skip)) {
        c_project(hidden_new + size_t(skip)*hidden, w_q, q + size_t(skip)*heads*dim,
                   rows - skip, heads*dim);
        c_prepare_packed_queries(q, q_norm_w, query_angles, t_q, rows, skip);
    }
    if (fresh_count)
        c_project(hidden_new, w_k, fresh, batch*fresh_pitch, dim);
    if (!cached_decode)
        c_prepare_packed_keys(cached_ik, fresh, k_norm_w, angles, keys,
                              t_c, fresh_pitch, competitive, stride, batch);
    if (prefill_tiles) {
        uint2* winners = reinterpret_cast<uint2*>(selection_workspace);
        c_score_prefill_winners(q, keys, winners, batch, t_q, t_c, stride);
        c_merge_winners(winners, aligned_out, batch, t_q, t_c, stride);
    } else {
        if (cached_decode)
            c_score_decode(cached_ik, k_norm_w, angles, q, scores, batch, t_c, stride);
        else
            c_score_packed(q, keys, scores, batch, t_q, t_c, stride);
        c_select(scores, aligned_out, batch, t_q, t_c, stride, selection_workspace);
    }
    if (staged_out)
        cudaMemcpyAsync(out, aligned_out, staged_out*sizeof(int), cudaMemcpyDeviceToDevice);
}
