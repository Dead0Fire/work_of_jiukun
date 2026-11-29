// IQuest Problem B: Sink Attention forward with 8 always-visible sink keys.
#include <cuda_runtime.h>
#include <cuda_bf16.h>

namespace problem_b {

using Bf16 = __nv_bfloat16;
constexpr int kSinkCount = 8;
constexpr int kWarpSize = 32;
constexpr int kQueryRowsPerWarp = 16;
constexpr float kLog2E = 1.4426950408889634f;
constexpr float kLn2 = 0.6931471805599453f;

__device__ __forceinline__ unsigned shared_address(const void* ptr) {
    return static_cast<unsigned>(__cvta_generic_to_shared(ptr));
}

template<int HeadDim, int Rows, int Threads>
__device__ __forceinline__ void stage_rows(
    Bf16* shared, const Bf16* global, int global_stride, int valid_rows) {
    constexpr int shared_stride = HeadDim + 8;
    if ((reinterpret_cast<unsigned long long>(global) & 15u) == 0) {
        // Aligned inputs use 16-byte asynchronous copies with hardware zero fill.
        constexpr int segments_per_row = HeadDim / 8;
        for (int segment = threadIdx.x; segment < Rows * segments_per_row;
             segment += Threads) {
            const int row = segment / segments_per_row;
            const int col = (segment % segments_per_row) * 8;
            const bool valid = row < valid_rows;
            const Bf16* source = global + (valid ? row * global_stride + col : 0);
            const unsigned dest = shared_address(shared + row * shared_stride + col);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::
                         "r"(dest), "l"(source), "r"(valid ? 16 : 0) : "memory");
        }
    } else {
        for (int index = threadIdx.x; index < Rows * HeadDim; index += Threads) {
            const int row = index / HeadDim;
            const int col = index % HeadDim;
            shared[row * shared_stride + col] = row < valid_rows
                ? global[row * global_stride + col] : __float2bfloat16_rn(0.0f);
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ __forceinline__ void finish_staging() {
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
}

__device__ __forceinline__ void load_query_fragment(
    const Bf16* tile, int stride, int lane, unsigned (&fragment)[4]) {
    const unsigned address = shared_address(tile + (lane & 15) * stride + (lane >> 4) * 8);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(fragment[0]), "=r"(fragment[1]), "=r"(fragment[2]), "=r"(fragment[3])
                 : "r"(address) : "memory");
}

__device__ __forceinline__ void load_key_fragment(
    const Bf16* tile, int stride, int lane, unsigned (&fragment)[2]) {
    const unsigned address = shared_address(tile + (lane & 7) * stride + ((lane >> 3) & 1) * 8);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(fragment[0]), "=r"(fragment[1]) : "r"(address) : "memory");
}

__device__ __forceinline__ void load_value_fragment(
    const Bf16* tile, int stride, int lane, unsigned (&fragment)[2]) {
    const unsigned address = shared_address(tile + (lane & 15) * stride);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                 : "=r"(fragment[0]), "=r"(fragment[1]) : "r"(address) : "memory");
}

__device__ __forceinline__ void mma(
    float (&acc)[4], const unsigned (&lhs)[4], const unsigned (&rhs)[2]) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                 : "r"(lhs[0]), "r"(lhs[1]), "r"(lhs[2]), "r"(lhs[3]),
                   "r"(rhs[0]), "r"(rhs[1]));
}

template<int HeadDim, int Fragments>
__device__ __forceinline__ void score_keys(
    const Bf16* query, const Bf16* key, int lane, float (&scores)[Fragments][4]) {
    constexpr int stride = HeadDim + 8;
    #pragma unroll
    for (int channel = 0; channel < HeadDim; channel += 16) {
        unsigned q_fragment[4];
        load_query_fragment(query + channel, stride, lane, q_fragment);
        #pragma unroll
        for (int tile = 0; tile < Fragments; ++tile) {
            unsigned k_fragment[2];
            load_key_fragment(key + tile * 8 * stride + channel, stride, lane, k_fragment);
            mma(scores[tile], q_fragment, k_fragment);
        }
    }
}

// Four consecutive lanes own eight scores for each of two query rows.
__device__ __forceinline__ float row_maximum(float value) {
    value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, 1, 4));
    return fmaxf(value, __shfl_xor_sync(0xffffffffu, value, 2, 4));
}

__device__ __forceinline__ float row_sum(float value) {
    value += __shfl_xor_sync(0xffffffffu, value, 1, 4);
    return value + __shfl_xor_sync(0xffffffffu, value, 2, 4);
}

__device__ __forceinline__ float exp2_softmax(float exponent) {
    float value;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(value) : "f"(exponent));
    return value;
}

__device__ __forceinline__ unsigned pack_bf16(float low, float high) {
    return static_cast<unsigned>(__bfloat16_as_ushort(__float2bfloat16_rn(low))) |
           (static_cast<unsigned>(__bfloat16_as_ushort(__float2bfloat16_rn(high))) << 16);
}

template<int HeadDim, int QueryRows, int KeyRows>
struct alignas(16) SharedTiles {
    Bf16 query[QueryRows * (HeadDim + 8)];
    Bf16 key[KeyRows * (HeadDim + 8)];
    Bf16 value[KeyRows * (HeadDim + 8)];
};

template<int HeadDim, int Warps, int KeyRows, int HeadsPerBlock>
__global__ __launch_bounds__(Warps * kWarpSize) void forward(
    const Bf16* __restrict__ q, const Bf16* __restrict__ k, const Bf16* __restrict__ v,
    const Bf16* __restrict__ sink_key, const int* __restrict__ cu_seqlens_q,
    const int* __restrict__ cu_seqlens_k, Bf16* __restrict__ out, float* __restrict__ lse,
    int total_q, int hq, int hkv) {
    static_assert(Warps % HeadsPerBlock == 0, "Each query head needs a whole number of warps");
    constexpr int kThreads = Warps * kWarpSize;
    constexpr int kWarpsPerHead = Warps / HeadsPerBlock;
    constexpr int kQueryRows = kWarpsPerHead * kQueryRowsPerWarp;
    constexpr int kStride = HeadDim + 8;
    constexpr int kScoreFragments = KeyRows / 8;
    constexpr int kOutputFragments = HeadDim / 8;
    using Tiles = SharedTiles<HeadDim, HeadsPerBlock * kQueryRows, KeyRows>;
    extern __shared__ __align__(16) unsigned char tile_storage[];
    Tiles& shared = *reinterpret_cast<Tiles*>(tile_storage);

    const int sequence = blockIdx.z;
    const int first_head = blockIdx.y * HeadsPerBlock;
    const int query_start = blockIdx.x * kQueryRows;
    const int q_offset = cu_seqlens_q[sequence];
    const int q_length = cu_seqlens_q[sequence + 1] - q_offset;
    if (query_start >= q_length) return;

    const int kv_head = first_head / (hq / hkv);
    const int k_offset = cu_seqlens_k[sequence];
    const int k_length = cu_seqlens_k[sequence + 1] - k_offset;
    const int valid_queries = min(kQueryRows, q_length - query_start);
    const int shift = k_length - q_length;
    const int key_stop = max(0, query_start + valid_queries + shift);
    const int fully_visible_keys = max(0, query_start + shift + 1);

    const int warp = threadIdx.x / kWarpSize;
    const int lane = threadIdx.x % kWarpSize;
    const int query_head = first_head + warp / kWarpsPerHead;
    const int row = (warp % kWarpsPerHead) * kQueryRowsPerWarp + lane / 4;
    const int pair = (lane % 4) * 2;
    const int first_q_row = q_offset + query_start;
    const float scale_log2 = rsqrtf(static_cast<float>(HeadDim)) * kLog2E;
    const float negative_infinity = -__int_as_float(0x7f800000);

    #pragma unroll
    for (int head = 0; head < HeadsPerBlock; ++head) {
        stage_rows<HeadDim, kQueryRows, kThreads>(
            shared.query + head * kQueryRows * kStride,
            q + (first_q_row * hq + first_head + head) * HeadDim, hq * HeadDim, valid_queries);
    }
    stage_rows<HeadDim, kSinkCount, kThreads>(
        shared.key, sink_key + kv_head * kSinkCount * HeadDim, HeadDim, kSinkCount);
    finish_staging();

    const Bf16* warp_query = shared.query + warp * kQueryRowsPerWarp * kStride;
    float sink_scores[1][4] = {};
    score_keys<HeadDim>(warp_query, shared.key, lane, sink_scores);
    float maxima[2], denominators[2];
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const float s0 = sink_scores[0][2 * half] * scale_log2;
        const float s1 = sink_scores[0][2 * half + 1] * scale_log2;
        maxima[half] = row_maximum(fmaxf(s0, s1));
        denominators[half] = row_sum(exp2_softmax(s0 - maxima[half]) +
                                    exp2_softmax(s1 - maxima[half]));
    }
    float output[kOutputFragments][4] = {};
    // The next K tile reuses the sink storage after all warps have read it.
    __syncthreads();

    const int last_visible[2] = {query_start + row + shift, query_start + row + 8 + shift};
    for (int key_start = 0; key_start < key_stop; key_start += KeyRows) {
        const int valid_keys = min(KeyRows, key_stop - key_start);
        const int kv_base = ((k_offset + key_start) * hkv + kv_head) * HeadDim;
        stage_rows<HeadDim, KeyRows, kThreads>(shared.key, k + kv_base, hkv * HeadDim, valid_keys);
        stage_rows<HeadDim, KeyRows, kThreads>(shared.value, v + kv_base, hkv * HeadDim, valid_keys);
        finish_staging();

        float scores[kScoreFragments][4] = {};
        score_keys<HeadDim>(warp_query, shared.key, lane, scores);
        if (key_start + KeyRows > fully_visible_keys) {
            #pragma unroll
            for (int fragment = 0; fragment < kScoreFragments; ++fragment) {
                const int key_index = key_start + fragment * 8 + pair;
                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int limit = min(last_visible[half], key_stop - 1);
                    if (key_index > limit) scores[fragment][2 * half] = negative_infinity;
                    if (key_index + 1 > limit) scores[fragment][2 * half + 1] = negative_infinity;
                }
            }
        }

        float rescale[2];
        unsigned probabilities[KeyRows / 16][4];
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int index = half * 2;
            float tile_max = negative_infinity;
            #pragma unroll
            for (int fragment = 0; fragment < kScoreFragments; ++fragment) {
                scores[fragment][index] *= scale_log2;
                scores[fragment][index + 1] *= scale_log2;
                tile_max = fmaxf(tile_max, fmaxf(scores[fragment][index], scores[fragment][index + 1]));
            }
            const float new_max = fmaxf(maxima[half], row_maximum(tile_max));
            rescale[half] = exp2_softmax(maxima[half] - new_max);

            float partial_sum = 0.0f;
            #pragma unroll
            for (int fragment = 0; fragment < kScoreFragments; ++fragment) {
                const float p0 = exp2_softmax(scores[fragment][index] - new_max);
                const float p1 = exp2_softmax(scores[fragment][index + 1] - new_max);
                partial_sum += p0 + p1;
                // An MMA score pair already has the correct lane for the next MMA's A operand.
                probabilities[fragment / 2][2 * (fragment % 2) + half] = pack_bf16(p0, p1);
            }
            denominators[half] = fmaf(denominators[half], rescale[half], row_sum(partial_sum));
            maxima[half] = new_max;
        }

        // The maximum often stays fixed across KV tiles. Only skip when every
        // lane's two rows have unit rescaling, so the branch is uniform per warp.
        if (__any_sync(0xffffffffu, rescale[0] != 1.0f || rescale[1] != 1.0f)) {
            #pragma unroll
            for (int fragment = 0; fragment < kOutputFragments; ++fragment) {
                output[fragment][0] *= rescale[0];
                output[fragment][1] *= rescale[0];
                output[fragment][2] *= rescale[1];
                output[fragment][3] *= rescale[1];
            }
        }
        #pragma unroll
        for (int fragment = 0; fragment < kOutputFragments; ++fragment) {
            #pragma unroll
            for (int step = 0; step < KeyRows / 16; ++step) {
                unsigned value_fragment[2];
                load_value_fragment(shared.value + step * 16 * kStride + fragment * 8,
                                    kStride, lane, value_fragment);
                mma(output[fragment], probabilities[step], value_fragment);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int tile_row = row + half * 8;
        if (tile_row < valid_queries) {
            const int packed_row = first_q_row + tile_row;
            Bf16* destination = out + (packed_row * hq + query_head) * HeadDim;
            const float inverse_denominator = 1.0f / denominators[half];
            #pragma unroll
            for (int fragment = 0; fragment < kOutputFragments; ++fragment) {
                const int column = fragment * 8 + pair;
                destination[column] = __float2bfloat16_rn(output[fragment][half * 2] * inverse_denominator);
                destination[column + 1] = __float2bfloat16_rn(output[fragment][half * 2 + 1] * inverse_denominator);
            }
            if (pair == 0) {
                lse[query_head * total_q + packed_row] = (maxima[half] + log2f(denominators[half])) * kLn2;
            }
        }
    }
}

template<int HeadDim, int Warps, int KeyRows, int HeadsPerBlock = 1>
void launch(const Bf16* q, const Bf16* k, const Bf16* v, const Bf16* sink_key,
            const int* cu_seqlens_q, const int* cu_seqlens_k, Bf16* out, float* lse,
            int batch, int total_q, int hq, int hkv, int max_seqlen_q) {
    constexpr int kQueryRows = (Warps / HeadsPerBlock) * kQueryRowsPerWarp;
    constexpr int kSharedBytes = sizeof(SharedTiles<HeadDim, Warps * kQueryRowsPerWarp, KeyRows>);
    const dim3 grid((max_seqlen_q + kQueryRows - 1) / kQueryRows, hq / HeadsPerBlock, batch);
    forward<HeadDim, Warps, KeyRows, HeadsPerBlock><<<grid, Warps * kWarpSize, kSharedBytes>>>(
        q, k, v, sink_key, cu_seqlens_q, cu_seqlens_k, out, lse, total_q, hq, hkv);
}

bool wide_d256_tile_available() {
    constexpr int kSharedBytes = sizeof(SharedTiles<256, 2 * kQueryRowsPerWarp, 32>);
    int device;
    if (cudaGetDevice(&device) != cudaSuccess) return false;

    static thread_local int configured_device = -1;
    static thread_local bool enabled = false;
    if (configured_device != device) {
        int limit;
        enabled = cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) == cudaSuccess &&
                  limit >= kSharedBytes &&
                  cudaFuncSetAttribute(forward<256, 2, 32, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                       kSharedBytes) == cudaSuccess;
        configured_device = device;
    }
    return enabled;
}

}  // namespace problem_b

// All tensor arguments are device pointers.
extern "C" void solution(
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    const __nv_bfloat16* sink_key, const int* cu_seqlens_q, const int* cu_seqlens_k,
    __nv_bfloat16* out, float* lse,
    int batch, int total_q, int total_k, int hq, int hkv, int d,
    int max_seqlen_q, int max_seqlen_k) {
    (void)total_k;
    if (total_q == 0) return;

    switch (d) {
        case 64:
            // An even group size keeps the two query heads in the same KV group.
            if (max_seqlen_q <= 256 && max_seqlen_k <= 256 && (hq / hkv) % 2 == 0) {
                problem_b::launch<64, 4, 32, 2>(q, k, v, sink_key, cu_seqlens_q, cu_seqlens_k,
                                               out, lse, batch, total_q, hq, hkv, max_seqlen_q);
            } else {
                problem_b::launch<64, 2, 32>(q, k, v, sink_key, cu_seqlens_q, cu_seqlens_k,
                                            out, lse, batch, total_q, hq, hkv, max_seqlen_q);
            }
            break;
        case 128:
            problem_b::launch<128, 4, 32>(q, k, v, sink_key, cu_seqlens_q, cu_seqlens_k,
                                          out, lse, batch, total_q, hq, hkv, max_seqlen_q);
            break;
        case 256:
            if (max_seqlen_k >= 1024 && problem_b::wide_d256_tile_available()) {
                problem_b::launch<256, 2, 32>(q, k, v, sink_key, cu_seqlens_q, cu_seqlens_k,
                                              out, lse, batch, total_q, hq, hkv, max_seqlen_q);
            } else {
                problem_b::launch<256, 2, 16>(q, k, v, sink_key, cu_seqlens_q, cu_seqlens_k,
                                              out, lse, batch, total_q, hq, hkv, max_seqlen_q);
            }
            break;
    }
}
