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

__device__ __forceinline__ void store_bf16_pair(Bf16* destination, float low, float high) {
    unsigned packed;
    // PTX places the first converted operand in the high half of the register.
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(packed) : "f"(high), "f"(low));
    asm volatile("st.global.b32 [%0], %1;" :: "l"(destination), "r"(packed) : "memory");
}

template<int HeadDim, int QueryRows, int KeyRows, int KeyStages = 1>
struct alignas(16) SharedTiles {
    Bf16 query[QueryRows * (HeadDim + 8)];
    Bf16 key[KeyStages][KeyRows * (HeadDim + 8)];
    Bf16 value[KeyStages][KeyRows * (HeadDim + 8)];
};

template<int HeadDim, int KeyRows, int Threads>
__device__ __forceinline__ void stage_kv_tile(
    Bf16* key_tile, Bf16* value_tile, const Bf16* k, const Bf16* v,
    int k_offset, int hkv, int kv_head, int key_start, int key_stop) {
    const int valid_keys = min(KeyRows, key_stop - key_start);
    const int kv_base = ((k_offset + key_start) * hkv + kv_head) * HeadDim;
    stage_rows<HeadDim, KeyRows, Threads>(key_tile, k + kv_base, hkv * HeadDim, valid_keys);
    stage_rows<HeadDim, KeyRows, Threads>(value_tile, v + kv_base, hkv * HeadDim, valid_keys);
}

template<int HeadDim, int KeyRows>
__device__ __forceinline__ void attend_tile(
    const Bf16* query, const Bf16* key, const Bf16* value, int lane, int pair,
    int key_start, int key_stop, int fully_visible_keys, const int (&last_visible)[2],
    float scale_log2, float negative_infinity, float (&maxima)[2],
    float (&denominators)[2], float (&output)[HeadDim / 8][4]) {
    constexpr int kScoreFragments = KeyRows / 8;
    constexpr int kOutputFragments = HeadDim / 8;
    constexpr int kStride = HeadDim + 8;
    float scores[kScoreFragments][4] = {};
    score_keys<HeadDim>(query, key, lane, scores);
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
            // The MMA score pair already has the lane of the next MMA's A operand.
            probabilities[fragment / 2][2 * (fragment % 2) + half] = pack_bf16(p0, p1);
        }
        denominators[half] = fmaf(denominators[half], rescale[half], row_sum(partial_sum));
        maxima[half] = new_max;
    }

    // The branch is uniform per warp and only skips exact unit rescaling.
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
            load_value_fragment(value + step * 16 * kStride + fragment * 8,
                                kStride, lane, value_fragment);
            mma(output[fragment], probabilities[step], value_fragment);
        }
    }
}

template<int QueryRows>
__device__ __forceinline__ void select_compact_query_tile(
    const int* offsets, int batch, int ordinal, int2& selected) {
    if (threadIdx.x < kWarpSize) {
        constexpr unsigned full_warp = 0xffffffffu;
        const int lane = threadIdx.x;
        const int second = lane + kWarpSize;
        const int first_count = lane < batch
            ? (offsets[lane + 1] - offsets[lane] + QueryRows - 1) / QueryRows : 0;
        const int second_count = second < batch
            ? (offsets[second + 1] - offsets[second] + QueryRows - 1) / QueryRows : 0;
        int first_end = first_count;
        int second_end = second_count;
        #pragma unroll
        for (int distance = 1; distance < kWarpSize; distance *= 2) {
            const int first_previous = __shfl_up_sync(full_warp, first_end, distance);
            const int second_previous = __shfl_up_sync(full_warp, second_end, distance);
            if (lane >= distance) {
                first_end += first_previous;
                second_end += second_previous;
            }
        }
        second_end += __shfl_sync(full_warp, first_end, kWarpSize - 1);
        const int tile_count = __shfl_sync(full_warp, second_end, kWarpSize - 1);
        const int first_begin = first_end - first_count;
        const int second_begin = second_end - second_count;
        if (ordinal >= first_begin && ordinal < first_end) {
            selected = make_int2(lane, (ordinal - first_begin) * QueryRows);
        } else if (ordinal >= second_begin && ordinal < second_end) {
            selected = make_int2(second, (ordinal - second_begin) * QueryRows);
        } else if (lane == 0 && ordinal >= tile_count) {
            selected = make_int2(-1, 0);
        }
    }
    __syncthreads();
}

template<int HeadDim, int Warps, int KeyRows, int HeadsPerBlock, int KeyStages = 1,
         bool CompactSchedule = false>
__global__ __launch_bounds__(Warps * kWarpSize) void forward(
    const Bf16* __restrict__ q, const Bf16* __restrict__ k, const Bf16* __restrict__ v,
    const Bf16* __restrict__ sink_key, const int* __restrict__ cu_seqlens_q,
    const int* __restrict__ cu_seqlens_k, Bf16* __restrict__ out, float* __restrict__ lse,
    int batch, int total_q, int hq, int hkv) {
    static_assert(Warps % HeadsPerBlock == 0, "Each query head needs a whole number of warps");
    static_assert(KeyStages == 1 || KeyStages == 2, "One or two K/V stages are supported");
    constexpr int kThreads = Warps * kWarpSize;
    constexpr int kWarpsPerHead = Warps / HeadsPerBlock;
    constexpr int kQueryRows = kWarpsPerHead * kQueryRowsPerWarp;
    constexpr int kStride = HeadDim + 8;
    constexpr int kOutputFragments = HeadDim / 8;
    using Tiles = SharedTiles<HeadDim, HeadsPerBlock * kQueryRows, KeyRows, KeyStages>;
    extern __shared__ __align__(16) unsigned char tile_storage[];
    Tiles& shared = *reinterpret_cast<Tiles*>(tile_storage);

    int sequence = blockIdx.z;
    const int first_head = blockIdx.y * HeadsPerBlock;
    int query_start = blockIdx.x * kQueryRows;
    if (CompactSchedule) {
        __shared__ int2 selected;
        select_compact_query_tile<kQueryRows>(cu_seqlens_q, batch, blockIdx.x, selected);
        sequence = selected.x;
        query_start = selected.y;
        if (sequence < 0) return;
    }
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
    const int warp_row = (warp % kWarpsPerHead) * kQueryRowsPerWarp;
    const int row = warp_row + lane / 4;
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
        shared.key[0], sink_key + kv_head * kSinkCount * HeadDim, HeadDim, kSinkCount);
    finish_staging();

    const Bf16* warp_query = shared.query + warp * kQueryRowsPerWarp * kStride;
    float sink_scores[1][4] = {};
    score_keys<HeadDim>(warp_query, shared.key[0], lane, sink_scores);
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
    const int warp_key_stop = warp_row < valid_queries
        ? query_start + min(warp_row + kQueryRowsPerWarp, valid_queries) + shift : 0;
    if (KeyStages == 2 && key_stop > 0) {
        stage_kv_tile<HeadDim, KeyRows, kThreads>(shared.key[0], shared.value[0],
            k, v, k_offset, hkv, kv_head, 0, key_stop);
        finish_staging();
    }

    int stage = 0;
    for (int key_start = 0; key_start < key_stop; key_start += KeyRows) {
        const int next_key = key_start + KeyRows;
        const bool has_next = next_key < key_stop;
        if (KeyStages == 1) {
            stage_kv_tile<HeadDim, KeyRows, kThreads>(shared.key[0], shared.value[0],
                k, v, k_offset, hkv, kv_head, key_start, key_stop);
            finish_staging();
        } else if (has_next) {
            // The earlier wait completed the current stage. Queue the next one
            // into disjoint storage before issuing this tile's warp math.
            stage_kv_tile<HeadDim, KeyRows, kThreads>(shared.key[stage ^ 1], shared.value[stage ^ 1],
                k, v, k_offset, hkv, kv_head, next_key, key_stop);
        }

        // A short warp can omit both MMAs for an entirely invisible 16-key step.
        // This branch is warp-uniform; all warps still reach the staging barrier.
        if (HeadDim != 64 || key_start < warp_key_stop) {
            if (HeadDim == 64 && KeyRows == 32 && key_start + 16 >= warp_key_stop) {
                attend_tile<HeadDim, 16>(warp_query, shared.key[stage], shared.value[stage],
                    lane, pair, key_start, key_stop, fully_visible_keys, last_visible,
                    scale_log2, negative_infinity, maxima, denominators, output);
            } else {
                attend_tile<HeadDim, KeyRows>(warp_query, shared.key[stage], shared.value[stage],
                    lane, pair, key_start, key_stop, fully_visible_keys, last_visible,
                    scale_log2, negative_infinity, maxima, denominators, output);
            }
        }

        if (KeyStages == 1) {
            __syncthreads();
        } else if (has_next) {
            // One CTA barrier covers both readiness and retirement of the stages.
            finish_staging();
            stage ^= 1;
        }
    }

    const bool packed_output = HeadDim == 64 && (reinterpret_cast<unsigned long long>(out) & 3u) == 0;
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int tile_row = row + half * 8;
        if (tile_row < valid_queries) {
            const int packed_row = first_q_row + tile_row;
            Bf16* destination = out + (packed_row * hq + query_head) * HeadDim;
            const float inverse_denominator = 1.0f / denominators[half];
            if (packed_output) {
                #pragma unroll
                for (int fragment = 0; fragment < kOutputFragments; ++fragment) {
                    const int column = fragment * 8 + pair;
                    store_bf16_pair(destination + column,
                        output[fragment][half * 2] * inverse_denominator,
                        output[fragment][half * 2 + 1] * inverse_denominator);
                }
            } else {
                #pragma unroll
                for (int fragment = 0; fragment < kOutputFragments; ++fragment) {
                    const int column = fragment * 8 + pair;
                    destination[column] = __float2bfloat16_rn(output[fragment][half * 2] * inverse_denominator);
                    destination[column + 1] = __float2bfloat16_rn(output[fragment][half * 2 + 1] * inverse_denominator);
                }
            }
            if (pair == 0) {
                lse[query_head * total_q + packed_row] = (maxima[half] + log2f(denominators[half])) * kLn2;
            }
        }
    }
}

template<int HeadDim, int Warps, int KeyRows, int HeadsPerBlock = 1, int KeyStages = 1,
         bool CompactSchedule = false>
void launch(const Bf16* q, const Bf16* k, const Bf16* v, const Bf16* sink_key,
            const int* cu_seqlens_q, const int* cu_seqlens_k, Bf16* out, float* lse,
            int batch, int total_q, int hq, int hkv, int max_seqlen_q, int compact_tiles = 0) {
    constexpr int kQueryRows = (Warps / HeadsPerBlock) * kQueryRowsPerWarp;
    constexpr int kSharedBytes = sizeof(SharedTiles<HeadDim, Warps * kQueryRowsPerWarp, KeyRows, KeyStages>);
    const int q_tiles = CompactSchedule ? compact_tiles : (max_seqlen_q + kQueryRows - 1) / kQueryRows;
    const dim3 grid(q_tiles, hq / HeadsPerBlock, CompactSchedule ? 1 : batch);
    forward<HeadDim, Warps, KeyRows, HeadsPerBlock, KeyStages, CompactSchedule>
        <<<grid, Warps * kWarpSize, kSharedBytes>>>(
            q, k, v, sink_key, cu_seqlens_q, cu_seqlens_k, out, lse, batch, total_q, hq, hkv);
}

template<int HeadsPerBlock>
void launch_short_d64(const Bf16* q, const Bf16* k, const Bf16* v, const Bf16* sink_key,
                      const int* cu_seqlens_q, const int* cu_seqlens_k, Bf16* out, float* lse,
                      int batch, int total_q, int hq, int hkv, int max_seqlen_q) {
    constexpr int kQueryRows = 2 * kQueryRowsPerWarp;
    const int padded_tiles = batch * ((max_seqlen_q + kQueryRows - 1) / kQueryRows);
    const int nonempty_bound = batch < total_q ? batch : total_q;
    // Rounding each nonempty sequence up adds at most kQueryRows - 1 rows.
    const int compact_tiles = (total_q + nonempty_bound * (kQueryRows - 1)) / kQueryRows;
    if (batch <= 2 * kWarpSize && total_q < batch * max_seqlen_q && compact_tiles < padded_tiles) {
        launch<64, 2 * HeadsPerBlock, 32, HeadsPerBlock, 2, true>(
            q, k, v, sink_key, cu_seqlens_q, cu_seqlens_k, out, lse,
            batch, total_q, hq, hkv, max_seqlen_q, compact_tiles);
    } else {
        launch<64, 2 * HeadsPerBlock, 32, HeadsPerBlock, 2>(
            q, k, v, sink_key, cu_seqlens_q, cu_seqlens_k, out, lse,
            batch, total_q, hq, hkv, max_seqlen_q);
    }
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


namespace hopper {

// Long-sequence path adapted from the supplied H20 comparison kernel.
constexpr int BN = 64;
constexpr int kWarpgroupRows = 64;
constexpr int kWarpgroupThreads = 128;

// D256 defaults to cooperative lookahead with early reuse of the K half.
// Set 1 or 2 for dedicated copies; split readiness applies to those modes.
constexpr int kD256ProducerWarps = 0;
constexpr bool kD256SplitReadiness = false;
constexpr bool kD256CooperativeLookahead = true;

template<int QueryRows>
constexpr int kBlockThreads = (QueryRows / kWarpgroupRows) * kWarpgroupThreads;

// Hopper WGMMA SWIZZLE_128B descriptor (base_offset = 0, SBO = 1024B)
__device__ __forceinline__ unsigned long long make_wgmma_desc_sw128(unsigned addr_u32) {
    unsigned long long desc = 0;
    desc |= static_cast<unsigned long long>((addr_u32 & 0x3FFFFu) >> 4);
    desc |= (1ULL << 16);   // LBO / 16 = 1
    desc |= (64ULL << 32);  // SBO / 16 = 1024 / 16 = 64
    desc |= (1ULL << 62);   // SWIZZLE_128B
    return desc;
}

__device__ __forceinline__ void cp_async_cg_16_z(unsigned smem_addr, const void* gmem_ptr, int src_bytes) {
    asm volatile(
        "cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n"
        :
        : "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" : : "n"(N) : "memory");
}

__device__ __forceinline__ void wgmma_fence() {
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}

__device__ __forceinline__ void wgmma_commit() {
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void wgmma_wait() {
    asm volatile("wgmma.wait_group.sync.aligned %0;\n" : : "n"(N) : "memory");
}

__device__ __forceinline__ void st_global_cs_u32(void* ptr, unsigned val) {
    asm volatile("st.global.cs.b32 [%0], %1;\n" : : "l"(ptr), "r"(val));
}

// SS-mode WGMMA: S[64,64] += Q[64,16] @ K[64,16]^T (both K-major, trans_a=0, trans_b=0)
__device__ __forceinline__ void wgmma_m64n64k16_ss(
    float d[32], unsigned long long desc_a, unsigned long long desc_b) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,  "
        " %8,  %9,  %10, %11, %12, %13, %14, %15, "
        " %16, %17, %18, %19, %20, %21, %22, %23, "
        " %24, %25, %26, %27, %28, %29, %30, %31}, "
        "%32, %33, 1, 1, 1, 0, 0;\n"
        : "+f"(d[0]),  "+f"(d[1]),  "+f"(d[2]),  "+f"(d[3]),
          "+f"(d[4]),  "+f"(d[5]),  "+f"(d[6]),  "+f"(d[7]),
          "+f"(d[8]),  "+f"(d[9]),  "+f"(d[10]), "+f"(d[11]),
          "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
          "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
        : "l"(desc_a), "l"(desc_b));
}

// RS-mode WGMMA: O[64,64] += P_reg[64,16] @ V_smem[16,64] (V is MN-major: trans_b=1)
__device__ __forceinline__ void wgmma_m64n64k16_rs_transb(
    float d[32], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned long long desc_b) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,  "
        " %8,  %9,  %10, %11, %12, %13, %14, %15, "
        " %16, %17, %18, %19, %20, %21, %22, %23, "
        " %24, %25, %26, %27, %28, %29, %30, %31}, "
        "{%32, %33, %34, %35}, %36, 1, 1, 1, 1;\n"
        : "+f"(d[0]),  "+f"(d[1]),  "+f"(d[2]),  "+f"(d[3]),
          "+f"(d[4]),  "+f"(d[5]),  "+f"(d[6]),  "+f"(d[7]),
          "+f"(d[8]),  "+f"(d[9]),  "+f"(d[10]), "+f"(d[11]),
          "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
          "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b));
}

__device__ __forceinline__ void fence_fp32_fragment(float (&fragment)[32]) {
    #pragma unroll
    for (int r = 0; r < 32; ++r)
        asm volatile("" : "+f"(fragment[r]) :: "memory");
}

template<int D_TILES, int QueryRows>
__device__ __forceinline__ void issue_qk(unsigned q_base, unsigned k_base, float (&scores)[32]) {
    #pragma unroll
    for (int r = 0; r < 32; ++r) scores[r] = 0.0f;
    fence_fp32_fragment(scores);
    wgmma_fence();
    #pragma unroll
    for (int dt = 0; dt < D_TILES; ++dt) {
        const unsigned q_stripe = q_base + dt * QueryRows * 128;
        const unsigned k_stripe = k_base + dt * BN * 128;
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            wgmma_m64n64k16_ss(scores,
                make_wgmma_desc_sw128(q_stripe + step * 32u),
                make_wgmma_desc_sw128(k_stripe + step * 32u));
        }
    }
    wgmma_commit();
}

// Load Q into shared memory as [D/64][QueryRows][64] with SWIZZLE_128B.
template<int D_TILES, int QueryRows>
__device__ __forceinline__ void load_q_tile(
    unsigned char* __restrict__ smem_q,
    const __nv_bfloat16* __restrict__ q,
    int qs, int lq, int q_start, int h_q, int hq, int tid) {
    constexpr int D = D_TILES * 64;
    constexpr int block_threads = kBlockThreads<QueryRows>;
    const int chunk = tid & 7;
    const unsigned smem_q_u32 = shared_address(smem_q);

    #pragma unroll
    for (int dt = 0; dt < D_TILES; ++dt) {
        const unsigned tile_base = smem_q_u32 + static_cast<unsigned>(dt * QueryRows * 128);
        #pragma unroll
        for (int offset = 0; offset < QueryRows * 8; offset += block_threads) {
            const int r = (tid + offset) >> 3;
            const int q_local = q_start + r;
            const bool valid = (q_local < lq);
            const int sw_chunk = chunk ^ (r & 7);
            const unsigned dst = tile_base + static_cast<unsigned>(r * 128 + sw_chunk * 16);
            const void* src = valid
                ? static_cast<const void*>(
                    q + (static_cast<long long>(qs + q_local) * hq + h_q) * D + dt * 64 + chunk * 8)
                : static_cast<const void*>(q);
            cp_async_cg_16_z(dst, src, valid ? 16 : 0);
        }
    }
}

// Load K and V tile [BN=64, D] into SMEM as [D/64][BN=64][64] SWIZZLE_128B each
template<int D_TILES, int BlockThreads, bool CopyKey = true, bool CopyValue = true>
__device__ __forceinline__ void load_kv_stage(
    unsigned char* __restrict__ smem_k,
    unsigned char* __restrict__ smem_v,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    int ks, int lk, int k_start, int h_kv, int hkv, int tid) {
    constexpr int D = D_TILES * 64;
    constexpr int segments = BN * 8;
    const int chunk = tid & 7;
    const unsigned smem_k_u32 = shared_address(smem_k);
    const unsigned smem_v_u32 = shared_address(smem_v);

    #pragma unroll
    for (int dt = 0; dt < D_TILES; ++dt) {
        const unsigned k_tile_base = smem_k_u32 + static_cast<unsigned>(dt * BN * 128);
        const unsigned v_tile_base = smem_v_u32 + static_cast<unsigned>(dt * BN * 128);
        #pragma unroll
        for (int offset = 0; offset < segments; offset += BlockThreads) {
            const int segment = tid + offset;
            if constexpr (segments % BlockThreads != 0) {
                if (segment >= segments) continue;
            }
            const int r = segment >> 3;
            const int k_local = k_start + r;
            const bool valid = (k_local < lk);
            const int sw_chunk = chunk ^ (r & 7);
            const unsigned off = static_cast<unsigned>(r * 128 + sw_chunk * 16);
            const long long g_off = (static_cast<long long>(ks + k_local) * hkv + h_kv) * D + dt * 64 + chunk * 8;

            if constexpr (CopyKey) {
                const Bf16* src = valid ? k + g_off : k;
                cp_async_cg_16_z(k_tile_base + off, src, valid ? 16 : 0);
            }
            if constexpr (CopyValue) {
                const Bf16* src = valid ? v + g_off : v;
                cp_async_cg_16_z(v_tile_base + off, src, valid ? 16 : 0);
            }
        }
    }
}

template<int D_TILES, int BlockThreads, bool SplitKV>
__device__ __forceinline__ void prefetch_kv_stage(
    unsigned char* key_stage, unsigned char* value_stage, const Bf16* k, const Bf16* v,
    int ks, int lk, int k_start, int h_kv, int hkv, int tid) {
    if constexpr (SplitKV) {
        load_kv_stage<D_TILES, BlockThreads, true, false>(
            key_stage, value_stage, k, v, ks, lk, k_start, h_kv, hkv, tid);
        cp_async_commit();
        load_kv_stage<D_TILES, BlockThreads, false, true>(
            key_stage, value_stage, k, v, ks, lk, k_start, h_kv, hkv, tid);
    } else {
        load_kv_stage<D_TILES, BlockThreads>(
            key_stage, value_stage, k, v, ks, lk, k_start, h_kv, hkv, tid);
    }
    cp_async_commit();
}

// Producers and consumers reach different instructions for the same stage.
// Use the non-aligned barrier forms for their separately scheduled warps.
template<int Participants>
__device__ __forceinline__ void wait_stage(int id) {
    asm volatile("barrier.sync %0, %1;" :: "r"(id), "n"(Participants) : "memory");
}

template<int Participants>
__device__ __forceinline__ void arrive_stage(int id) {
    asm volatile("barrier.arrive %0, %1;" :: "r"(id), "n"(Participants) : "memory");
}

// Barrier 0 is the full CTA barrier. Each of the two stages has separate
// K/joint and V publication barriers for each consumer warpgroup.
__device__ __forceinline__ int ready_barrier(int stage, int half, int group) {
    return 1 + stage * 4 + half * 2 + group;
}

__device__ __forceinline__ int released_barrier(int stage) {
    return 9 + stage;
}

template<int D_TILES, int ProducerThreads, bool SeparateReady>
__device__ __forceinline__ void produce_kv(
    unsigned char* smem, const Bf16* k, const Bf16* v,
    int ks, int lk, int num_kv_blocks, int kv_head, int hkv, int tid) {
    constexpr int half_bytes = D_TILES * BN * 128;
    constexpr int ready_threads = kWarpgroupThreads + ProducerThreads;
    constexpr int release_threads = 2 * kWarpgroupThreads + ProducerThreads;

    for (int tile = 0; tile < num_kv_blocks; ++tile) {
        const int stage = tile & 1;
        if (tile >= 2)
            wait_stage<release_threads>(released_barrier(stage));

        unsigned char* key_stage = smem + stage * 2 * half_bytes;
        prefetch_kv_stage<D_TILES, ProducerThreads, SeparateReady>(
            key_stage, key_stage + half_bytes, k, v, ks, lk, tile * BN, kv_head, hkv, tid);
        cp_async_wait<SeparateReady ? 1 : 0>();
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        arrive_stage<ready_threads>(ready_barrier(stage, 0, 0));
        arrive_stage<ready_threads>(ready_barrier(stage, 0, 1));

        if constexpr (SeparateReady) {
            cp_async_wait<0>();
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            arrive_stage<ready_threads>(ready_barrier(stage, 1, 0));
            arrive_stage<ready_threads>(ready_barrier(stage, 1, 1));
        }
    }
}

// Each warp scores 16 query rows against all eight sink keys.
template<int D_TILES, int QueryRows>
__device__ __forceinline__ void score_sink_keys(
    const unsigned char* __restrict__ smem_q,
    const __nv_bfloat16* __restrict__ smem_sink,
    int warp_row, int lane, float (&scores)[4]) {
    constexpr int D = D_TILES * 64;
    const int row = warp_row + (lane & 15);
    const unsigned q_row_address = shared_address(smem_q + row * 128);

    #pragma unroll
    for (int dt = 0; dt < D_TILES; ++dt) {
        #pragma unroll
        for (int chunk = 0; chunk < 8; chunk += 2) {
            // The first 16 lanes address the low K half and the next 16 the
            // high K half. Undo the per-row XOR used when staging Q.
            const int sw_chunk = (chunk + (lane >> 4)) ^ (row & 7);
            const unsigned address = q_row_address + dt * QueryRows * 128 + sw_chunk * 16;
            unsigned query_fragment[4];
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(query_fragment[0]), "=r"(query_fragment[1]),
                           "=r"(query_fragment[2]), "=r"(query_fragment[3])
                         : "r"(address) : "memory");

            unsigned sink_fragment[2];
            problem_b::load_key_fragment(smem_sink + dt * 64 + chunk * 8,
                                         D, lane, sink_fragment);
            problem_b::mma(scores, query_fragment, sink_fragment);
        }
    }
}

template<int D_TILES, int NUM_KV_STAGES, int QueryRows, int ProducerWarps,
         bool SeparateReady, bool EnableScoreLookahead>
__global__ void __launch_bounds__(kBlockThreads<QueryRows> + ProducerWarps * kWarpSize, 1) long_attention(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const __nv_bfloat16* __restrict__ sink_key,
    const int* __restrict__ cu_seqlens_q,
    const int* __restrict__ cu_seqlens_k,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ lse,
    int total_q,
    int hq,
    int hkv) {
    constexpr int D = D_TILES * 64;
    constexpr bool dedicated_producer = ProducerWarps != 0;
    static_assert(ProducerWarps >= 0 && ProducerWarps <= 2, "Use zero, one or two producer warps");
    static_assert(!dedicated_producer || (D_TILES == 4 && QueryRows == 128 && NUM_KV_STAGES == 2),
                  "Dedicated copies use the two-group D256 path");
    static_assert(!SeparateReady || dedicated_producer, "Split readiness requires dedicated copies");
    constexpr int consumer_threads = kBlockThreads<QueryRows>;
    constexpr int producer_threads = ProducerWarps * kWarpSize;
    constexpr int block_threads = consumer_threads + producer_threads;
    constexpr int ready_threads = kWarpgroupThreads + producer_threads;
    constexpr int Q_BYTES = D_TILES * QueryRows * 128;
    constexpr int KV_HALF_BYTES = D_TILES * BN * 128;
    constexpr int KV_STAGE_BYTES = 2 * KV_HALF_BYTES;

    extern __shared__ unsigned char smem_raw[];
    const auto raw_addr = reinterpret_cast<unsigned long long>(smem_raw);
    const auto smem_addr = (raw_addr + 1023ull) & ~1023ull;
    unsigned char* smem_q = reinterpret_cast<unsigned char*>(smem_addr);
    unsigned char* smem_kv_base = smem_q + Q_BYTES;

    const int tid = threadIdx.x;
    const bool is_consumer = !dedicated_producer || tid < consumer_threads;
    const int wg_id = tid / kWarpgroupThreads;
    const int tid_in_wg = tid % kWarpgroupThreads;
    const int warp_in_wg = tid_in_wg >> 5;    // 0..3
    const int lane_id = tid_in_wg & 31;
    const int group_in_warp = lane_id >> 2;   // 0..7
    const int t_in_group = lane_id & 3;       // 0..3
    const int col_pair = t_in_group * 2;      // 0, 2, 4, 6

    const int row0_local = wg_id * kWarpgroupRows + warp_in_wg * 16 + group_in_warp;
    const int row1_local = row0_local + 8;

    const float scale_log2 = rsqrtf(static_cast<float>(D)) * kLog2E;
    const float negative_infinity = -__int_as_float(0x7f800000);
    const int group_size = hq / hkv;
    const int num_programs = gridDim.x;

    const int qs = cu_seqlens_q[0];
    const int lq = cu_seqlens_q[1] - qs;
    const int ks = cu_seqlens_k[0];
    const int lk = cu_seqlens_k[1] - ks;
    const int num_m_tiles = (lq + QueryRows - 1) / QueryRows;
    const int num_tiles = num_m_tiles * hq;

    for (int tile_id = blockIdx.x; tile_id < num_tiles; tile_id += num_programs) {
        // Reverse M-tile order (heaviest causal blocks first) + GQA head clustering for L2 hit
        const int m_desc = tile_id / hq;
        const int h_q = tile_id % hq;
        const int pid_m = (num_m_tiles - 1) - m_desc;
        const int h_kv = h_q / group_size;

        const int q_start = pid_m * QueryRows;
        const int causal_offset = lk - lq; // j <= i + (lk - lq)

        // Temporarily stage the sink keys in the same buffer reused by the KV pipeline.
        if (is_consumer)
            load_q_tile<D_TILES, QueryRows>(smem_q, q, qs, lq, q_start, h_q, hq, tid);

        // Load 8 * D BF16 sink keys (1KB / 2KB / 4KB) into smem_kv_base (contiguous)
        constexpr int total_sink_16b = kSinkCount * D / 8;
        const unsigned sink_smem_u32 = shared_address(smem_kv_base);
        const __nv_bfloat16* sink_g_ptr = sink_key + h_kv * kSinkCount * D;
        for (int c = tid; c < total_sink_16b; c += block_threads) {
            cp_async_cg_16_z(sink_smem_u32 + static_cast<unsigned>(c * 16), sink_g_ptr + c * 8, 16);
        }
        cp_async_commit();
        cp_async_wait<0>();
        __syncthreads();

        float m0, m1, l0, l1;
        if (is_consumer) {
            // Seed online softmax with the eight zero-value sink tokens.
            const __nv_bfloat16* smem_sink = reinterpret_cast<const __nv_bfloat16*>(smem_kv_base);
            float sink_scores[4] = {};
            score_sink_keys<D_TILES, QueryRows>(smem_q, smem_sink, row0_local - group_in_warp,
                                               lane_id, sink_scores);
            const float s00 = sink_scores[0] * scale_log2;
            const float s01 = sink_scores[1] * scale_log2;
            const float s10 = sink_scores[2] * scale_log2;
            const float s11 = sink_scores[3] * scale_log2;
            m0 = problem_b::row_maximum(fmaxf(s00, s01));
            m1 = problem_b::row_maximum(fmaxf(s10, s11));
            l0 = problem_b::row_sum(exp2f(s00 - m0) + exp2f(s01 - m0));
            l1 = problem_b::row_sum(exp2f(s10 - m1) + exp2f(s11 - m1));
        }

        // Ensure all threads finished reading smem_sink before reusing smem_kv_base for KV pipeline
        __syncthreads();

        // Compute visible KV range for this Q-tile (right-bottom aligned causal mask)
        const int max_q_in_tile = min(q_start + QueryRows, lq) - 1;
        const int max_k_inclusive = max_q_in_tile + causal_offset;
        const int max_k_len = (max_k_inclusive >= 0) ? min(lk, max_k_inclusive + 1) : 0;
        const int num_kv_blocks = (max_k_len + BN - 1) / BN;

        if (!is_consumer) {
            if constexpr (dedicated_producer) {
                produce_kv<D_TILES, producer_threads, SeparateReady>(
                    smem_kv_base, k, v, ks, lk, num_kv_blocks, h_kv, hkv,
                    tid - consumer_threads);
            }
        } else {
            // Zero O accumulators (sink value == 0)
            float o_acc[D_TILES][32];
            #pragma unroll
            for (int dt = 0; dt < D_TILES; ++dt) {
                #pragma unroll
                for (int r = 0; r < 32; ++r) o_acc[dt][r] = 0.0f;
            }

            if (num_kv_blocks > 0) {
                constexpr bool kScoreLookahead = EnableScoreLookahead && !dedicated_producer &&
                    D_TILES == 4 && NUM_KV_STAGES == 2;
                if constexpr (!dedicated_producer) {
                    // Prologue: prefetch first (NUM_KV_STAGES - 1) KV blocks
                    #pragma unroll
                    for (int s = 0; s < NUM_KV_STAGES - 1; ++s) {
                        if (s < num_kv_blocks) {
                            unsigned char* stage_ptr = smem_kv_base + s * KV_STAGE_BYTES;
                            prefetch_kv_stage<D_TILES, block_threads, kScoreLookahead>(
                                stage_ptr, stage_ptr + KV_HALF_BYTES,
                                k, v, ks, lk, s * BN, h_kv, hkv, tid);
                        } else {
                            cp_async_commit();
                        }
                    }
                }

                const unsigned smem_q_u32 =
                    shared_address(smem_q) + static_cast<unsigned>(wg_id * kWarpgroupRows * 128);
                const int q_row0_abs = q_start + row0_local;
                const int q_row1_abs = q_start + row1_local;
                const int first_group_query = q_start + wg_id * kWarpgroupRows;
                const int last_group_query = min(first_group_query + kWarpgroupRows, lq) - 1;
                const int last_group_key = last_group_query + causal_offset;
                float s_acc[32];

                for (int kv_idx = 0; kv_idx < num_kv_blocks; ++kv_idx) {
                    const int s_read = kv_idx % NUM_KV_STAGES;
                    const int s_write = (kv_idx + NUM_KV_STAGES - 1) % NUM_KV_STAGES;
                    const int k_start = kv_idx * BN;
                    const bool use_saved_scores = kScoreLookahead && kv_idx > 0;

                    const int next_kv = kv_idx + NUM_KV_STAGES - 1;
                    const bool has_next = next_kv < num_kv_blocks;
                    unsigned char* write_stage = smem_kv_base + s_write * KV_STAGE_BYTES;
                    if constexpr (dedicated_producer) {
                        wait_stage<ready_threads>(ready_barrier(s_read, 0, wg_id));
                    } else {
                        if (!use_saved_scores) {
                            // The first QK needs K; the newest group can still be filling V.
                            cp_async_wait<kScoreLookahead ? 1 : NUM_KV_STAGES - 2>();
                            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                            __syncthreads();
                        }

                        if (has_next) {
                            if constexpr (kScoreLookahead) {
                                // After the first tile, the previous iteration
                                // already queued this K into the freed half.
                                if (!use_saved_scores) {
                                    load_kv_stage<D_TILES, block_threads, true, false>(
                                        write_stage, write_stage + KV_HALF_BYTES,
                                        k, v, ks, lk, next_kv * BN, h_kv, hkv, tid);
                                    cp_async_commit();
                                }
                                load_kv_stage<D_TILES, block_threads, false, true>(
                                    write_stage, write_stage + KV_HALF_BYTES,
                                    k, v, ks, lk, next_kv * BN, h_kv, hkv, tid);
                                cp_async_commit();
                            } else {
                                prefetch_kv_stage<D_TILES, block_threads, false>(
                                    write_stage, write_stage + KV_HALF_BYTES,
                                    k, v, ks, lk, next_kv * BN, h_kv, hkv, tid);
                            }
                        } else if (NUM_KV_STAGES > 2) {
                            // The three-stage FIFO needs an empty group when the tail
                            // has no more copies, so wait_group<1> drains the current tile.
                            cp_async_commit();
                        }
                    }

                    unsigned char* read_stage = smem_kv_base + s_read * KV_STAGE_BYTES;
                    const bool group_has_keys = first_group_query < lq && k_start <= last_group_key;
                    const bool next_group_has_keys = kScoreLookahead && has_next &&
                        group_has_keys && next_kv * BN <= last_group_key;
                    float m0_new = m0, m1_new = m1;
                    if (group_has_keys) {
                        if (!use_saved_scores) {
                            issue_qk<D_TILES, QueryRows>(smem_q_u32, shared_address(read_stage), s_acc);
                            wgmma_wait<0>();
                            fence_fp32_fragment(s_acc);
                        }

                        // Keep online softmax statistics and probabilities in registers.
                        const bool need_mask = k_start + BN > lk ||
                                               k_start + BN - 1 > first_group_query + causal_offset;

                        float m0_blk = negative_infinity;
                        float m1_blk = negative_infinity;

                        if (need_mask) {
                            const int max_k0 = min(lk - 1, q_row0_abs + causal_offset);
                            const int max_k1 = min(lk - 1, q_row1_abs + causal_offset);
                            #pragma unroll
                            for (int c = 0; c < 8; ++c) {
                                const int col0 = k_start + c * 8 + col_pair;
                                const int col1 = col0 + 1;

                                float v00 = (col0 <= max_k0) ? (s_acc[4 * c + 0] * scale_log2) : negative_infinity;
                                float v01 = (col1 <= max_k0) ? (s_acc[4 * c + 1] * scale_log2) : negative_infinity;
                                float v10 = (col0 <= max_k1) ? (s_acc[4 * c + 2] * scale_log2) : negative_infinity;
                                float v11 = (col1 <= max_k1) ? (s_acc[4 * c + 3] * scale_log2) : negative_infinity;

                                s_acc[4 * c + 0] = v00;
                                s_acc[4 * c + 1] = v01;
                                s_acc[4 * c + 2] = v10;
                                s_acc[4 * c + 3] = v11;

                                m0_blk = fmaxf(m0_blk, fmaxf(v00, v01));
                                m1_blk = fmaxf(m1_blk, fmaxf(v10, v11));
                            }
                        } else {
                            #pragma unroll
                            for (int c = 0; c < 8; ++c) {
                                float v00 = s_acc[4 * c + 0] * scale_log2;
                                float v01 = s_acc[4 * c + 1] * scale_log2;
                                float v10 = s_acc[4 * c + 2] * scale_log2;
                                float v11 = s_acc[4 * c + 3] * scale_log2;

                                s_acc[4 * c + 0] = v00;
                                s_acc[4 * c + 1] = v01;
                                s_acc[4 * c + 2] = v10;
                                s_acc[4 * c + 3] = v11;

                                m0_blk = fmaxf(m0_blk, fmaxf(v00, v01));
                                m1_blk = fmaxf(m1_blk, fmaxf(v10, v11));
                            }
                        }

                        // 4-thread butterfly max reduction
                        m0_blk = fmaxf(m0_blk, __shfl_xor_sync(0xffffffffu, m0_blk, 1));
                        m0_blk = fmaxf(m0_blk, __shfl_xor_sync(0xffffffffu, m0_blk, 2));
                        m1_blk = fmaxf(m1_blk, __shfl_xor_sync(0xffffffffu, m1_blk, 1));
                        m1_blk = fmaxf(m1_blk, __shfl_xor_sync(0xffffffffu, m1_blk, 2));

                        m0_new = fmaxf(m0, m0_blk);
                        m1_new = fmaxf(m1, m1_blk);
                    }

                    float next_scores[32];
                    if constexpr (kScoreLookahead) {
                        // Current V and next K are older than the next V group.
                        // At the tail, drain the only remaining V before PV.
                        if (has_next) cp_async_wait<1>();
                        else cp_async_wait<0>();
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                        __syncthreads();
                        if (next_group_has_keys)
                            issue_qk<D_TILES, QueryRows>(smem_q_u32, shared_address(write_stage), next_scores);

                        // QK no longer reads this K half. Leave the current V
                        // alone until PV finishes and the CTA retires the tile.
                        const int future_kv = kv_idx + 2;
                        if (future_kv < num_kv_blocks) {
                            load_kv_stage<D_TILES, block_threads, true, false>(
                                read_stage, read_stage + KV_HALF_BYTES,
                                k, v, ks, lk, future_kv * BN, h_kv, hkv, tid);
                            cp_async_commit();
                        }
                    }

                    unsigned p_reg[16];
                    if (group_has_keys) {
                        const float alpha0 = exp2f(m0 - m0_new);
                        const float alpha1 = exp2f(m1 - m1_new);
                        if (__any_sync(0xffffffffu, alpha0 != 1.0f || alpha1 != 1.0f)) {
                            #pragma unroll
                            for (int dt = 0; dt < D_TILES; ++dt) {
                                #pragma unroll
                                for (int c = 0; c < 8; ++c) {
                                    o_acc[dt][4 * c + 0] *= alpha0;
                                    o_acc[dt][4 * c + 1] *= alpha0;
                                    o_acc[dt][4 * c + 2] *= alpha1;
                                    o_acc[dt][4 * c + 3] *= alpha1;
                                }
                            }
                        }

                        // Pack exp2(S - m_new) into the RS WGMMA A operand.
                        float l0_blk = 0.0f;
                        float l1_blk = 0.0f;

                        #pragma unroll
                        for (int ks_step = 0; ks_step < 4; ++ks_step) {
                            const int c0 = ks_step * 2;
                            const int c1 = c0 + 1;

                            float p00 = exp2f(s_acc[4 * c0 + 0] - m0_new);
                            float p01 = exp2f(s_acc[4 * c0 + 1] - m0_new);
                            float p10 = exp2f(s_acc[4 * c0 + 2] - m1_new);
                            float p11 = exp2f(s_acc[4 * c0 + 3] - m1_new);

                            float p02 = exp2f(s_acc[4 * c1 + 0] - m0_new);
                            float p03 = exp2f(s_acc[4 * c1 + 1] - m0_new);
                            float p12 = exp2f(s_acc[4 * c1 + 2] - m1_new);
                            float p13 = exp2f(s_acc[4 * c1 + 3] - m1_new);

                            l0_blk += (p00 + p01) + (p02 + p03);
                            l1_blk += (p10 + p11) + (p12 + p13);

                            __nv_bfloat162 a0 = __floats2bfloat162_rn(p00, p01);
                            __nv_bfloat162 a1 = __floats2bfloat162_rn(p10, p11);
                            __nv_bfloat162 a2 = __floats2bfloat162_rn(p02, p03);
                            __nv_bfloat162 a3 = __floats2bfloat162_rn(p12, p13);

                            p_reg[ks_step * 4 + 0] = *reinterpret_cast<unsigned*>(&a0);
                            p_reg[ks_step * 4 + 1] = *reinterpret_cast<unsigned*>(&a1);
                            p_reg[ks_step * 4 + 2] = *reinterpret_cast<unsigned*>(&a2);
                            p_reg[ks_step * 4 + 3] = *reinterpret_cast<unsigned*>(&a3);
                        }

                        l0_blk += __shfl_xor_sync(0xffffffffu, l0_blk, 1);
                        l0_blk += __shfl_xor_sync(0xffffffffu, l0_blk, 2);
                        l1_blk += __shfl_xor_sync(0xffffffffu, l1_blk, 1);
                        l1_blk += __shfl_xor_sync(0xffffffffu, l1_blk, 2);

                        l0 = l0 * alpha0 + l0_blk;
                        l1 = l1 * alpha1 + l1_blk;
                        m0 = m0_new;
                        m1 = m1_new;
                    }

                    if constexpr (SeparateReady)
                        wait_stage<ready_threads>(ready_barrier(s_read, 1, wg_id));

                    if (group_has_keys) {
                        const unsigned smem_v_u32 = shared_address(read_stage + KV_HALF_BYTES);
                        #pragma unroll
                        for (int dt = 0; dt < D_TILES; ++dt)
                            fence_fp32_fragment(o_acc[dt]);
                        #pragma unroll
                        for (int fragment = 0; fragment < 16; ++fragment)
                            asm volatile("" : "+r"(p_reg[fragment]) :: "memory");
                        // --- GEMM 2: O[64, D] += P_reg[64, 64] @ V_smem[64, D] (RS-mode WGMMA) ---
                        wgmma_fence();
                        #pragma unroll
                        for (int dt = 0; dt < D_TILES; ++dt) {
                            const unsigned v_dt_base = smem_v_u32 + static_cast<unsigned>(dt * BN * 128);
                            #pragma unroll
                            for (int ks_step = 0; ks_step < 4; ++ks_step) {
                                wgmma_m64n64k16_rs_transb(
                                    o_acc[dt],
                                    p_reg[ks_step * 4 + 0],
                                    p_reg[ks_step * 4 + 1],
                                    p_reg[ks_step * 4 + 2],
                                    p_reg[ks_step * 4 + 3],
                                    make_wgmma_desc_sw128(v_dt_base + ks_step * 2048u));
                            }
                        }
                        wgmma_commit();
                        wgmma_wait<0>();
                        #pragma unroll
                        for (int dt = 0; dt < D_TILES; ++dt)
                            fence_fp32_fragment(o_acc[dt]);
                        if (next_group_has_keys) {
                            // Keep the two fragments scalarizable; dynamic indexing
                            // of a combined score array could force local memory.
                            fence_fp32_fragment(next_scores);
                            #pragma unroll
                            for (int r = 0; r < 32; ++r)
                                s_acc[r] = next_scores[r];
                        }
                    }
                    if constexpr (dedicated_producer) {
                        if (kv_idx + 2 < num_kv_blocks)
                            arrive_stage<block_threads>(released_barrier(s_read));
                    } else {
                        __syncthreads();
                    }
                }

                if constexpr (!dedicated_producer)
                    cp_async_wait<0>();
            }

            // Step 3: Normalize & Write out [total_q, Hq, D] (BF16) and lse [Hq, total_q] (FP32)
            const int q0_local = q_start + row0_local;
            const int q1_local = q_start + row1_local;
            const float inv_l0 = 1.0f / l0;
            const float inv_l1 = 1.0f / l1;

            if (q0_local < lq) {
                const int g_q0 = qs + q0_local;
                const long long out_row0 = (static_cast<long long>(g_q0) * hq + h_q) * D;
                #pragma unroll
                for (int dt = 0; dt < D_TILES; ++dt) {
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        __nv_bfloat162 o2 = __floats2bfloat162_rn(
                            o_acc[dt][4 * c + 0] * inv_l0,
                            o_acc[dt][4 * c + 1] * inv_l0);
                        st_global_cs_u32(
                            out + out_row0 + dt * 64 + c * 8 + col_pair,
                            *reinterpret_cast<unsigned*>(&o2));
                    }
                }
                if (t_in_group == 0) {
                    lse[static_cast<long long>(h_q) * total_q + g_q0] = m0 * kLn2 + logf(l0);
                }
            }

            if (q1_local < lq) {
                const int g_q1 = qs + q1_local;
                const long long out_row1 = (static_cast<long long>(g_q1) * hq + h_q) * D;
                #pragma unroll
                for (int dt = 0; dt < D_TILES; ++dt) {
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        __nv_bfloat162 o2 = __floats2bfloat162_rn(
                            o_acc[dt][4 * c + 2] * inv_l1,
                            o_acc[dt][4 * c + 3] * inv_l1);
                        st_global_cs_u32(
                            out + out_row1 + dt * 64 + c * 8 + col_pair,
                            *reinterpret_cast<unsigned*>(&o2));
                    }
                }
                if (t_in_group == 0) {
                    lse[static_cast<long long>(h_q) * total_q + g_q1] = m1 * kLn2 + logf(l1);
                }
            }
        }

        __syncthreads();
    }
}

bool aligned_io(const Bf16* q, const Bf16* k, const Bf16* v,
                const Bf16* sink_key, const Bf16* out) {
    const auto inputs = reinterpret_cast<unsigned long long>(q) |
                        reinterpret_cast<unsigned long long>(k) |
                        reinterpret_cast<unsigned long long>(v) |
                        reinterpret_cast<unsigned long long>(sink_key);
    return (inputs & 15u) == 0 && (reinterpret_cast<unsigned long long>(out) & 3u) == 0;
}

template<int D_TILES, int NUM_KV_STAGES, int QueryRows, int ProducerWarps = 0,
         bool SeparateReady = false, bool EnableScoreLookahead = true>
bool try_launch(const Bf16* q, const Bf16* k, const Bf16* v, const Bf16* sink_key,
                const int* cu_seqlens_q, const int* cu_seqlens_k, Bf16* out, float* lse,
                int total_q, int hq, int hkv) {
    constexpr int shared_bytes = D_TILES * (QueryRows + NUM_KV_STAGES * 2 * BN) * 128 + 1024;
    constexpr int block_threads = kBlockThreads<QueryRows> + ProducerWarps * kWarpSize;
    struct LaunchConfig {
        int device = -1;
        int grid = 0;
    };
    static thread_local LaunchConfig config;

    int device;
    if (cudaGetDevice(&device) != cudaSuccess) return false;
    if (device != config.device) {
        config.device = device;
        config.grid = 0;
        int major, shared_limit, sm_count;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) == cudaSuccess &&
            major == 9 &&
            cudaDeviceGetAttribute(&shared_limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) == cudaSuccess &&
            shared_limit >= shared_bytes &&
            cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device) == cudaSuccess &&
            cudaFuncSetAttribute(
                long_attention<D_TILES, NUM_KV_STAGES, QueryRows, ProducerWarps,
                               SeparateReady, EnableScoreLookahead>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes) == cudaSuccess) {
            config.grid = sm_count;
        }
    }
    if (config.grid == 0) return false;

    long_attention<D_TILES, NUM_KV_STAGES, QueryRows, ProducerWarps, SeparateReady, EnableScoreLookahead>
        <<<config.grid, block_threads, shared_bytes>>>(
        q, k, v, sink_key, cu_seqlens_q, cu_seqlens_k, out, lse, total_q, hq, hkv);
    return true;
}

}  // namespace hopper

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

    if (batch == 1 && max_seqlen_q >= 2048 && max_seqlen_k >= 2048 &&
        (d == 128 || d == 256) && problem_b::hopper::aligned_io(q, k, v, sink_key, out)) {
        const bool launched = d == 128
            ? problem_b::hopper::try_launch<2, 3, 192>(q, k, v, sink_key, cu_seqlens_q, cu_seqlens_k,
                                                       out, lse, total_q, hq, hkv)
            : problem_b::hopper::try_launch<4, 2, 128, problem_b::hopper::kD256ProducerWarps,
                  (problem_b::hopper::kD256ProducerWarps > 0 && problem_b::hopper::kD256SplitReadiness),
                  problem_b::hopper::kD256CooperativeLookahead>(
                      q, k, v, sink_key, cu_seqlens_q, cu_seqlens_k, out, lse, total_q, hq, hkv);
        if (launched) return;
    }

    switch (d) {
        case 64:
            if (max_seqlen_q <= 256 && max_seqlen_k <= 256) {
                // Each CTA shares one KV head, so its query-head count must divide the GQA group.
                const int group_size = hq / hkv;
                if (group_size % 3 == 0) {
                    problem_b::launch_short_d64<3>(q, k, v, sink_key, cu_seqlens_q, cu_seqlens_k,
                                                    out, lse, batch, total_q, hq, hkv, max_seqlen_q);
                } else if (group_size % 2 == 0) {
                    problem_b::launch_short_d64<2>(q, k, v, sink_key, cu_seqlens_q, cu_seqlens_k,
                                                    out, lse, batch, total_q, hq, hkv, max_seqlen_q);
                } else {
                    problem_b::launch_short_d64<1>(q, k, v, sink_key, cu_seqlens_q, cu_seqlens_k,
                                                    out, lse, batch, total_q, hq, hkv, max_seqlen_q);
                }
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
