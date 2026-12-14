// Round evaluations and multilinear folds for masked native arithmetic
// and committed-inverse LogUp. The host binds the existing transcript.
#include "goldilocks.cuh"
#include <cuda_runtime.h>
#include <cstring>
#include <new>

namespace {
constexpr unsigned THREADS = 128;
constexpr unsigned CAP_BLOCKS = 512;
constexpr unsigned TRIALS = 10;
constexpr unsigned MAX_MASKS = 4;

enum Relation : unsigned { LINEAR, MUL, BYTE_INVERSE, INDEXED_INVERSE };

struct TrialParameters {
    gl2 offsets[TRIALS][MAX_MASKS];
    gl2 alpha;
    gl2 rho;
};
static_assert(sizeof(gl2) == 2 * sizeof(uint64_t), "interleaved extension coefficients");

struct State {
    size_t capacity;
    size_t length;
    unsigned columns;
    gl2* tables = nullptr;
    gl2* next = nullptr;
    gl2* partials = nullptr;
    gl2* result = nullptr;

    State(size_t size, unsigned column_count) : capacity(size), length(size), columns(column_count) {}

    ~State() {
        if (tables) cudaFree(tables);
        if (next) cudaFree(next);
        if (partials) cudaFree(partials);
        if (result) cudaFree(result);
    }
};

template<unsigned COLUMNS, Relation RELATION>
__global__ void round_partials(const gl2* tables, size_t capacity, unsigned half,
                               TrialParameters params, gl2* partials) {
    __shared__ gl2 sums[THREADS];
    const unsigned sample = blockIdx.y;
    const gl2 trial = {sample, 0};
    gl2 sum = gl2_zero();
    for (unsigned k = blockIdx.x * blockDim.x + threadIdx.x; k < half;
         k += gridDim.x * blockDim.x) {
        gl2 v[COLUMNS];
        #pragma unroll
        for (unsigned j = 0; j < COLUMNS; ++j) {
            const gl2* pair = tables + j * capacity + 2 * k;
            v[j] = gl2_add(pair[0], gl2_mul(trial, gl2_sub(pair[1], pair[0])));
        }
        constexpr unsigned MASKS = COLUMNS == 8 ? 4 : 2;
        #pragma unroll
        for (unsigned j = 0; j < MASKS; ++j) v[j] = gl2_add(v[j], params.offsets[sample][j]);
        gl2 value;
        if (RELATION == LINEAR) {
            value = gl2_sub(gl2_sub(gl2_sub(v[2], gl2_mul(v[4], v[0])),
                                              gl2_mul(v[5], v[1])), v[6]);
        } else if (RELATION == MUL) {
            value = gl2_sub(v[2], gl2_mul(v[0], v[1]));
        } else if (RELATION == BYTE_INVERSE) {
            value = gl2_sub(gl2_mul(gl2_sub(params.alpha, v[0]), v[1]), gl2{1, 0});
        } else {
            const gl2 pole = gl2_sub(gl2_sub(params.alpha, gl2_mul(params.rho, v[3])), v[0]);
            value = gl2_sub(gl2_mul(pole, v[1]), v[4]);
        }
        sum = gl2_add(sum, gl2_mul(v[COLUMNS == 8 ? 7 : 2], value));
    }
    sums[threadIdx.x] = sum;
    __syncthreads();
    for (unsigned width = THREADS / 2; width > 0; width >>= 1) {
        if (threadIdx.x < width) sums[threadIdx.x] = gl2_add(sums[threadIdx.x], sums[threadIdx.x + width]);
        __syncthreads();
    }
    if (threadIdx.x == 0) partials[sample * gridDim.x + blockIdx.x] = sums[0];
}

__global__ void reduce_trials(const gl2* partials, unsigned blocks, gl2* result) {
    __shared__ gl2 sums[THREADS];
    gl2 sum = gl2_zero();
    for (unsigned i = threadIdx.x; i < blocks; i += THREADS) {
        sum = gl2_add(sum, partials[blockIdx.x * blocks + i]);
    }
    sums[threadIdx.x] = sum;
    __syncthreads();
    for (unsigned width = THREADS / 2; width > 0; width >>= 1) {
        if (threadIdx.x < width) sums[threadIdx.x] = gl2_add(sums[threadIdx.x], sums[threadIdx.x + width]);
        __syncthreads();
    }
    if (threadIdx.x == 0) result[blockIdx.x] = sums[0];
}

__global__ void fold_tables(const gl2* source, gl2* dest, size_t capacity, unsigned half, gl2 r) {
    source += blockIdx.y * capacity;
    dest += blockIdx.y * capacity;
    for (unsigned k = blockIdx.x * blockDim.x + threadIdx.x; k < half;
         k += gridDim.x * blockDim.x) {
        dest[k] = gl2_add(source[2 * k], gl2_mul(r, gl2_sub(source[2 * k + 1], source[2 * k])));
    }
}

unsigned blocks_for(unsigned half) {
    const unsigned count = (half + THREADS - 1) / THREADS;
    return count < CAP_BLOCKS ? count : CAP_BLOCKS;
}
} // namespace

extern "C" void* zkml_gl2_native_sc_init(const uint64_t* words, size_t length, unsigned columns) {
    if (!words || length < 2 || length > (1u << 23) || (length & (length - 1))
        || (columns != 3 && columns != 5 && columns != 8)) return nullptr;
    auto* state = new (std::nothrow) State(length, columns);
    if (!state) return nullptr;
    const size_t bytes = sizeof(gl2) * length * columns;
    if (cudaMalloc(&state->tables, bytes) != cudaSuccess
        || cudaMalloc(&state->next, bytes) != cudaSuccess
        || cudaMalloc(&state->partials, sizeof(gl2) * TRIALS * CAP_BLOCKS) != cudaSuccess
        || cudaMalloc(&state->result, sizeof(gl2) * TRIALS) != cudaSuccess
        || cudaMemcpy(state->tables, words, bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        delete state;
        return nullptr;
    }
    return state;
}

extern "C" int zkml_gl2_native_sc_round(void* opaque, unsigned half, unsigned relation,
                                        const uint64_t* offsets, const uint64_t* challenges,
                                        uint64_t* output) {
    auto* state = static_cast<State*>(opaque);
    if (!state || !half || half * 2 != state->length || !offsets || !challenges || !output)
        return cudaErrorInvalidValue;
    const gl2 alpha{challenges[0], challenges[1]}, rho{challenges[2], challenges[3]};
    TrialParameters params{{}, alpha, rho};
    std::memcpy(params.offsets, offsets, sizeof(params.offsets));
    const unsigned blocks = blocks_for(half);
    const dim3 grid(blocks, TRIALS);
    switch (relation) {
        case LINEAR:
            if (state->columns != 8) return cudaErrorInvalidValue;
            round_partials<8, LINEAR><<<grid, THREADS>>>(state->tables, state->capacity,
                                                        half, params, state->partials);
            break;
        case MUL:
            if (state->columns != 8) return cudaErrorInvalidValue;
            round_partials<8, MUL><<<grid, THREADS>>>(state->tables, state->capacity,
                                                     half, params, state->partials);
            break;
        case BYTE_INVERSE:
            if (state->columns != 3) return cudaErrorInvalidValue;
            round_partials<3, BYTE_INVERSE><<<grid, THREADS>>>(state->tables, state->capacity,
                                                              half, params, state->partials);
            break;
        case INDEXED_INVERSE:
            if (state->columns != 5) return cudaErrorInvalidValue;
            round_partials<5, INDEXED_INVERSE><<<grid, THREADS>>>(state->tables, state->capacity,
                                                                 half, params, state->partials);
            break;
        default: return cudaErrorInvalidValue;
    }
    auto rc = cudaGetLastError();
    if (rc != cudaSuccess) return rc;
    reduce_trials<<<TRIALS, THREADS>>>(state->partials, blocks, state->result);
    rc = cudaGetLastError();
    if (rc != cudaSuccess) return rc;
    return cudaMemcpy(output, state->result, sizeof(gl2) * TRIALS, cudaMemcpyDeviceToHost);
}

extern "C" int zkml_gl2_native_sc_fold(void* opaque, unsigned half, uint64_t r0, uint64_t r1) {
    auto* state = static_cast<State*>(opaque);
    if (!state || !half || half * 2 != state->length) return cudaErrorInvalidValue;
    const dim3 grid(blocks_for(half), state->columns);
    fold_tables<<<grid, THREADS>>>(state->tables, state->next, state->capacity, half, gl2{r0, r1});
    const auto rc = cudaGetLastError();
    if (rc != cudaSuccess) return rc;
    auto* previous = state->tables;
    state->tables = state->next;
    state->next = previous;
    state->length = half;
    return cudaSuccess;
}

extern "C" int zkml_gl2_native_sc_final(void* opaque, uint64_t* output) {
    auto* state = static_cast<State*>(opaque);
    if (!state || state->length != 1 || !output) return cudaErrorInvalidValue;
    return cudaMemcpy2D(output, sizeof(gl2), state->tables, sizeof(gl2) * state->capacity,
                        sizeof(gl2), state->columns, cudaMemcpyDeviceToHost);
}

extern "C" void zkml_gl2_native_sc_free(void* opaque) {
    delete static_cast<State*>(opaque);
}
