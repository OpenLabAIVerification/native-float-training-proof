// One thread per round of the generic Goldilocks extension-field sumcheck.
// The verifier derives the ordered transcript challenges on the host.
#include "goldilocks.cuh"
#include <cuda_runtime.h>
#include <cstddef>

namespace {

struct VerificationResult {
    gl2 terminal;
    unsigned int rejected;
};

__device__ gl2 interpolate(
    const gl2* evaluations,
    gl2 point,
    const uint64_t* inverse_denominators,
    uint32_t width
) {
    gl2 result = gl2_zero();
    for (uint32_t i = 0; i < width; ++i) {
        gl2 numerator = {1, 0};
        for (uint32_t j = 0; j < width; ++j) {
            if (i != j) {
                numerator = gl2_mul(numerator, gl2_sub(point, gl2{j, 0}));
            }
        }
        const gl2 term = gl2_mul(evaluations[i], numerator);
        result = gl2_add(result, gl2_scale_base(term, inverse_denominators[i]));
    }
    return result;
}

__device__ gl2 cube_sum(const gl2* evaluations, uint32_t width) {
    return gl2_add(evaluations[0], evaluations[width == 1 ? 0 : 1]);
}

__device__ bool equal(gl2 left, gl2 right) {
    return left.c0 == right.c0 && left.c1 == right.c1;
}

__global__ void verify_rounds(
    const gl2* rounds,
    const gl2* points,
    const uint64_t* inverse_denominators,
    uint32_t variables,
    uint32_t width,
    gl2 sum,
    VerificationResult* result
) {
    const uint32_t round = threadIdx.x;
    if (round >= variables) {
        return;
    }
    const gl2* evaluations = rounds + round * width;
    if (round == 0 && !equal(cube_sum(evaluations, width), sum)) {
        atomicOr(&result->rejected, 1);
    }
    const gl2 at_point = interpolate(evaluations, points[round], inverse_denominators, width);
    if (round + 1 == variables) {
        result->terminal = at_point;
    } else if (!equal(at_point, cube_sum(evaluations + width, width))) {
        atomicOr(&result->rejected, 1);
    }
}

} // namespace

extern "C" int zkml_gl2_native_verify_rounds(
    const uint64_t* rounds,
    const uint64_t* points,
    const uint64_t* inverse_denominators,
    size_t variables,
    size_t width,
    const uint64_t* sum,
    uint64_t* output
) {
    constexpr size_t max_variables = 64;
    constexpr size_t max_width = 10;
    if (!rounds || !points || !inverse_denominators || !sum || !output ||
        variables == 0 || variables > max_variables || width == 0 || width > max_width) {
        return -1;
    }

    const size_t rounds_words = 2 * variables * width;
    const size_t point_words = 2 * variables;
    const size_t input_bytes = sizeof(uint64_t) * (rounds_words + point_words + width);
    uint64_t* inputs = nullptr;
    VerificationResult* device_result = nullptr;
    VerificationResult result{};
    cudaError_t status = cudaMalloc(&inputs, input_bytes);

    if (status == cudaSuccess) {
        status = cudaMalloc(reinterpret_cast<void**>(&device_result), sizeof(VerificationResult));
    }
    if (status == cudaSuccess) {
        status = cudaMemset(device_result, 0, sizeof(VerificationResult));
    }
    if (status == cudaSuccess) {
        status = cudaMemcpy(inputs, rounds, sizeof(uint64_t) * rounds_words, cudaMemcpyHostToDevice);
    }
    if (status == cudaSuccess) {
        status = cudaMemcpy(inputs + rounds_words, points, sizeof(uint64_t) * point_words, cudaMemcpyHostToDevice);
    }
    if (status == cudaSuccess) {
        status = cudaMemcpy(
            inputs + rounds_words + point_words,
            inverse_denominators,
            sizeof(uint64_t) * width,
            cudaMemcpyHostToDevice
        );
    }
    if (status == cudaSuccess) {
        verify_rounds<<<1, max_variables>>>(
            reinterpret_cast<const gl2*>(inputs),
            reinterpret_cast<const gl2*>(inputs + rounds_words),
            inputs + rounds_words + point_words,
            static_cast<uint32_t>(variables),
            static_cast<uint32_t>(width),
            gl2{sum[0], sum[1]},
            device_result
        );
        status = cudaGetLastError();
    }
    if (status == cudaSuccess) {
        status = cudaMemcpy(&result, device_result, sizeof(result), cudaMemcpyDeviceToHost);
    }
    if (device_result) {
        const cudaError_t cleanup = cudaFree(device_result);
        if (status == cudaSuccess) {
            status = cleanup;
        }
    }
    if (inputs) {
        const cudaError_t cleanup = cudaFree(inputs);
        if (status == cudaSuccess) {
            status = cleanup;
        }
    }
    if (status != cudaSuccess) {
        return static_cast<int>(status);
    }
    if (result.rejected) {
        return -2;
    }
    output[0] = result.terminal.c0;
    output[1] = result.terminal.c1;
    return 0;
}
