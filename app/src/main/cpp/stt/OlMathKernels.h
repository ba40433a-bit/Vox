#ifndef VOX_OL_MATH_KERNELS_H
#define VOX_OL_MATH_KERNELS_H

#include <cstddef>
#include <cstdint>

namespace vox::stt::math {

enum class OlMathStatus : int32_t {
    Ok = 0,
    InvalidArgument = 1,
    DimensionMismatch = 2,
    IntegerOverflow = 3,
    NonFiniteValue = 4
};

inline const char* mathStatusToString(OlMathStatus status) noexcept {
    switch (status) {
        case OlMathStatus::Ok:
            return "OK";
        case OlMathStatus::InvalidArgument:
            return "INVALID_ARGUMENT";
        case OlMathStatus::DimensionMismatch:
            return "DIMENSION_MISMATCH";
        case OlMathStatus::IntegerOverflow:
            return "INTEGER_OVERFLOW";
        case OlMathStatus::NonFiniteValue:
            return "NON_FINITE_VALUE";
    }
    return "INVALID_ARGUMENT";
}

/**
 * Deterministic, OL-owned FP32 numerical kernels for Phase 5C.
 *
 * Design notes:
 *  - Pure C++17 with zero external numerical libraries (no BLAS/Eigen/TFLite/ONNX).
 *  - No speculative SIMD in Phase 5C; correctness and reproducibility take priority.
 *  - Dot products accumulate in IEEE-754 double to reduce FP32 catastrophic cancellation
 *    and improve reproducibility across 32-bit and 64-bit Android targets, then cast
 *    back to float and verify finiteness.
 *  - Known limitation: scalar loops are not yet benchmarked or tuned for device latency.
 */

bool checkedAddSize(std::size_t a, std::size_t b, std::size_t& out) noexcept;
bool checkedMulSize(std::size_t a, std::size_t b, std::size_t& out) noexcept;
bool checkedTensorElements(
    const std::size_t* dims,
    std::size_t rank,
    std::size_t& outElements
) noexcept;

/** Returns true iff count == 0 or every element in [data, data + count) is finite. */
bool allFinite(const float* data, std::size_t count) noexcept;

/**
 * Numerically stable logistic sigmoid.
 *  - Returns quiet NaN for NaN inputs so callers never silently hide corruption.
 *  - Clamps finite magnitudes >= 88.0f (and +/-Inf) to 1.0f / 0.0f without exp overflow.
 */
float sigmoidStable(float x) noexcept;

/**
 * Numerically stable hyperbolic tangent.
 *  - Returns quiet NaN for NaN inputs so callers never silently hide corruption.
 *  - Clamps finite magnitudes >= 20.0f (and +/-Inf) to 1.0f / -1.0f.
 */
float tanhStable(float x) noexcept;

/**
 * Row-major matrix-vector multiply: out[rows] = matrix[rows, cols] * vec[cols].
 * Rejects aliasing between [out] and [matrix]/[vec].
 */
OlMathStatus matVecMul(
    const float* matrix,
    std::size_t rows,
    std::size_t cols,
    const float* vec,
    std::size_t vecLen,
    float* out,
    std::size_t outLen,
    bool validateInputs = true
) noexcept;

/**
 * Row-major matrix multiply: out[lhsRows, rhsCols] = lhs[lhsRows, lhsCols] * rhs[rhsRows, rhsCols].
 * Rejects aliasing between [out] and [lhs]/[rhs].
 */
OlMathStatus matMul(
    const float* lhs,
    std::size_t lhsRows,
    std::size_t lhsCols,
    const float* rhs,
    std::size_t rhsRows,
    std::size_t rhsCols,
    float* out,
    std::size_t outRows,
    std::size_t outCols,
    bool validateInputs = true
) noexcept;

/** Element-wise vector addition: out[i] = a[i] + b[i]. Supports in-place aliasing. */
OlMathStatus vecAdd(
    const float* a,
    const float* b,
    float* out,
    std::size_t count,
    bool validateInputs = true
) noexcept;

/** Bias addition: out[i] = input[i] + bias[i]. Supports in-place (out == input). */
OlMathStatus biasAdd(
    const float* input,
    const float* bias,
    float* out,
    std::size_t count,
    bool validateInputs = true
) noexcept;

/** Element-wise multiplication: out[i] = a[i] * b[i]. Supports in-place aliasing. */
OlMathStatus elemMul(
    const float* a,
    const float* b,
    float* out,
    std::size_t count,
    bool validateInputs = true
) noexcept;

/** Vectorized stable sigmoid over [count] elements. Supports in-place (out == input). */
OlMathStatus applySigmoid(
    const float* input,
    float* out,
    std::size_t count
) noexcept;

/** Vectorized stable tanh over [count] elements. Supports in-place (out == input). */
OlMathStatus applyTanh(
    const float* input,
    float* out,
    std::size_t count
) noexcept;

}  // namespace vox::stt::math

#endif  // VOX_OL_MATH_KERNELS_H
