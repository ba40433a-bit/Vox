#include "OlMathKernels.h"

#include <cmath>
#include <cstdint>
#include <limits>

namespace vox::stt::math {

namespace {

constexpr float kSigmoidClampLimit = 88.0f;
constexpr float kTanhClampLimit = 20.0f;

bool rangesOverlap(const float* a, std::size_t aLen, const float* b, std::size_t bLen) noexcept {
    if (a == nullptr || b == nullptr || aLen == 0u || bLen == 0u) {
        return false;
    }
    const std::uintptr_t aStart = reinterpret_cast<std::uintptr_t>(a);
    const std::uintptr_t bStart = reinterpret_cast<std::uintptr_t>(b);
    const std::uintptr_t aBytes = static_cast<std::uintptr_t>(aLen) * sizeof(float);
    const std::uintptr_t bBytes = static_cast<std::uintptr_t>(bLen) * sizeof(float);
    if (aStart <= bStart) {
        return (bStart - aStart) < aBytes;
    }
    return (aStart - bStart) < bBytes;
}

}  // namespace

bool checkedAddSize(std::size_t a, std::size_t b, std::size_t& out) noexcept {
    if (a > std::numeric_limits<std::size_t>::max() - b) {
        return false;
    }
    out = a + b;
    return true;
}

bool checkedMulSize(std::size_t a, std::size_t b, std::size_t& out) noexcept {
    if (a != 0u && b > std::numeric_limits<std::size_t>::max() / a) {
        return false;
    }
    out = a * b;
    return true;
}

bool checkedTensorElements(
    const std::size_t* dims,
    std::size_t rank,
    std::size_t& outElements
) noexcept {
    if (dims == nullptr || rank == 0u) {
        return false;
    }
    std::size_t total = 1u;
    for (std::size_t i = 0; i < rank; ++i) {
        if (dims[i] == 0u) {
            return false;
        }
        if (!checkedMulSize(total, dims[i], total)) {
            return false;
        }
    }
    outElements = total;
    return true;
}

bool allFinite(const float* data, std::size_t count) noexcept {
    if (count == 0u) {
        return true;
    }
    if (data == nullptr) {
        return false;
    }
    for (std::size_t i = 0; i < count; ++i) {
        if (!std::isfinite(data[i])) {
            return false;
        }
    }
    return true;
}

float sigmoidStable(float x) noexcept {
    if (std::isnan(x)) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    if (x >= kSigmoidClampLimit) {
        return 1.0f;
    }
    if (x <= -kSigmoidClampLimit) {
        return 0.0f;
    }
    if (x >= 0.0f) {
        return 1.0f / (1.0f + std::exp(-x));
    }
    const float ex = std::exp(x);
    return ex / (1.0f + ex);
}

float tanhStable(float x) noexcept {
    if (std::isnan(x)) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    if (x >= kTanhClampLimit) {
        return 1.0f;
    }
    if (x <= -kTanhClampLimit) {
        return -1.0f;
    }
    return std::tanh(x);
}

OlMathStatus matVecMul(
    const float* matrix,
    std::size_t rows,
    std::size_t cols,
    const float* vec,
    std::size_t vecLen,
    float* out,
    std::size_t outLen,
    bool validateInputs
) noexcept {
    if (matrix == nullptr || vec == nullptr || out == nullptr) {
        return OlMathStatus::InvalidArgument;
    }
    if (rows == 0u || cols == 0u) {
        return OlMathStatus::InvalidArgument;
    }
    if (cols != vecLen || rows != outLen) {
        return OlMathStatus::DimensionMismatch;
    }

    std::size_t matElements = 0u;
    if (!checkedMulSize(rows, cols, matElements)) {
        return OlMathStatus::IntegerOverflow;
    }
    std::size_t matBytesCheck = 0u;
    if (!checkedMulSize(matElements, sizeof(float), matBytesCheck)) {
        return OlMathStatus::IntegerOverflow;
    }
    (void)matBytesCheck;

    if (rangesOverlap(out, outLen, matrix, matElements) ||
        rangesOverlap(out, outLen, vec, vecLen)) {
        return OlMathStatus::InvalidArgument;
    }

    if (validateInputs) {
        if (!allFinite(matrix, matElements) || !allFinite(vec, vecLen)) {
            return OlMathStatus::NonFiniteValue;
        }
    }

    for (std::size_t r = 0; r < rows; ++r) {
        const std::size_t rowBase = r * cols;
        double acc = 0.0;
        for (std::size_t c = 0; c < cols; ++c) {
            acc += static_cast<double>(matrix[rowBase + c]) * static_cast<double>(vec[c]);
        }
        const float val = static_cast<float>(acc);
        if (!std::isfinite(val)) {
            return OlMathStatus::NonFiniteValue;
        }
        out[r] = val;
    }
    return OlMathStatus::Ok;
}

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
    bool validateInputs
) noexcept {
    if (lhs == nullptr || rhs == nullptr || out == nullptr) {
        return OlMathStatus::InvalidArgument;
    }
    if (lhsRows == 0u || lhsCols == 0u || rhsRows == 0u || rhsCols == 0u) {
        return OlMathStatus::InvalidArgument;
    }
    if (lhsCols != rhsRows || outRows != lhsRows || outCols != rhsCols) {
        return OlMathStatus::DimensionMismatch;
    }

    std::size_t lhsElements = 0u;
    std::size_t rhsElements = 0u;
    std::size_t outElements = 0u;
    if (!checkedMulSize(lhsRows, lhsCols, lhsElements) ||
        !checkedMulSize(rhsRows, rhsCols, rhsElements) ||
        !checkedMulSize(outRows, outCols, outElements)) {
        return OlMathStatus::IntegerOverflow;
    }
    std::size_t byteCheck = 0u;
    if (!checkedMulSize(lhsElements, sizeof(float), byteCheck) ||
        !checkedMulSize(rhsElements, sizeof(float), byteCheck) ||
        !checkedMulSize(outElements, sizeof(float), byteCheck)) {
        return OlMathStatus::IntegerOverflow;
    }
    (void)byteCheck;

    if (rangesOverlap(out, outElements, lhs, lhsElements) ||
        rangesOverlap(out, outElements, rhs, rhsElements)) {
        return OlMathStatus::InvalidArgument;
    }

    if (validateInputs) {
        if (!allFinite(lhs, lhsElements) || !allFinite(rhs, rhsElements)) {
            return OlMathStatus::NonFiniteValue;
        }
    }

    for (std::size_t r = 0; r < lhsRows; ++r) {
        const std::size_t lhsRowBase = r * lhsCols;
        const std::size_t outRowBase = r * rhsCols;
        for (std::size_t c = 0; c < rhsCols; ++c) {
            double acc = 0.0;
            for (std::size_t k = 0; k < lhsCols; ++k) {
                acc += static_cast<double>(lhs[lhsRowBase + k]) *
                       static_cast<double>(rhs[k * rhsCols + c]);
            }
            const float val = static_cast<float>(acc);
            if (!std::isfinite(val)) {
                return OlMathStatus::NonFiniteValue;
            }
            out[outRowBase + c] = val;
        }
    }
    return OlMathStatus::Ok;
}

OlMathStatus vecAdd(
    const float* a,
    const float* b,
    float* out,
    std::size_t count,
    bool validateInputs
) noexcept {
    if (count == 0u) {
        return OlMathStatus::Ok;
    }
    if (a == nullptr || b == nullptr || out == nullptr) {
        return OlMathStatus::InvalidArgument;
    }
    if (validateInputs && (!allFinite(a, count) || !allFinite(b, count))) {
        return OlMathStatus::NonFiniteValue;
    }
    for (std::size_t i = 0; i < count; ++i) {
        const float val = a[i] + b[i];
        if (!std::isfinite(val)) {
            return OlMathStatus::NonFiniteValue;
        }
        out[i] = val;
    }
    return OlMathStatus::Ok;
}

OlMathStatus biasAdd(
    const float* input,
    const float* bias,
    float* out,
    std::size_t count,
    bool validateInputs
) noexcept {
    return vecAdd(input, bias, out, count, validateInputs);
}

OlMathStatus elemMul(
    const float* a,
    const float* b,
    float* out,
    std::size_t count,
    bool validateInputs
) noexcept {
    if (count == 0u) {
        return OlMathStatus::Ok;
    }
    if (a == nullptr || b == nullptr || out == nullptr) {
        return OlMathStatus::InvalidArgument;
    }
    if (validateInputs && (!allFinite(a, count) || !allFinite(b, count))) {
        return OlMathStatus::NonFiniteValue;
    }
    for (std::size_t i = 0; i < count; ++i) {
        const float val = a[i] * b[i];
        if (!std::isfinite(val)) {
            return OlMathStatus::NonFiniteValue;
        }
        out[i] = val;
    }
    return OlMathStatus::Ok;
}

OlMathStatus applySigmoid(const float* input, float* out, std::size_t count) noexcept {
    if (count == 0u) {
        return OlMathStatus::Ok;
    }
    if (input == nullptr || out == nullptr) {
        return OlMathStatus::InvalidArgument;
    }
    if (!allFinite(input, count)) {
        return OlMathStatus::NonFiniteValue;
    }
    for (std::size_t i = 0; i < count; ++i) {
        const float val = sigmoidStable(input[i]);
        if (!std::isfinite(val)) {
            return OlMathStatus::NonFiniteValue;
        }
        out[i] = val;
    }
    return OlMathStatus::Ok;
}

OlMathStatus applyTanh(const float* input, float* out, std::size_t count) noexcept {
    if (count == 0u) {
        return OlMathStatus::Ok;
    }
    if (input == nullptr || out == nullptr) {
        return OlMathStatus::InvalidArgument;
    }
    if (!allFinite(input, count)) {
        return OlMathStatus::NonFiniteValue;
    }
    for (std::size_t i = 0; i < count; ++i) {
        const float val = tanhStable(input[i]);
        if (!std::isfinite(val)) {
            return OlMathStatus::NonFiniteValue;
        }
        out[i] = val;
    }
    return OlMathStatus::Ok;
}

}  // namespace vox::stt::math
