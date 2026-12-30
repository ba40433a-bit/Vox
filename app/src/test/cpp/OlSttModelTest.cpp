#include "OlGruCtcModel.h"
#include "OlMathKernels.h"
#include "OlModelFormat.h"
#include "OlModelLoader.h"
#include "VoxAcousticFrontend.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <string>
#include <vector>

#ifdef VOX_STATIC_TEST_HARNESS
extern "C" int __android_log_print(int, const char*, const char*, ...) {
    return 0;
}
#endif

// Allocation counter hook for verifying zero heap allocations during frame/batch inference.
namespace {
std::atomic<bool> gTrackAllocs{false};
std::atomic<uint64_t> gAllocCount{0};
}  // namespace

void* operator new(std::size_t size) {
    if (gTrackAllocs.load(std::memory_order_relaxed)) {
        gAllocCount.fetch_add(1, std::memory_order_relaxed);
    }
    void* p = std::malloc(size == 0 ? 1 : size);
    if (!p) {
        throw std::bad_alloc();
    }
    return p;
}

void operator delete(void* ptr) noexcept {
    std::free(ptr);
}

void operator delete(void* ptr, std::size_t) noexcept {
    std::free(ptr);
}

namespace {

using vox::stt::OlArchitectureId;
using vox::stt::OlGruCtcModel;
using vox::stt::OlGruLimits;
using vox::stt::OlModelError;
using vox::stt::OlModelLoadResult;
using vox::stt::OlModelLoader;
using vox::stt::OlSttStatus;
using vox::stt::OlTensorDescriptor;
using vox::stt::OlWeightType;
using vox::stt::format::OlSectionType;
namespace math = vox::stt::math;

bool gLastTestSkipped = false;
std::string gLastSkipReason;

#define VOX_ASSERT_TRUE(cond)                                                          \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            std::fprintf(stderr, "ASSERTION FAILED (%s:%d): %s\n", __FILE__, __LINE__, \
                         #cond);                                                       \
            return false;                                                              \
        }                                                                              \
    } while (false)

#define VOX_ASSERT_EQ(a, b)                                                            \
    do {                                                                               \
        if (!((a) == (b))) {                                                           \
            std::fprintf(stderr, "ASSERT_EQ FAILED (%s:%d): %s != %s\n", __FILE__,     \
                         __LINE__, #a, #b);                                            \
            return false;                                                              \
        }                                                                              \
    } while (false)

#define VOX_ASSERT_NEAR(a, b, tol)                                                     \
    do {                                                                               \
        const double diff_ = std::abs(static_cast<double>(a) - static_cast<double>(b)); \
        if (!(diff_ <= static_cast<double>(tol))) {                                    \
            std::fprintf(stderr,                                                       \
                         "ASSERT_NEAR FAILED (%s:%d): |%g - %g| = %g > %g\n",         \
                         __FILE__, __LINE__, static_cast<double>(a),                   \
                         static_cast<double>(b), diff_, static_cast<double>(tol));     \
            return false;                                                              \
        }                                                                              \
    } while (false)

struct ScopedAllocGuard {
    ScopedAllocGuard() {
        gAllocCount.store(0, std::memory_order_seq_cst);
        gTrackAllocs.store(true, std::memory_order_seq_cst);
    }
    ~ScopedAllocGuard() {
        gTrackAllocs.store(false, std::memory_order_seq_cst);
    }
    uint64_t allocations() const {
        return gAllocCount.load(std::memory_order_seq_cst);
    }
};

void appendU16Le(std::vector<uint8_t>& buf, uint16_t v) {
    buf.push_back(static_cast<uint8_t>(v & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 8u) & 0xFFu));
}

void appendU32Le(std::vector<uint8_t>& buf, uint32_t v) {
    buf.push_back(static_cast<uint8_t>(v & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 8u) & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 16u) & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 24u) & 0xFFu));
}

void appendU64Le(std::vector<uint8_t>& buf, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        buf.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
    }
}

void appendF32Le(std::vector<uint8_t>& buf, float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(float));
    appendU32Le(buf, bits);
}

void appendBytes(std::vector<uint8_t>& buf, const std::string& s) {
    buf.insert(buf.end(), s.begin(), s.end());
}

void writeU32LeAt(std::vector<uint8_t>& buf, std::size_t off, uint32_t v) {
    buf[off + 0u] = static_cast<uint8_t>(v & 0xFFu);
    buf[off + 1u] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    buf[off + 2u] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
    buf[off + 3u] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
}

void writeU64LeAt(std::vector<uint8_t>& buf, std::size_t off, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        buf[off + static_cast<std::size_t>(i)] = static_cast<uint8_t>((v >> (i * 8)) & 0xFFu);
    }
}

// Synthetic test fixture helpers ONLY — NEVER trained speech models.
struct NamedTensorSpec {
    std::string name;
    uint32_t rank = 1u;
    uint32_t dim0 = 0u;
    uint32_t dim1 = 0u;
    std::vector<float> values;
};

struct SyntheticOlBundle {
    std::vector<uint8_t> containerBytes;
    std::vector<uint8_t> weightsBytes;
    OlModelLoadResult loadResult;
};

SyntheticOlBundle buildSyntheticGruBundle(
    uint32_t numLayers,
    uint32_t hiddenDim,
    uint32_t vocabSize,
    const std::vector<NamedTensorSpec>& tensors,
    uint32_t modelFlags = 0u,
    uint32_t inputDim = 40u,
    uint32_t normalizationMode = 2u
) {
    SyntheticOlBundle bundle;

    // 1. Serialize WEIGHTS_INDEX and WEIGHTS_DATA.
    std::vector<uint8_t> wIndex;
    appendU32Le(wIndex, vox::stt::format::kOlWeightsIndexPayloadVersionV1);
    appendU32Le(wIndex, static_cast<uint32_t>(tensors.size()));
    appendU32Le(wIndex, 0u);
    appendU32Le(wIndex, 0u);

    std::vector<uint8_t> wData;
    for (const auto& t : tensors) {
        const uint64_t dataOffset = static_cast<uint64_t>(wData.size());
        const uint64_t dataBytes = static_cast<uint64_t>(t.values.size()) * sizeof(float);
        for (float f : t.values) {
            appendF32Le(wData, f);
        }
        appendU32Le(wIndex, static_cast<uint32_t>(t.name.size()));
        appendU32Le(wIndex, static_cast<uint32_t>(OlWeightType::Float32));
        appendU32Le(wIndex, t.rank);
        appendU32Le(wIndex, 0u);
        appendU32Le(wIndex, t.dim0);
        appendU32Le(wIndex, t.rank == 2u ? t.dim1 : 0u);
        appendU32Le(wIndex, 0u);
        appendU32Le(wIndex, 0u);
        appendU64Le(wIndex, dataOffset);
        appendU64Le(wIndex, dataBytes);
        appendBytes(wIndex, t.name);
    }

    // 2. Build mandatory sections.
    struct Sec {
        uint32_t type = 0;
        uint32_t flags = 0;
        std::vector<uint8_t> payload;
    };
    std::vector<Sec> secs;

    // METADATA
    {
        const std::string name = "synthetic_gru_test";
        const std::string ver = "0.0.1-synthetic";
        const std::string owner = "OL-unit-test";
        const std::string desc = "Deterministic synthetic weights for unit tests only.";
        std::vector<uint8_t> p;
        appendU32Le(p, vox::stt::format::kOlMetadataPayloadVersionV1);
        appendU32Le(p, 0u);
        appendU32Le(p, static_cast<uint32_t>(name.size()));
        appendU32Le(p, static_cast<uint32_t>(ver.size()));
        appendU32Le(p, static_cast<uint32_t>(owner.size()));
        appendU32Le(p, static_cast<uint32_t>(desc.size()));
        appendBytes(p, name);
        appendBytes(p, ver);
        appendBytes(p, owner);
        appendBytes(p, desc);
        secs.push_back({static_cast<uint32_t>(OlSectionType::Metadata),
                        vox::stt::format::kOlSectionFlagRequired, std::move(p)});
    }
    // FRONTEND_CONFIG
    {
        std::vector<uint8_t> p;
        appendU32Le(p, vox::stt::format::kOlFrontendConfigPayloadVersionV1);
        appendU32Le(p, 16000u);
        appendU32Le(p, 1u);
        appendU32Le(p, 400u);
        appendU32Le(p, 160u);
        appendU32Le(p, 512u);
        appendU32Le(p, 40u);
        appendU32Le(p, normalizationMode);
        appendU32Le(p, 96000u);
        appendU32Le(p, 0u);
        secs.push_back({static_cast<uint32_t>(OlSectionType::FrontendConfig),
                        vox::stt::format::kOlSectionFlagRequired, std::move(p)});
    }
    // MODEL_CONFIG
    {
        std::vector<uint8_t> p;
        appendU32Le(p, vox::stt::format::kOlModelConfigPayloadVersionV1);
        appendU32Le(p, static_cast<uint32_t>(OlArchitectureId::OlCtcRnnV1));
        appendU32Le(p, static_cast<uint32_t>(OlWeightType::Float32));
        appendU32Le(p, inputDim);
        appendU32Le(p, hiddenDim);
        appendU32Le(p, numLayers);
        appendU32Le(p, vocabSize);
        appendU32Le(p, 0u);    // blankTokenId
        appendU32Le(p, 600u);  // maxSequenceFrames
        appendU32Le(p, 0u);
        secs.push_back({static_cast<uint32_t>(OlSectionType::ModelConfig),
                        vox::stt::format::kOlSectionFlagRequired, std::move(p)});
    }
    // VOCABULARY
    {
        std::vector<uint8_t> p;
        appendU32Le(p, vox::stt::format::kOlVocabPayloadVersionV1);
        appendU32Le(p, vox::stt::format::kOlVocabFlagUniqueTokens);
        appendU32Le(p, vocabSize);
        appendU32Le(p, 0u);
        appendU32Le(p, 0u);
        appendU32Le(p, 0u);
        for (uint32_t i = 0; i < vocabSize; ++i) {
            const std::string tok = (i == 0u) ? "<blank>" : ("t" + std::to_string(i));
            appendU32Le(p, i);
            appendU16Le(p, static_cast<uint16_t>(tok.size()));
            appendU16Le(p, 0u);
            appendBytes(p, tok);
        }
        secs.push_back({static_cast<uint32_t>(OlSectionType::Vocabulary),
                        vox::stt::format::kOlSectionFlagRequired, std::move(p)});
    }
    // LANGUAGE_CONFIG
    {
        std::vector<uint8_t> p;
        appendU32Le(p, vox::stt::format::kOlLanguageConfigPayloadVersionV1);
        appendU32Le(p, 1u);
        appendU32Le(p, 0u);
        appendU32Le(p, 0u);
        appendU16Le(p, 2u);
        appendU16Le(p, 0u);
        appendBytes(p, "en");
        secs.push_back({static_cast<uint32_t>(OlSectionType::LanguageConfig),
                        vox::stt::format::kOlSectionFlagRequired, std::move(p)});
    }

    secs.push_back({static_cast<uint32_t>(OlSectionType::WeightsIndex), 0u, std::move(wIndex)});
    secs.push_back({static_cast<uint32_t>(OlSectionType::WeightsData), 0u, wData});

    const uint64_t tableStart = vox::stt::format::kOlSectionTableOffset;
    const uint64_t tableBytes = static_cast<uint64_t>(secs.size()) * vox::stt::format::kOlSectionEntrySize;
    uint64_t cursor = 0u;
    vox::stt::format::checkedAlignUpU64(tableStart + tableBytes, vox::stt::format::kOlSectionAlignment, cursor);
    std::vector<uint64_t> offsets;
    for (const auto& s : secs) {
        offsets.push_back(cursor);
        uint64_t next = 0u;
        vox::stt::format::checkedAlignUpU64(cursor + s.payload.size(), vox::stt::format::kOlSectionAlignment, next);
        cursor = next;
    }

    std::vector<uint8_t> file(static_cast<std::size_t>(cursor), 0u);
    std::memcpy(file.data(), vox::stt::format::kOlMagic.data(), vox::stt::format::kOlMagic.size());
    writeU32LeAt(file, vox::stt::format::kHdrOffVersion, vox::stt::format::kOlFormatVersionV1);
    writeU32LeAt(file, vox::stt::format::kHdrOffHeaderSize, static_cast<uint32_t>(vox::stt::format::kOlFixedHeaderSize));
    writeU32LeAt(file, vox::stt::format::kHdrOffArchId, static_cast<uint32_t>(OlArchitectureId::OlCtcRnnV1));
    writeU32LeAt(file, vox::stt::format::kHdrOffModelFlags, modelFlags);
    writeU64LeAt(file, vox::stt::format::kHdrOffTotalFileSize, static_cast<uint64_t>(file.size()));
    writeU32LeAt(file, vox::stt::format::kHdrOffSectionCount, static_cast<uint32_t>(secs.size()));
    writeU32LeAt(file, vox::stt::format::kHdrOffSectionEntrySize, static_cast<uint32_t>(vox::stt::format::kOlSectionEntrySize));
    writeU64LeAt(file, vox::stt::format::kHdrOffSectionTableOffset, tableStart);
    writeU64LeAt(file, vox::stt::format::kHdrOffTimestamp, 1700000000ULL);

    for (std::size_t i = 0; i < secs.size(); ++i) {
        const std::size_t off = static_cast<std::size_t>(offsets[i]);
        if (!secs[i].payload.empty()) {
            std::memcpy(file.data() + off, secs[i].payload.data(), secs[i].payload.size());
        }
        const uint32_t crc = vox::stt::integrity::computeCrc32c(
            secs[i].payload.empty() ? nullptr : secs[i].payload.data(), secs[i].payload.size());
        const std::size_t ent = static_cast<std::size_t>(tableStart) + (i * 32u);
        writeU32LeAt(file, ent + vox::stt::format::kSecOffType, secs[i].type);
        writeU32LeAt(file, ent + vox::stt::format::kSecOffFlags, secs[i].flags);
        writeU64LeAt(file, ent + vox::stt::format::kSecOffOffset, offsets[i]);
        writeU64LeAt(file, ent + vox::stt::format::kSecOffSize, static_cast<uint64_t>(secs[i].payload.size()));
        writeU32LeAt(file, ent + vox::stt::format::kSecOffCrc32c, crc);
        writeU32LeAt(file, ent + vox::stt::format::kSecOffReserved, 0u);
    }

    const auto sha = vox::stt::integrity::computeSha256(
        file.data() + vox::stt::format::kOlHashStartOffset,
        file.size() - static_cast<std::size_t>(vox::stt::format::kOlHashStartOffset));
    std::memcpy(file.data() + vox::stt::format::kHdrOffSha256, sha.data(), sha.size());

    bundle.weightsBytes = std::move(wData);
    bundle.containerBytes = std::move(file);
    bundle.loadResult = OlModelLoader::loadFromBytes(bundle.containerBytes.data(), bundle.containerBytes.size());
    return bundle;
}

std::vector<NamedTensorSpec> makeCanonicalZeroOrScaledTensors(
    uint32_t numLayers,
    uint32_t hiddenDim,
    uint32_t vocabSize,
    float fillVal = 0.0f
) {
    std::vector<NamedTensorSpec> list;
    for (uint32_t l = 0; l < numLayers; ++l) {
        const uint32_t inDim = (l == 0u) ? 40u : hiddenDim;
        const uint32_t g = 3u * hiddenDim;
        list.push_back({OlGruCtcModel::layerWeightIhName(l), 2u, g, inDim,
                        std::vector<float>(static_cast<std::size_t>(g) * inDim, fillVal)});
        list.push_back({OlGruCtcModel::layerWeightHhName(l), 2u, g, hiddenDim,
                        std::vector<float>(static_cast<std::size_t>(g) * hiddenDim, fillVal)});
        list.push_back({OlGruCtcModel::layerBiasIhName(l), 1u, g, 0u,
                        std::vector<float>(g, fillVal)});
        list.push_back({OlGruCtcModel::layerBiasHhName(l), 1u, g, 0u,
                        std::vector<float>(g, fillVal)});
    }
    list.push_back({OlGruCtcModel::outputWeightName(), 2u, vocabSize, hiddenDim,
                    std::vector<float>(static_cast<std::size_t>(vocabSize) * hiddenDim, fillVal)});
    list.push_back({OlGruCtcModel::outputBiasName(), 1u, vocabSize, 0u,
                    std::vector<float>(vocabSize, fillVal)});
    return list;
}

// Independent double-precision reference GRU step matching the documented [z, r, n] equations.
void referenceGruStep(
    const float* x, std::size_t inDim,
    std::vector<double>& h, std::size_t H,
    const std::vector<float>& wIh,
    const std::vector<float>& wHh,
    const std::vector<float>& bIh,
    const std::vector<float>& bHh
) {
    auto sig = [](double v) {
        if (v >= 0.0) {
            return 1.0 / (1.0 + std::exp(-v));
        }
        const double e = std::exp(v);
        return e / (1.0 + e);
    };
    const std::size_t g = 3u * H;
    std::vector<double> gx(g, 0.0);
    std::vector<double> gh(g, 0.0);
    for (std::size_t r = 0; r < g; ++r) {
        double sx = bIh[r];
        for (std::size_t c = 0; c < inDim; ++c) {
            sx += static_cast<double>(wIh[r * inDim + c]) * static_cast<double>(x[c]);
        }
        gx[r] = sx;
        double sh = bHh[r];
        for (std::size_t c = 0; c < H; ++c) {
            sh += static_cast<double>(wHh[r * H + c]) * h[c];
        }
        gh[r] = sh;
    }
    std::vector<double> hNext(H, 0.0);
    for (std::size_t j = 0; j < H; ++j) {
        const double z = sig(gx[j] + gh[j]);
        const double r = sig(gx[H + j] + gh[H + j]);
        const double n = std::tanh(gx[2u * H + j] + r * gh[2u * H + j]);
        hNext[j] = (1.0 - z) * n + z * h[j];
    }
    h = std::move(hNext);
}

// --- 1. Numerical kernel tests ---
bool testMathKernels() {
    // matVecMul [2, 3] * [3] = [2]
    const float A[] = {1.0f, 2.0f, 3.0f, -4.0f, 0.5f, 2.0f};
    const float x[] = {2.0f, -1.0f, 4.0f};
    float y[2]{};
    VOX_ASSERT_EQ(math::matVecMul(A, 2u, 3u, x, 3u, y, 2u), math::OlMathStatus::Ok);
    VOX_ASSERT_NEAR(y[0], 12.0f, 1.0e-6);  // 2 - 2 + 12
    VOX_ASSERT_NEAR(y[1], -0.5f, 1.0e-6);  // -8 - 0.5 + 8

    // matMul [2, 3] * [3, 2] = [2, 2]
    const float B[] = {1.0f, 0.0f, 2.0f, -1.0f, -1.0f, 3.0f};
    float C[4]{};
    VOX_ASSERT_EQ(math::matMul(A, 2u, 3u, B, 3u, 2u, C, 2u, 2u), math::OlMathStatus::Ok);
    VOX_ASSERT_NEAR(C[0], 2.0f, 1.0e-6);   // 1+4-3
    VOX_ASSERT_NEAR(C[1], 7.0f, 1.0e-6);   // 0-2+9
    VOX_ASSERT_NEAR(C[2], -5.0f, 1.0e-6);  // -4+1-2
    VOX_ASSERT_NEAR(C[3], 5.5f, 1.0e-6);   // 0-0.5+6

    // biasAdd & elemMul (in-place and out-of-place)
    const float bias[] = {0.25f, -1.25f};
    VOX_ASSERT_EQ(math::biasAdd(y, bias, y, 2u), math::OlMathStatus::Ok);
    VOX_ASSERT_NEAR(y[0], 12.25f, 1.0e-6);
    VOX_ASSERT_NEAR(y[1], -1.75f, 1.0e-6);

    float prod[2]{};
    VOX_ASSERT_EQ(math::elemMul(y, bias, prod, 2u), math::OlMathStatus::Ok);
    VOX_ASSERT_NEAR(prod[0], 3.0625f, 1.0e-6);
    VOX_ASSERT_NEAR(prod[1], 2.1875f, 1.0e-6);

    // sigmoidStable & tanhStable stability
    VOX_ASSERT_NEAR(math::sigmoidStable(0.0f), 0.5f, 1.0e-6);
    VOX_ASSERT_NEAR(math::sigmoidStable(100.0f), 1.0f, 1.0e-6);
    VOX_ASSERT_NEAR(math::sigmoidStable(-100.0f), 0.0f, 1.0e-6);
    VOX_ASSERT_NEAR(math::sigmoidStable(std::numeric_limits<float>::infinity()), 1.0f, 1.0e-6);
    VOX_ASSERT_NEAR(math::sigmoidStable(-std::numeric_limits<float>::infinity()), 0.0f, 1.0e-6);
    VOX_ASSERT_TRUE(std::isnan(math::sigmoidStable(std::numeric_limits<float>::quiet_NaN())));

    VOX_ASSERT_NEAR(math::tanhStable(0.0f), 0.0f, 1.0e-6);
    VOX_ASSERT_NEAR(math::tanhStable(50.0f), 1.0f, 1.0e-6);
    VOX_ASSERT_NEAR(math::tanhStable(-50.0f), -1.0f, 1.0e-6);
    VOX_ASSERT_NEAR(math::tanhStable(std::numeric_limits<float>::infinity()), 1.0f, 1.0e-6);
    VOX_ASSERT_TRUE(std::isnan(math::tanhStable(std::numeric_limits<float>::quiet_NaN())));

    // NaN / Inf rejection
    const float badNan[] = {1.0f, std::numeric_limits<float>::quiet_NaN(), 2.0f};
    const float badInf[] = {1.0f, std::numeric_limits<float>::infinity(), 2.0f};
    VOX_ASSERT_TRUE(!math::allFinite(badNan, 3u));
    VOX_ASSERT_TRUE(!math::allFinite(badInf, 3u));
    VOX_ASSERT_EQ(math::matVecMul(A, 2u, 3u, badNan, 3u, y, 2u), math::OlMathStatus::NonFiniteValue);
    VOX_ASSERT_EQ(math::matVecMul(A, 2u, 3u, badInf, 3u, y, 2u), math::OlMathStatus::NonFiniteValue);
    VOX_ASSERT_EQ(math::vecAdd(badNan, x, prod, 2u), math::OlMathStatus::NonFiniteValue);
    VOX_ASSERT_EQ(math::elemMul(badInf, x, prod, 2u), math::OlMathStatus::NonFiniteValue);
    VOX_ASSERT_EQ(math::applySigmoid(badNan, prod, 2u), math::OlMathStatus::NonFiniteValue);
    VOX_ASSERT_EQ(math::applyTanh(badInf, prod, 2u), math::OlMathStatus::NonFiniteValue);

    // Dimension mismatch & aliasing rejection
    VOX_ASSERT_EQ(math::matVecMul(A, 2u, 3u, x, 2u, y, 2u), math::OlMathStatus::DimensionMismatch);
    VOX_ASSERT_EQ(math::matMul(A, 2u, 3u, B, 2u, 2u, C, 2u, 2u), math::OlMathStatus::DimensionMismatch);
    float aliasBuf[3] = {1.0f, 2.0f, 3.0f};
    VOX_ASSERT_EQ(math::matVecMul(A, 2u, 3u, aliasBuf, 3u, aliasBuf, 2u), math::OlMathStatus::InvalidArgument);

    // Overflow protection
    std::size_t ov = 0u;
    const std::size_t maxSz = std::numeric_limits<std::size_t>::max();
    VOX_ASSERT_TRUE(!math::checkedAddSize(maxSz, 1u, ov));
    VOX_ASSERT_TRUE(!math::checkedMulSize(maxSz, 2u, ov));
    const std::size_t hugeDims[2] = {maxSz, 2u};
    VOX_ASSERT_TRUE(!math::checkedTensorElements(hugeDims, 2u, ov));
    return true;
}

// --- 2. Hand-verified GRU gates, multi-frame sequence, reset, and determinism ---
bool testGruEquationsMultiFrameAndReset() {
    constexpr uint32_t kLayers = 2u;
    constexpr uint32_t kHidden = 2u;
    constexpr uint32_t kVocab = 3u;
    auto tensors = makeCanonicalZeroOrScaledTensors(kLayers, kHidden, kVocab, 0.0f);

    // Deterministic synthetic weights (not trained!) exercising z, r, n, and CTC projection.
    // Layer 0 (inDim=40, H=2, 3H=6)
    tensors[0].values[0 * 40 + 0] = 0.4f;    // z0
    tensors[0].values[1 * 40 + 1] = -0.3f;   // z1
    tensors[0].values[2 * 40 + 0] = 0.8f;    // r0
    tensors[0].values[3 * 40 + 1] = -0.5f;   // r1
    tensors[0].values[4 * 40 + 0] = 0.6f;    // n0
    tensors[0].values[5 * 40 + 1] = 0.9f;    // n1
    tensors[1].values = {
        0.2f, -0.1f,   // z0
        0.1f,  0.3f,   // z1
        -0.4f, 0.2f,   // r0
        0.3f, -0.2f,   // r1
        0.5f,  0.1f,   // n0
        -0.2f, 0.4f    // n1
    };
    tensors[2].values = {0.1f, -0.2f, 0.3f, 0.05f, -0.15f, 0.25f};
    tensors[3].values = {-0.05f, 0.1f, -0.2f, 0.15f, 0.3f, -0.1f};

    // Layer 1 (inDim=2, H=2, 3H=6)
    tensors[4].values = {
        0.3f, 0.2f,  -0.1f, 0.4f,
        0.5f, -0.3f,  0.2f, 0.6f,
        -0.2f, 0.7f,  0.4f, -0.5f
    };
    tensors[5].values = {
        0.15f, -0.25f, 0.2f, 0.1f,
        -0.3f, 0.2f,   0.1f, -0.1f,
        0.4f, -0.2f,  -0.15f, 0.35f
    };
    tensors[6].values = {0.0f, 0.1f, -0.1f, 0.2f, 0.05f, -0.05f};
    tensors[7].values = {0.05f, -0.05f, 0.1f, 0.0f, -0.1f, 0.15f};

    // CTC projection [3, 2] + bias [3]
    tensors[8].values = {1.0f, -0.5f, 0.25f, 0.75f, -0.8f, 0.6f};
    tensors[9].values = {0.1f, -0.2f, 0.3f};

    auto bundle = buildSyntheticGruBundle(kLayers, kHidden, kVocab, tensors,
                                          vox::stt::format::kOlModelFlagTrainedValidated);
    VOX_ASSERT_EQ(bundle.loadResult.status, OlSttStatus::StructurallyValid);

    OlGruCtcModel model;
    VOX_ASSERT_EQ(model.initialize(bundle.loadResult, bundle.weightsBytes.data(), bundle.weightsBytes.size()),
                  OlModelError::None);
    VOX_ASSERT_TRUE(model.isInitialized());
    VOX_ASSERT_EQ(model.inputDim(), 40u);
    VOX_ASSERT_EQ(model.hiddenDim(), kHidden);
    VOX_ASSERT_EQ(model.numLayers(), kLayers);
    VOX_ASSERT_EQ(model.vocabSize(), kVocab);
    VOX_ASSERT_EQ(model.blankTokenId(), 0u);
    // CRITICAL: TRAINED_VALIDATED flag must NEVER confer trust or production readiness!
    VOX_ASSERT_TRUE(!model.trustedOrAuthentic());
    VOX_ASSERT_TRUE(!model.productionReady());

    // Build 3 deterministic input frames (shape [3, 40]).
    std::vector<float> frames(3u * 40u, 0.0f);
    for (std::size_t t = 0; t < 3u; ++t) {
        frames[t * 40u + 0u] = 0.5f + static_cast<float>(t) * 0.25f;
        frames[t * 40u + 1u] = -0.4f + static_cast<float>(t) * 0.3f;
    }

    // Independent double-precision reference.
    std::vector<double> h0(kHidden, 0.0);
    std::vector<double> h1(kHidden, 0.0);
    std::vector<float> refLogits(3u * kVocab, 0.0f);
    for (std::size_t t = 0; t < 3u; ++t) {
        referenceGruStep(&frames[t * 40u], 40u, h0, kHidden,
                         tensors[0].values, tensors[1].values, tensors[2].values, tensors[3].values);
        const float h0f[2] = {static_cast<float>(h0[0]), static_cast<float>(h0[1])};
        referenceGruStep(h0f, kHidden, h1, kHidden,
                         tensors[4].values, tensors[5].values, tensors[6].values, tensors[7].values);
        for (std::size_t v = 0; v < kVocab; ++v) {
            double acc = tensors[9].values[v];
            for (std::size_t j = 0; j < kHidden; ++j) {
                acc += static_cast<double>(tensors[8].values[v * kHidden + j]) * h1[j];
            }
            refLogits[t * kVocab + v] = static_cast<float>(acc);
        }
    }

    // Frame-by-frame inference with zero heap allocations check.
    std::vector<float> stepLogits(3u * kVocab, 0.0f);
    {
        ScopedAllocGuard guard;
        for (std::size_t t = 0; t < 3u; ++t) {
            VOX_ASSERT_EQ(model.inferFrame(&frames[t * 40u], 40u,
                                           &stepLogits[t * kVocab], kVocab),
                          OlModelError::None);
        }
        VOX_ASSERT_EQ(guard.allocations(), 0ULL);
    }

    for (std::size_t i = 0; i < refLogits.size(); ++i) {
        VOX_ASSERT_NEAR(stepLogits[i], refLogits[i], 1.0e-5);
    }

    // Reset state and verify batch inference matches frame-by-frame bit-for-bit with 0 allocs.
    VOX_ASSERT_EQ(model.resetState(), OlModelError::None);
    std::vector<float> batchLogits(3u * kVocab, 0.0f);
    std::size_t processed = 0u;
    {
        ScopedAllocGuard guard;
        VOX_ASSERT_EQ(model.inferBatch(frames.data(), 3u, 40u,
                                       batchLogits.data(), batchLogits.size(), processed),
                      OlModelError::None);
        VOX_ASSERT_EQ(guard.allocations(), 0ULL);
    }
    VOX_ASSERT_EQ(processed, 3u);
    VOX_ASSERT_EQ(std::memcmp(stepLogits.data(), batchLogits.data(),
                              stepLogits.size() * sizeof(float)), 0);

    // Explicit update-gate saturation test (z near 1 preserves old state; z near 0 replaces).
    auto zKeepTensors = makeCanonicalZeroOrScaledTensors(1u, 1u, 1u, 0.0f);
    zKeepTensors[2].values = {+80.0f, 0.0f, +5.0f};  // z ~ 1, n ~ 1
    zKeepTensors[4].values = {1.0f};
    auto zKeepBundle = buildSyntheticGruBundle(1u, 1u, 1u, zKeepTensors);
    OlGruCtcModel zKeepModel;
    VOX_ASSERT_EQ(zKeepModel.initialize(zKeepBundle.loadResult, zKeepBundle.weightsBytes.data(),
                                        zKeepBundle.weightsBytes.size()),
                  OlModelError::None);
    std::vector<float> zeroIn(40u, 0.0f);
    float outKeep = 99.0f;
    VOX_ASSERT_EQ(zKeepModel.inferFrame(zeroIn.data(), 40u, &outKeep, 1u), OlModelError::None);
    VOX_ASSERT_NEAR(outKeep, 0.0f, 1.0e-6);  // z=1 retains h_prev=0 despite n=1

    // Explicit reset-gate test (r ~ 0 suppresses recurrent term gh_n).
    auto rTensors = makeCanonicalZeroOrScaledTensors(1u, 1u, 1u, 0.0f);
    rTensors[1].values = {0.0f, 0.0f, 10.0f};   // W_hh_n = 10
    rTensors[2].values = {-80.0f, -80.0f, 0.0f}; // z ~ 0, r ~ 0
    rTensors[3].values = {0.0f, 0.0f, 1.0f};     // b_hh_n = 1 (should be gated off by r=0!)
    rTensors[4].values = {1.0f};
    auto rBundle = buildSyntheticGruBundle(1u, 1u, 1u, rTensors);
    OlGruCtcModel rModel;
    VOX_ASSERT_EQ(rModel.initialize(rBundle.loadResult, rBundle.weightsBytes.data(),
                                    rBundle.weightsBytes.size()),
                  OlModelError::None);
    float outR = 99.0f;
    VOX_ASSERT_EQ(rModel.inferFrame(zeroIn.data(), 40u, &outR, 1u), OlModelError::None);
    VOX_ASSERT_NEAR(outR, 0.0f, 1.0e-6);  // tanh(0 + 0 * 1) = 0

    return true;
}

// --- 3. Validation, error handling, cancellation & lifecycle tests ---
bool testModelValidationAndErrors() {
    // Baseline architecture shape check (2 layers, H=128, input=40, vocab=4).
    {
        auto baseTensors = makeCanonicalZeroOrScaledTensors(2u, 128u, 4u, 0.0f);
        auto b = buildSyntheticGruBundle(2u, 128u, 4u, baseTensors);
        OlGruCtcModel m;
        VOX_ASSERT_EQ(m.initialize(b.loadResult, b.weightsBytes.data(), b.weightsBytes.size()),
                      OlModelError::None);
        VOX_ASSERT_EQ(m.hiddenDim(), 128u);
        VOX_ASSERT_EQ(m.numLayers(), 2u);
        VOX_ASSERT_TRUE(m.estimatedMemoryBytes() > 0ULL);
        VOX_ASSERT_TRUE(!m.productionReady());
        VOX_ASSERT_EQ(m.shutdown(), OlModelError::None);
        VOX_ASSERT_TRUE(!m.isInitialized());
    }

    // Missing tensor
    {
        auto t = makeCanonicalZeroOrScaledTensors(1u, 2u, 3u, 0.0f);
        t.pop_back();  // drop ctc_proj.bias
        auto b = buildSyntheticGruBundle(1u, 2u, 3u, t);
        OlGruCtcModel m;
        VOX_ASSERT_EQ(m.initialize(b.loadResult, b.weightsBytes.data(), b.weightsBytes.size()),
                      OlModelError::MissingTensor);
        VOX_ASSERT_EQ(m.shutdown(), OlModelError::None);
    }

    // Unexpected extra tensor
    {
        auto t = makeCanonicalZeroOrScaledTensors(1u, 2u, 3u, 0.0f);
        t.push_back({"extra.tensor", 1u, 2u, 0u, {0.0f, 0.0f}});
        auto b = buildSyntheticGruBundle(1u, 2u, 3u, t);
        OlGruCtcModel m;
        VOX_ASSERT_EQ(m.initialize(b.loadResult, b.weightsBytes.data(), b.weightsBytes.size()),
                      OlModelError::UnexpectedTensor);
    }

    // Incorrect tensor shape
    {
        auto t = makeCanonicalZeroOrScaledTensors(1u, 2u, 3u, 0.0f);
        t[5].dim0 = 2u;  // ctc_proj.bias expected 3
        t[5].values.resize(2u, 0.0f);
        auto b = buildSyntheticGruBundle(1u, 2u, 3u, t);
        OlGruCtcModel m;
        VOX_ASSERT_EQ(m.initialize(b.loadResult, b.weightsBytes.data(), b.weightsBytes.size()),
                      OlModelError::InvalidTensorShape);
    }

    // Duplicate tensor descriptor passed directly
    {
        auto t = makeCanonicalZeroOrScaledTensors(1u, 2u, 3u, 0.0f);
        auto b = buildSyntheticGruBundle(1u, 2u, 3u, t);
        b.loadResult.tensorDescriptors.push_back(b.loadResult.tensorDescriptors[0]);
        OlGruCtcModel m;
        VOX_ASSERT_EQ(m.initialize(b.loadResult, b.weightsBytes.data(), b.weightsBytes.size()),
                      OlModelError::DuplicateTensor);
    }

    // Invalid offset (out of bounds / misaligned)
    {
        auto t = makeCanonicalZeroOrScaledTensors(1u, 2u, 3u, 0.0f);
        auto b = buildSyntheticGruBundle(1u, 2u, 3u, t);
        b.loadResult.tensorDescriptors[0].dataOffset = 2u;  // misaligned
        OlGruCtcModel m;
        VOX_ASSERT_EQ(m.initialize(b.loadResult, b.weightsBytes.data(), b.weightsBytes.size()),
                      OlModelError::InvalidTensorOffset);
    }

    // NaN weight in raw weightsData buffer
    {
        auto t = makeCanonicalZeroOrScaledTensors(1u, 2u, 3u, 0.0f);
        auto b = buildSyntheticGruBundle(1u, 2u, 3u, t);
        const float nanVal = std::numeric_limits<float>::quiet_NaN();
        std::memcpy(b.weightsBytes.data(), &nanVal, sizeof(float));
        OlGruCtcModel m;
        VOX_ASSERT_EQ(m.initialize(b.loadResult, b.weightsBytes.data(), b.weightsBytes.size()),
                      OlModelError::NonFiniteValue);
    }

    // Unsupported weight type
    {
        auto t = makeCanonicalZeroOrScaledTensors(1u, 2u, 3u, 0.0f);
        auto b = buildSyntheticGruBundle(1u, 2u, 3u, t);
        b.loadResult.modelConfig.weightType = OlWeightType::Int8;
        OlGruCtcModel m;
        VOX_ASSERT_EQ(m.initialize(b.loadResult, b.weightsBytes.data(), b.weightsBytes.size()),
                      OlModelError::UnsupportedWeightType);
    }

    // Incorrect input/vocab dimensions & allocation limit violations
    {
        auto t = makeCanonicalZeroOrScaledTensors(1u, 2u, 3u, 0.0f);
        auto b = buildSyntheticGruBundle(1u, 2u, 3u, t);
        OlGruCtcModel m;
        OlGruLimits tight;
        tight.maxWeightsBytes = 16u;
        VOX_ASSERT_EQ(m.initialize(b.loadResult, b.weightsBytes.data(), b.weightsBytes.size(), tight),
                      OlModelError::AllocationLimitExceeded);

        auto bBadInput = b;
        bBadInput.loadResult.modelConfig.inputFeatureDim = 20u;
        VOX_ASSERT_EQ(m.initialize(bBadInput.loadResult, bBadInput.weightsBytes.data(),
                                   bBadInput.weightsBytes.size()),
                      OlModelError::DimensionMismatch);

        auto bBadVocab = b;
        bBadVocab.loadResult.modelConfig.vocabSize = 99u;
        VOX_ASSERT_EQ(m.initialize(bBadVocab.loadResult, bBadVocab.weightsBytes.data(),
                                   bBadVocab.weightsBytes.size()),
                      OlModelError::DimensionMismatch);
    }

    // Runtime guards: empty input, NaN feature, buffer too small, cancellation
    {
        auto t = makeCanonicalZeroOrScaledTensors(1u, 2u, 3u, 0.0f);
        auto b = buildSyntheticGruBundle(1u, 2u, 3u, t);
        OlGruCtcModel m;
        VOX_ASSERT_EQ(m.initialize(b.loadResult, b.weightsBytes.data(), b.weightsBytes.size()),
                      OlModelError::None);
        std::vector<float> f(40u, 0.1f);
        std::vector<float> out(3u, 0.0f);
        std::size_t processed = 99u;

        VOX_ASSERT_EQ(m.inferBatch(f.data(), 0u, 40u, out.data(), out.size(), processed),
                      OlModelError::EmptyInput);
        VOX_ASSERT_EQ(processed, 0u);
        VOX_ASSERT_EQ(m.inferFrame(f.data(), 40u, out.data(), 2u),
                      OlModelError::BufferTooSmall);

        f[10] = std::numeric_limits<float>::quiet_NaN();
        VOX_ASSERT_EQ(m.inferFrame(f.data(), 40u, out.data(), 3u),
                      OlModelError::NonFiniteValue);
        f[10] = 0.1f;

        std::atomic<bool> cancel{true};
        VOX_ASSERT_EQ(m.inferFrame(f.data(), 40u, out.data(), 3u, &cancel),
                      OlModelError::Cancelled);
        VOX_ASSERT_EQ(m.inferBatch(f.data(), 1u, 40u, out.data(), 3u, processed, &cancel),
                      OlModelError::Cancelled);
        VOX_ASSERT_EQ(processed, 0u);
    }

    return true;
}

// --- 4. Acoustic frontend contract integration check (zero frontend modifications) ---
bool testFrontendFeatureCompatibility() {
    vox::audio::VoxAcousticFrontend fe;
    vox::audio::VoxAcousticConfig feCfg;  // Canonical 16 kHz mono, 400/160/512, 40 Mel, StreamingCmvn
    VOX_ASSERT_EQ(fe.initialize(feCfg), vox::audio::VoxAcousticError::None);

    std::vector<int16_t> pcm(880u, 1000);  // produces 4 frames of 40-dim log-Mel
    std::vector<float> feats(4u * 40u, 0.0f);
    vox::audio::VoxAcousticProcessResult feRes{};
    VOX_ASSERT_EQ(fe.processPcm16(pcm.data(), pcm.size(), feats.data(), feats.size(), feRes),
                  vox::audio::VoxAcousticError::None);
    VOX_ASSERT_EQ(feRes.framesProduced, 4u);

    auto t = makeCanonicalZeroOrScaledTensors(2u, 4u, 5u, 0.01f);
    auto b = buildSyntheticGruBundle(2u, 4u, 5u, t);
    OlGruCtcModel model;
    VOX_ASSERT_EQ(model.initialize(b.loadResult, b.weightsBytes.data(), b.weightsBytes.size()),
                  OlModelError::None);

    std::vector<float> logits(4u * 5u, 0.0f);
    std::size_t processed = 0u;
    VOX_ASSERT_EQ(model.inferBatch(feats.data(), feRes.framesProduced,
                                   fe.getFeatureDimensions().numMelBins,
                                   logits.data(), logits.size(), processed),
                  OlModelError::None);
    VOX_ASSERT_EQ(processed, 4u);
    VOX_ASSERT_TRUE(math::allFinite(logits.data(), logits.size()));
    return true;
}

// --- Helper for deterministic non-trivial 2-layer GRU weights (synthetic only) ---
std::vector<NamedTensorSpec> makeNonTrivial2LayerGruTensors() {
    auto tensors = makeCanonicalZeroOrScaledTensors(2u, 2u, 3u, 0.0f);
    tensors[0].values[0 * 40 + 0] = 0.4f;
    tensors[0].values[1 * 40 + 1] = -0.3f;
    tensors[0].values[2 * 40 + 0] = 0.8f;
    tensors[0].values[3 * 40 + 1] = -0.5f;
    tensors[0].values[4 * 40 + 0] = 0.6f;
    tensors[0].values[5 * 40 + 1] = 0.9f;
    tensors[1].values = {
        0.2f, -0.1f,
        0.1f,  0.3f,
        -0.4f, 0.2f,
        0.3f, -0.2f,
        0.5f,  0.1f,
        -0.2f, 0.4f
    };
    tensors[2].values = {0.1f, -0.2f, 0.3f, 0.05f, -0.15f, 0.25f};
    tensors[3].values = {-0.05f, 0.1f, -0.2f, 0.15f, 0.3f, -0.1f};
    tensors[4].values = {
        0.3f, 0.2f,  -0.1f, 0.4f,
        0.5f, -0.3f,  0.2f, 0.6f,
        -0.2f, 0.7f,  0.4f, -0.5f
    };
    tensors[5].values = {
        0.15f, -0.25f, 0.2f, 0.1f,
        -0.3f, 0.2f,   0.1f, -0.1f,
        0.4f, -0.2f,  -0.15f, 0.35f
    };
    tensors[6].values = {0.0f, 0.1f, -0.1f, 0.2f, 0.05f, -0.05f};
    tensors[7].values = {0.05f, -0.05f, 0.1f, 0.0f, -0.1f, 0.15f};
    tensors[8].values = {1.0f, -0.5f, 0.25f, 0.75f, -0.8f, 0.6f};
    tensors[9].values = {0.1f, -0.2f, 0.3f};
    return tensors;
}

bool allFloatsZero(const std::vector<float>& values) {
    for (float v : values) {
        if (v != 0.0f) {
            return false;
        }
    }
    return true;
}

// --- 5. Pre-frame and pre-batch cancellation state safety ---
bool testCancellationStateSafety() {
    constexpr uint32_t kLayers = 2u;
    constexpr uint32_t kHidden = 2u;
    constexpr uint32_t kVocab = 3u;
    auto tensors = makeNonTrivial2LayerGruTensors();
    auto bundle = buildSyntheticGruBundle(kLayers, kHidden, kVocab, tensors);
    VOX_ASSERT_EQ(bundle.loadResult.status, OlSttStatus::StructurallyValid);

    OlGruCtcModel model;
    VOX_ASSERT_EQ(model.initialize(bundle.loadResult, bundle.weightsBytes.data(),
                                   bundle.weightsBytes.size()),
                  OlModelError::None);

    std::vector<float> frame0(40u, 0.0f);
    frame0[0] = 0.5f;
    frame0[1] = -0.4f;
    std::vector<float> frame1(40u, 0.0f);
    frame1[0] = 0.75f;
    frame1[1] = -0.1f;
    std::vector<float> frames(2u * 40u, 0.0f);
    std::copy(frame0.begin(), frame0.end(), frames.begin());
    std::copy(frame1.begin(), frame1.end(), frames.begin() + 40);

    // Capture fresh-state baseline for frame0 and confirm frame1 depends on recurrent state.
    std::vector<float> baseFrame0(kVocab, 0.0f);
    std::vector<float> baseFrame1(kVocab, 0.0f);
    VOX_ASSERT_EQ(model.inferFrame(frame0.data(), 40u, baseFrame0.data(), kVocab),
                  OlModelError::None);
    VOX_ASSERT_EQ(model.inferFrame(frame0.data(), 40u, baseFrame1.data(), kVocab),
                  OlModelError::None);
    VOX_ASSERT_TRUE(std::memcmp(baseFrame0.data(), baseFrame1.data(),
                                kVocab * sizeof(float)) != 0);

    // Pre-frame cancel resets hidden state, zeroes sentinel outLogits, and allocates 0 bytes.
    std::vector<float> out(kVocab, 77.0f);
    std::atomic<bool> cancelFlag{true};
    {
        ScopedAllocGuard guard;
        VOX_ASSERT_EQ(model.inferFrame(frame1.data(), 40u, out.data(), kVocab, &cancelFlag),
                      OlModelError::Cancelled);
        VOX_ASSERT_EQ(guard.allocations(), 0ULL);
    }
    VOX_ASSERT_TRUE(allFloatsZero(out));

    // Subsequent frame0 after cancel must match fresh-state baseFrame0 bit-for-bit.
    std::vector<float> recovered(kVocab, 0.0f);
    VOX_ASSERT_EQ(model.inferFrame(frame0.data(), 40u, recovered.data(), kVocab),
                  OlModelError::None);
    VOX_ASSERT_EQ(std::memcmp(recovered.data(), baseFrame0.data(),
                              kVocab * sizeof(float)), 0);

    // Pre-batch cancel resets state, zeroes entire output buffer, sets processed=0, 0 allocs.
    std::vector<float> batchOut(2u * kVocab, 77.0f);
    std::size_t processed = 99u;
    {
        ScopedAllocGuard guard;
        VOX_ASSERT_EQ(model.inferBatch(frames.data(), 2u, 40u, batchOut.data(),
                                       batchOut.size(), processed, &cancelFlag),
                      OlModelError::Cancelled);
        VOX_ASSERT_EQ(guard.allocations(), 0ULL);
    }
    VOX_ASSERT_EQ(processed, 0u);
    VOX_ASSERT_TRUE(allFloatsZero(batchOut));

    VOX_ASSERT_EQ(model.inferFrame(frame0.data(), 40u, recovered.data(), kVocab),
                  OlModelError::None);
    VOX_ASSERT_EQ(std::memcmp(recovered.data(), baseFrame0.data(),
                              kVocab * sizeof(float)), 0);
    return true;
}

// --- 6. Hook-driven mid-frame and between-frame cancellation state safety ---
bool testHookDrivenCancellationStateSafety() {
#if defined(VOX_STATIC_TEST_HARNESS)
    constexpr uint32_t kLayers = 2u;
    constexpr uint32_t kHidden = 2u;
    constexpr uint32_t kVocab = 3u;
    auto tensors = makeNonTrivial2LayerGruTensors();
    auto bundle = buildSyntheticGruBundle(kLayers, kHidden, kVocab, tensors);
    VOX_ASSERT_EQ(bundle.loadResult.status, OlSttStatus::StructurallyValid);

    OlGruCtcModel model;
    VOX_ASSERT_EQ(model.initialize(bundle.loadResult, bundle.weightsBytes.data(),
                                   bundle.weightsBytes.size()),
                  OlModelError::None);

    struct CancelHookCtx {
        std::atomic<bool>* flag = nullptr;
        std::size_t triggerFrame = 0u;
        uint32_t triggerLayer = 0u;
        bool triggered = false;
    };
    auto triggerHook = [](std::size_t frameIndex, uint32_t layerIndex, void* userData) {
        auto* ctx = static_cast<CancelHookCtx*>(userData);
        if (ctx != nullptr && ctx->flag != nullptr &&
            frameIndex == ctx->triggerFrame && layerIndex == ctx->triggerLayer) {
            ctx->triggered = true;
            ctx->flag->store(true, std::memory_order_release);
        }
    };

    std::vector<float> frame0(40u, 0.0f);
    frame0[0] = 0.5f;
    frame0[1] = -0.4f;
    std::vector<float> frame1(40u, 0.0f);
    frame1[0] = 0.75f;
    frame1[1] = -0.1f;
    std::vector<float> frames(2u * 40u, 0.0f);
    std::copy(frame0.begin(), frame0.end(), frames.begin());
    std::copy(frame1.begin(), frame1.end(), frames.begin() + 40);

    std::vector<float> baseFrame0(kVocab, 0.0f);
    VOX_ASSERT_EQ(model.inferFrame(frame0.data(), 40u, baseFrame0.data(), kVocab),
                  OlModelError::None);
    VOX_ASSERT_EQ(model.resetState(), OlModelError::None);

    // (a) Between-frame cancel in inferBatch (layerIndex == numLayers == 2).
    {
        std::atomic<bool> flag{false};
        CancelHookCtx ctx{&flag, 0u, kLayers, false};
        model.setPostStepHookForTesting(triggerHook, &ctx);

        std::vector<float> batchOut(2u * kVocab, 77.0f);
        std::size_t processed = 99u;
        {
            ScopedAllocGuard guard;
            VOX_ASSERT_EQ(model.inferBatch(frames.data(), 2u, 40u, batchOut.data(),
                                           batchOut.size(), processed, &flag),
                          OlModelError::Cancelled);
            VOX_ASSERT_EQ(guard.allocations(), 0ULL);
        }
        model.setPostStepHookForTesting(nullptr, nullptr);
        VOX_ASSERT_TRUE(ctx.triggered);
        VOX_ASSERT_EQ(processed, 0u);
        VOX_ASSERT_TRUE(allFloatsZero(batchOut));

        std::vector<float> rec(kVocab, 0.0f);
        VOX_ASSERT_EQ(model.inferFrame(frame0.data(), 40u, rec.data(), kVocab),
                      OlModelError::None);
        VOX_ASSERT_EQ(std::memcmp(rec.data(), baseFrame0.data(),
                                  kVocab * sizeof(float)), 0);
    }

    // (b) Mid-frame cancel after layer 0 (before layer 1).
    {
        std::atomic<bool> flag{false};
        CancelHookCtx ctx{&flag, 0u, 0u, false};
        model.setPostStepHookForTesting(triggerHook, &ctx);

        std::vector<float> out(kVocab, 77.0f);
        {
            ScopedAllocGuard guard;
            VOX_ASSERT_EQ(model.inferFrame(frame1.data(), 40u, out.data(), kVocab, &flag),
                          OlModelError::Cancelled);
            VOX_ASSERT_EQ(guard.allocations(), 0ULL);
        }
        model.setPostStepHookForTesting(nullptr, nullptr);
        VOX_ASSERT_TRUE(ctx.triggered);
        VOX_ASSERT_TRUE(allFloatsZero(out));

        std::vector<float> rec(kVocab, 0.0f);
        VOX_ASSERT_EQ(model.inferFrame(frame0.data(), 40u, rec.data(), kVocab),
                      OlModelError::None);
        VOX_ASSERT_EQ(std::memcmp(rec.data(), baseFrame0.data(),
                                  kVocab * sizeof(float)), 0);
    }

    // (c) Mid-frame cancel after layer 1 (before CTC projection).
    {
        std::atomic<bool> flag{false};
        CancelHookCtx ctx{&flag, 0u, 1u, false};
        model.setPostStepHookForTesting(triggerHook, &ctx);

        std::vector<float> out(kVocab, 77.0f);
        {
            ScopedAllocGuard guard;
            VOX_ASSERT_EQ(model.inferFrame(frame1.data(), 40u, out.data(), kVocab, &flag),
                          OlModelError::Cancelled);
            VOX_ASSERT_EQ(guard.allocations(), 0ULL);
        }
        model.setPostStepHookForTesting(nullptr, nullptr);
        VOX_ASSERT_TRUE(ctx.triggered);
        VOX_ASSERT_TRUE(allFloatsZero(out));

        std::vector<float> rec(kVocab, 0.0f);
        VOX_ASSERT_EQ(model.inferFrame(frame0.data(), 40u, rec.data(), kVocab),
                      OlModelError::None);
        VOX_ASSERT_EQ(std::memcmp(rec.data(), baseFrame0.data(),
                                  kVocab * sizeof(float)), 0);
    }
    return true;
#else
    gLastTestSkipped = true;
    gLastSkipReason = "VOX_STATIC_TEST_HARNESS not defined: mid-frame/between-frame hooks unavailable";
    return true;
#endif
}

// --- 7. NumericalError and NonFiniteValue cleanup and state recovery ---
bool testNumericalErrorAndNonFiniteStateRecovery() {
    constexpr uint32_t kLayers = 2u;
    constexpr uint32_t kHidden = 2u;
    constexpr uint32_t kVocab = 3u;

    std::vector<float> frame0(40u, 0.0f);
    frame0[0] = 0.5f;
    std::vector<float> frame1(40u, 0.0f);
    frame1[0] = 10.0f;
    std::vector<float> frames(2u * 40u, 0.0f);
    std::copy(frame0.begin(), frame0.end(), frames.begin());
    std::copy(frame1.begin(), frame1.end(), frames.begin() + 40);

    // Subtest A: Later GRU layer (layer 1) overflow after layer 0 commits.
    // Layer 0: h0 = 0.5*tanh(x0) + 0.5*h_prev -> frame0: ~0.23106, frame1: ~0.61553.
    // Layer 1: gx_n = 3.2e38 * (h0[0] + h0[1]) -> frame0: ~1.479e38 (finite),
    //          frame1: ~3.939e38 (> FLT_MAX -> NumericalError).
    {
        auto t = makeCanonicalZeroOrScaledTensors(kLayers, kHidden, kVocab, 0.0f);
        t[0].values[4 * 40 + 0] = 1.0f;
        t[0].values[5 * 40 + 0] = 1.0f;
        t[4].values[4 * 2 + 0] = 3.2e38f;
        t[4].values[4 * 2 + 1] = 3.2e38f;
        t[4].values[5 * 2 + 0] = 3.2e38f;
        t[4].values[5 * 2 + 1] = 3.2e38f;
        t[8].values = {1.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f};
        auto bundle = buildSyntheticGruBundle(kLayers, kHidden, kVocab, t);
        VOX_ASSERT_EQ(bundle.loadResult.status, OlSttStatus::StructurallyValid);

        OlGruCtcModel model;
        VOX_ASSERT_EQ(model.initialize(bundle.loadResult, bundle.weightsBytes.data(),
                                       bundle.weightsBytes.size()),
                      OlModelError::None);

        std::vector<float> initLogits(kVocab, 0.0f);
        VOX_ASSERT_EQ(model.inferFrame(frame0.data(), 40u, initLogits.data(), kVocab),
                      OlModelError::None);
        VOX_ASSERT_NEAR(initLogits[0], 0.5f, 1.0e-5);
        VOX_ASSERT_NEAR(initLogits[1], 0.5f, 1.0e-5);

        std::vector<float> failOut(kVocab, 77.0f);
        VOX_ASSERT_EQ(model.inferFrame(frame1.data(), 40u, failOut.data(), kVocab),
                      OlModelError::NumericalError);
        VOX_ASSERT_TRUE(allFloatsZero(failOut));

        std::vector<float> rec(kVocab, 0.0f);
        VOX_ASSERT_EQ(model.inferFrame(frame0.data(), 40u, rec.data(), kVocab),
                      OlModelError::None);
        VOX_ASSERT_EQ(std::memcmp(rec.data(), initLogits.data(),
                                  kVocab * sizeof(float)), 0);

        // Repeat via inferBatch to verify batch-level zeroing and processed=0.
        VOX_ASSERT_EQ(model.resetState(), OlModelError::None);
        std::vector<float> batchOut(2u * kVocab, 77.0f);
        std::size_t processed = 99u;
        VOX_ASSERT_EQ(model.inferBatch(frames.data(), 2u, 40u, batchOut.data(),
                                       batchOut.size(), processed),
                      OlModelError::NumericalError);
        VOX_ASSERT_EQ(processed, 0u);
        VOX_ASSERT_TRUE(allFloatsZero(batchOut));

        VOX_ASSERT_EQ(model.inferFrame(frame0.data(), 40u, rec.data(), kVocab),
                      OlModelError::None);
        VOX_ASSERT_EQ(std::memcmp(rec.data(), initLogits.data(),
                                  kVocab * sizeof(float)), 0);
    }

    // Subtest B: CTC projection overflow after both GRU layers commit.
    // Layer 1: h1 -> frame0: ~0.30001 (logits[0] ~1.920e38 finite),
    //          frame1: ~0.62571 (logits[0] ~4.004e38 > FLT_MAX -> NumericalError).
    {
        auto t = makeCanonicalZeroOrScaledTensors(kLayers, kHidden, kVocab, 0.0f);
        t[0].values[4 * 40 + 0] = 1.0f;
        t[0].values[5 * 40 + 0] = 1.0f;
        t[4].values[4 * 2 + 0] = 3.0f;
        t[4].values[5 * 2 + 1] = 3.0f;
        t[8].values = {3.2e38f, 3.2e38f, 1.0f, 0.0f, 0.0f, 1.0f};
        auto bundle = buildSyntheticGruBundle(kLayers, kHidden, kVocab, t);
        VOX_ASSERT_EQ(bundle.loadResult.status, OlSttStatus::StructurallyValid);

        OlGruCtcModel model;
        VOX_ASSERT_EQ(model.initialize(bundle.loadResult, bundle.weightsBytes.data(),
                                       bundle.weightsBytes.size()),
                      OlModelError::None);

        std::vector<float> initLogits(kVocab, 0.0f);
        VOX_ASSERT_EQ(model.inferFrame(frame0.data(), 40u, initLogits.data(), kVocab),
                      OlModelError::None);
        VOX_ASSERT_TRUE(math::allFinite(initLogits.data(), initLogits.size()));

        std::vector<float> failOut(kVocab, 77.0f);
        VOX_ASSERT_EQ(model.inferFrame(frame1.data(), 40u, failOut.data(), kVocab),
                      OlModelError::NumericalError);
        VOX_ASSERT_TRUE(allFloatsZero(failOut));

        std::vector<float> rec(kVocab, 0.0f);
        VOX_ASSERT_EQ(model.inferFrame(frame0.data(), 40u, rec.data(), kVocab),
                      OlModelError::None);
        VOX_ASSERT_EQ(std::memcmp(rec.data(), initLogits.data(),
                                  kVocab * sizeof(float)), 0);
    }

    // Subtest C: NonFiniteValue (NaN in inferFrame, +Inf in inferBatch) resets state and outputs.
    {
        auto t = makeNonTrivial2LayerGruTensors();
        auto bundle = buildSyntheticGruBundle(kLayers, kHidden, kVocab, t);
        OlGruCtcModel model;
        VOX_ASSERT_EQ(model.initialize(bundle.loadResult, bundle.weightsBytes.data(),
                                       bundle.weightsBytes.size()),
                      OlModelError::None);

        std::vector<float> baseFrame0(kVocab, 0.0f);
        VOX_ASSERT_EQ(model.inferFrame(frame0.data(), 40u, baseFrame0.data(), kVocab),
                      OlModelError::None);

        std::vector<float> nanFrame = frame1;
        nanFrame[5] = std::numeric_limits<float>::quiet_NaN();
        std::vector<float> out(kVocab, 77.0f);
        VOX_ASSERT_EQ(model.inferFrame(nanFrame.data(), 40u, out.data(), kVocab),
                      OlModelError::NonFiniteValue);
        VOX_ASSERT_TRUE(allFloatsZero(out));

        std::vector<float> rec(kVocab, 0.0f);
        VOX_ASSERT_EQ(model.inferFrame(frame0.data(), 40u, rec.data(), kVocab),
                      OlModelError::None);
        VOX_ASSERT_EQ(std::memcmp(rec.data(), baseFrame0.data(),
                                  kVocab * sizeof(float)), 0);

        std::vector<float> infFrames = frames;
        infFrames[40u + 0u] = std::numeric_limits<float>::infinity();
        std::vector<float> batchOut(2u * kVocab, 77.0f);
        std::size_t processed = 99u;
        VOX_ASSERT_EQ(model.inferBatch(infFrames.data(), 2u, 40u, batchOut.data(),
                                       batchOut.size(), processed),
                      OlModelError::NonFiniteValue);
        VOX_ASSERT_EQ(processed, 0u);
        VOX_ASSERT_TRUE(allFloatsZero(batchOut));

        VOX_ASSERT_EQ(model.inferFrame(frame0.data(), 40u, rec.data(), kVocab),
                      OlModelError::None);
        VOX_ASSERT_EQ(std::memcmp(rec.data(), baseFrame0.data(),
                                  kVocab * sizeof(float)), 0);
    }
    return true;
}

// --- 8. Strict frontend normalizationMode validation ---
bool testFrontendNormalizationValidation() {
    auto t = makeCanonicalZeroOrScaledTensors(1u, 2u, 3u, 0.0f);

    // Mode 2 (StreamingCmvn) succeeds.
    {
        auto b = buildSyntheticGruBundle(1u, 2u, 3u, t, 0u, 40u, 2u);
        VOX_ASSERT_EQ(b.loadResult.status, OlSttStatus::StructurallyValid);
        OlGruCtcModel m;
        VOX_ASSERT_EQ(m.initialize(b.loadResult, b.weightsBytes.data(), b.weightsBytes.size()),
                      OlModelError::None);
        VOX_ASSERT_TRUE(m.isInitialized());
    }
    // Modes 0 and 1 pass OlModelLoader but are rejected by OlGruCtcModel::initialize().
    for (uint32_t badMode : {0u, 1u}) {
        auto b = buildSyntheticGruBundle(1u, 2u, 3u, t, 0u, 40u, badMode);
        VOX_ASSERT_EQ(b.loadResult.status, OlSttStatus::StructurallyValid);
        OlGruCtcModel m;
        VOX_ASSERT_EQ(m.initialize(b.loadResult, b.weightsBytes.data(), b.weightsBytes.size()),
                      OlModelError::DimensionMismatch);
        VOX_ASSERT_TRUE(!m.isInitialized());
    }
    // Invalid mode 99 is rejected by OlModelLoader and also rejected if forged directly.
    {
        auto bBad = buildSyntheticGruBundle(1u, 2u, 3u, t, 0u, 40u, 99u);
        VOX_ASSERT_EQ(bBad.loadResult.error, vox::stt::OlSttError::InvalidFrontendConfig);

        auto bForged = buildSyntheticGruBundle(1u, 2u, 3u, t, 0u, 40u, 2u);
        VOX_ASSERT_EQ(bForged.loadResult.status, OlSttStatus::StructurallyValid);
        bForged.loadResult.frontendConfig.normalizationMode = 99u;
        OlGruCtcModel m;
        VOX_ASSERT_EQ(m.initialize(bForged.loadResult, bForged.weightsBytes.data(),
                                   bForged.weightsBytes.size()),
                      OlModelError::DimensionMismatch);
        VOX_ASSERT_TRUE(!m.isInitialized());
    }
    return true;
}

// --- 9. Nonzero h_prev gate behavior, oversized descriptor guard, post-shutdown guards ---
bool testNonZeroGateBehaviorAndPostShutdownGuards() {
    // Update-gate saturation (z ~ 1) preserves nonzero h_prev despite strong negative n.
    {
        auto t = makeCanonicalZeroOrScaledTensors(1u, 1u, 1u, 0.0f);
        t[0].values[0 * 40 + 1] = 80.0f;  // z gate driven by x[1]
        t[0].values[2 * 40 + 0] = 0.8f;   // n gate driven by x[0]
        t[4].values = {1.0f};
        auto b = buildSyntheticGruBundle(1u, 1u, 1u, t);
        OlGruCtcModel m;
        VOX_ASSERT_EQ(m.initialize(b.loadResult, b.weightsBytes.data(), b.weightsBytes.size()),
                      OlModelError::None);

        std::vector<float> f0(40u, 0.0f);
        f0[0] = 1.0f;
        float out0 = 0.0f;
        VOX_ASSERT_EQ(m.inferFrame(f0.data(), 40u, &out0, 1u), OlModelError::None);
        VOX_ASSERT_NEAR(out0, 0.332018f, 1.0e-5);

        std::vector<float> f1(40u, 0.0f);
        f1[0] = -10.0f;
        f1[1] = 1.0f;
        float out1 = 0.0f;
        VOX_ASSERT_EQ(m.inferFrame(f1.data(), 40u, &out1, 1u), OlModelError::None);
        VOX_ASSERT_NEAR(out1, out0, 1.0e-5);
    }

    // Reset-gate suppression (r ~ 0) suppresses strong recurrent gh_n from nonzero h_prev.
    {
        auto t = makeCanonicalZeroOrScaledTensors(1u, 1u, 1u, 0.0f);
        t[0].values[0 * 40 + 1] = -80.0f;  // z ~ 0 when x[1]=1
        t[0].values[1 * 40 + 1] = -80.0f;  // r ~ 0 when x[1]=1
        t[0].values[2 * 40 + 0] = 1.0f;    // n driven by x[0]
        t[1].values[2] = 20.0f;            // W_hh_n
        t[3].values[2] = 5.0f;             // b_hh_n
        t[4].values = {1.0f};
        auto b = buildSyntheticGruBundle(1u, 1u, 1u, t);
        OlGruCtcModel m;
        VOX_ASSERT_EQ(m.initialize(b.loadResult, b.weightsBytes.data(), b.weightsBytes.size()),
                      OlModelError::None);

        std::vector<float> f0(40u, 0.0f);
        f0[0] = 1.0f;
        float out0 = 0.0f;
        VOX_ASSERT_EQ(m.inferFrame(f0.data(), 40u, &out0, 1u), OlModelError::None);
        VOX_ASSERT_NEAR(out0, 0.499089f, 1.0e-5);

        std::vector<float> f1(40u, 0.0f);
        f1[1] = 1.0f;
        float out1 = 99.0f;
        VOX_ASSERT_EQ(m.inferFrame(f1.data(), 40u, &out1, 1u), OlModelError::None);
        VOX_ASSERT_NEAR(out1, 0.0f, 1.0e-5);
    }

    // Oversized forged tensorDescriptors (> kMaxTensorCount) rejected with UnexpectedTensor.
    {
        auto t = makeCanonicalZeroOrScaledTensors(1u, 2u, 3u, 0.0f);
        auto b = buildSyntheticGruBundle(1u, 2u, 3u, t);
        const std::size_t targetCount = static_cast<std::size_t>(vox::stt::kMaxTensorCount) + 50u;
        for (std::size_t i = b.loadResult.tensorDescriptors.size(); i < targetCount; ++i) {
            OlTensorDescriptor forged;
            forged.name = "forged.extra." + std::to_string(i);
            forged.weightType = OlWeightType::Float32;
            forged.rank = 1u;
            forged.dims = {1u, 0u, 0u, 0u};
            forged.dataOffset = 0u;
            forged.dataByteSize = 4u;
            b.loadResult.tensorDescriptors.push_back(std::move(forged));
        }
        OlGruCtcModel m;
        VOX_ASSERT_EQ(m.initialize(b.loadResult, b.weightsBytes.data(), b.weightsBytes.size()),
                      OlModelError::UnexpectedTensor);
        VOX_ASSERT_TRUE(!m.isInitialized());
    }

    // Post-shutdown guards.
    {
        auto t = makeCanonicalZeroOrScaledTensors(1u, 2u, 3u, 0.0f);
        auto b = buildSyntheticGruBundle(1u, 2u, 3u, t);
        OlGruCtcModel m;
        VOX_ASSERT_EQ(m.initialize(b.loadResult, b.weightsBytes.data(), b.weightsBytes.size()),
                      OlModelError::None);
        VOX_ASSERT_EQ(m.shutdown(), OlModelError::None);
        VOX_ASSERT_TRUE(!m.isInitialized());
        VOX_ASSERT_EQ(m.estimatedMemoryBytes(), 0ULL);

        std::vector<float> f(40u, 0.0f);
        std::vector<float> out(3u, 0.0f);
        std::size_t processed = 99u;
        VOX_ASSERT_EQ(m.resetState(), OlModelError::NotInitialized);
        VOX_ASSERT_EQ(m.inferFrame(f.data(), 40u, out.data(), out.size()),
                      OlModelError::NotInitialized);
        VOX_ASSERT_EQ(m.inferBatch(f.data(), 1u, 40u, out.data(), out.size(), processed),
                      OlModelError::NotInitialized);
        VOX_ASSERT_EQ(processed, 0u);
    }
    return true;
}

}  // namespace

int main() {
    struct TestCase {
        const char* name;
        bool (*fn)();
    };

    const TestCase cases[] = {
        {"testMathKernels", testMathKernels},
        {"testGruEquationsMultiFrameAndReset", testGruEquationsMultiFrameAndReset},
        {"testModelValidationAndErrors", testModelValidationAndErrors},
        {"testFrontendFeatureCompatibility", testFrontendFeatureCompatibility},
        {"testCancellationStateSafety", testCancellationStateSafety},
        {"testHookDrivenCancellationStateSafety", testHookDrivenCancellationStateSafety},
        {"testNumericalErrorAndNonFiniteStateRecovery", testNumericalErrorAndNonFiniteStateRecovery},
        {"testFrontendNormalizationValidation", testFrontendNormalizationValidation},
        {"testNonZeroGateBehaviorAndPostShutdownGuards", testNonZeroGateBehaviorAndPostShutdownGuards},
    };

    int passed = 0;
    int skipped = 0;
    const int total = static_cast<int>(sizeof(cases) / sizeof(cases[0]));
    for (const auto& c : cases) {
        gLastTestSkipped = false;
        gLastSkipReason.clear();
        std::printf("[RUN ] %s\n", c.name);
        if (!c.fn()) {
            std::fprintf(stderr, "[FAIL] %s\n", c.name);
            return 1;
        }
        if (gLastTestSkipped) {
            std::printf("[SKIP] %s (%s)\n", c.name, gLastSkipReason.c_str());
            ++skipped;
        } else {
            std::printf("[PASS] %s\n", c.name);
            ++passed;
        }
    }
    std::printf("\nOlSttModelTest summary: %d passed, %d skipped, %d total.\n",
                passed, skipped, total);
    return 0;
}
