#include "OlGruCtcTrainer.h"

#include "OlCtcDecoder.h"
#include "VoxAcousticFrontend.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>

namespace vox::trainer {

namespace {

constexpr double kNegInf = -1.0e30;
constexpr double kPi = 3.14159265358979323846;
constexpr char kCkptMagic[8] = {'O', 'L', 'C', 'K', 'P', 'T', '1', '\0'};
constexpr uint32_t kCkptVersion = 1u;

inline float sigmoidF(float x) noexcept {
    if (x >= 0.0f) {
        const float z = std::exp(-x);
        return 1.0f / (1.0f + z);
    }
    const float z = std::exp(x);
    return z / (1.0f + z);
}

inline double logAddExp(double a, double b) noexcept {
    if (a <= kNegInf * 0.5) return b;
    if (b <= kNegInf * 0.5) return a;
    if (a > b) return a + std::log1p(std::exp(b - a));
    return b + std::log1p(std::exp(a - b));
}

template <typename T>
std::size_t levenshteinDistance(const std::vector<T>& a, const std::vector<T>& b) {
    const std::size_t n = a.size();
    const std::size_t m = b.size();
    std::vector<std::size_t> prev(m + 1u), cur(m + 1u);
    std::iota(prev.begin(), prev.end(), 0u);
    for (std::size_t i = 1u; i <= n; ++i) {
        cur[0] = i;
        for (std::size_t j = 1u; j <= m; ++j) {
            const std::size_t cost = (a[i - 1u] == b[j - 1u]) ? 0u : 1u;
            cur[j] = std::min({prev[j] + 1u, cur[j - 1u] + 1u, prev[j - 1u] + cost});
        }
        prev.swap(cur);
    }
    return prev[m];
}

std::vector<std::string> splitWords(const std::string& text) {
    std::vector<std::string> words;
    std::istringstream iss(text);
    std::string w;
    while (iss >> w) {
        words.push_back(std::move(w));
    }
    return words;
}

void writeVecF32(std::ostream& os, const std::vector<float>& v) {
    const uint64_t n = static_cast<uint64_t>(v.size());
    os.write(reinterpret_cast<const char*>(&n), sizeof(n));
    if (n > 0u) {
        os.write(reinterpret_cast<const char*>(v.data()),
                 static_cast<std::streamsize>(n * sizeof(float)));
    }
}

bool readVecF32(std::istream& is, std::vector<float>& v, std::size_t expected) {
    uint64_t n = 0u;
    if (!is.read(reinterpret_cast<char*>(&n), sizeof(n)) || n != expected) {
        return false;
    }
    v.resize(expected);
    if (expected > 0u) {
        return static_cast<bool>(is.read(reinterpret_cast<char*>(v.data()),
                                         static_cast<std::streamsize>(expected * sizeof(float))));
    }
    return true;
}

bool allFiniteVec(const std::vector<float>& v) noexcept {
    for (float x : v) {
        if (!std::isfinite(x)) return false;
    }
    return true;
}

}  // namespace

bool extractFeaturesForDataset(
    const DatasetValidationReport& dataset,
    const BuiltVocabulary& vocab,
    const WavValidationOptions& wavOptions,
    uint32_t maxFramesPerUtterance,
    std::vector<PreparedUtteranceFeatures>& outPrepared,
    std::string& outError
) {
    outPrepared.clear();
    if (!dataset.valid || !vocab.ok) {
        outError = "Dataset or vocabulary is not valid.";
        return false;
    }

    vox::audio::VoxAcousticConfig feCfg;
    feCfg.sampleRateHz = vox::stt::kExpectedSampleRateHz;
    feCfg.channels = vox::stt::kExpectedChannels;
    feCfg.frameSamples = vox::stt::kDefaultFrontendFrameSamples;
    feCfg.hopSamples = vox::stt::kDefaultFrontendHopSamples;
    feCfg.fftSize = vox::stt::kDefaultFrontendFftSize;
    feCfg.numMelBins = vox::stt::kDefaultNumMelBins;
    feCfg.normalizationMode = vox::audio::VoxNormalizationMode::StreamingCmvn;

    vox::audio::VoxAcousticFrontend frontend;
    if (frontend.initialize(feCfg) != vox::audio::VoxAcousticError::None) {
        outError = "Failed initializing VoxAcousticFrontend.";
        return false;
    }

    std::vector<float> feScratch(static_cast<std::size_t>(maxFramesPerUtterance) *
                                 vox::stt::kDefaultNumMelBins);

    for (const auto& utt : dataset.utterances) {
        if (frontend.reset() != vox::audio::VoxAcousticError::None) {
            outError = "Failed resetting VoxAcousticFrontend.";
            return false;
        }
        WavReadResult wav = readAndValidateWavPcm16(utt.wavPath, wavOptions);
        if (!wav.ok) {
            outError = "WAV re-read failed for " + utt.uttId + ": " + wav.error;
            return false;
        }
        vox::audio::VoxAcousticProcessResult feRes{};
        const auto feErr = frontend.processPcm16(
            wav.samples.data(),
            wav.samples.size(),
            feScratch.data(),
            feScratch.size(),
            feRes
        );
        if (feErr != vox::audio::VoxAcousticError::None || !feRes.hasFiniteOutputs ||
            feRes.framesProduced == 0u || feRes.framesProduced > maxFramesPerUtterance) {
            outError = "Feature extraction failed or exceeded maxFrames for " + utt.uttId;
            return false;
        }

        std::vector<uint32_t> targets;
        std::string unknownTok;
        if (!encodeTranscriptToTokenIds(utt.normalizedTranscript, vocab, targets, &unknownTok)) {
            if (utt.split == DatasetSplit::Train) {
                outError = "Unknown token in train utterance " + utt.uttId + ": " + unknownTok;
                return false;
            }
            // Skip eval utterances only if explicitly flagged; fail closed so metrics aren't biased.
            outError = "OOV token in eval utterance " + utt.uttId + ": " + unknownTok;
            return false;
        }

        // Check CTC minimum length feasibility: T >= U + num_consecutive_repeats.
        std::size_t minFrames = targets.size();
        for (std::size_t i = 1u; i < targets.size(); ++i) {
            if (targets[i] == targets[i - 1u]) {
                ++minFrames;
            }
        }
        if (feRes.framesProduced < minFrames) {
            outError = "Utterance too short for CTC alignment (" + utt.uttId + "): frames=" +
                       std::to_string(feRes.framesProduced) + " < min=" + std::to_string(minFrames);
            return false;
        }

        PreparedUtteranceFeatures prep;
        prep.uttId = utt.uttId;
        prep.speakerId = utt.speakerId;
        prep.split = utt.split;
        prep.languageTag = utt.languageTag;
        prep.normalizedTranscript = utt.normalizedTranscript;
        prep.targetTokenIds = std::move(targets);
        prep.frameCount = static_cast<uint32_t>(feRes.framesProduced);
        prep.features.assign(feScratch.begin(), feScratch.begin() + static_cast<std::ptrdiff_t>(feRes.floatsWritten));
        outPrepared.push_back(std::move(prep));
    }

    (void)frontend.shutdown();
    return true;
}

bool OlGruCtcTrainer::initialize(
    const TrainingHyperparams& hyperparams,
    uint32_t vocabSize,
    uint32_t blankTokenId,
    std::string& outError
) {
    if (hyperparams.hiddenDim == 0u || hyperparams.hiddenDim > vox::stt::kMaxGruHiddenDim ||
        hyperparams.numLayers == 0u || hyperparams.numLayers > vox::stt::kMaxGruNumLayers ||
        vocabSize == 0u || vocabSize > vox::stt::kMaxGruVocabSize ||
        blankTokenId >= vocabSize ||
        !std::isfinite(hyperparams.learningRate) || hyperparams.learningRate <= 0.0f) {
        outError = "Invalid training hyperparameters or vocabulary size.";
        return false;
    }

    hp_ = hyperparams;
    meta_ = TrainerCheckpointMeta{};
    meta_.seed = hp_.seed;

    params_ = OlGruCtcModelParams{};
    params_.inputDim = vox::stt::kDefaultNumMelBins;
    params_.hiddenDim = hp_.hiddenDim;
    params_.numLayers = hp_.numLayers;
    params_.vocabSize = vocabSize;
    params_.blankTokenId = blankTokenId;
    params_.maxSequenceFrames = hp_.maxFramesPerUtterance;
    params_.layers.resize(hp_.numLayers);
    layerAdam_.resize(hp_.numLayers);

    std::mt19937_64 rng(hp_.seed);
    const uint32_t H = params_.hiddenDim;
    const uint32_t g3 = 3u * H;

    for (uint32_t l = 0u; l < params_.numLayers; ++l) {
        const uint32_t inDim = (l == 0u) ? params_.inputDim : H;
        auto& lw = params_.layers[l];
        lw.inputDim = inDim;
        const float stdIh = std::sqrt(2.0f / static_cast<float>(inDim + H));
        const float stdHh = std::sqrt(2.0f / static_cast<float>(H + H));
        std::normal_distribution<float> distIh(0.0f, stdIh);
        std::normal_distribution<float> distHh(0.0f, stdHh);

        lw.weightIh.resize(static_cast<std::size_t>(g3) * inDim);
        lw.weightHh.resize(static_cast<std::size_t>(g3) * H);
        lw.biasIh.assign(g3, 0.0f);
        lw.biasHh.assign(g3, 0.0f);
        for (float& w : lw.weightIh) w = distIh(rng);
        for (float& w : lw.weightHh) w = distHh(rng);

        auto& la = layerAdam_[l];
        la.mWih.assign(lw.weightIh.size(), 0.0f);
        la.vWih.assign(lw.weightIh.size(), 0.0f);
        la.mWhh.assign(lw.weightHh.size(), 0.0f);
        la.vWhh.assign(lw.weightHh.size(), 0.0f);
        la.mBih.assign(lw.biasIh.size(), 0.0f);
        la.vBih.assign(lw.biasIh.size(), 0.0f);
        la.mBhh.assign(lw.biasHh.size(), 0.0f);
        la.vBhh.assign(lw.biasHh.size(), 0.0f);
    }

    const float stdCtc = std::sqrt(2.0f / static_cast<float>(H + vocabSize));
    std::normal_distribution<float> distCtc(0.0f, stdCtc);
    params_.ctcWeight.resize(static_cast<std::size_t>(vocabSize) * H);
    params_.ctcBias.assign(vocabSize, 0.0f);
    for (float& w : params_.ctcWeight) w = distCtc(rng);

    mCtcW_.assign(params_.ctcWeight.size(), 0.0f);
    vCtcW_.assign(params_.ctcWeight.size(), 0.0f);
    mCtcB_.assign(params_.ctcBias.size(), 0.0f);
    vCtcB_.assign(params_.ctcBias.size(), 0.0f);
    return true;
}

void OlGruCtcTrainer::forwardSequence(
    const float* features,
    std::size_t frameCount,
    ForwardCache& cache
) const {
    const std::size_t L = params_.numLayers;
    const std::size_t H = params_.hiddenDim;
    const std::size_t g3 = 3u * H;
    const std::size_t V = params_.vocabSize;

    cache.layerInputs.assign(L, {});
    cache.layerHidden.assign(L, std::vector<float>(frameCount * H, 0.0f));
    cache.layerGx.assign(L, std::vector<float>(frameCount * g3, 0.0f));
    cache.layerGh.assign(L, std::vector<float>(frameCount * g3, 0.0f));
    cache.layerZ.assign(L, std::vector<float>(frameCount * H, 0.0f));
    cache.layerR.assign(L, std::vector<float>(frameCount * H, 0.0f));
    cache.layerN.assign(L, std::vector<float>(frameCount * H, 0.0f));
    cache.logits.assign(frameCount * V, 0.0f);

    for (std::size_t l = 0u; l < L; ++l) {
        const auto& lw = params_.layers[l];
        const std::size_t inDim = lw.inputDim;
        const float* seqIn = (l == 0u) ? features : cache.layerHidden[l - 1u].data();
        cache.layerInputs[l].assign(seqIn, seqIn + (frameCount * inDim));

        std::vector<float> hPrev(H, 0.0f);
        for (std::size_t t = 0u; t < frameCount; ++t) {
            const float* xt = cache.layerInputs[l].data() + (t * inDim);
            float* gx = cache.layerGx[l].data() + (t * g3);
            float* gh = cache.layerGh[l].data() + (t * g3);
            float* zt = cache.layerZ[l].data() + (t * H);
            float* rt = cache.layerR[l].data() + (t * H);
            float* nt = cache.layerN[l].data() + (t * H);
            float* ht = cache.layerHidden[l].data() + (t * H);

            // gx = W_ih * x_t + b_ih, gh = W_hh * h_{t-1} + b_hh
            for (std::size_t r = 0u; r < g3; ++r) {
                float sx = lw.biasIh[r];
                const float* wRowX = lw.weightIh.data() + (r * inDim);
                for (std::size_t k = 0u; k < inDim; ++k) {
                    sx += wRowX[k] * xt[k];
                }
                gx[r] = sx;

                float sh = lw.biasHh[r];
                const float* wRowH = lw.weightHh.data() + (r * H);
                for (std::size_t k = 0u; k < H; ++k) {
                    sh += wRowH[k] * hPrev[k];
                }
                gh[r] = sh;
            }

            // Exact OlGruCtcModel gate order [z, r, n] and reset-after-recurrent-matmul.
            for (std::size_t j = 0u; j < H; ++j) {
                const float z = sigmoidF(gx[j] + gh[j]);
                const float r = sigmoidF(gx[H + j] + gh[H + j]);
                const float n = std::tanh(gx[2u * H + j] + (r * gh[2u * H + j]));
                const float h = ((1.0f - z) * n) + (z * hPrev[j]);
                zt[j] = z;
                rt[j] = r;
                nt[j] = n;
                ht[j] = h;
            }
            std::copy(ht, ht + H, hPrev.data());
        }
    }

    // CTC output projection logits_t = W_ctc * h_t^(L-1) + b_ctc
    const auto& topH = cache.layerHidden[L - 1u];
    for (std::size_t t = 0u; t < frameCount; ++t) {
        const float* ht = topH.data() + (t * H);
        float* lt = cache.logits.data() + (t * V);
        for (std::size_t v = 0u; v < V; ++v) {
            float s = params_.ctcBias[v];
            const float* wRow = params_.ctcWeight.data() + (v * H);
            for (std::size_t j = 0u; j < H; ++j) {
                s += wRow[j] * ht[j];
            }
            lt[v] = s;
        }
    }
}

bool OlGruCtcTrainer::computeCtcLossAndGrad(
    const float* logits,
    std::size_t frameCount,
    const std::vector<uint32_t>& targets,
    double& outLoss,
    std::vector<float>* outDLogits
) const {
    const std::size_t V = params_.vocabSize;
    const uint32_t blank = params_.blankTokenId;
    const std::size_t U = targets.size();
    const std::size_t S = (2u * U) + 1u;
    if (frameCount == 0u || U == 0u) {
        return false;
    }

    // Build expanded label sequence [blank, y0, blank, y1, ..., y_{U-1}, blank].
    std::vector<uint32_t> ext(S, blank);
    for (std::size_t u = 0u; u < U; ++u) {
        ext[(2u * u) + 1u] = targets[u];
    }

    // Compute log-softmax probabilities per frame (numerically stable double precision).
    std::vector<double> logProbs(frameCount * V, 0.0);
    for (std::size_t t = 0u; t < frameCount; ++t) {
        const float* lt = logits + (t * V);
        double maxVal = static_cast<double>(lt[0]);
        for (std::size_t v = 1u; v < V; ++v) {
            if (!std::isfinite(lt[v])) return false;
            maxVal = std::max(maxVal, static_cast<double>(lt[v]));
        }
        double sumExp = 0.0;
        for (std::size_t v = 0u; v < V; ++v) {
            sumExp += std::exp(static_cast<double>(lt[v]) - maxVal);
        }
        const double lse = maxVal + std::log(sumExp);
        for (std::size_t v = 0u; v < V; ++v) {
            logProbs[(t * V) + v] = static_cast<double>(lt[v]) - lse;
        }
    }

    // Forward pass (alpha)
    std::vector<double> alpha(frameCount * S, kNegInf);
    alpha[0u] = logProbs[blank];
    if (S > 1u) {
        alpha[1u] = logProbs[ext[1u]];
    }
    for (std::size_t t = 1u; t < frameCount; ++t) {
        const double* lp = logProbs.data() + (t * V);
        const double* aPrev = alpha.data() + ((t - 1u) * S);
        double* aCur = alpha.data() + (t * S);
        for (std::size_t s = 0u; s < S; ++s) {
            double acc = aPrev[s];
            if (s >= 1u) acc = logAddExp(acc, aPrev[s - 1u]);
            if (s >= 2u && ext[s] != blank && ext[s] != ext[s - 2u]) {
                acc = logAddExp(acc, aPrev[s - 2u]);
            }
            aCur[s] = acc + lp[ext[s]];
        }
    }

    double logLik = alpha[((frameCount - 1u) * S) + (S - 1u)];
    if (S >= 2u) {
        logLik = logAddExp(logLik, alpha[((frameCount - 1u) * S) + (S - 2u)]);
    }
    if (!std::isfinite(logLik) || logLik <= kNegInf * 0.5) {
        return false;
    }
    outLoss = -logLik;

    if (outDLogits == nullptr) {
        return true;
    }

    // Backward pass (beta)
    std::vector<double> beta(frameCount * S, kNegInf);
    beta[((frameCount - 1u) * S) + (S - 1u)] = 0.0;
    if (S >= 2u) {
        beta[((frameCount - 1u) * S) + (S - 2u)] = 0.0;
    }
    for (std::size_t t = frameCount - 1u; t-- > 0u;) {
        const double* lpNext = logProbs.data() + ((t + 1u) * V);
        const double* bNext = beta.data() + ((t + 1u) * S);
        double* bCur = beta.data() + (t * S);
        for (std::size_t s = 0u; s < S; ++s) {
            double acc = bNext[s] + lpNext[ext[s]];
            if (s + 1u < S) acc = logAddExp(acc, bNext[s + 1u] + lpNext[ext[s + 1u]]);
            if (s + 2u < S && ext[s] != blank && ext[s + 2u] != ext[s]) {
                acc = logAddExp(acc, bNext[s + 2u] + lpNext[ext[s + 2u]]);
            }
            bCur[s] = acc;
        }
    }

    // Exact CTC gradient wrt raw logits: dL/dLogit[t, v] = P(v|t) - sum_{s: ext[s]==v} exp(alpha[t,s]+beta[t,s]-logLik)
    outDLogits->assign(frameCount * V, 0.0f);
    for (std::size_t t = 0u; t < frameCount; ++t) {
        const double* lp = logProbs.data() + (t * V);
        const double* aCur = alpha.data() + (t * S);
        const double* bCur = beta.data() + (t * S);
        float* grad = outDLogits->data() + (t * V);

        std::vector<double> occ(V, 0.0);
        for (std::size_t s = 0u; s < S; ++s) {
            const double logOcc = aCur[s] + bCur[s] - logLik;
            if (logOcc > -60.0) {
                occ[ext[s]] += std::exp(logOcc);
            }
        }
        for (std::size_t v = 0u; v < V; ++v) {
            grad[v] = static_cast<float>(std::exp(lp[v]) - occ[v]);
        }
    }
    return true;
}

void OlGruCtcTrainer::backwardSequence(
    const ForwardCache& cache,
    std::size_t frameCount,
    const std::vector<float>& dLogits,
    std::vector<LayerGrad>& layerGrads,
    std::vector<float>& dCtcW,
    std::vector<float>& dCtcB
) const {
    const std::size_t L = params_.numLayers;
    const std::size_t H = params_.hiddenDim;
    const std::size_t g3 = 3u * H;
    const std::size_t V = params_.vocabSize;

    // Backprop through CTC projection
    std::vector<float> dUpstream(frameCount * H, 0.0f);
    const auto& topH = cache.layerHidden[L - 1u];
    for (std::size_t t = 0u; t < frameCount; ++t) {
        const float* dl = dLogits.data() + (t * V);
        const float* ht = topH.data() + (t * H);
        float* dh = dUpstream.data() + (t * H);
        for (std::size_t v = 0u; v < V; ++v) {
            const float g = dl[v];
            dCtcB[v] += g;
            float* dWRow = dCtcW.data() + (v * H);
            const float* wRow = params_.ctcWeight.data() + (v * H);
            for (std::size_t j = 0u; j < H; ++j) {
                dWRow[j] += g * ht[j];
                dh[j] += g * wRow[j];
            }
        }
    }

    // BPTT top layer -> bottom layer
    std::vector<float> dGx(g3, 0.0f);
    std::vector<float> dGh(g3, 0.0f);
    std::vector<float> dhNext(H, 0.0f);

    for (std::size_t l = L; l-- > 0u;) {
        const auto& lw = params_.layers[l];
        auto& lg = layerGrads[l];
        const std::size_t inDim = lw.inputDim;

        std::fill(dhNext.begin(), dhNext.end(), 0.0f);
        std::vector<float> dLower((l > 0u) ? (frameCount * inDim) : 0u, 0.0f);

        for (std::size_t t = frameCount; t-- > 0u;) {
            const float* xt = cache.layerInputs[l].data() + (t * inDim);
            const float* hPrev = (t > 0u) ? (cache.layerHidden[l].data() + ((t - 1u) * H)) : nullptr;
            const float* gh = cache.layerGh[l].data() + (t * g3);
            const float* z = cache.layerZ[l].data() + (t * H);
            const float* r = cache.layerR[l].data() + (t * H);
            const float* n = cache.layerN[l].data() + (t * H);
            const float* dhOut = dUpstream.data() + (t * H);

            std::vector<float> dhPrevRec(H, 0.0f);
            for (std::size_t j = 0u; j < H; ++j) {
                const float dh = dhOut[j] + dhNext[j];
                const float hp = (hPrev != nullptr) ? hPrev[j] : 0.0f;

                const float dn = dh * (1.0f - z[j]);
                const float dz = dh * (hp - n[j]);
                dhPrevRec[j] = dh * z[j];

                const float dPreN = dn * (1.0f - (n[j] * n[j]));
                const float dPreZ = dz * z[j] * (1.0f - z[j]);
                const float ghN = gh[(2u * H) + j];
                const float dr = dPreN * ghN;
                const float dPreR = dr * r[j] * (1.0f - r[j]);

                dGx[j] = dPreZ;
                dGx[H + j] = dPreR;
                dGx[(2u * H) + j] = dPreN;

                dGh[j] = dPreZ;
                dGh[H + j] = dPreR;
                dGh[(2u * H) + j] = dPreN * r[j];
            }

            // Accumulate parameter grads and propagate to x_t and h_{t-1}
            float* dXt = (l > 0u) ? (dLower.data() + (t * inDim)) : nullptr;
            for (std::size_t row = 0u; row < g3; ++row) {
                const float gxVal = dGx[row];
                const float ghVal = dGh[row];
                lg.dBih[row] += gxVal;
                lg.dBhh[row] += ghVal;

                float* dWihRow = lg.dWih.data() + (row * inDim);
                const float* wihRow = lw.weightIh.data() + (row * inDim);
                for (std::size_t k = 0u; k < inDim; ++k) {
                    dWihRow[k] += gxVal * xt[k];
                    if (dXt != nullptr) {
                        dXt[k] += gxVal * wihRow[k];
                    }
                }

                float* dWhhRow = lg.dWhh.data() + (row * H);
                const float* whhRow = lw.weightHh.data() + (row * H);
                for (std::size_t k = 0u; k < H; ++k) {
                    if (hPrev != nullptr) {
                        dWhhRow[k] += ghVal * hPrev[k];
                    }
                    dhPrevRec[k] += ghVal * whhRow[k];
                }
            }
            dhNext.swap(dhPrevRec);
        }

        if (l > 0u) {
            dUpstream.swap(dLower);
        }
    }
}

float OlGruCtcTrainer::currentLearningRate(uint32_t epochIndex) const noexcept {
    if (hp_.epochs <= 1u) {
        return hp_.learningRate;
    }
    const double progress = static_cast<double>(epochIndex) / static_cast<double>(hp_.epochs - 1u);
    const double cosDecay = 0.5 * (1.0 + std::cos(kPi * std::clamp(progress, 0.0, 1.0)));
    return static_cast<float>(hp_.minLearningRate + (hp_.learningRate - hp_.minLearningRate) * cosDecay);
}

void OlGruCtcTrainer::applyAdamUpdate(
    std::vector<LayerGrad>& layerGrads,
    std::vector<float>& dCtcW,
    std::vector<float>& dCtcB,
    float lr
) {
    // Global L2 gradient clipping
    double sumSq = 0.0;
    auto accSq = [&](const std::vector<float>& g) {
        for (float x : g) sumSq += static_cast<double>(x) * static_cast<double>(x);
    };
    for (const auto& lg : layerGrads) {
        accSq(lg.dWih);
        accSq(lg.dWhh);
        accSq(lg.dBih);
        accSq(lg.dBhh);
    }
    accSq(dCtcW);
    accSq(dCtcB);

    const double norm = std::sqrt(sumSq);
    const float clipScale = (norm > hp_.gradClipNorm && norm > 0.0)
        ? static_cast<float>(hp_.gradClipNorm / norm)
        : 1.0f;

    ++meta_.optimizerStep;
    const double b1 = hp_.adamBeta1;
    const double b2 = hp_.adamBeta2;
    const double corr1 = 1.0 - std::pow(b1, static_cast<double>(meta_.optimizerStep));
    const double corr2 = 1.0 - std::pow(b2, static_cast<double>(meta_.optimizerStep));
    const double eps = hp_.adamEps;

    auto adamStep = [&](std::vector<float>& p, std::vector<float>& g,
                        std::vector<float>& m, std::vector<float>& v) {
        for (std::size_t i = 0u; i < p.size(); ++i) {
            const double gi = static_cast<double>(g[i] * clipScale);
            m[i] = static_cast<float>(b1 * m[i] + (1.0 - b1) * gi);
            v[i] = static_cast<float>(b2 * v[i] + (1.0 - b2) * gi * gi);
            const double mHat = static_cast<double>(m[i]) / corr1;
            const double vHat = static_cast<double>(v[i]) / corr2;
            p[i] -= static_cast<float>(lr * mHat / (std::sqrt(vHat) + eps));
        }
    };

    for (std::size_t l = 0u; l < params_.numLayers; ++l) {
        auto& lw = params_.layers[l];
        auto& lg = layerGrads[l];
        auto& la = layerAdam_[l];
        adamStep(lw.weightIh, lg.dWih, la.mWih, la.vWih);
        adamStep(lw.weightHh, lg.dWhh, la.mWhh, la.vWhh);
        adamStep(lw.biasIh, lg.dBih, la.mBih, la.vBih);
        adamStep(lw.biasHh, lg.dBhh, la.mBhh, la.vBhh);
    }
    adamStep(params_.ctcWeight, dCtcW, mCtcW_, vCtcW_);
    adamStep(params_.ctcBias, dCtcB, mCtcB_, vCtcB_);
}

bool OlGruCtcTrainer::trainEpoch(
    const std::vector<PreparedUtteranceFeatures>& trainSamples,
    uint32_t epochIndex,
    double& outMeanLoss,
    std::string& outError
) {
    outMeanLoss = 0.0;
    if (trainSamples.empty()) {
        outError = "Training split is empty.";
        return false;
    }

    // Deterministic per-epoch shuffle
    std::vector<std::size_t> order(trainSamples.size());
    std::iota(order.begin(), order.end(), 0u);
    std::mt19937_64 shuffleRng(hp_.seed + static_cast<uint64_t>(epochIndex + 1u) * 1000003ULL);
    std::shuffle(order.begin(), order.end(), shuffleRng);

    const float lr = currentLearningRate(epochIndex);
    double totalLoss = 0.0;

    std::vector<LayerGrad> layerGrads(params_.numLayers);
    for (std::size_t l = 0u; l < params_.numLayers; ++l) {
        const auto& lw = params_.layers[l];
        layerGrads[l].dWih.resize(lw.weightIh.size());
        layerGrads[l].dWhh.resize(lw.weightHh.size());
        layerGrads[l].dBih.resize(lw.biasIh.size());
        layerGrads[l].dBhh.resize(lw.biasHh.size());
    }
    std::vector<float> dCtcW(params_.ctcWeight.size());
    std::vector<float> dCtcB(params_.ctcBias.size());

    ForwardCache cache;
    std::vector<float> dLogits;

    for (std::size_t idx : order) {
        const auto& sample = trainSamples[idx];
        forwardSequence(sample.features.data(), sample.frameCount, cache);

        double loss = 0.0;
        if (!computeCtcLossAndGrad(cache.logits.data(), sample.frameCount,
                                   sample.targetTokenIds, loss, &dLogits)) {
            outError = "CTC loss/gradient failure on utterance " + sample.uttId;
            return false;
        }
        if (!std::isfinite(loss)) {
            outError = "Non-finite CTC loss detected (divergence guard) on " + sample.uttId;
            return false;
        }
        totalLoss += loss;

        for (auto& lg : layerGrads) {
            std::fill(lg.dWih.begin(), lg.dWih.end(), 0.0f);
            std::fill(lg.dWhh.begin(), lg.dWhh.end(), 0.0f);
            std::fill(lg.dBih.begin(), lg.dBih.end(), 0.0f);
            std::fill(lg.dBhh.begin(), lg.dBhh.end(), 0.0f);
        }
        std::fill(dCtcW.begin(), dCtcW.end(), 0.0f);
        std::fill(dCtcB.begin(), dCtcB.end(), 0.0f);

        backwardSequence(cache, sample.frameCount, dLogits, layerGrads, dCtcW, dCtcB);
        applyAdamUpdate(layerGrads, dCtcW, dCtcB, lr);
    }

    if (!params_.validateShapesAndFiniteness(outError)) {
        return false;
    }
    meta_.completedEpoch = epochIndex + 1u;
    outMeanLoss = totalLoss / static_cast<double>(trainSamples.size());
    return true;
}

bool OlGruCtcTrainer::evaluateSplit(
    const std::vector<PreparedUtteranceFeatures>& samples,
    const BuiltVocabulary& vocab,
    SplitEvalMetrics& outMetrics,
    std::string& outError
) const {
    outMetrics = SplitEvalMetrics{};
    if (samples.empty()) {
        return true;
    }
    if (!vocab.ok) {
        outError = "Vocabulary not ready for evaluation.";
        return false;
    }

    // Build OlVocab via the binary section format to reuse OlCtcDecoder verbatim.
    std::vector<uint8_t> vocabSec;
    auto pushU16 = [&](uint16_t v) {
        vocabSec.push_back(static_cast<uint8_t>(v & 0xFFu));
        vocabSec.push_back(static_cast<uint8_t>((v >> 8u) & 0xFFu));
    };
    auto pushU32 = [&](uint32_t v) {
        vocabSec.push_back(static_cast<uint8_t>(v & 0xFFu));
        vocabSec.push_back(static_cast<uint8_t>((v >> 8u) & 0xFFu));
        vocabSec.push_back(static_cast<uint8_t>((v >> 16u) & 0xFFu));
        vocabSec.push_back(static_cast<uint8_t>((v >> 24u) & 0xFFu));
    };
    pushU32(vox::stt::format::kOlVocabPayloadVersionV1);
    pushU32(vox::stt::format::kOlVocabFlagUniqueTokens);
    pushU32(static_cast<uint32_t>(vocab.tokensById.size()));
    pushU32(vocab.blankTokenId);
    pushU32(0u);
    pushU32(0u);
    for (uint32_t id = 0u; id < static_cast<uint32_t>(vocab.tokensById.size()); ++id) {
        const auto& tok = vocab.tokensById[id];
        pushU32(id);
        pushU16(static_cast<uint16_t>(tok.size()));
        pushU16(0u);
        vocabSec.insert(vocabSec.end(), tok.begin(), tok.end());
    }

    vox::stt::OlVocab olVocab;
    std::string vocabErr;
    if (olVocab.parse(vocabSec.data(), vocabSec.size(),
                      vox::stt::kMaxGruVocabSize, vox::stt::kMaxVocabTokenBytes,
                      &vocabErr) != vox::stt::OlSttError::None) {
        outError = "Failed building OlVocab for evaluation: " + vocabErr;
        return false;
    }

    ForwardCache cache;
    double sumLoss = 0.0;

    for (const auto& sample : samples) {
        forwardSequence(sample.features.data(), sample.frameCount, cache);
        double loss = 0.0;
        if (!computeCtcLossAndGrad(cache.logits.data(), sample.frameCount,
                                   sample.targetTokenIds, loss, nullptr)) {
            outError = "Evaluation CTC loss failed on " + sample.uttId;
            return false;
        }
        sumLoss += loss;

        vox::stt::OlCtcDecodeResult decoded;
        const auto decErr = vox::stt::OlCtcDecoder::decodeGreedy(
            cache.logits.data(),
            sample.frameCount,
            params_.vocabSize,
            cache.logits.size(),
            olVocab,
            decoded
        );
        if (decErr != vox::stt::OlModelError::None) {
            outError = "Evaluation CTC decode failed on " + sample.uttId;
            return false;
        }

        const auto refChars = splitUtf8Codepoints(sample.normalizedTranscript);
        const auto hypChars = splitUtf8Codepoints(decoded.text);
        const std::size_t cEdit = levenshteinDistance(refChars, hypChars);

        const auto refWords = splitWords(sample.normalizedTranscript);
        const auto hypWords = splitWords(decoded.text);
        const std::size_t wEdit = levenshteinDistance(refWords, hypWords);

        ++outMetrics.utterances;
        outMetrics.charEdits += cEdit;
        outMetrics.charRefLen += refChars.size();
        outMetrics.wordEdits += wEdit;
        outMetrics.wordRefLen += refWords.size();

        auto& lang = outMetrics.byLanguage[sample.languageTag];
        ++lang.utterances;
        lang.meanCtcLoss += loss;
        lang.charEdits += cEdit;
        lang.charRefLen += refChars.size();
        lang.wordEdits += wEdit;
        lang.wordRefLen += refWords.size();
    }

    outMetrics.meanCtcLoss = sumLoss / static_cast<double>(outMetrics.utterances);
    for (auto& kv : outMetrics.byLanguage) {
        if (kv.second.utterances > 0u) {
            kv.second.meanCtcLoss /= static_cast<double>(kv.second.utterances);
        }
    }
    return true;
}

void OlGruCtcTrainer::recordValidationLoss(
    double valLoss,
    float minImprovement,
    bool& outImproved,
    bool& outShouldStop
) {
    outImproved = false;
    outShouldStop = false;
    if (!std::isfinite(valLoss)) {
        outShouldStop = true;
        return;
    }
    if (valLoss + static_cast<double>(minImprovement) < meta_.bestValLoss) {
        meta_.bestValLoss = valLoss;
        meta_.epochsWithoutImprovement = 0u;
        outImproved = true;
    } else {
        ++meta_.epochsWithoutImprovement;
        if (hp_.patienceEpochs > 0u && meta_.epochsWithoutImprovement >= hp_.patienceEpochs) {
            outShouldStop = true;
        }
    }
}

bool OlGruCtcTrainer::saveCheckpoint(const std::string& path, std::string& outError) const {
    const std::string tmpPath = path + ".tmp";
    std::ofstream out(tmpPath, std::ios::binary | std::ios::trunc);
    if (!out.is_open()) {
        outError = "Cannot open checkpoint for writing: " + tmpPath;
        return false;
    }
    out.write(kCkptMagic, sizeof(kCkptMagic));
    out.write(reinterpret_cast<const char*>(&kCkptVersion), sizeof(kCkptVersion));
    out.write(reinterpret_cast<const char*>(&params_.inputDim), sizeof(params_.inputDim));
    out.write(reinterpret_cast<const char*>(&params_.hiddenDim), sizeof(params_.hiddenDim));
    out.write(reinterpret_cast<const char*>(&params_.numLayers), sizeof(params_.numLayers));
    out.write(reinterpret_cast<const char*>(&params_.vocabSize), sizeof(params_.vocabSize));
    out.write(reinterpret_cast<const char*>(&params_.blankTokenId), sizeof(params_.blankTokenId));
    out.write(reinterpret_cast<const char*>(&meta_.completedEpoch), sizeof(meta_.completedEpoch));
    out.write(reinterpret_cast<const char*>(&meta_.seed), sizeof(meta_.seed));
    out.write(reinterpret_cast<const char*>(&meta_.optimizerStep), sizeof(meta_.optimizerStep));
    out.write(reinterpret_cast<const char*>(&meta_.bestValLoss), sizeof(meta_.bestValLoss));
    out.write(reinterpret_cast<const char*>(&meta_.epochsWithoutImprovement), sizeof(meta_.epochsWithoutImprovement));

    for (std::size_t l = 0u; l < params_.numLayers; ++l) {
        const auto& lw = params_.layers[l];
        const auto& la = layerAdam_[l];
        writeVecF32(out, lw.weightIh);
        writeVecF32(out, lw.weightHh);
        writeVecF32(out, lw.biasIh);
        writeVecF32(out, lw.biasHh);
        writeVecF32(out, la.mWih);
        writeVecF32(out, la.vWih);
        writeVecF32(out, la.mWhh);
        writeVecF32(out, la.vWhh);
        writeVecF32(out, la.mBih);
        writeVecF32(out, la.vBih);
        writeVecF32(out, la.mBhh);
        writeVecF32(out, la.vBhh);
    }
    writeVecF32(out, params_.ctcWeight);
    writeVecF32(out, params_.ctcBias);
    writeVecF32(out, mCtcW_);
    writeVecF32(out, vCtcW_);
    writeVecF32(out, mCtcB_);
    writeVecF32(out, vCtcB_);
    out.flush();
    if (!out.good()) {
        out.close();
        std::remove(tmpPath.c_str());
        outError = "Failed writing checkpoint.";
        return false;
    }
    out.close();
    if (std::rename(tmpPath.c_str(), path.c_str()) != 0) {
        std::remove(tmpPath.c_str());
        outError = "Failed renaming temp checkpoint to " + path;
        return false;
    }
    return true;
}

bool OlGruCtcTrainer::loadCheckpoint(const std::string& path, std::string& outError) {
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) {
        outError = "Cannot open checkpoint: " + path;
        return false;
    }
    char magic[8]{};
    uint32_t ver = 0u, inDim = 0u, hDim = 0u, nLay = 0u, vSize = 0u, blank = 0u;
    if (!in.read(magic, sizeof(magic)) || std::memcmp(magic, kCkptMagic, sizeof(kCkptMagic)) != 0 ||
        !in.read(reinterpret_cast<char*>(&ver), sizeof(ver)) || ver != kCkptVersion ||
        !in.read(reinterpret_cast<char*>(&inDim), sizeof(inDim)) ||
        !in.read(reinterpret_cast<char*>(&hDim), sizeof(hDim)) ||
        !in.read(reinterpret_cast<char*>(&nLay), sizeof(nLay)) ||
        !in.read(reinterpret_cast<char*>(&vSize), sizeof(vSize)) ||
        !in.read(reinterpret_cast<char*>(&blank), sizeof(blank))) {
        outError = "Invalid checkpoint header.";
        return false;
    }
    if (inDim != params_.inputDim || hDim != params_.hiddenDim ||
        nLay != params_.numLayers || vSize != params_.vocabSize || blank != params_.blankTokenId) {
        outError = "Checkpoint dimensions do not match initialized trainer.";
        return false;
    }
    if (!in.read(reinterpret_cast<char*>(&meta_.completedEpoch), sizeof(meta_.completedEpoch)) ||
        !in.read(reinterpret_cast<char*>(&meta_.seed), sizeof(meta_.seed)) ||
        !in.read(reinterpret_cast<char*>(&meta_.optimizerStep), sizeof(meta_.optimizerStep)) ||
        !in.read(reinterpret_cast<char*>(&meta_.bestValLoss), sizeof(meta_.bestValLoss)) ||
        !in.read(reinterpret_cast<char*>(&meta_.epochsWithoutImprovement), sizeof(meta_.epochsWithoutImprovement))) {
        outError = "Truncated checkpoint metadata.";
        return false;
    }

    for (std::size_t l = 0u; l < params_.numLayers; ++l) {
        auto& lw = params_.layers[l];
        auto& la = layerAdam_[l];
        if (!readVecF32(in, lw.weightIh, lw.weightIh.size()) ||
            !readVecF32(in, lw.weightHh, lw.weightHh.size()) ||
            !readVecF32(in, lw.biasIh, lw.biasIh.size()) ||
            !readVecF32(in, lw.biasHh, lw.biasHh.size()) ||
            !readVecF32(in, la.mWih, la.mWih.size()) ||
            !readVecF32(in, la.vWih, la.vWih.size()) ||
            !readVecF32(in, la.mWhh, la.mWhh.size()) ||
            !readVecF32(in, la.vWhh, la.vWhh.size()) ||
            !readVecF32(in, la.mBih, la.mBih.size()) ||
            !readVecF32(in, la.vBih, la.vBih.size()) ||
            !readVecF32(in, la.mBhh, la.mBhh.size()) ||
            !readVecF32(in, la.vBhh, la.vBhh.size())) {
            outError = "Corrupt or truncated checkpoint layer tensors.";
            return false;
        }
        if (!allFiniteVec(lw.weightIh) || !allFiniteVec(lw.weightHh) ||
            !allFiniteVec(lw.biasIh) || !allFiniteVec(lw.biasHh)) {
            outError = "Checkpoint contains non-finite weights.";
            return false;
        }
    }
    if (!readVecF32(in, params_.ctcWeight, params_.ctcWeight.size()) ||
        !readVecF32(in, params_.ctcBias, params_.ctcBias.size()) ||
        !readVecF32(in, mCtcW_, mCtcW_.size()) ||
        !readVecF32(in, vCtcW_, vCtcW_.size()) ||
        !readVecF32(in, mCtcB_, mCtcB_.size()) ||
        !readVecF32(in, vCtcB_, vCtcB_.size())) {
        outError = "Corrupt or truncated checkpoint CTC projection tensors.";
        return false;
    }
    return params_.validateShapesAndFiniteness(outError);
}

}  // namespace vox::trainer
