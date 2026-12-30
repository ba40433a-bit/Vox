#include <jni.h>
#include "whisper.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace {

constexpr int32_t kExpectedSampleRateHz = 16000;
constexpr std::size_t kMaxUtteranceSamples = 16000U * 30U;  // 30 seconds hard bound
constexpr int32_t kMinUtteranceSamples = 1600;              // 100 ms minimum

constexpr jint kErrNone = 0;
constexpr jint kErrInvalidArg = 1;
constexpr jint kErrInitFailed = 2;
constexpr jint kErrNotInitialized = 3;
constexpr jint kErrCancelled = 4;
constexpr jint kErrTranscribeFailed = 5;

std::mutex g_whisperMutex;
whisper_context* g_whisperCtx = nullptr;
std::atomic<bool> g_cancelRequested{false};
std::string g_loadedModelPath;
std::string g_lastError;

bool abortCallback(void* /*user_data*/) {
    return g_cancelRequested.load(std::memory_order_relaxed);
}

void setLastErrorLocked(const char* message) {
    g_lastError = (message != nullptr) ? message : "Unknown whisper runtime error.";
}

std::string jstringToUtf8(JNIEnv* env, jstring value) {
    if (env == nullptr || value == nullptr) return {};
    const char* chars = env->GetStringUTFChars(value, nullptr);
    if (chars == nullptr) return {};
    std::string out(chars);
    env->ReleaseStringUTFChars(value, chars);
    return out;
}

std::string trimWhitespace(const std::string& input) {
    std::size_t start = 0;
    while (start < input.size() &&
           (input[start] == ' ' || input[start] == '\t' || input[start] == '\r' || input[start] == '\n')) {
        ++start;
    }
    std::size_t end = input.size();
    while (end > start &&
           (input[end - 1] == ' ' || input[end - 1] == '\t' || input[end - 1] == '\r' || input[end - 1] == '\n')) {
        --end;
    }
    return input.substr(start, end - start);
}

jbyteArray stringToUtf8ByteArray(JNIEnv* env, const std::string& text) {
    const jsize len = static_cast<jsize>(text.size());
    jbyteArray out = env->NewByteArray(len);
    if (out != nullptr && len > 0) {
        env->SetByteArrayRegion(out, 0, len, reinterpret_cast<const jbyte*>(text.data()));
    }
    return out;
}

}  // namespace

extern "C" JNIEXPORT jint JNICALL
Java_com_vox_assistant_ol_VoxWhisperBridge_nativeInit(
    JNIEnv* env,
    jobject /*thiz*/,
    jstring modelPath
) {
    const std::string path = jstringToUtf8(env, modelPath);
    if (path.empty()) {
        std::lock_guard<std::mutex> lock(g_whisperMutex);
        setLastErrorLocked("Model path is empty.");
        return kErrInvalidArg;
    }

    std::lock_guard<std::mutex> lock(g_whisperMutex);
    if (g_whisperCtx != nullptr && g_loadedModelPath == path) {
        g_cancelRequested.store(false, std::memory_order_relaxed);
        g_lastError.clear();
        return kErrNone;
    }

    if (g_whisperCtx != nullptr) {
        whisper_free(g_whisperCtx);
        g_whisperCtx = nullptr;
        g_loadedModelPath.clear();
    }

    whisper_context_params cparams = whisper_context_default_params();
    cparams.use_gpu = false;
    cparams.flash_attn = false;

    whisper_context* ctx = whisper_init_from_file_with_params(path.c_str(), cparams);
    if (ctx == nullptr) {
        setLastErrorLocked("Failed initializing Whisper GGML model from app-private storage.");
        return kErrInitFailed;
    }

    g_whisperCtx = ctx;
    g_loadedModelPath = path;
    g_cancelRequested.store(false, std::memory_order_relaxed);
    g_lastError.clear();
    return kErrNone;
}

extern "C" JNIEXPORT jbyteArray JNICALL
Java_com_vox_assistant_ol_VoxWhisperBridge_nativeTranscribeUtf8(
    JNIEnv* env,
    jobject /*thiz*/,
    jshortArray pcm16,
    jint sampleRateHz,
    jstring languageHint,
    jint maxThreads,
    jintArray outStatusCode
) {
    auto writeStatus = [&](jint code) {
        if (outStatusCode != nullptr && env->GetArrayLength(outStatusCode) >= 1) {
            env->SetIntArrayRegion(outStatusCode, 0, 1, &code);
        }
    };

    if (env == nullptr || pcm16 == nullptr || sampleRateHz != kExpectedSampleRateHz) {
        writeStatus(kErrInvalidArg);
        return nullptr;
    }

    const jsize nSamples = env->GetArrayLength(pcm16);
    if (nSamples < kMinUtteranceSamples || static_cast<std::size_t>(nSamples) > kMaxUtteranceSamples) {
        writeStatus(kErrInvalidArg);
        return nullptr;
    }

    const std::string lang = jstringToUtf8(env, languageHint);
    const char* whisperLang = nullptr;  // nullptr triggers whisper.cpp automatic language ID
    if (lang == "ur") {
        whisperLang = "ur";
    } else if (lang == "en") {
        whisperLang = "en";
    }

    std::vector<float> audioF32(static_cast<std::size_t>(nSamples), 0.0f);
    {
        jshort* ptr = env->GetShortArrayElements(pcm16, nullptr);
        if (ptr == nullptr) {
            writeStatus(kErrInvalidArg);
            return nullptr;
        }
        constexpr float kScale = 1.0f / 32768.0f;
        double sum = 0.0;
        for (jsize i = 0; i < nSamples; ++i) {
            const float v = static_cast<float>(ptr[i]) * kScale;
            audioF32[static_cast<std::size_t>(i)] = v;
            sum += static_cast<double>(v);
        }
        env->ReleaseShortArrayElements(pcm16, ptr, JNI_ABORT);

        // Remove DC bias and normalize quiet speech (without boosting background silence).
        const double mean = sum / static_cast<double>(nSamples);
        double sumSq = 0.0;
        float peak = 0.0f;
        for (float& s : audioF32) {
            s = static_cast<float>(s - mean);
            sumSq += static_cast<double>(s) * static_cast<double>(s);
            peak = std::max(peak, std::fabs(s));
        }
        const float rms = static_cast<float>(std::sqrt(sumSq / static_cast<double>(nSamples)));
        if (rms > 0.003f && rms < 0.08f && peak > 1.0e-4f) {
            const float gain = std::min({0.08f / rms, 0.90f / peak, 10.0f});
            for (float& s : audioF32) {
                s *= gain;
            }
        }
    }

    auto wipeAudio = [&]() {
        std::fill(audioF32.begin(), audioF32.end(), 0.0f);
    };

    std::lock_guard<std::mutex> lock(g_whisperMutex);
    if (g_whisperCtx == nullptr) {
        wipeAudio();
        setLastErrorLocked("Whisper context is not initialized.");
        writeStatus(kErrNotInitialized);
        return nullptr;
    }
    if (g_cancelRequested.load(std::memory_order_relaxed)) {
        wipeAudio();
        writeStatus(kErrCancelled);
        return nullptr;
    }

    whisper_full_params wparams = whisper_full_default_params(WHISPER_SAMPLING_GREEDY);
    wparams.n_threads = std::clamp(static_cast<int>(maxThreads), 1, 4);
    wparams.translate = false;
    wparams.no_context = true;
    wparams.no_timestamps = true;
    wparams.single_segment = false;
    wparams.print_special = false;
    wparams.print_progress = false;
    wparams.print_realtime = false;
    wparams.print_timestamps = false;
    wparams.suppress_blank = true;
    wparams.suppress_nst = true;
    wparams.language = whisperLang;
    wparams.detect_language = false;
    wparams.temperature = 0.0f;
    wparams.greedy.best_of = 1;
    wparams.abort_callback = abortCallback;
    wparams.abort_callback_user_data = nullptr;

    const int rc = whisper_full(
        g_whisperCtx,
        wparams,
        audioF32.data(),
        static_cast<int>(audioF32.size())
    );
    wipeAudio();

    if (g_cancelRequested.load(std::memory_order_relaxed)) {
        writeStatus(kErrCancelled);
        return nullptr;
    }
    if (rc != 0) {
        setLastErrorLocked("Whisper inference returned a non-zero error status.");
        writeStatus(kErrTranscribeFailed);
        return nullptr;
    }

    std::string combined;
    const int nSegments = whisper_full_n_segments(g_whisperCtx);
    for (int i = 0; i < nSegments; ++i) {
        const char* seg = whisper_full_get_segment_text(g_whisperCtx, i);
        if (seg != nullptr) {
            combined.append(seg);
        }
    }
    combined = trimWhitespace(combined);
    g_lastError.clear();
    writeStatus(kErrNone);
    return stringToUtf8ByteArray(env, combined);
}

extern "C" JNIEXPORT void JNICALL
Java_com_vox_assistant_ol_VoxWhisperBridge_nativeCancel(JNIEnv* /*env*/, jobject /*thiz*/) {
    g_cancelRequested.store(true, std::memory_order_relaxed);
}

extern "C" JNIEXPORT void JNICALL
Java_com_vox_assistant_ol_VoxWhisperBridge_nativeReset(JNIEnv* /*env*/, jobject /*thiz*/) {
    g_cancelRequested.store(false, std::memory_order_relaxed);
}

extern "C" JNIEXPORT void JNICALL
Java_com_vox_assistant_ol_VoxWhisperBridge_nativeShutdown(JNIEnv* /*env*/, jobject /*thiz*/) {
    g_cancelRequested.store(true, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lock(g_whisperMutex);
    if (g_whisperCtx != nullptr) {
        whisper_free(g_whisperCtx);
        g_whisperCtx = nullptr;
    }
    g_loadedModelPath.clear();
    g_lastError.clear();
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_vox_assistant_ol_VoxWhisperBridge_nativeGetLastError(JNIEnv* env, jobject /*thiz*/) {
    std::lock_guard<std::mutex> lock(g_whisperMutex);
    return env->NewStringUTF(g_lastError.c_str());
}
