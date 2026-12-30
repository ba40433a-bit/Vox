#include "OlSttPipeline.h"
#include "VoxAudioProcessor.h"
#include "VoxEngine.h"
#include "VoxWakeWordEngine.h"
#include "VoxWakeWordTemplates.h"

#include <jni.h>
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <limits>
#include <mutex>
#include <new>
#include <sstream>
#include <string>
#include <vector>

#if defined(__unix__) || defined(__APPLE__) || defined(__ANDROID__)
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#define VOX_JNI_HAS_POSIX_FS 1
#else
#define VOX_JNI_HAS_POSIX_FS 0
#endif

namespace {

using vox::audio::VoxAcousticError;
using vox::audio::VoxAudioError;
using vox::audio::VoxAudioFrameResult;
using vox::audio::VoxAudioProcessor;
using vox::audio::VoxAudioStreamConfig;
using vox::audio::VoxCaptureState;
using vox::audio::captureStateToString;
using vox::audio::vadStateToString;
using vox::native::VoxEngine;
using vox::native::VoxEngineConfig;
using vox::native::VoxErrorCode;
using vox::stt::OlModelError;
using vox::stt::OlSttError;
using vox::stt::OlSttPipeline;
using vox::stt::OlSttPipelineLimits;
using vox::stt::OlSttPipelineResult;
using vox::stt::OlSttPipelineStage;
using vox::stt::OlSttPipelineStatus;
using vox::stt::kMaxModelFileSizeBytes;
using vox::stt::kMaxPipelineInputSamples;
using vox::stt::format::kOlFixedHeaderSize;
using vox::wakeword::VoxWakeError;
using vox::wakeword::VoxWakeLocalEvalMetrics;
using vox::wakeword::VoxWakePhraseId;
using vox::wakeword::VoxWakeTemplate;
using vox::wakeword::VoxWakeWordConfig;
using vox::wakeword::VoxWakeWordEngine;
using vox::wakeword::VoxWakeWordTemplateBank;
using vox::wakeword::activityModeToString;
using vox::wakeword::calibrationStatusToString;
using vox::wakeword::kWakeFeatureDim;
using vox::wakeword::kWakeMaxPhraseFrames;
using vox::wakeword::kWakeMaxTemplatesPerBank;
using vox::wakeword::kWakeMinPhraseFrames;
using vox::wakeword::wakePhraseToString;

std::string jstringToStdString(JNIEnv* env, jstring value) {
    if (env == nullptr || value == nullptr) {
        return {};
    }
    const char* chars = env->GetStringUTFChars(value, nullptr);
    if (chars == nullptr) {
        return {};
    }
    std::string result(chars);
    env->ReleaseStringUTFChars(value, chars);
    return result;
}

jstring stdStringToJstring(JNIEnv* env, const std::string& value) {
    if (env == nullptr) {
        return nullptr;
    }
    return env->NewStringUTF(value.c_str());
}

// ==========================================
// Phase 5F: OL-STT Bridge Helpers & State
// ==========================================

constexpr jsize kSttOutMetaLength = 6;

void wipeByteBuffer(uint8_t* data, std::size_t size) noexcept {
    if (data == nullptr || size == 0u) {
        return;
    }
    volatile uint8_t* p = data;
    for (std::size_t i = 0; i < size; ++i) {
        p[i] = 0u;
    }
}

void wipeStringBuffer(std::string& value) noexcept {
    if (!value.empty()) {
        volatile char* p = &value[0];
        const std::size_t len = value.size();
        for (std::size_t i = 0; i < len; ++i) {
            p[i] = '\0';
        }
        value.clear();
    }
}

bool jstringToStdStringStrict(JNIEnv* env, jstring value, std::string& out) {
    out.clear();
    if (env == nullptr || value == nullptr) {
        return false;
    }
    const jsize utfLen = env->GetStringUTFLength(value);
    if (env->ExceptionCheck()) {
        env->ExceptionClear();
        return false;
    }
    if (utfLen <= 0) {
        return false;
    }
    const char* chars = env->GetStringUTFChars(value, nullptr);
    if (chars == nullptr || env->ExceptionCheck()) {
        if (env->ExceptionCheck()) {
            env->ExceptionClear();
        }
        if (chars != nullptr) {
            env->ReleaseStringUTFChars(value, chars);
        }
        return false;
    }
    const std::size_t actualLen = std::strlen(chars);
    const bool valid = (actualLen == static_cast<std::size_t>(utfLen));
    if (valid) {
        out.assign(chars, actualLen);
    }
    env->ReleaseStringUTFChars(value, chars);
    return valid;
}

bool hasPathTraversalSegment(const char* path) noexcept {
    if (path == nullptr || path[0] == '\0') {
        return true;
    }
    const char* p = path;
    while (*p != '\0') {
        while (*p == '/') {
            ++p;
        }
        if (*p == '\0') {
            break;
        }
        const char* start = p;
        while (*p != '\0' && *p != '/') {
            ++p;
        }
        const std::size_t segLen = static_cast<std::size_t>(p - start);
        if (segLen == 2u && start[0] == '.' && start[1] == '.') {
            return true;
        }
    }
    return false;
}

#if VOX_JNI_HAS_POSIX_FS
class ScopedFd final {
public:
    explicit ScopedFd(int fd) noexcept : fd_(fd) {}
    ~ScopedFd() {
        if (fd_ >= 0) {
            ::close(fd_);
        }
    }
    ScopedFd(const ScopedFd&) = delete;
    ScopedFd& operator=(const ScopedFd&) = delete;

    int get() const noexcept { return fd_; }
    bool valid() const noexcept { return fd_ >= 0; }

private:
    int fd_ = -1;
};

OlModelError readApprovedModelFile(
    const char* filePath,
    const char* allowedRootDir,
    std::vector<uint8_t>& outBytes,
    OlSttError& outLoaderError,
    std::string& outErrorMessage
) {
    outBytes.clear();
    outLoaderError = OlSttError::None;
    outErrorMessage.clear();

    if (filePath == nullptr || filePath[0] == '\0' ||
        allowedRootDir == nullptr || allowedRootDir[0] == '\0') {
        outLoaderError = OlSttError::InvalidArgument;
        outErrorMessage = "Model file path or allowed root directory is empty.";
        return OlModelError::InvalidArgument;
    }
    if (hasPathTraversalSegment(filePath) || hasPathTraversalSegment(allowedRootDir)) {
        outLoaderError = OlSttError::InsecureFilePath;
        outErrorMessage = "Model path contains disallowed traversal segment.";
        return OlModelError::InvalidArgument;
    }

    char rootBuf[PATH_MAX]{};
    char fileBuf[PATH_MAX]{};
    if (::realpath(allowedRootDir, rootBuf) == nullptr) {
        outLoaderError = OlSttError::InsecureFilePath;
        outErrorMessage = "Failed resolving approved model root directory.";
        return OlModelError::InvalidArgument;
    }
    if (::realpath(filePath, fileBuf) == nullptr) {
        outLoaderError = (errno == ENOENT) ? OlSttError::FileNotFound : OlSttError::IoError;
        outErrorMessage = (errno == ENOENT)
            ? "Model file does not exist."
            : "Failed resolving model file path.";
        return OlModelError::InvalidArgument;
    }

    const std::size_t rootLen = std::strlen(rootBuf);
    const std::size_t fileLen = std::strlen(fileBuf);
    const bool insideRoot =
        (fileLen > rootLen) &&
        (std::strncmp(fileBuf, rootBuf, rootLen) == 0) &&
        ((rootLen == 1u && rootBuf[0] == '/') || fileBuf[rootLen] == '/');
    if (!insideRoot) {
        outLoaderError = OlSttError::InsecureFilePath;
        outErrorMessage = "Model file path escapes approved app-private directory.";
        return OlModelError::InvalidArgument;
    }

    int openFlags = O_RDONLY;
#ifdef O_NOFOLLOW
    openFlags |= O_NOFOLLOW;
#endif
#ifdef O_CLOEXEC
    openFlags |= O_CLOEXEC;
#endif

    // Open using the validated caller path so trailing symlinks fail with ELOOP under O_NOFOLLOW.
    ScopedFd fd(::open(filePath, openFlags));
    if (!fd.valid()) {
        if (errno == ELOOP) {
            outLoaderError = OlSttError::InsecureFilePath;
            outErrorMessage = "Refusing to open symbolic link as model file.";
        } else if (errno == ENOENT) {
            outLoaderError = OlSttError::FileNotFound;
            outErrorMessage = "Model file does not exist.";
        } else {
            outLoaderError = OlSttError::IoError;
            outErrorMessage = "Failed opening model file.";
        }
        return OlModelError::InvalidArgument;
    }

    struct stat st{};
    if (::fstat(fd.get(), &st) != 0) {
        outLoaderError = OlSttError::IoError;
        outErrorMessage = "Failed inspecting model file metadata.";
        return OlModelError::InvalidArgument;
    }
    if (!S_ISREG(st.st_mode)) {
        outLoaderError = OlSttError::InsecureFilePath;
        outErrorMessage = "Model path does not refer to a regular file.";
        return OlModelError::InvalidArgument;
    }
    if (st.st_size < 0) {
        outLoaderError = OlSttError::IoError;
        outErrorMessage = "Model file reported negative size.";
        return OlModelError::InvalidArgument;
    }

    const uint64_t fileSize = static_cast<uint64_t>(st.st_size);
    if (fileSize < kOlFixedHeaderSize) {
        outLoaderError = OlSttError::FileTooSmall;
        outErrorMessage = "Model file is smaller than the 128-byte fixed header.";
        return OlModelError::InvalidArgument;
    }
    if (fileSize > kMaxModelFileSizeBytes) {
        outLoaderError = OlSttError::FileTooLarge;
        outErrorMessage = "Model file exceeds maximum allowed size.";
        return OlModelError::AllocationLimitExceeded;
    }
    if (fileSize > static_cast<uint64_t>(std::numeric_limits<std::size_t>::max())) {
        outLoaderError = OlSttError::AllocationLimitExceeded;
        outErrorMessage = "Model file size cannot be addressed on this platform.";
        return OlModelError::AllocationLimitExceeded;
    }

    try {
        const std::size_t totalBytes = static_cast<std::size_t>(fileSize);
        std::vector<uint8_t> buffer(totalBytes);
        std::size_t bytesRead = 0u;
        constexpr std::size_t kChunkSize = 64u * 1024u;

        while (bytesRead < totalBytes) {
            const std::size_t toRead = std::min(kChunkSize, totalBytes - bytesRead);
            const ssize_t n = ::read(fd.get(), buffer.data() + bytesRead, toRead);
            if (n < 0) {
                if (errno == EINTR) {
                    continue;
                }
                wipeByteBuffer(buffer.data(), buffer.size());
                outLoaderError = OlSttError::IoError;
                outErrorMessage = "I/O error while reading model file.";
                return OlModelError::InvalidArgument;
            }
            if (n == 0) {
                wipeByteBuffer(buffer.data(), buffer.size());
                outLoaderError = OlSttError::TruncatedRead;
                outErrorMessage = "Unexpected EOF while reading model file.";
                return OlModelError::InvalidArgument;
            }
            bytesRead += static_cast<std::size_t>(n);
        }

        uint8_t probe = 0u;
        ssize_t extra = 0;
        do {
            extra = ::read(fd.get(), &probe, 1u);
        } while (extra < 0 && errno == EINTR);
        if (extra > 0) {
            wipeByteBuffer(buffer.data(), buffer.size());
            outLoaderError = OlSttError::IoError;
            outErrorMessage = "Model file changed size during read.";
            return OlModelError::InvalidArgument;
        }
        if (extra < 0) {
            wipeByteBuffer(buffer.data(), buffer.size());
            outLoaderError = OlSttError::IoError;
            outErrorMessage = "I/O error verifying model file EOF.";
            return OlModelError::InvalidArgument;
        }

        outBytes = std::move(buffer);
        return OlModelError::None;
    } catch (const std::bad_alloc&) {
        outLoaderError = OlSttError::OutOfMemory;
        outErrorMessage = "Out of memory while loading model file.";
        return OlModelError::OutOfMemory;
    }
}
#endif

struct VoxSttSnapshot {
    bool initialized = false;
    bool structurallyValid = false;
    bool authenticModel = false;
    bool productionReady = false;
    uint32_t inputDim = 0u;
    uint32_t vocabSize = 0u;
    uint32_t blankId = 0u;
    uint32_t maxFrames = 0u;
    std::size_t maxSamples = 0u;
    uint64_t scratchBytes = 0u;
    int32_t lastErrorCode = static_cast<int32_t>(OlModelError::NotInitialized);
    int32_t lastStage = static_cast<int32_t>(OlSttPipelineStage::None);
    int32_t lastLoaderError = static_cast<int32_t>(OlSttError::None);
    int32_t lastFrontendError = static_cast<int32_t>(VoxAcousticError::None);
    std::string lastErrorMessage = "OL-STT pipeline is not initialized.";
};

struct VoxSttBridgeState {
    // Serializes all OlSttPipeline method invocations.
    std::mutex lifecycleMutex;
    // Strictly leaf lock protecting cached snapshot, inferenceActive, and cancel coordination.
    std::mutex metaMutex;
    std::atomic<bool> cancelFlag{false};
    bool inferenceActive = false;
    VoxSttSnapshot snapshot{};
    OlSttPipeline pipeline;
};

VoxSttBridgeState& sttBridge() {
    static VoxSttBridgeState instance;
    return instance;
}

void updateSnapshotFromPipelineLocked(
    VoxSttBridgeState& state,
    OlModelError err,
    OlSttPipelineStage stage,
    OlSttError loaderErr,
    VoxAcousticError frontendErr,
    const std::string& message
) {
    const OlSttPipelineStatus pStatus = state.pipeline.getStatus();
    std::lock_guard<std::mutex> metaLock(state.metaMutex);
    state.snapshot.initialized = pStatus.initialized;
    state.snapshot.structurallyValid = pStatus.containerStructurallyValid;
    state.snapshot.authenticModel = false;
    state.snapshot.productionReady = false;
    state.snapshot.inputDim = state.pipeline.inputFeatureDim();
    state.snapshot.vocabSize = state.pipeline.vocabSize();
    state.snapshot.blankId = state.pipeline.blankTokenId();
    state.snapshot.maxFrames = state.pipeline.maxFrames();
    state.snapshot.maxSamples = state.pipeline.maxInputSamples();
    state.snapshot.scratchBytes = state.pipeline.estimatedScratchBytes();
    state.snapshot.lastErrorCode = static_cast<int32_t>(err);
    state.snapshot.lastStage = static_cast<int32_t>(stage);
    state.snapshot.lastLoaderError = static_cast<int32_t>(loaderErr);
    state.snapshot.lastFrontendError = static_cast<int32_t>(frontendErr);
    state.snapshot.lastErrorMessage = message;
}

void writeSttOutMeta(
    JNIEnv* env,
    jintArray outMeta,
    int32_t errorCode,
    int32_t stage,
    int32_t loaderError,
    int32_t frontendError,
    int32_t featureFrames,
    int32_t tokenCount
) noexcept {
    if (env == nullptr || outMeta == nullptr) {
        return;
    }
    const jsize len = env->GetArrayLength(outMeta);
    if (env->ExceptionCheck()) {
        env->ExceptionClear();
        return;
    }
    if (len < kSttOutMetaLength) {
        return;
    }
    const jint values[kSttOutMetaLength] = {
        static_cast<jint>(errorCode),
        static_cast<jint>(stage),
        static_cast<jint>(loaderError),
        static_cast<jint>(frontendError),
        static_cast<jint>(featureFrames),
        static_cast<jint>(tokenCount)
    };
    env->SetIntArrayRegion(outMeta, 0, kSttOutMetaLength, values);
    if (env->ExceptionCheck()) {
        env->ExceptionClear();
    }
}

jint clampSizeToJint(std::size_t value) noexcept {
    constexpr std::size_t kMax = static_cast<std::size_t>(std::numeric_limits<jint>::max());
    return static_cast<jint>(value > kMax ? kMax : value);
}

}  // namespace

extern "C" {

// ==========================================
// Phase 2: VoxEngine Core Lifecycle
// ==========================================

JNIEXPORT jint JNICALL
Java_com_vox_assistant_ol_VoxNativeBridge_nativeInitialize(
    JNIEnv* env,
    jobject /* thiz */,
    jstring appId,
    jstring engineName,
    jboolean enableDebugLogging
) {
    try {
        VoxEngineConfig config;
        config.appId = jstringToStdString(env, appId);
        config.engineName = jstringToStdString(env, engineName);
        config.enableDebugLogging = (enableDebugLogging == JNI_TRUE);
        return static_cast<jint>(VoxEngine::instance().initialize(config));
    } catch (...) {
        return static_cast<jint>(VoxErrorCode::InternalError);
    }
}

JNIEXPORT jint JNICALL
Java_com_vox_assistant_ol_VoxNativeBridge_nativeShutdown(
    JNIEnv* /* env */,
    jobject /* thiz */
) {
    try {
        return static_cast<jint>(VoxEngine::instance().shutdown());
    } catch (...) {
        return static_cast<jint>(VoxErrorCode::InternalError);
    }
}

JNIEXPORT jboolean JNICALL
Java_com_vox_assistant_ol_VoxNativeBridge_nativeIsInitialized(
    JNIEnv* /* env */,
    jobject /* thiz */
) {
    try {
        return VoxEngine::instance().isInitialized() ? JNI_TRUE : JNI_FALSE;
    } catch (...) {
        return JNI_FALSE;
    }
}

JNIEXPORT jstring JNICALL
Java_com_vox_assistant_ol_VoxNativeBridge_nativeGetState(
    JNIEnv* env,
    jobject /* thiz */
) {
    try {
        const char* state = VoxEngine::stateToString(VoxEngine::instance().getState());
        return stdStringToJstring(env, state);
    } catch (...) {
        return stdStringToJstring(env, "ERROR");
    }
}

JNIEXPORT jstring JNICALL
Java_com_vox_assistant_ol_VoxNativeBridge_nativeGetLastError(
    JNIEnv* env,
    jobject /* thiz */
) {
    try {
        return stdStringToJstring(env, VoxEngine::instance().getLastError());
    } catch (...) {
        return stdStringToJstring(env, "Native error retrieval failed.");
    }
}

JNIEXPORT jstring JNICALL
Java_com_vox_assistant_ol_VoxNativeBridge_nativeGetStatusSummary(
    JNIEnv* env,
    jobject /* thiz */
) {
    try {
        const auto status = VoxEngine::instance().getStatus();
        std::ostringstream oss;
        oss << "engine=" << (status.engineName.empty() ? "unassigned" : status.engineName)
            << ";version=" << VoxEngine::version()
            << ";appId=" << (status.appId.empty() ? "unassigned" : status.appId)
            << ";state=" << VoxEngine::stateToString(status.state)
            << ";errorCode=" << VoxEngine::errorCodeToString(status.lastErrorCode)
            << ";initCount=" << status.initCount
            << ";uptimeMs=" << status.uptimeMillis;
        return stdStringToJstring(env, oss.str());
    } catch (...) {
        return stdStringToJstring(env, "state=ERROR;errorCode=INTERNAL_ERROR");
    }
}

JNIEXPORT jstring JNICALL
Java_com_vox_assistant_ol_VoxNativeBridge_nativeGetEngineVersion(
    JNIEnv* env,
    jobject /* thiz */
) {
    try {
        return stdStringToJstring(env, VoxEngine::version());
    } catch (...) {
        return stdStringToJstring(env, "UNKNOWN");
    }
}

// ==========================================
// Phase 3: Native Audio Pipeline, NR & VAD
// ==========================================

JNIEXPORT jint JNICALL
Java_com_vox_assistant_ol_VoxNativeBridge_nativeAudioInitialize(
    JNIEnv* /* env */,
    jobject /* thiz */,
    jint sampleRateHz,
    jint channels,
    jint frameSamples
) {
    try {
        if (frameSamples <= 0) {
            return static_cast<jint>(VoxAudioError::InvalidConfig);
        }
        VoxAudioStreamConfig config;
        config.sampleRateHz = static_cast<int32_t>(sampleRateHz);
        config.channels = static_cast<int32_t>(channels);
        config.frameSamples = static_cast<std::size_t>(frameSamples);
        return static_cast<jint>(VoxAudioProcessor::instance().initialize(config));
    } catch (...) {
        return static_cast<jint>(VoxAudioError::InternalError);
    }
}

JNIEXPORT jint JNICALL
Java_com_vox_assistant_ol_VoxNativeBridge_nativeAudioShutdown(
    JNIEnv* /* env */,
    jobject /* thiz */
) {
    try {
        return static_cast<jint>(VoxAudioProcessor::instance().shutdown());
    } catch (...) {
        return static_cast<jint>(VoxAudioError::InternalError);
    }
}

JNIEXPORT jboolean JNICALL
Java_com_vox_assistant_ol_VoxNativeBridge_nativeAudioIsInitialized(
    JNIEnv* /* env */,
    jobject /* thiz */
) {
    try {
        return VoxAudioProcessor::instance().isInitialized() ? JNI_TRUE : JNI_FALSE;
    } catch (...) {
        return JNI_FALSE;
    }
}

JNIEXPORT jint JNICALL
Java_com_vox_assistant_ol_VoxNativeBridge_nativeAudioReset(
    JNIEnv* /* env */,
    jobject /* thiz */
) {
    try {
        return static_cast<jint>(VoxAudioProcessor::instance().reset());
    } catch (...) {
        return static_cast<jint>(VoxAudioError::InternalError);
    }
}

JNIEXPORT jint JNICALL
Java_com_vox_assistant_ol_VoxNativeBridge_nativeAudioConfigureNoiseReduction(
    JNIEnv* /* env */,
    jobject /* thiz */,
    jboolean enabled,
    jfloat strength
) {
    try {
        return static_cast<jint>(
            VoxAudioProcessor::instance().configureNoiseReduction(
                enabled == JNI_TRUE,
                static_cast<float>(strength)
            )
        );
    } catch (...) {
        return static_cast<jint>(VoxAudioError::InternalError);
    }
}

JNIEXPORT jint JNICALL
Java_com_vox_assistant_ol_VoxNativeBridge_nativeAudioConfigureVad(
    JNIEnv* /* env */,
    jobject /* thiz */,
    jfloat sensitivity,
    jint minSpeechFrames,
    jint hangoverFrames
) {
    try {
        if (minSpeechFrames < 1 || hangoverFrames < 1) {
            return static_cast<jint>(VoxAudioError::InvalidConfig);
        }
        return static_cast<jint>(
            VoxAudioProcessor::instance().configureVad(
                static_cast<float>(sensitivity),
                static_cast<uint32_t>(minSpeechFrames),
                static_cast<uint32_t>(hangoverFrames)
            )
        );
    } catch (...) {
        return static_cast<jint>(VoxAudioError::InternalError);
    }
}

JNIEXPORT jint JNICALL
Java_com_vox_assistant_ol_VoxNativeBridge_nativeAudioSetCaptureState(
    JNIEnv* /* env */,
    jobject /* thiz */,
    jint stateOrdinal
) {
    try {
        if (stateOrdinal < 0 || stateOrdinal > static_cast<jint>(VoxCaptureState::Stopped)) {
            return static_cast<jint>(VoxAudioError::InvalidConfig);
        }
        return static_cast<jint>(
            VoxAudioProcessor::instance().setCaptureState(static_cast<VoxCaptureState>(stateOrdinal))
        );
    } catch (...) {
        return static_cast<jint>(VoxAudioError::InternalError);
    }
}

JNIEXPORT jint JNICALL
Java_com_vox_assistant_ol_VoxNativeBridge_nativeAudioRecordDroppedFrame(
    JNIEnv* /* env */,
    jobject /* thiz */
) {
    try {
        return static_cast<jint>(VoxAudioProcessor::instance().recordDroppedFrame());
    } catch (...) {
        return static_cast<jint>(VoxAudioError::InternalError);
    }
}

JNIEXPORT jint JNICALL
Java_com_vox_assistant_ol_VoxNativeBridge_nativeAudioSubmitPcm16(
    JNIEnv* env,
    jobject /* thiz */,
    jshortArray inputSamples,
    jint sampleCount,
    jshortArray denoisedOut
) {
    if (env == nullptr || inputSamples == nullptr || sampleCount <= 0) {
        return -static_cast<jint>(VoxAudioError::InvalidBuffer);
    }

    const jsize inputLength = env->GetArrayLength(inputSamples);
    if (sampleCount > inputLength) {
        return -static_cast<jint>(VoxAudioError::InvalidBuffer);
    }

    jsize outCapacity = 0;
    if (denoisedOut != nullptr) {
        outCapacity = env->GetArrayLength(denoisedOut);
        if (outCapacity < sampleCount) {
            return -static_cast<jint>(VoxAudioError::InvalidBuffer);
        }
    }

    jshort* inPtr = nullptr;
    jshort* outPtr = nullptr;
    try {
        // JNI_ABORT avoids writeback on inputSamples; denoisedOut only commits on success.
        inPtr = env->GetShortArrayElements(inputSamples, nullptr);
        if (inPtr == nullptr) {
            return -static_cast<jint>(VoxAudioError::InternalError);
        }

        if (denoisedOut != nullptr) {
            outPtr = env->GetShortArrayElements(denoisedOut, nullptr);
            if (outPtr == nullptr) {
                env->ReleaseShortArrayElements(inputSamples, inPtr, JNI_ABORT);
                return -static_cast<jint>(VoxAudioError::InternalError);
            }
        }

        VoxAudioFrameResult frameResult{};
        const VoxAudioError err = VoxAudioProcessor::instance().submitPcm16(
            reinterpret_cast<const int16_t*>(inPtr),
            static_cast<std::size_t>(sampleCount),
            reinterpret_cast<int16_t*>(outPtr),
            static_cast<std::size_t>(outCapacity),
            frameResult
        );

        env->ReleaseShortArrayElements(inputSamples, inPtr, JNI_ABORT);
        if (outPtr != nullptr) {
            const bool writeBack = (err == VoxAudioError::None && frameResult.denoisedSamplesWritten > 0);
            env->ReleaseShortArrayElements(denoisedOut, outPtr, writeBack ? 0 : JNI_ABORT);
        }

        if (err != VoxAudioError::None) {
            return -static_cast<jint>(err);
        }
        const jint vadBits = static_cast<jint>(frameResult.vadState) & 0x07;
        const jint wakeBit = frameResult.wakeTriggered ? 0x08 : 0x00;
        const jint lowNibble = vadBits | wakeBit;
        const jint maxEncodableSamples = 0x07FFFFFF;
        const jint writtenSamples =
            (frameResult.denoisedSamplesWritten > static_cast<std::size_t>(maxEncodableSamples))
                ? maxEncodableSamples
                : static_cast<jint>(frameResult.denoisedSamplesWritten);
        return (writtenSamples << 4) | lowNibble;
    } catch (...) {
        if (inPtr != nullptr) {
            env->ReleaseShortArrayElements(inputSamples, inPtr, JNI_ABORT);
        }
        if (outPtr != nullptr) {
            env->ReleaseShortArrayElements(denoisedOut, outPtr, JNI_ABORT);
        }
        return -static_cast<jint>(VoxAudioError::InternalError);
    }
}

JNIEXPORT jint JNICALL
Java_com_vox_assistant_ol_VoxNativeBridge_nativeAudioGetVadState(
    JNIEnv* /* env */,
    jobject /* thiz */
) {
    try {
        if (!VoxAudioProcessor::instance().isInitialized()) {
            return -1;
        }
        return static_cast<jint>(VoxAudioProcessor::instance().getVadState());
    } catch (...) {
        return -static_cast<jint>(VoxAudioError::InternalError);
    }
}

JNIEXPORT jstring JNICALL
Java_com_vox_assistant_ol_VoxNativeBridge_nativeAudioGetDiagnostics(
    JNIEnv* env,
    jobject /* thiz */
) {
    try {
        const auto s = VoxAudioProcessor::instance().getStats();
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(4)
            << "engineReady=" << (VoxEngine::instance().isReadyLockFree() ? "true" : "false")
            << ";initialized=" << (s.initialized ? "true" : "false")
            << ";sampleRate=" << s.sampleRateHz
            << ";channels=" << s.channels
            << ";frameSamples=" << s.frameSamples
            << ";captureState=" << captureStateToString(s.captureState)
            << ";nrEnabled=" << (s.noiseReductionEnabled ? "true" : "false")
            << ";nrStrength=" << s.noiseReductionStrength
            << ";vadSensitivity=" << s.vadSensitivity
            << ";vadState=" << vadStateToString(s.lastFrame.vadState)
            << ";inputRms=" << s.lastFrame.inputRms
            << ";outputRms=" << s.lastFrame.outputRms
            << ";noiseFloorRms=" << s.lastFrame.noiseFloorRms
            << ";snrDb=" << s.lastFrame.estimatedSnrDb
            << ";frames=" << s.framesProcessed
            << ";droppedFrames=" << s.droppedFrames
            << ";overflow=" << s.overflowCount
            << ";underflow=" << s.underflowCount
            << ";tsUs=" << s.lastFrame.timestampUs;
        return stdStringToJstring(env, oss.str());
    } catch (...) {
        return stdStringToJstring(env, "engineReady=false;initialized=false;error=INTERNAL_ERROR");
    }
}

// ==========================================
// Phase 4A-4C: Native Wake Word Control & Trigger Bridge
// ==========================================

JNIEXPORT jint JNICALL
Java_com_vox_assistant_ol_VoxNativeBridge_nativeWakeInitialize(
    JNIEnv* /* env */,
    jobject /* thiz */
) {
    try {
        VoxWakeWordConfig config;
        config.enabled = false;
        return static_cast<jint>(VoxWakeWordEngine::instance().initialize(config));
    } catch (...) {
        return static_cast<jint>(VoxWakeError::InternalError);
    }
}

JNIEXPORT jint JNICALL
Java_com_vox_assistant_ol_VoxNativeBridge_nativeWakeShutdown(
    JNIEnv* /* env */,
    jobject /* thiz */
) {
    try {
        return static_cast<jint>(VoxWakeWordEngine::instance().shutdown());
    } catch (...) {
        return static_cast<jint>(VoxWakeError::InternalError);
    }
}

JNIEXPORT jint JNICALL
Java_com_vox_assistant_ol_VoxNativeBridge_nativeWakeReset(
    JNIEnv* /* env */,
    jobject /* thiz */
) {
    try {
        return static_cast<jint>(VoxWakeWordEngine::instance().reset());
    } catch (...) {
        return static_cast<jint>(VoxWakeError::InternalError);
    }
}

JNIEXPORT jint JNICALL
Java_com_vox_assistant_ol_VoxNativeBridge_nativeWakeConfigure(
    JNIEnv* /* env */,
    jobject /* thiz */,
    jboolean enabled,
    jint phraseOrdinal,
    jfloat sensitivity,
    jint cooldownMs
) {
    try {
        const VoxWakePhraseId phrase = VoxWakeWordTemplateBank::phraseIdFromOrdinal(phraseOrdinal);
        if (phrase == VoxWakePhraseId::None || cooldownMs < 0) {
            return static_cast<jint>(VoxWakeError::InvalidConfig);
        }
        VoxWakeWordConfig config;
        config.enabled = (enabled == JNI_TRUE);
        config.activePhrase = phrase;
        config.sensitivity = static_cast<float>(sensitivity);
        config.cooldownMs = static_cast<uint32_t>(cooldownMs);
        return static_cast<jint>(VoxWakeWordEngine::instance().configure(config));
    } catch (...) {
        return static_cast<jint>(VoxWakeError::InternalError);
    }
}

JNIEXPORT jint JNICALL
Java_com_vox_assistant_ol_VoxNativeBridge_nativeWakeSetPaused(
    JNIEnv* /* env */,
    jobject /* thiz */,
    jboolean paused
) {
    try {
        return static_cast<jint>(VoxWakeWordEngine::instance().setPaused(paused == JNI_TRUE));
    } catch (...) {
        return static_cast<jint>(VoxWakeError::InternalError);
    }
}

JNIEXPORT jlong JNICALL
Java_com_vox_assistant_ol_VoxNativeBridge_nativeWakeConsumeLastTrigger(
    JNIEnv* /* env */,
    jobject /* thiz */
) {
    try {
        const auto ev = VoxWakeWordEngine::instance().consumeLastTrigger();
        if (!ev.valid || ev.phraseId == VoxWakePhraseId::None) {
            return 0L;
        }
        const uint64_t phraseByte = static_cast<uint64_t>(static_cast<int32_t>(ev.phraseId) & 0xFF);
        const uint64_t confQ8 = static_cast<uint64_t>(
            std::clamp(static_cast<int32_t>(ev.confidence * 255.0f + 0.5f), 0, 255)
        );
        const uint64_t seqBits = ev.triggerSequence & 0x0000FFFFFFFFFFFFULL;
        return static_cast<jlong>((seqBits << 16) | (confQ8 << 8) | phraseByte);
    } catch (...) {
        return 0L;
    }
}

JNIEXPORT jint JNICALL
Java_com_vox_assistant_ol_VoxNativeBridge_nativeWakeGetCalibrationStatus(
    JNIEnv* /* env */,
    jobject /* thiz */
) {
    try {
        return static_cast<jint>(VoxWakeWordEngine::instance().getCalibrationStatus());
    } catch (...) {
        return 0;
    }
}

JNIEXPORT jstring JNICALL
Java_com_vox_assistant_ol_VoxNativeBridge_nativeWakeGetDiagnostics(
    JNIEnv* env,
    jobject /* thiz */
) {
    try {
        const auto d = VoxWakeWordEngine::instance().getDiagnostics();
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(2)
            << "engineReady=" << (VoxEngine::instance().isReadyLockFree() ? "true" : "false")
            << ";initialized=" << (d.initialized ? "true" : "false")
            << ";enabled=" << (d.enabled ? "true" : "false")
            << ";paused=" << (d.paused ? "true" : "false")
            << ";phrase=" << wakePhraseToString(d.activePhrase)
            << ";calibration=" << calibrationStatusToString(d.calibrationStatus)
            << ";mode=" << activityModeToString(d.activityMode)
            << ";sensitivity=" << d.sensitivity
            << ";latencyUs=" << d.algorithmicLatencyUs
            << ";frames=" << d.framesProcessed
            << ";featFrames=" << d.featureFramesProduced
            << ";softOnsets=" << d.softOnsetActivations
            << ";triggers=" << d.triggerCount;
        std::string summary = oss.str();
        if (summary.size() > 512U) {
            summary.resize(512U);
        }
        return stdStringToJstring(env, summary);
    } catch (...) {
        return stdStringToJstring(env, "engineReady=false;initialized=false;calibration=NOT_CALIBRATED");
    }
}

JNIEXPORT jint JNICALL
Java_com_vox_assistant_ol_VoxNativeBridge_nativeWakeClearTemplates(
    JNIEnv* /* env */,
    jobject /* thiz */
) {
    try {
        return static_cast<jint>(VoxWakeWordEngine::instance().clearTemplates());
    } catch (...) {
        return static_cast<jint>(VoxWakeError::InternalError);
    }
}

JNIEXPORT jint JNICALL
Java_com_vox_assistant_ol_VoxNativeBridge_nativeWakeGetTemplateCounts(
    JNIEnv* /* env */,
    jobject /* thiz */
) {
    try {
        std::size_t pos = 0u;
        std::size_t neg = 0u;
        VoxWakeWordEngine::instance().getTemplateCounts(pos, neg);
        const jint posClamped = static_cast<jint>(std::min<std::size_t>(pos, 0xFFFFu));
        const jint negClamped = static_cast<jint>(std::min<std::size_t>(neg, 0xFFFFu));
        return (posClamped << 16) | negClamped;
    } catch (...) {
        return 0;
    }
}

JNIEXPORT jint JNICALL
Java_com_vox_assistant_ol_VoxNativeBridge_nativeWakeInstallTemplateBank(
    JNIEnv* env,
    jobject /* thiz */,
    jintArray phraseOrdinals,
    jbooleanArray isNegativeFlags,
    jintArray frameCounts,
    jfloatArray flatFeatures,
    jfloat falseRejectRate,
    jfloat falseAcceptRate,
    jfloat minMargin
) {
    if (env == nullptr || phraseOrdinals == nullptr || isNegativeFlags == nullptr ||
        frameCounts == nullptr || flatFeatures == nullptr) {
        return static_cast<jint>(VoxWakeError::InvalidConfig);
    }
    try {
        const jsize count = env->GetArrayLength(phraseOrdinals);
        if (count <= 0 || count > static_cast<jsize>(kWakeMaxTemplatesPerBank * 2u)) {
            return static_cast<jint>(VoxWakeError::InvalidConfig);
        }
        if (env->GetArrayLength(isNegativeFlags) != count ||
            env->GetArrayLength(frameCounts) != count) {
            return static_cast<jint>(VoxWakeError::InvalidConfig);
        }
        const jsize totalFloats = env->GetArrayLength(flatFeatures);
        if (totalFloats <= 0) {
            return static_cast<jint>(VoxWakeError::InvalidBuffer);
        }

        jint* ordPtr = env->GetIntArrayElements(phraseOrdinals, nullptr);
        jboolean* negPtr = env->GetBooleanArrayElements(isNegativeFlags, nullptr);
        jint* frmPtr = env->GetIntArrayElements(frameCounts, nullptr);
        jfloat* featPtr = env->GetFloatArrayElements(flatFeatures, nullptr);

        auto releaseAll = [&]() noexcept {
            if (ordPtr != nullptr) env->ReleaseIntArrayElements(phraseOrdinals, ordPtr, JNI_ABORT);
            if (negPtr != nullptr) env->ReleaseBooleanArrayElements(isNegativeFlags, negPtr, JNI_ABORT);
            if (frmPtr != nullptr) env->ReleaseIntArrayElements(frameCounts, frmPtr, JNI_ABORT);
            if (featPtr != nullptr) env->ReleaseFloatArrayElements(flatFeatures, featPtr, JNI_ABORT);
        };

        if (ordPtr == nullptr || negPtr == nullptr || frmPtr == nullptr || featPtr == nullptr) {
            releaseAll();
            return static_cast<jint>(VoxWakeError::InvalidBuffer);
        }

        std::vector<VoxWakeTemplate> templates;
        templates.reserve(static_cast<std::size_t>(count));
        std::size_t offset = 0u;
        const std::size_t totalFloatCount = static_cast<std::size_t>(totalFloats);
        for (jsize i = 0; i < count; ++i) {
            const jint frames = frmPtr[i];
            if (frames < static_cast<jint>(kWakeMinPhraseFrames) ||
                frames > static_cast<jint>(kWakeMaxPhraseFrames)) {
                releaseAll();
                return static_cast<jint>(VoxWakeError::InvalidConfig);
            }
            const std::size_t needed = static_cast<std::size_t>(frames) * kWakeFeatureDim;
            if (needed > totalFloatCount || offset > totalFloatCount - needed) {
                releaseAll();
                return static_cast<jint>(VoxWakeError::InvalidBuffer);
            }
            VoxWakeTemplate tmpl{};
            tmpl.isNegativeConfusable = (negPtr[i] == JNI_TRUE);
            if (tmpl.isNegativeConfusable) {
                tmpl.phraseId = VoxWakePhraseId::None;
                tmpl.label = "hard_negative";
            } else {
                tmpl.phraseId = VoxWakeWordTemplateBank::phraseIdFromOrdinal(ordPtr[i]);
                if (tmpl.phraseId == VoxWakePhraseId::None) {
                    releaseAll();
                    return static_cast<jint>(VoxWakeError::InvalidConfig);
                }
            }
            tmpl.frameCount = static_cast<std::size_t>(frames);
            tmpl.features.assign(featPtr + offset, featPtr + offset + needed);
            offset += needed;
            if (!tmpl.isValid()) {
                releaseAll();
                return static_cast<jint>(VoxWakeError::InvalidConfig);
            }
            templates.push_back(std::move(tmpl));
        }
        releaseAll();

        if (offset != totalFloatCount) {
            return static_cast<jint>(VoxWakeError::InvalidBuffer);
        }

        VoxWakeLocalEvalMetrics metrics{};
        metrics.falseRejectRate = falseRejectRate;
        metrics.falseAcceptRate = falseAcceptRate;
        metrics.minPositiveNegativeMargin = minMargin;

        return static_cast<jint>(
            VoxWakeWordEngine::instance().installLocalCalibratedTemplateBank(templates, metrics)
        );
    } catch (...) {
        return static_cast<jint>(VoxWakeError::InternalError);
    }
}

// ==========================================
// Phase 5F: OL-STT Native Inference Bridge
// ==========================================

JNIEXPORT jint JNICALL
Java_com_vox_assistant_ol_VoxNativeBridge_nativeSttInitialize(
    JNIEnv* env,
    jobject /* thiz */,
    jstring modelFilePath,
    jstring allowedRootDir
) {
    try {
        std::string filePath;
        std::string rootDir;
        if (!jstringToStdStringStrict(env, modelFilePath, filePath) ||
            !jstringToStdStringStrict(env, allowedRootDir, rootDir)) {
            VoxSttBridgeState& state = sttBridge();
            std::lock_guard<std::mutex> metaLock(state.metaMutex);
            state.snapshot.lastErrorCode = static_cast<int32_t>(OlModelError::InvalidArgument);
            state.snapshot.lastStage = static_cast<int32_t>(OlSttPipelineStage::Validation);
            state.snapshot.lastLoaderError = static_cast<int32_t>(OlSttError::InvalidArgument);
            state.snapshot.lastFrontendError = static_cast<int32_t>(VoxAcousticError::None);
            state.snapshot.lastErrorMessage = "Model file path or root directory is null, empty, or invalid.";
            return static_cast<jint>(OlModelError::InvalidArgument);
        }

        VoxSttBridgeState& state = sttBridge();
        std::lock_guard<std::mutex> lifeLock(state.lifecycleMutex);
        if (state.pipeline.isInitialized()) {
            std::lock_guard<std::mutex> metaLock(state.metaMutex);
            state.snapshot.lastErrorCode = static_cast<int32_t>(OlModelError::AlreadyInitialized);
            state.snapshot.lastStage = static_cast<int32_t>(OlSttPipelineStage::Initialization);
            state.snapshot.lastLoaderError = static_cast<int32_t>(OlSttError::None);
            state.snapshot.lastFrontendError = static_cast<int32_t>(VoxAcousticError::None);
            state.snapshot.lastErrorMessage = "OL-STT pipeline is already initialized.";
            return static_cast<jint>(OlModelError::AlreadyInitialized);
        }

#if !VOX_JNI_HAS_POSIX_FS
        updateSnapshotFromPipelineLocked(
            state,
            OlModelError::InvalidArgument,
            OlSttPipelineStage::Initialization,
            OlSttError::InternalError,
            VoxAcousticError::None,
            "POSIX file loading is not available on this platform."
        );
        return static_cast<jint>(OlModelError::InvalidArgument);
#else
        std::vector<uint8_t> containerBytes;
        OlSttError loaderErr = OlSttError::None;
        std::string errMessage;
        const OlModelError readErr = readApprovedModelFile(
            filePath.c_str(),
            rootDir.c_str(),
            containerBytes,
            loaderErr,
            errMessage
        );
        if (readErr != OlModelError::None) {
            wipeByteBuffer(containerBytes.data(), containerBytes.size());
            updateSnapshotFromPipelineLocked(
                state,
                readErr,
                OlSttPipelineStage::Validation,
                loaderErr,
                VoxAcousticError::None,
                errMessage
            );
            return static_cast<jint>(readErr);
        }

        OlSttError pipelineLoaderErr = OlSttError::None;
        const OlModelError initErr = state.pipeline.initializeFromContainerBytes(
            containerBytes.data(),
            containerBytes.size(),
            OlSttPipelineLimits{},
            &pipelineLoaderErr
        );
        wipeByteBuffer(containerBytes.data(), containerBytes.size());
        containerBytes.clear();

        if (initErr != OlModelError::None) {
            const std::string msg = state.pipeline.lastErrorMessage().empty()
                ? "Failed to initialize OL-STT pipeline from container."
                : state.pipeline.lastErrorMessage();
            updateSnapshotFromPipelineLocked(
                state,
                initErr,
                OlSttPipelineStage::Initialization,
                pipelineLoaderErr,
                VoxAcousticError::None,
                msg
            );
            return static_cast<jint>(initErr);
        }

        {
            std::lock_guard<std::mutex> metaLock(state.metaMutex);
            state.cancelFlag.store(false, std::memory_order_release);
            state.inferenceActive = false;
        }
        updateSnapshotFromPipelineLocked(
            state,
            OlModelError::None,
            OlSttPipelineStage::None,
            OlSttError::None,
            VoxAcousticError::None,
            ""
        );
        return static_cast<jint>(OlModelError::None);
#endif
    } catch (const std::bad_alloc&) {
        return static_cast<jint>(OlModelError::OutOfMemory);
    } catch (...) {
        return static_cast<jint>(OlModelError::InvalidModelState);
    }
}

JNIEXPORT jboolean JNICALL
Java_com_vox_assistant_ol_VoxNativeBridge_nativeSttIsInitialized(
    JNIEnv* /* env */,
    jobject /* thiz */
) {
    try {
        VoxSttBridgeState& state = sttBridge();
        std::lock_guard<std::mutex> metaLock(state.metaMutex);
        return state.snapshot.initialized ? JNI_TRUE : JNI_FALSE;
    } catch (...) {
        return JNI_FALSE;
    }
}

JNIEXPORT jstring JNICALL
Java_com_vox_assistant_ol_VoxNativeBridge_nativeSttGetStatus(
    JNIEnv* env,
    jobject /* thiz */
) {
    try {
        VoxSttSnapshot snap;
        {
            VoxSttBridgeState& state = sttBridge();
            std::lock_guard<std::mutex> metaLock(state.metaMutex);
            snap = state.snapshot;
        }
        std::ostringstream oss;
        oss << "initialized=" << (snap.initialized ? "true" : "false")
            << ";structurallyValid=" << (snap.structurallyValid ? "true" : "false")
            << ";authentic=" << (snap.authenticModel ? "true" : "false")
            << ";productionReady=" << (snap.productionReady ? "true" : "false")
            << ";inputDim=" << snap.inputDim
            << ";vocabSize=" << snap.vocabSize
            << ";blankId=" << snap.blankId
            << ";maxFrames=" << snap.maxFrames
            << ";maxSamples=" << snap.maxSamples
            << ";scratchBytes=" << snap.scratchBytes
            << ";lastErrorCode=" << snap.lastErrorCode
            << ";lastStage=" << snap.lastStage
            << ";lastLoaderError=" << snap.lastLoaderError
            << ";lastFrontendError=" << snap.lastFrontendError;
        return stdStringToJstring(env, oss.str());
    } catch (...) {
        return stdStringToJstring(
            env,
            "initialized=false;structurallyValid=false;authentic=false;productionReady=false"
        );
    }
}

JNIEXPORT jstring JNICALL
Java_com_vox_assistant_ol_VoxNativeBridge_nativeSttGetLastError(
    JNIEnv* env,
    jobject /* thiz */
) {
    try {
        std::string message;
        {
            VoxSttBridgeState& state = sttBridge();
            std::lock_guard<std::mutex> metaLock(state.metaMutex);
            message = state.snapshot.lastErrorMessage;
        }
        return stdStringToJstring(env, message);
    } catch (...) {
        return stdStringToJstring(env, "Native STT error retrieval failed.");
    }
}

JNIEXPORT jbyteArray JNICALL
Java_com_vox_assistant_ol_VoxNativeBridge_nativeSttRecognizePcm16(
    JNIEnv* env,
    jobject /* thiz */,
    jshortArray pcmSamples,
    jint sampleCount,
    jintArray outMeta
) {
    if (env == nullptr || pcmSamples == nullptr || outMeta == nullptr) {
        writeSttOutMeta(
            env, outMeta,
            static_cast<int32_t>(OlModelError::InvalidArgument),
            static_cast<int32_t>(OlSttPipelineStage::Validation),
            static_cast<int32_t>(OlSttError::None),
            static_cast<int32_t>(VoxAcousticError::None),
            0, 0
        );
        return nullptr;
    }

    const jsize metaLen = env->GetArrayLength(outMeta);
    if (env->ExceptionCheck()) {
        env->ExceptionClear();
        return nullptr;
    }
    if (metaLen < kSttOutMetaLength) {
        return nullptr;
    }

    if (sampleCount == 0) {
        writeSttOutMeta(
            env, outMeta,
            static_cast<int32_t>(OlModelError::EmptyInput),
            static_cast<int32_t>(OlSttPipelineStage::Validation),
            static_cast<int32_t>(OlSttError::None),
            static_cast<int32_t>(VoxAcousticError::None),
            0, 0
        );
        return nullptr;
    }

    const jsize inputLen = env->GetArrayLength(pcmSamples);
    if (env->ExceptionCheck()) {
        env->ExceptionClear();
        writeSttOutMeta(
            env, outMeta,
            static_cast<int32_t>(OlModelError::InvalidArgument),
            static_cast<int32_t>(OlSttPipelineStage::Validation),
            static_cast<int32_t>(OlSttError::None),
            static_cast<int32_t>(VoxAcousticError::None),
            0, 0
        );
        return nullptr;
    }
    if (sampleCount < 0 || sampleCount > inputLen ||
        static_cast<std::size_t>(sampleCount) > kMaxPipelineInputSamples) {
        writeSttOutMeta(
            env, outMeta,
            static_cast<int32_t>(OlModelError::InvalidArgument),
            static_cast<int32_t>(OlSttPipelineStage::Validation),
            static_cast<int32_t>(OlSttError::None),
            static_cast<int32_t>(VoxAcousticError::None),
            0, 0
        );
        return nullptr;
    }

    jshort* inPtr = nullptr;
    try {
        VoxSttBridgeState& state = sttBridge();
        std::lock_guard<std::mutex> lifeLock(state.lifecycleMutex);
        if (!state.pipeline.isInitialized()) {
            const std::string msg = "OL-STT pipeline is not initialized.";
            updateSnapshotFromPipelineLocked(
                state,
                OlModelError::NotInitialized,
                OlSttPipelineStage::Validation,
                OlSttError::None,
                VoxAcousticError::None,
                msg
            );
            writeSttOutMeta(
                env, outMeta,
                static_cast<int32_t>(OlModelError::NotInitialized),
                static_cast<int32_t>(OlSttPipelineStage::Validation),
                static_cast<int32_t>(OlSttError::None),
                static_cast<int32_t>(VoxAcousticError::None),
                0, 0
            );
            return nullptr;
        }

        inPtr = env->GetShortArrayElements(pcmSamples, nullptr);
        if (inPtr == nullptr || env->ExceptionCheck()) {
            if (env->ExceptionCheck()) {
                env->ExceptionClear();
            }
            if (inPtr != nullptr) {
                env->ReleaseShortArrayElements(pcmSamples, inPtr, JNI_ABORT);
                inPtr = nullptr;
            }
            writeSttOutMeta(
                env, outMeta,
                static_cast<int32_t>(OlModelError::OutOfMemory),
                static_cast<int32_t>(OlSttPipelineStage::Validation),
                static_cast<int32_t>(OlSttError::None),
                static_cast<int32_t>(VoxAcousticError::None),
                0, 0
            );
            return nullptr;
        }

        struct InferenceActiveGuard {
            VoxSttBridgeState& state;
            explicit InferenceActiveGuard(VoxSttBridgeState& s) noexcept : state(s) {
                std::lock_guard<std::mutex> metaLock(state.metaMutex);
                state.cancelFlag.store(false, std::memory_order_release);
                state.inferenceActive = true;
            }
            ~InferenceActiveGuard() {
                std::lock_guard<std::mutex> metaLock(state.metaMutex);
                state.inferenceActive = false;
                state.cancelFlag.store(false, std::memory_order_release);
            }
        };

        OlSttPipelineResult result;
        OlModelError err = OlModelError::InvalidModelState;
        {
            InferenceActiveGuard activeGuard(state);
            err = state.pipeline.recognizeUtterance(
                reinterpret_cast<const int16_t*>(inPtr),
                static_cast<std::size_t>(sampleCount),
                result,
                &state.cancelFlag
            );
        }

        // Read-only PCM input: JNI_ABORT avoids unnecessary heap writeback.
        env->ReleaseShortArrayElements(pcmSamples, inPtr, JNI_ABORT);
        inPtr = nullptr;

        updateSnapshotFromPipelineLocked(
            state,
            err,
            result.stage,
            result.loaderError,
            result.frontendError,
            err == OlModelError::None ? std::string() : result.errorMessage
        );

        writeSttOutMeta(
            env, outMeta,
            static_cast<int32_t>(err),
            static_cast<int32_t>(result.stage),
            static_cast<int32_t>(result.loaderError),
            static_cast<int32_t>(result.frontendError),
            clampSizeToJint(result.featureFramesProduced),
            clampSizeToJint(result.tokenIds.size())
        );

        if (err != OlModelError::None) {
            wipeStringBuffer(result.text);
            return nullptr;
        }

        constexpr std::size_t kMaxJsize = static_cast<std::size_t>(std::numeric_limits<jsize>::max());
        if (result.text.size() > kMaxJsize) {
            wipeStringBuffer(result.text);
            writeSttOutMeta(
                env, outMeta,
                static_cast<int32_t>(OlModelError::AllocationLimitExceeded),
                static_cast<int32_t>(OlSttPipelineStage::CtcDecode),
                static_cast<int32_t>(OlSttError::None),
                static_cast<int32_t>(VoxAcousticError::None),
                clampSizeToJint(result.featureFramesProduced),
                clampSizeToJint(result.tokenIds.size())
            );
            return nullptr;
        }

        // Return raw RFC 3629 UTF-8 bytes to avoid JNI Modified UTF-8 issues (e.g. supplementary code points).
        const jsize byteLen = static_cast<jsize>(result.text.size());
        jbyteArray utf8Bytes = env->NewByteArray(byteLen);
        if (utf8Bytes == nullptr || env->ExceptionCheck()) {
            if (env->ExceptionCheck()) {
                env->ExceptionClear();
            }
            wipeStringBuffer(result.text);
            writeSttOutMeta(
                env, outMeta,
                static_cast<int32_t>(OlModelError::OutOfMemory),
                static_cast<int32_t>(OlSttPipelineStage::CtcDecode),
                static_cast<int32_t>(OlSttError::None),
                static_cast<int32_t>(VoxAcousticError::None),
                clampSizeToJint(result.featureFramesProduced),
                clampSizeToJint(result.tokenIds.size())
            );
            return nullptr;
        }
        if (byteLen > 0) {
            env->SetByteArrayRegion(
                utf8Bytes,
                0,
                byteLen,
                reinterpret_cast<const jbyte*>(result.text.data())
            );
            if (env->ExceptionCheck()) {
                env->ExceptionClear();
                wipeStringBuffer(result.text);
                writeSttOutMeta(
                    env, outMeta,
                    static_cast<int32_t>(OlModelError::OutOfMemory),
                    static_cast<int32_t>(OlSttPipelineStage::CtcDecode),
                    static_cast<int32_t>(OlSttError::None),
                    static_cast<int32_t>(VoxAcousticError::None),
                    clampSizeToJint(result.featureFramesProduced),
                    clampSizeToJint(result.tokenIds.size())
                );
                return nullptr;
            }
        }
        wipeStringBuffer(result.text);
        return utf8Bytes;
    } catch (const std::bad_alloc&) {
        if (inPtr != nullptr) {
            env->ReleaseShortArrayElements(pcmSamples, inPtr, JNI_ABORT);
        }
        writeSttOutMeta(
            env, outMeta,
            static_cast<int32_t>(OlModelError::OutOfMemory),
            static_cast<int32_t>(OlSttPipelineStage::Validation),
            static_cast<int32_t>(OlSttError::None),
            static_cast<int32_t>(VoxAcousticError::None),
            0, 0
        );
        return nullptr;
    } catch (...) {
        if (inPtr != nullptr) {
            env->ReleaseShortArrayElements(pcmSamples, inPtr, JNI_ABORT);
        }
        writeSttOutMeta(
            env, outMeta,
            static_cast<int32_t>(OlModelError::InvalidModelState),
            static_cast<int32_t>(OlSttPipelineStage::Validation),
            static_cast<int32_t>(OlSttError::None),
            static_cast<int32_t>(VoxAcousticError::None),
            0, 0
        );
        return nullptr;
    }
}

JNIEXPORT void JNICALL
Java_com_vox_assistant_ol_VoxNativeBridge_nativeSttCancel(
    JNIEnv* /* env */,
    jobject /* thiz */
) {
    try {
        VoxSttBridgeState& state = sttBridge();
        std::lock_guard<std::mutex> metaLock(state.metaMutex);
        if (state.inferenceActive) {
            state.cancelFlag.store(true, std::memory_order_release);
        }
    } catch (...) {
        // Cancellation is best-effort and never throws across JNI.
    }
}

JNIEXPORT jint JNICALL
Java_com_vox_assistant_ol_VoxNativeBridge_nativeSttReset(
    JNIEnv* /* env */,
    jobject /* thiz */
) {
    try {
        VoxSttBridgeState& state = sttBridge();
        std::lock_guard<std::mutex> lifeLock(state.lifecycleMutex);
        {
            std::lock_guard<std::mutex> metaLock(state.metaMutex);
            state.cancelFlag.store(false, std::memory_order_release);
            state.inferenceActive = false;
        }
        const OlModelError err = state.pipeline.reset();
        updateSnapshotFromPipelineLocked(
            state,
            err,
            OlSttPipelineStage::None,
            OlSttError::None,
            VoxAcousticError::None,
            err == OlModelError::None ? std::string() : state.pipeline.lastErrorMessage()
        );
        return static_cast<jint>(err);
    } catch (...) {
        return static_cast<jint>(OlModelError::InvalidModelState);
    }
}

JNIEXPORT jint JNICALL
Java_com_vox_assistant_ol_VoxNativeBridge_nativeSttShutdown(
    JNIEnv* /* env */,
    jobject /* thiz */
) {
    try {
        VoxSttBridgeState& state = sttBridge();
        {
            // Promptly cancel any in-flight inference before waiting for lifecycleMutex.
            std::lock_guard<std::mutex> metaLock(state.metaMutex);
            if (state.inferenceActive) {
                state.cancelFlag.store(true, std::memory_order_release);
            }
        }
        std::lock_guard<std::mutex> lifeLock(state.lifecycleMutex);
        const OlModelError err = state.pipeline.shutdown();
        {
            std::lock_guard<std::mutex> metaLock(state.metaMutex);
            state.inferenceActive = false;
            state.cancelFlag.store(false, std::memory_order_release);
        }
        updateSnapshotFromPipelineLocked(
            state,
            err == OlModelError::None ? OlModelError::NotInitialized : err,
            OlSttPipelineStage::None,
            OlSttError::None,
            VoxAcousticError::None,
            err == OlModelError::None ? "OL-STT pipeline shut down." : state.pipeline.lastErrorMessage()
        );
        return static_cast<jint>(err);
    } catch (...) {
        return static_cast<jint>(OlModelError::InvalidModelState);
    }
}

JNIEXPORT jint JNICALL
Java_com_vox_assistant_ol_VoxNativeBridge_nativeSttReplaceModel(
    JNIEnv* env,
    jobject /* thiz */,
    jstring modelFilePath,
    jstring allowedRootDir
) {
    try {
        std::string filePath;
        std::string rootDir;
        if (!jstringToStdStringStrict(env, modelFilePath, filePath) ||
            !jstringToStdStringStrict(env, allowedRootDir, rootDir) ||
            filePath.empty() || rootDir.empty()) {
            VoxSttBridgeState& state = sttBridge();
            std::lock_guard<std::mutex> metaLock(state.metaMutex);
            state.snapshot.lastErrorCode = static_cast<int32_t>(OlModelError::InvalidArgument);
            state.snapshot.lastStage = static_cast<int32_t>(OlSttPipelineStage::Validation);
            state.snapshot.lastLoaderError = static_cast<int32_t>(OlSttError::InvalidArgument);
            state.snapshot.lastFrontendError = static_cast<int32_t>(VoxAcousticError::None);
            state.snapshot.lastErrorMessage = "Model file path or root directory is null, empty, or invalid.";
            return static_cast<jint>(OlModelError::InvalidArgument);
        }

        VoxSttBridgeState& state = sttBridge();
        {
            // Promptly cancel any in-flight inference before acquiring lifecycleMutex.
            std::lock_guard<std::mutex> metaLock(state.metaMutex);
            if (state.inferenceActive) {
                state.cancelFlag.store(true, std::memory_order_release);
            }
        }
        std::lock_guard<std::mutex> lifeLock(state.lifecycleMutex);
#if !VOX_JNI_HAS_POSIX_FS
        return static_cast<jint>(OlModelError::InvalidArgument);
#else
        std::vector<uint8_t> containerBytes;
        OlSttError loaderErr = OlSttError::None;
        std::string errMessage;
        const OlModelError readErr = readApprovedModelFile(
            filePath.c_str(),
            rootDir.c_str(),
            containerBytes,
            loaderErr,
            errMessage
        );
        if (readErr != OlModelError::None) {
            wipeByteBuffer(containerBytes.data(), containerBytes.size());
            updateSnapshotFromPipelineLocked(
                state,
                readErr,
                OlSttPipelineStage::Validation,
                loaderErr,
                VoxAcousticError::None,
                errMessage
            );
            return static_cast<jint>(readErr);
        }

        // Cleanly shut down and wipe any previous model before loading the replacement.
        (void)state.pipeline.shutdown();
        OlSttError pipelineLoaderErr = OlSttError::None;
        const OlModelError initErr = state.pipeline.initializeFromContainerBytes(
            containerBytes.data(),
            containerBytes.size(),
            OlSttPipelineLimits{},
            &pipelineLoaderErr
        );
        wipeByteBuffer(containerBytes.data(), containerBytes.size());
        containerBytes.clear();

        {
            std::lock_guard<std::mutex> metaLock(state.metaMutex);
            state.cancelFlag.store(false, std::memory_order_release);
            state.inferenceActive = false;
        }
        if (initErr != OlModelError::None) {
            (void)state.pipeline.shutdown();
            const std::string msg = state.pipeline.lastErrorMessage().empty()
                ? "Failed to initialize replacement OL-STT model."
                : state.pipeline.lastErrorMessage();
            updateSnapshotFromPipelineLocked(
                state,
                initErr,
                OlSttPipelineStage::Initialization,
                pipelineLoaderErr,
                VoxAcousticError::None,
                msg
            );
            return static_cast<jint>(initErr);
        }

        updateSnapshotFromPipelineLocked(
            state,
            OlModelError::None,
            OlSttPipelineStage::None,
            OlSttError::None,
            VoxAcousticError::None,
            ""
        );
        return static_cast<jint>(OlModelError::None);
#endif
    } catch (const std::bad_alloc&) {
        return static_cast<jint>(OlModelError::OutOfMemory);
    } catch (...) {
        return static_cast<jint>(OlModelError::InvalidModelState);
    }
}

}  // extern "C"
