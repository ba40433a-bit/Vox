#include "VoxEngine.h"
#include "VoxAudioProcessor.h"
#include "VoxNativeLogger.h"
#include "VoxWakeWordEngine.h"

#include <exception>

namespace vox::native {

VoxEngine& VoxEngine::instance() {
    static VoxEngine engine;
    return engine;
}

VoxErrorCode VoxEngine::initialize(const VoxEngineConfig& config) {
    std::lock_guard<std::mutex> lock(mutex_);

    if (state_ == VoxEngineState::Ready) {
        lastErrorCode_ = VoxErrorCode::AlreadyInitialized;
        lastErrorMessage_ = "VoxEngine is already initialized.";
        VoxNativeLogger::log(LogLevel::Warn, lastErrorMessage_.c_str());
        return lastErrorCode_;
    }

    if (state_ == VoxEngineState::Initializing || state_ == VoxEngineState::ShuttingDown) {
        lastErrorCode_ = VoxErrorCode::InvalidStateTransition;
        lastErrorMessage_ = "VoxEngine cannot initialize during a transition state.";
        VoxNativeLogger::log(LogLevel::Warn, lastErrorMessage_.c_str());
        return lastErrorCode_;
    }

    std::string validationError;
    if (!config.isValid(validationError)) {
        ready_.store(false, std::memory_order_release);
        state_ = VoxEngineState::Error;
        lastErrorCode_ = VoxErrorCode::InvalidConfig;
        lastErrorMessage_ = validationError;
        VoxNativeLogger::log(LogLevel::Error, lastErrorMessage_.c_str());
        return lastErrorCode_;
    }

    try {
        ready_.store(false, std::memory_order_release);
        state_ = VoxEngineState::Initializing;
        VoxNativeLogger::setDebugEnabled(config.enableDebugLogging);
        activeConfig_ = config;
        initTimestamp_ = std::chrono::steady_clock::now();
        hasInitTimestamp_ = true;
        ++initCount_;
        lastErrorCode_ = VoxErrorCode::None;
        lastErrorMessage_.clear();
        state_ = VoxEngineState::Ready;
        ready_.store(true, std::memory_order_release);

        VoxNativeLogger::log(LogLevel::Info, "VoxEngine initialized cleanly (Phase 2 core).");
        return VoxErrorCode::None;
    } catch (const std::exception& ex) {
        ready_.store(false, std::memory_order_release);
        state_ = VoxEngineState::Error;
        hasInitTimestamp_ = false;
        activeConfig_ = VoxEngineConfig{};
        lastErrorCode_ = VoxErrorCode::InternalError;
        lastErrorMessage_ = ex.what();
        VoxNativeLogger::log(LogLevel::Error, lastErrorMessage_.c_str());
        return lastErrorCode_;
    } catch (...) {
        ready_.store(false, std::memory_order_release);
        state_ = VoxEngineState::Error;
        hasInitTimestamp_ = false;
        activeConfig_ = VoxEngineConfig{};
        lastErrorCode_ = VoxErrorCode::InternalError;
        lastErrorMessage_ = "Unknown native initialization failure.";
        VoxNativeLogger::log(LogLevel::Error, lastErrorMessage_.c_str());
        return lastErrorCode_;
    }
}

VoxErrorCode VoxEngine::shutdown() {
    std::lock_guard<std::mutex> lock(mutex_);

    if (state_ == VoxEngineState::Uninitialized) {
        lastErrorCode_ = VoxErrorCode::NotInitialized;
        lastErrorMessage_ = "VoxEngine is not initialized.";
        VoxNativeLogger::log(LogLevel::Debug, lastErrorMessage_.c_str());
        return lastErrorCode_;
    }

    if (state_ == VoxEngineState::Initializing || state_ == VoxEngineState::ShuttingDown) {
        lastErrorCode_ = VoxErrorCode::InvalidStateTransition;
        lastErrorMessage_ = "VoxEngine cannot shut down during a transition state.";
        VoxNativeLogger::log(LogLevel::Warn, lastErrorMessage_.c_str());
        return lastErrorCode_;
    }

    ready_.store(false, std::memory_order_release);
    state_ = VoxEngineState::ShuttingDown;

    // Release active audio pipeline resources deterministically before resetting engine state.
    vox::audio::VoxAudioProcessor::instance().shutdownFromEngine();
    vox::wakeword::VoxWakeWordEngine::instance().shutdownFromEngine();

    activeConfig_ = VoxEngineConfig{};
    hasInitTimestamp_ = false;
    initTimestamp_ = std::chrono::steady_clock::time_point{};
    lastErrorCode_ = VoxErrorCode::None;
    lastErrorMessage_.clear();
    state_ = VoxEngineState::Uninitialized;

    VoxNativeLogger::log(LogLevel::Info, "VoxEngine shut down cleanly.");
    return VoxErrorCode::None;
}

bool VoxEngine::isInitialized() const {
    return ready_.load(std::memory_order_acquire);
}

bool VoxEngine::isReadyLockFree() const noexcept {
    return ready_.load(std::memory_order_acquire);
}

VoxEngineState VoxEngine::getState() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return state_;
}

std::string VoxEngine::getLastError() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return lastErrorMessage_;
}

VoxEngineStatus VoxEngine::getStatus() const {
    std::lock_guard<std::mutex> lock(mutex_);
    VoxEngineStatus status;
    status.state = state_;
    status.lastErrorCode = lastErrorCode_;
    status.appId = activeConfig_.appId;
    status.engineName = activeConfig_.engineName;
    status.lastErrorMessage = lastErrorMessage_;
    status.initCount = initCount_;
    if (state_ == VoxEngineState::Ready && hasInitTimestamp_) {
        const auto elapsed = std::chrono::steady_clock::now() - initTimestamp_;
        status.uptimeMillis = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::milliseconds>(elapsed).count()
        );
    } else {
        status.uptimeMillis = 0;
    }
    return status;
}

const char* VoxEngine::version() noexcept {
    return kVoxEngineVersion;
}

const char* VoxEngine::stateToString(VoxEngineState state) noexcept {
    switch (state) {
        case VoxEngineState::Uninitialized:
            return "UNINITIALIZED";
        case VoxEngineState::Initializing:
            return "INITIALIZING";
        case VoxEngineState::Ready:
            return "READY";
        case VoxEngineState::Error:
            return "ERROR";
        case VoxEngineState::ShuttingDown:
            return "SHUTTING_DOWN";
    }
    return "UNKNOWN";
}

const char* VoxEngine::errorCodeToString(VoxErrorCode code) noexcept {
    switch (code) {
        case VoxErrorCode::None:
            return "NONE";
        case VoxErrorCode::InvalidConfig:
            return "INVALID_CONFIG";
        case VoxErrorCode::AlreadyInitialized:
            return "ALREADY_INITIALIZED";
        case VoxErrorCode::NotInitialized:
            return "NOT_INITIALIZED";
        case VoxErrorCode::InvalidStateTransition:
            return "INVALID_STATE_TRANSITION";
        case VoxErrorCode::InternalError:
            return "INTERNAL_ERROR";
    }
    return "UNKNOWN";
}

}  // namespace vox::native
