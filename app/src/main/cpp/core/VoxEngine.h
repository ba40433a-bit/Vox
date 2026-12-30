#ifndef VOX_ENGINE_H
#define VOX_ENGINE_H

#include "VoxEngineConfig.h"

#include <atomic>
#include <chrono>
#include <mutex>
#include <string>

namespace vox::native {

/**
 * Thread-safe singleton core lifecycle manager for VoxEngine.
 *
 * Acts as the single master lifecycle authority for the native runtime,
 * governing VoxAudioProcessor readiness and deterministic cleanup on shutdown.
 */
class VoxEngine final {
public:
    static VoxEngine& instance();

    VoxEngine(const VoxEngine&) = delete;
    VoxEngine& operator=(const VoxEngine&) = delete;
    VoxEngine(VoxEngine&&) = delete;
    VoxEngine& operator=(VoxEngine&&) = delete;

    VoxErrorCode initialize(const VoxEngineConfig& config);
    VoxErrorCode shutdown();

    bool isInitialized() const;
    bool isReadyLockFree() const noexcept;
    VoxEngineState getState() const;
    std::string getLastError() const;
    VoxEngineStatus getStatus() const;

    static const char* version() noexcept;
    static const char* stateToString(VoxEngineState state) noexcept;
    static const char* errorCodeToString(VoxErrorCode code) noexcept;

private:
    VoxEngine() = default;
    ~VoxEngine() = default;

    mutable std::mutex mutex_;
    std::atomic<bool> ready_{false};
    VoxEngineState state_ = VoxEngineState::Uninitialized;
    VoxErrorCode lastErrorCode_ = VoxErrorCode::None;
    VoxEngineConfig activeConfig_{};
    std::string lastErrorMessage_;
    uint64_t initCount_ = 0;
    std::chrono::steady_clock::time_point initTimestamp_{};
    bool hasInitTimestamp_ = false;
};

}  // namespace vox::native

#endif  // VOX_ENGINE_H
