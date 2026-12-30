#ifndef VOX_ENGINE_CONFIG_H
#define VOX_ENGINE_CONFIG_H

#include <cstdint>
#include <string>

namespace vox::native {

constexpr const char* kVoxEngineVersion = "VoxEngine-1.0.0-phase2";
constexpr std::size_t kMaxIdentifierLength = 128;

enum class VoxEngineState : int32_t {
    Uninitialized = 0,
    Initializing = 1,
    Ready = 2,
    Error = 3,
    ShuttingDown = 4
};

enum class VoxErrorCode : int32_t {
    None = 0,
    InvalidConfig = 1,
    AlreadyInitialized = 2,
    NotInitialized = 3,
    InvalidStateTransition = 4,
    InternalError = 5
};

struct VoxEngineConfig {
    std::string appId;
    std::string engineName;
    bool enableDebugLogging = false;

    bool isValid(std::string& outError) const {
        if (appId.empty() || appId.size() > kMaxIdentifierLength) {
            outError = "Invalid application identifier length.";
            return false;
        }
        if (engineName.empty() || engineName.size() > kMaxIdentifierLength) {
            outError = "Invalid engine name length.";
            return false;
        }
        return true;
    }
};

struct VoxEngineStatus {
    VoxEngineState state = VoxEngineState::Uninitialized;
    VoxErrorCode lastErrorCode = VoxErrorCode::None;
    std::string appId;
    std::string engineName;
    std::string lastErrorMessage;
    uint64_t initCount = 0;
    uint64_t uptimeMillis = 0;
};

}  // namespace vox::native

#endif  // VOX_ENGINE_CONFIG_H
