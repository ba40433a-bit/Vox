#include "VoxNativeLogger.h"

#include <atomic>

#ifdef __ANDROID__
#include <android/log.h>
#endif

namespace vox::native {

namespace {
constexpr const char* kLogTag = "VoxNative";
std::atomic<bool> gDebugEnabled{false};
}  // namespace

void VoxNativeLogger::setDebugEnabled(bool enabled) noexcept {
    gDebugEnabled.store(enabled, std::memory_order_relaxed);
}

bool VoxNativeLogger::isDebugEnabled() noexcept {
    return gDebugEnabled.load(std::memory_order_relaxed);
}

void VoxNativeLogger::log(LogLevel level, const char* message) noexcept {
    if (message == nullptr) {
        return;
    }
    if (level == LogLevel::Debug && !isDebugEnabled()) {
        return;
    }

#ifdef __ANDROID__
    int androidPriority = ANDROID_LOG_INFO;
    switch (level) {
        case LogLevel::Debug:
            androidPriority = ANDROID_LOG_DEBUG;
            break;
        case LogLevel::Info:
            androidPriority = ANDROID_LOG_INFO;
            break;
        case LogLevel::Warn:
            androidPriority = ANDROID_LOG_WARN;
            break;
        case LogLevel::Error:
            androidPriority = ANDROID_LOG_ERROR;
            break;
    }
    __android_log_print(androidPriority, kLogTag, "%s", message);
#else
    (void)level;
#endif
}

}  // namespace vox::native
