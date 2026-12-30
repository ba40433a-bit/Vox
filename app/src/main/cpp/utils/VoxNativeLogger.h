#ifndef VOX_NATIVE_LOGGER_H
#define VOX_NATIVE_LOGGER_H

namespace vox::native {

enum class LogLevel {
    Debug,
    Info,
    Warn,
    Error
};

class VoxNativeLogger final {
public:
    static void setDebugEnabled(bool enabled) noexcept;
    static bool isDebugEnabled() noexcept;
    static void log(LogLevel level, const char* message) noexcept;

private:
    VoxNativeLogger() = delete;
};

}  // namespace vox::native

#endif  // VOX_NATIVE_LOGGER_H
