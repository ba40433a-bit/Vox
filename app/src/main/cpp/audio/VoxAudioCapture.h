#ifndef VOX_AUDIO_CAPTURE_H
#define VOX_AUDIO_CAPTURE_H

#include "VoxAudioConfig.h"

#include <atomic>
#include <cstdint>

namespace vox::audio {

/**
 * Native-side state tracker for a single Android AudioRecord capture session.
 * Hardware microphone access stays strictly inside Android's foreground service
 * layer so system microphone privacy indicators are always respected.
 */
class VoxAudioCapture final {
public:
    VoxAudioCapture() = default;

    void setState(VoxCaptureState state) noexcept;
    VoxCaptureState getState() const noexcept;

    void recordFrame(int64_t timestampUs) noexcept;
    void recordDroppedFrame() noexcept;
    void recordDroppedFrames(uint64_t count) noexcept;
    void reset() noexcept;

    uint64_t framesCaptured() const noexcept;
    uint64_t droppedFrames() const noexcept;
    int64_t lastTimestampUs() const noexcept;

private:
    std::atomic<int32_t> state_{static_cast<int32_t>(VoxCaptureState::Idle)};
    std::atomic<uint64_t> framesCaptured_{0};
    std::atomic<uint64_t> droppedFrames_{0};
    std::atomic<int64_t> lastTimestampUs_{0};
};

}  // namespace vox::audio

#endif  // VOX_AUDIO_CAPTURE_H
