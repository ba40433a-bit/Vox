#include "VoxAudioCapture.h"

namespace vox::audio {

void VoxAudioCapture::setState(VoxCaptureState state) noexcept {
    state_.store(static_cast<int32_t>(state), std::memory_order_release);
}

VoxCaptureState VoxAudioCapture::getState() const noexcept {
    return static_cast<VoxCaptureState>(state_.load(std::memory_order_acquire));
}

void VoxAudioCapture::recordFrame(int64_t timestampUs) noexcept {
    framesCaptured_.fetch_add(1, std::memory_order_relaxed);
    lastTimestampUs_.store(timestampUs, std::memory_order_relaxed);
}

void VoxAudioCapture::recordDroppedFrame() noexcept {
    droppedFrames_.fetch_add(1, std::memory_order_relaxed);
}

void VoxAudioCapture::recordDroppedFrames(uint64_t count) noexcept {
    if (count > 0) {
        droppedFrames_.fetch_add(count, std::memory_order_relaxed);
    }
}

void VoxAudioCapture::reset() noexcept {
    state_.store(static_cast<int32_t>(VoxCaptureState::Idle), std::memory_order_release);
    framesCaptured_.store(0, std::memory_order_relaxed);
    droppedFrames_.store(0, std::memory_order_relaxed);
    lastTimestampUs_.store(0, std::memory_order_relaxed);
}

uint64_t VoxAudioCapture::framesCaptured() const noexcept {
    return framesCaptured_.load(std::memory_order_relaxed);
}

uint64_t VoxAudioCapture::droppedFrames() const noexcept {
    return droppedFrames_.load(std::memory_order_relaxed);
}

int64_t VoxAudioCapture::lastTimestampUs() const noexcept {
    return lastTimestampUs_.load(std::memory_order_relaxed);
}

}  // namespace vox::audio
