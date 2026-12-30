#ifndef VOX_AUDIO_BUFFER_H
#define VOX_AUDIO_BUFFER_H

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

namespace vox::audio {

/**
 * Thread-safe pre-allocated PCM ring buffer with explicit overflow/underflow tracking.
 * Performs no heap allocations during push/pop operations.
 */
class VoxAudioBuffer final {
public:
    explicit VoxAudioBuffer(std::size_t capacitySamples = 0);

    VoxAudioBuffer(const VoxAudioBuffer&) = delete;
    VoxAudioBuffer& operator=(const VoxAudioBuffer&) = delete;

    void configure(std::size_t capacitySamples);
    void reset();
    void release();

    /**
     * Writes up to [count] samples. If the buffer cannot hold all samples,
     * oldest samples are dropped to keep the stream real-time and overflowCount
     * is incremented.
     *
     * @return number of samples written (0 if input is invalid or unconfigured).
     */
    std::size_t write(const float* samples, std::size_t count);

    /**
     * Writes up to [count] samples and outputs the exact count of overwritten/dropped
     * samples into [outDroppedSamples].
     */
    std::size_t writeCountingDrops(
        const float* samples,
        std::size_t count,
        std::size_t& outDroppedSamples
    );

    /**
     * Reads up to [count] samples into [outSamples]. Increments underflowCount
     * if fewer than [count] samples were available.
     *
     * @return number of samples actually read.
     */
    std::size_t read(float* outSamples, std::size_t count);

    std::size_t available() const;
    std::size_t capacity() const;
    uint64_t overflowCount() const;
    uint64_t droppedSamples() const;
    uint64_t underflowCount() const;
    uint64_t totalWritten() const;
    uint64_t totalRead() const;

private:
    mutable std::mutex mutex_;
    std::vector<float> storage_;
    std::size_t readIndex_ = 0;
    std::size_t writeIndex_ = 0;
    std::size_t count_ = 0;
    uint64_t overflowCount_ = 0;
    uint64_t droppedSamples_ = 0;
    uint64_t underflowCount_ = 0;
    uint64_t totalWritten_ = 0;
    uint64_t totalRead_ = 0;
};

}  // namespace vox::audio

#endif  // VOX_AUDIO_BUFFER_H
