#include "VoxAudioBuffer.h"

#include <algorithm>

namespace vox::audio {

VoxAudioBuffer::VoxAudioBuffer(std::size_t capacitySamples) {
    if (capacitySamples > 0) {
        storage_.assign(capacitySamples, 0.0f);
    }
}

void VoxAudioBuffer::configure(std::size_t capacitySamples) {
    std::lock_guard<std::mutex> lock(mutex_);
    std::fill(storage_.begin(), storage_.end(), 0.0f);
    storage_.assign(capacitySamples, 0.0f);
    readIndex_ = 0;
    writeIndex_ = 0;
    count_ = 0;
    overflowCount_ = 0;
    droppedSamples_ = 0;
    underflowCount_ = 0;
    totalWritten_ = 0;
    totalRead_ = 0;
}

void VoxAudioBuffer::reset() {
    std::lock_guard<std::mutex> lock(mutex_);
    std::fill(storage_.begin(), storage_.end(), 0.0f);
    readIndex_ = 0;
    writeIndex_ = 0;
    count_ = 0;
    overflowCount_ = 0;
    droppedSamples_ = 0;
    underflowCount_ = 0;
    totalWritten_ = 0;
    totalRead_ = 0;
}

void VoxAudioBuffer::release() {
    std::lock_guard<std::mutex> lock(mutex_);
    std::fill(storage_.begin(), storage_.end(), 0.0f);
    std::vector<float>().swap(storage_);
    readIndex_ = 0;
    writeIndex_ = 0;
    count_ = 0;
    overflowCount_ = 0;
    droppedSamples_ = 0;
    underflowCount_ = 0;
    totalWritten_ = 0;
    totalRead_ = 0;
}

std::size_t VoxAudioBuffer::write(const float* samples, std::size_t count) {
    std::size_t ignoredDrops = 0;
    return writeCountingDrops(samples, count, ignoredDrops);
}

std::size_t VoxAudioBuffer::writeCountingDrops(
    const float* samples,
    std::size_t count,
    std::size_t& outDroppedSamples
) {
    outDroppedSamples = 0;
    if (samples == nullptr || count == 0) {
        return 0;
    }

    std::lock_guard<std::mutex> lock(mutex_);
    const std::size_t cap = storage_.size();
    if (cap == 0) {
        ++overflowCount_;
        droppedSamples_ += count;
        outDroppedSamples = count;
        return 0;
    }

    // If the incoming chunk exceeds capacity, keep only the newest [cap] samples.
    std::size_t srcOffset = 0;
    std::size_t writeCount = count;
    if (count > cap) {
        srcOffset = count - cap;
        writeCount = cap;
        ++overflowCount_;
        droppedSamples_ += srcOffset;
        outDroppedSamples += srcOffset;
    }

    const std::size_t freeSpace = cap - count_;
    if (writeCount > freeSpace) {
        const std::size_t dropCount = writeCount - freeSpace;
        readIndex_ = (readIndex_ + dropCount) % cap;
        count_ -= dropCount;
        ++overflowCount_;
        droppedSamples_ += dropCount;
        outDroppedSamples += dropCount;
    }

    for (std::size_t i = 0; i < writeCount; ++i) {
        storage_[writeIndex_] = samples[srcOffset + i];
        writeIndex_ = (writeIndex_ + 1) % cap;
    }
    count_ += writeCount;
    totalWritten_ += writeCount;
    return writeCount;
}

std::size_t VoxAudioBuffer::read(float* outSamples, std::size_t count) {
    if (outSamples == nullptr || count == 0) {
        return 0;
    }

    std::lock_guard<std::mutex> lock(mutex_);
    const std::size_t cap = storage_.size();
    if (cap == 0 || count_ == 0) {
        ++underflowCount_;
        return 0;
    }

    const std::size_t toRead = std::min(count, count_);
    if (toRead < count) {
        ++underflowCount_;
    }

    for (std::size_t i = 0; i < toRead; ++i) {
        outSamples[i] = storage_[readIndex_];
        readIndex_ = (readIndex_ + 1) % cap;
    }
    count_ -= toRead;
    totalRead_ += toRead;
    return toRead;
}

std::size_t VoxAudioBuffer::available() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return count_;
}

std::size_t VoxAudioBuffer::capacity() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return storage_.size();
}

uint64_t VoxAudioBuffer::overflowCount() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return overflowCount_;
}

uint64_t VoxAudioBuffer::droppedSamples() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return droppedSamples_;
}

uint64_t VoxAudioBuffer::underflowCount() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return underflowCount_;
}

uint64_t VoxAudioBuffer::totalWritten() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return totalWritten_;
}

uint64_t VoxAudioBuffer::totalRead() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return totalRead_;
}

}  // namespace vox::audio
