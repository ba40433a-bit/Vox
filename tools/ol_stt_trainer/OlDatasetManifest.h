#ifndef VOX_OL_TRAINER_DATASET_MANIFEST_H
#define VOX_OL_TRAINER_DATASET_MANIFEST_H

#include "OlWavReader.h"

#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace vox::trainer {

enum class DatasetSplit {
    Train,
    Val,
    Test
};

struct DatasetUtterance {
    std::string uttId;
    std::string speakerId;
    DatasetSplit split = DatasetSplit::Train;
    std::string languageTag;      // e.g., "ur", "ur-Latn", "en"
    std::string wavPath;          // Resolved relative to manifest directory or absolute
    std::string rawTranscript;
    std::string normalizedTranscript;
    WavAudioStats audioStats{};
};

struct DatasetValidationIssue {
    std::size_t lineNumber = 0;
    std::string uttId;
    std::string severity;  // "ERROR" or "WARN"
    std::string message;
};

struct DatasetSplitSummary {
    std::size_t utterances = 0;
    std::size_t speakers = 0;
    double totalDurationSeconds = 0.0;
    std::map<std::string, std::size_t> byLanguage;
};

struct DatasetValidationReport {
    bool valid = false;
    bool speakerLeakageDetected = false;
    std::size_t totalManifestRows = 0;
    std::size_t acceptedUtterances = 0;
    std::size_t rejectedUtterances = 0;
    std::size_t duplicateAudioCount = 0;
    std::size_t duplicateTranscriptCount = 0;
    DatasetSplitSummary trainSummary;
    DatasetSplitSummary valSummary;
    DatasetSplitSummary testSummary;
    std::vector<DatasetUtterance> utterances;
    std::vector<DatasetValidationIssue> issues;

    std::string toJson() const;
};

/**
 * Deterministic UTF-8 transcript normalizer for Urdu Arabic-script, Roman Urdu, and English.
 * Mirrors VoxLanguageNormalizer.kt rules cleanly with zero third-party ICU/NLP dependencies:
 *  - Arabic/Urdu canonicalization: ي/ى->ی, ك->ک, ة->ہ, أ/إ/آ->ا, remove tatweel/diacritics.
 *  - Digit conversion: Arabic-Indic ٠-٩ and Urdu ۰-۹ -> ASCII 0-9.
 *  - Zero-width marks and punctuation separators -> single ASCII space.
 *  - ASCII uppercase A-Z -> lowercase a-z.
 *  - Collapse repeated whitespace and trim edges.
 */
std::string normalizeTranscriptUtf8(const std::string& input);

/** Splits a UTF-8 string into individual Unicode codepoint strings (no splitting mid-char). */
std::vector<std::string> splitUtf8Codepoints(const std::string& utf8);

/**
 * Parses and validates a TSV dataset manifest:
 *   utt_id<TAB>speaker_id<TAB>split<TAB>lang<TAB>wav_path<TAB>transcript
 * Lines beginning with '#' and blank lines are skipped. Header row "utt_id\t..." is allowed.
 * Strictly validates:
 *  - Unique utterance IDs.
 *  - Allowed splits: train, val, test.
 *  - Allowed language tags: [A-Za-z0-9-] (len 2..32).
 *  - Every WAV file with readAndValidateWavPcm16().
 *  - Duplicate PCM audio SHA-256 detection (errors if duplicated across splits).
 *  - Strict speaker separation across train/val/test (fails on speaker leakage!).
 *  - Non-empty normalized transcripts containing valid UTF-8.
 */
DatasetValidationReport loadAndValidateDatasetManifest(
    const std::string& manifestPath,
    const WavValidationOptions& wavOptions = WavValidationOptions{}
);

/**
 * Deterministic character/codepoint vocabulary builder for OlVocab v1 binary section.
 * Token 0 is always "<blank>" (blankTokenId = 0).
 * Token 1 is always " " (word separator / space) when present in data or reserved explicitly.
 * Remaining unique codepoints from training split transcripts are sorted by UTF-8 byte order
 * for 100% reproducible ID assignments across runs and machines.
 */
struct BuiltVocabulary {
    bool ok = false;
    std::string error;
    uint32_t blankTokenId = 0u;
    std::vector<std::string> tokensById;
    std::map<std::string, uint32_t> idByToken;
    std::size_t oovCodepointsInEval = 0u;
};

BuiltVocabulary buildDeterministicCharVocab(
    const std::vector<DatasetUtterance>& utterances,
    uint32_t maxTokens = 4096u
);

/** Encodes a normalized transcript into token IDs; fails on any unknown token. */
bool encodeTranscriptToTokenIds(
    const std::string& normalizedTranscript,
    const BuiltVocabulary& vocab,
    std::vector<uint32_t>& outTokenIds,
    std::string* outUnknownToken = nullptr
);

}  // namespace vox::trainer

#endif  // VOX_OL_TRAINER_DATASET_MANIFEST_H
