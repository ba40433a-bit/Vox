#include "OlDatasetManifest.h"

#include "OlVocab.h"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <set>
#include <sstream>

namespace vox::trainer {

namespace {

bool decodeNextCodepoint(const std::string& s, std::size_t& pos, uint32_t& outCp, std::size_t& outLen) {
    if (pos >= s.size()) {
        return false;
    }
    const uint8_t b0 = static_cast<uint8_t>(s[pos]);
    if (b0 < 0x80u) {
        outCp = b0;
        outLen = 1u;
        pos += 1u;
        return true;
    }
    if ((b0 & 0xE0u) == 0xC0u && pos + 1u < s.size()) {
        const uint8_t b1 = static_cast<uint8_t>(s[pos + 1u]);
        outCp = ((b0 & 0x1Fu) << 6u) | (b1 & 0x3Fu);
        outLen = 2u;
        pos += 2u;
        return true;
    }
    if ((b0 & 0xF0u) == 0xE0u && pos + 2u < s.size()) {
        const uint8_t b1 = static_cast<uint8_t>(s[pos + 1u]);
        const uint8_t b2 = static_cast<uint8_t>(s[pos + 2u]);
        outCp = ((b0 & 0x0Fu) << 12u) | ((b1 & 0x3Fu) << 6u) | (b2 & 0x3Fu);
        outLen = 3u;
        pos += 3u;
        return true;
    }
    if ((b0 & 0xF8u) == 0xF0u && pos + 3u < s.size()) {
        const uint8_t b1 = static_cast<uint8_t>(s[pos + 1u]);
        const uint8_t b2 = static_cast<uint8_t>(s[pos + 2u]);
        const uint8_t b3 = static_cast<uint8_t>(s[pos + 3u]);
        outCp = ((b0 & 0x07u) << 18u) | ((b1 & 0x3Fu) << 12u) |
                ((b2 & 0x3Fu) << 6u) | (b3 & 0x3Fu);
        outLen = 4u;
        pos += 4u;
        return true;
    }
    outCp = 0xFFFDu;
    outLen = 1u;
    pos += 1u;
    return false;
}

void appendUtf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6u)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12u)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0x10FFFFu) {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18u)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12u) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

std::string jsonEscape(const std::string& input) {
    std::string out;
    out.reserve(input.size() + 8u);
    for (char ch : input) {
        switch (ch) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default: out.push_back(ch); break;
        }
    }
    return out;
}

bool isValidLanguageTag(const std::string& tag) {
    if (tag.size() < 2u || tag.size() > 32u) {
        return false;
    }
    for (char c : tag) {
        const unsigned char u = static_cast<unsigned char>(c);
        if (!((u >= 'A' && u <= 'Z') || (u >= 'a' && u <= 'z') ||
              (u >= '0' && u <= '9') || c == '-')) {
            return false;
        }
    }
    return true;
}

std::string parentDirectoryOf(const std::string& path) {
    const std::size_t slash = path.find_last_of("/\\");
    if (slash == std::string::npos) {
        return ".";
    }
    return path.substr(0u, slash);
}

std::string resolveManifestWavPath(const std::string& manifestDir, const std::string& rawPath) {
    if (rawPath.empty()) {
        return "";
    }
    if (rawPath[0] == '/' || (rawPath.size() >= 2u && rawPath[1] == ':')) {
        return rawPath;
    }
    return manifestDir + "/" + rawPath;
}

bool parseSplit(const std::string& raw, DatasetSplit& out) {
    if (raw == "train") {
        out = DatasetSplit::Train;
        return true;
    }
    if (raw == "val" || raw == "validation" || raw == "dev") {
        out = DatasetSplit::Val;
        return true;
    }
    if (raw == "test") {
        out = DatasetSplit::Test;
        return true;
    }
    return false;
}

std::vector<std::string> splitTab(const std::string& line) {
    std::vector<std::string> cols;
    std::size_t start = 0u;
    while (start <= line.size()) {
        const std::size_t tab = line.find('\t', start);
        if (tab == std::string::npos) {
            cols.push_back(line.substr(start));
            break;
        }
        cols.push_back(line.substr(start, tab - start));
        start = tab + 1u;
    }
    return cols;
}

std::string trimCr(std::string s) {
    while (!s.empty() && (s.back() == '\r' || s.back() == '\n')) {
        s.pop_back();
    }
    return s;
}

}  // namespace

std::string normalizeTranscriptUtf8(const std::string& input) {
    std::string folded;
    folded.reserve(input.size());

    std::size_t pos = 0u;
    bool lastWasSpace = true;
    while (pos < input.size()) {
        uint32_t cp = 0u;
        std::size_t len = 0u;
        if (!decodeNextCodepoint(input, pos, cp, len)) {
            continue;
        }

        // Map Arabic/Urdu variants identically to VoxLanguageNormalizer.kt.
        if (cp == 0x064Au || cp == 0x0649u) {
            cp = 0x06CCu;  // ي / ى -> ی
        } else if (cp == 0x0643u) {
            cp = 0x06A9u;  // ك -> ک
        } else if (cp == 0x0629u) {
            cp = 0x06C1u;  // ة -> ہ
        } else if (cp == 0x0623u || cp == 0x0625u || cp == 0x0622u) {
            cp = 0x0627u;  // أ / إ / آ -> ا
        } else if (cp == 0x0640u || (cp >= 0x064Bu && cp <= 0x065Fu) || cp == 0x0670u) {
            continue;  // Remove tatweel & diacritics
        } else if (cp >= 0x0660u && cp <= 0x0669u) {
            cp = static_cast<uint32_t>('0') + (cp - 0x0660u);
        } else if (cp >= 0x06F0u && cp <= 0x06F9u) {
            cp = static_cast<uint32_t>('0') + (cp - 0x06F0u);
        } else if (cp == 0x200Cu || cp == 0x200Du || cp == 0x200Eu || cp == 0x200Fu) {
            cp = static_cast<uint32_t>(' ');
        } else if (cp == ',' || cp == 0x060Cu || cp == 0x06D4u || cp == '!' ||
                   cp == '?' || cp == 0x061Fu || cp == ';' || cp == 0x061Bu ||
                   cp == '.' || cp == '"' || cp == '\'' || cp == '-' || cp == '\t' ||
                   cp == '\r' || cp == '\n') {
            cp = static_cast<uint32_t>(' ');
        } else if (cp >= 'A' && cp <= 'Z') {
            cp = cp + 32u;
        }

        if (cp == static_cast<uint32_t>(' ')) {
            if (!lastWasSpace) {
                folded.push_back(' ');
                lastWasSpace = true;
            }
        } else {
            appendUtf8(folded, cp);
            lastWasSpace = false;
        }
    }

    if (!folded.empty() && folded.back() == ' ') {
        folded.pop_back();
    }
    return folded;
}

std::vector<std::string> splitUtf8Codepoints(const std::string& utf8) {
    std::vector<std::string> out;
    std::size_t pos = 0u;
    while (pos < utf8.size()) {
        const std::size_t start = pos;
        uint32_t cp = 0u;
        std::size_t len = 0u;
        if (!decodeNextCodepoint(utf8, pos, cp, len)) {
            continue;
        }
        out.push_back(utf8.substr(start, len));
    }
    return out;
}

std::string DatasetValidationReport::toJson() const {
    auto writeSplit = [](std::ostringstream& os, const char* name, const DatasetSplitSummary& s) {
        os << "\"" << name << "\":{"
           << "\"utterances\":" << s.utterances << ","
           << "\"speakers\":" << s.speakers << ","
           << "\"totalDurationSeconds\":" << s.totalDurationSeconds << ","
           << "\"byLanguage\":{";
        bool first = true;
        for (const auto& kv : s.byLanguage) {
            if (!first) os << ",";
            first = false;
            os << "\"" << jsonEscape(kv.first) << "\":" << kv.second;
        }
        os << "}}";
    };

    std::ostringstream os;
    os << "{"
       << "\"valid\":" << (valid ? "true" : "false") << ","
       << "\"speakerLeakageDetected\":" << (speakerLeakageDetected ? "true" : "false") << ","
       << "\"totalManifestRows\":" << totalManifestRows << ","
       << "\"acceptedUtterances\":" << acceptedUtterances << ","
       << "\"rejectedUtterances\":" << rejectedUtterances << ","
       << "\"duplicateAudioCount\":" << duplicateAudioCount << ","
       << "\"duplicateTranscriptCount\":" << duplicateTranscriptCount << ",";
    writeSplit(os, "train", trainSummary);
    os << ",";
    writeSplit(os, "val", valSummary);
    os << ",";
    writeSplit(os, "test", testSummary);
    os << ",\"issues\":[";
    for (std::size_t i = 0; i < issues.size(); ++i) {
        if (i > 0u) os << ",";
        os << "{\"line\":" << issues[i].lineNumber
           << ",\"uttId\":\"" << jsonEscape(issues[i].uttId)
           << "\",\"severity\":\"" << jsonEscape(issues[i].severity)
           << "\",\"message\":\"" << jsonEscape(issues[i].message) << "\"}";
    }
    os << "]}";
    return os.str();
}

DatasetValidationReport loadAndValidateDatasetManifest(
    const std::string& manifestPath,
    const WavValidationOptions& wavOptions
) {
    DatasetValidationReport report;
    std::ifstream in(manifestPath);
    if (!in.is_open()) {
        report.issues.push_back({0u, "", "ERROR", "Cannot open manifest file: " + manifestPath});
        return report;
    }

    const std::string manifestDir = parentDirectoryOf(manifestPath);
    std::set<std::string> seenUttIds;
    std::map<std::string, DatasetSplit> audioHashSplit;
    std::set<std::string> seenNormalizedTranscripts;
    std::map<std::string, std::set<DatasetSplit>> speakerSplits;
    std::set<std::string> trainSpeakers;
    std::set<std::string> valSpeakers;
    std::set<std::string> testSpeakers;

    std::string line;
    std::size_t lineNumber = 0u;
    bool hasErrors = false;

    while (std::getline(in, line)) {
        ++lineNumber;
        line = trimCr(line);
        if (line.empty() || line[0] == '#') {
            continue;
        }
        const auto cols = splitTab(line);
        if (lineNumber == 1u && !cols.empty() && cols[0] == "utt_id") {
            continue;
        }
        ++report.totalManifestRows;

        if (cols.size() != 6u) {
            hasErrors = true;
            ++report.rejectedUtterances;
            report.issues.push_back({lineNumber, "", "ERROR", "Expected 6 tab-separated columns."});
            continue;
        }

        const std::string& uttId = cols[0];
        const std::string& speakerId = cols[1];
        const std::string& splitStr = cols[2];
        const std::string& langTag = cols[3];
        const std::string& rawWavPath = cols[4];
        const std::string& rawTranscript = cols[5];

        if (uttId.empty() || speakerId.empty()) {
            hasErrors = true;
            ++report.rejectedUtterances;
            report.issues.push_back({lineNumber, uttId, "ERROR", "Empty utt_id or speaker_id."});
            continue;
        }
        if (!seenUttIds.insert(uttId).second) {
            hasErrors = true;
            ++report.rejectedUtterances;
            report.issues.push_back({lineNumber, uttId, "ERROR", "Duplicate utt_id."});
            continue;
        }

        DatasetSplit split = DatasetSplit::Train;
        if (!parseSplit(splitStr, split)) {
            hasErrors = true;
            ++report.rejectedUtterances;
            report.issues.push_back({lineNumber, uttId, "ERROR", "Invalid split: " + splitStr});
            continue;
        }
        if (!isValidLanguageTag(langTag)) {
            hasErrors = true;
            ++report.rejectedUtterances;
            report.issues.push_back({lineNumber, uttId, "ERROR", "Invalid language tag: " + langTag});
            continue;
        }
        if (rawWavPath.find("..") != std::string::npos) {
            hasErrors = true;
            ++report.rejectedUtterances;
            report.issues.push_back({lineNumber, uttId, "ERROR", "Path traversal rejected in wav_path."});
            continue;
        }
        if (!vox::stt::OlVocab::isValidUtf8(
                reinterpret_cast<const uint8_t*>(rawTranscript.data()),
                rawTranscript.size(),
                /*rejectNul=*/true)) {
            hasErrors = true;
            ++report.rejectedUtterances;
            report.issues.push_back({lineNumber, uttId, "ERROR", "Invalid UTF-8 in transcript."});
            continue;
        }

        const std::string normalized = normalizeTranscriptUtf8(rawTranscript);
        if (normalized.empty()) {
            hasErrors = true;
            ++report.rejectedUtterances;
            report.issues.push_back({lineNumber, uttId, "ERROR", "Transcript empty after normalization."});
            continue;
        }

        const std::string resolvedWav = resolveManifestWavPath(manifestDir, rawWavPath);
        WavReadResult wav = readAndValidateWavPcm16(resolvedWav, wavOptions);
        if (!wav.ok) {
            hasErrors = true;
            ++report.rejectedUtterances;
            report.issues.push_back({lineNumber, uttId, "ERROR", wav.error});
            continue;
        }

        const std::string audioHex = toHexLower(wav.stats.pcmSha256);
        auto hashIt = audioHashSplit.find(audioHex);
        if (hashIt != audioHashSplit.end()) {
            ++report.duplicateAudioCount;
            if (hashIt->second != split) {
                hasErrors = true;
                ++report.rejectedUtterances;
                report.issues.push_back({lineNumber, uttId, "ERROR",
                                         "Duplicate PCM audio detected across splits."});
                continue;
            }
            report.issues.push_back({lineNumber, uttId, "WARN",
                                     "Duplicate PCM audio inside the same split."});
        } else {
            audioHashSplit.emplace(audioHex, split);
        }

        if (!seenNormalizedTranscripts.insert(normalized).second) {
            ++report.duplicateTranscriptCount;
        }

        speakerSplits[speakerId].insert(split);

        DatasetUtterance utt;
        utt.uttId = uttId;
        utt.speakerId = speakerId;
        utt.split = split;
        utt.languageTag = langTag;
        utt.wavPath = resolvedWav;
        utt.rawTranscript = rawTranscript;
        utt.normalizedTranscript = normalized;
        utt.audioStats = wav.stats;
        report.utterances.push_back(std::move(utt));
        ++report.acceptedUtterances;

        DatasetSplitSummary* target = &report.trainSummary;
        std::set<std::string>* targetSpeakers = &trainSpeakers;
        if (split == DatasetSplit::Val) {
            target = &report.valSummary;
            targetSpeakers = &valSpeakers;
        } else if (split == DatasetSplit::Test) {
            target = &report.testSummary;
            targetSpeakers = &testSpeakers;
        }
        ++target->utterances;
        target->totalDurationSeconds += wav.stats.durationSeconds;
        ++target->byLanguage[langTag];
        targetSpeakers->insert(speakerId);
    }

    report.trainSummary.speakers = trainSpeakers.size();
    report.valSummary.speakers = valSpeakers.size();
    report.testSummary.speakers = testSpeakers.size();

    for (const auto& kv : speakerSplits) {
        if (kv.second.size() > 1u) {
            report.speakerLeakageDetected = true;
            hasErrors = true;
            report.issues.push_back({0u, kv.first, "ERROR",
                                     "Speaker leakage: speaker appears in multiple splits."});
        }
    }

    if (report.acceptedUtterances == 0u) {
        hasErrors = true;
        report.issues.push_back({0u, "", "ERROR", "Dataset contains zero valid utterances."});
    }
    if (report.trainSummary.utterances == 0u) {
        hasErrors = true;
        report.issues.push_back({0u, "", "ERROR", "Training split is empty."});
    }

    report.valid = !hasErrors;
    return report;
}

BuiltVocabulary buildDeterministicCharVocab(
    const std::vector<DatasetUtterance>& utterances,
    uint32_t maxTokens
) {
    BuiltVocabulary vocab;
    if (maxTokens < 3u) {
        vocab.error = "maxTokens must be >= 3.";
        return vocab;
    }

    std::set<std::string> uniqueTokens;
    for (const auto& utt : utterances) {
        if (utt.split != DatasetSplit::Train) {
            continue;
        }
        for (const auto& cp : splitUtf8Codepoints(utt.normalizedTranscript)) {
            if (cp != " " && !cp.empty()) {
                uniqueTokens.insert(cp);
            }
        }
    }

    if (uniqueTokens.empty()) {
        vocab.error = "No training-split tokens found to build vocabulary.";
        return vocab;
    }

    vocab.blankTokenId = 0u;
    vocab.tokensById.push_back("<blank>");
    vocab.tokensById.push_back(" ");
    for (const auto& tok : uniqueTokens) {
        if (vocab.tokensById.size() >= maxTokens) {
            vocab.error = "Vocabulary exceeded maxTokens ceiling.";
            return vocab;
        }
        if (tok.size() > vox::stt::kMaxVocabTokenBytes) {
            vocab.error = "Token byte length exceeded kMaxVocabTokenBytes.";
            return vocab;
        }
        vocab.tokensById.push_back(tok);
    }

    for (std::size_t i = 0; i < vocab.tokensById.size(); ++i) {
        vocab.idByToken[vocab.tokensById[i]] = static_cast<uint32_t>(i);
    }

    for (const auto& utt : utterances) {
        if (utt.split == DatasetSplit::Train) {
            continue;
        }
        for (const auto& cp : splitUtf8Codepoints(utt.normalizedTranscript)) {
            if (vocab.idByToken.find(cp) == vocab.idByToken.end()) {
                ++vocab.oovCodepointsInEval;
            }
        }
    }

    vocab.ok = true;
    return vocab;
}

bool encodeTranscriptToTokenIds(
    const std::string& normalizedTranscript,
    const BuiltVocabulary& vocab,
    std::vector<uint32_t>& outTokenIds,
    std::string* outUnknownToken
) {
    outTokenIds.clear();
    if (!vocab.ok) {
        if (outUnknownToken != nullptr) *outUnknownToken = "<vocab_not_ready>";
        return false;
    }
    const auto cps = splitUtf8Codepoints(normalizedTranscript);
    if (cps.empty()) {
        if (outUnknownToken != nullptr) *outUnknownToken = "<empty>";
        return false;
    }
    outTokenIds.reserve(cps.size());
    for (const auto& cp : cps) {
        auto it = vocab.idByToken.find(cp);
        if (it == vocab.idByToken.end()) {
            if (outUnknownToken != nullptr) *outUnknownToken = cp;
            outTokenIds.clear();
            return false;
        }
        outTokenIds.push_back(it->second);
    }
    return true;
}

}  // namespace vox::trainer
