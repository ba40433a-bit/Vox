#include "whisper.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <sys/resource.h>
#include <vector>

namespace {

bool loadWavF32(const char* wavPath, std::vector<float>& audio) {
    std::ifstream wf(wavPath, std::ios::binary);
    if (!wf) {
        return false;
    }
    char hdr[12];
    wf.read(hdr, 12);
    if (std::memcmp(hdr, "RIFF", 4) != 0 || std::memcmp(hdr + 8, "WAVE", 4) != 0) {
        return false;
    }
    while (wf) {
        char cid[4];
        uint32_t csz = 0;
        if (!wf.read(cid, 4)) break;
        if (!wf.read(reinterpret_cast<char*>(&csz), 4)) break;
        if (std::memcmp(cid, "data", 4) == 0) {
            std::vector<int16_t> pcm(csz / 2);
            wf.read(reinterpret_cast<char*>(pcm.data()), static_cast<std::streamsize>(pcm.size() * 2));
            audio.resize(pcm.size());
            for (size_t i = 0; i < pcm.size(); ++i) {
                audio[i] = static_cast<float>(pcm[i]) / 32768.0f;
            }
            return !audio.empty();
        }
        wf.seekg(static_cast<std::streamoff>(csz + (csz & 1U)), std::ios::cur);
    }
    return false;
}

void applyVoxPreprocessing(std::vector<float>& audio) {
    if (audio.empty()) return;
    double sum = 0.0;
    for (float s : audio) {
        sum += static_cast<double>(s);
    }
    const double mean = sum / static_cast<double>(audio.size());
    double sumSq = 0.0;
    float peak = 0.0f;
    for (float& s : audio) {
        s = static_cast<float>(s - mean);
        sumSq += static_cast<double>(s) * static_cast<double>(s);
        peak = std::max(peak, std::fabs(s));
    }
    const float rms = static_cast<float>(std::sqrt(sumSq / static_cast<double>(audio.size())));
    if (rms > 0.003f && rms < 0.08f && peak > 1.0e-4f) {
        const float gain = std::min({0.08f / rms, 0.90f / peak, 10.0f});
        for (float& s : audio) {
            s *= gain;
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <model.bin> <jobs.tsv>\n", argv[0]);
        return 2;
    }
    const char* modelPath = argv[1];
    const char* jobsPath = argv[2];

    const auto t0 = std::chrono::steady_clock::now();
    whisper_context_params cparams = whisper_context_default_params();
    cparams.use_gpu = false;
    cparams.flash_attn = false;
    whisper_context* ctx = whisper_init_from_file_with_params(modelPath, cparams);
    const auto t1 = std::chrono::steady_clock::now();
    if (!ctx) {
        std::fprintf(stderr, "Failed to load Whisper model: %s\n", modelPath);
        return 5;
    }
    const double loadMs = std::chrono::duration<double, std::milli>(t1 - t0).count();

    struct rusage ruLoad {};
    getrusage(RUSAGE_SELF, &ruLoad);
    std::printf("META\tversion=%s\tload_ms=%.1f\trss_after_load_mb=%.1f\n",
                whisper_version(), loadMs, ruLoad.ru_maxrss / 1024.0);

    std::ifstream jf(jobsPath);
    std::string line;
    while (std::getline(jf, line)) {
        if (line.empty()) continue;
        std::vector<std::string> cols;
        size_t start = 0;
        while (true) {
            const size_t pos = line.find('\t', start);
            if (pos == std::string::npos) {
                cols.push_back(line.substr(start));
                break;
            }
            cols.push_back(line.substr(start, pos - start));
            start = pos + 1;
        }
        if (cols.size() < 6) continue;
        const std::string& tag = cols[0];
        const std::string& wav = cols[1];
        const std::string& lang = cols[2];
        const int beam = std::atoi(cols[3].c_str());
        const int preprocess = std::atoi(cols[4].c_str());
        const std::string& prompt = cols[5];

        std::vector<float> audio;
        if (!loadWavF32(wav.c_str(), audio)) continue;
        if (preprocess > 0) {
            applyVoxPreprocessing(audio);
        }

        whisper_full_params wparams = whisper_full_default_params(
            beam > 1 ? WHISPER_SAMPLING_BEAM_SEARCH : WHISPER_SAMPLING_GREEDY
        );
        wparams.n_threads = 4;
        wparams.translate = false;
        wparams.no_context = true;
        wparams.no_timestamps = true;
        wparams.single_segment = false;
        wparams.print_special = false;
        wparams.print_progress = false;
        wparams.print_realtime = false;
        wparams.print_timestamps = false;
        wparams.suppress_blank = true;
        wparams.suppress_nst = true;
        wparams.language = (lang == "auto" || lang.empty()) ? nullptr : lang.c_str();
        wparams.detect_language = false;
        wparams.temperature = 0.0f;
        wparams.initial_prompt = prompt.empty() ? nullptr : prompt.c_str();
        if (beam > 1) {
            wparams.beam_search.beam_size = beam;
        } else {
            wparams.greedy.best_of = 1;
        }

        const auto s0 = std::chrono::steady_clock::now();
        const int rc = whisper_full(ctx, wparams, audio.data(), static_cast<int>(audio.size()));
        const auto s1 = std::chrono::steady_clock::now();
        const double inferMs = std::chrono::duration<double, std::milli>(s1 - s0).count();

        std::string text;
        int detLangId = -1;
        if (rc == 0) {
            detLangId = whisper_full_lang_id(ctx);
            const int nseg = whisper_full_n_segments(ctx);
            for (int i = 0; i < nseg; ++i) {
                const char* seg = whisper_full_get_segment_text(ctx, i);
                if (seg) text += seg;
            }
        }
        for (char& c : text) {
            if (c == '\t' || c == '\n' || c == '\r') c = ' ';
        }
        const char* detStr = (detLangId >= 0) ? whisper_lang_str(detLangId) : "?";
        std::printf("JOB\t%s\trc=%d\tdur_s=%.2f\tinfer_ms=%.1f\tdet=%s\t%s\n",
                    tag.c_str(), rc, audio.size() / 16000.0, inferMs, detStr, text.c_str());
    }

    struct rusage ruPeak {};
    getrusage(RUSAGE_SELF, &ruPeak);
    std::printf("META\tpeak_rss_mb=%.1f\n", ruPeak.ru_maxrss / 1024.0);
    whisper_free(ctx);
    return 0;
}
