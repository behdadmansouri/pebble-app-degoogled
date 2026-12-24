// Word error rate and speed of the speech engines on audio that went through the watch's codec.
// usage: bench <model> <shim|stock|parakeet> <clean|BITRATE> <snr_db|none> <threads> <level_dbfs> <raw|norm> < list.tsv
// level_dbfs is the speech's RMS where the codec reads it, after the firmware's x3; norm raises quiet audio on the phone side.
// list.tsv lines: wav path (16 kHz mono s16), TAB, reference text. Prints id, seconds, ms, reference, text.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>
#include <speex/speex.h>
#include "parakeet_engine.h"
#include "whisper.h"

static std::vector<int16_t> read_raw(const std::string &path) {
    std::ifstream f(path, std::ios::binary);
    std::vector<char> b((std::istreambuf_iterator<char>(f)), {});
    std::vector<int16_t> s(b.size() / 2);
    memcpy(s.data(), b.data(), s.size() * 2);
    return s;
}

// PebbleOS v4.44.3 voice_speex.c: wideband, quality 6, complexity 1, then SET_BITRATE; the phone decodes with defaults.
static std::vector<int16_t> through_speex(const std::vector<int16_t> &in, int bitrate, int *bytes) {
    void *enc = speex_encoder_init(&speex_wb_mode), *dec = speex_decoder_init(&speex_wb_mode);
    SpeexBits eb, db;
    speex_bits_init(&eb);
    speex_bits_init(&db);
    int v = 6;
    speex_encoder_ctl(enc, SPEEX_SET_QUALITY, &v);
    v = 1;
    speex_encoder_ctl(enc, SPEEX_SET_COMPLEXITY, &v);
    v = 16000;
    speex_encoder_ctl(enc, SPEEX_SET_SAMPLING_RATE, &v);
    v = bitrate;
    speex_encoder_ctl(enc, SPEEX_SET_BITRATE, &v);
    std::vector<int16_t> out;
    char packet[400];
    for (size_t i = 0; i + 320 <= in.size(); i += 320) {
        int16_t frame[320], pcm[320];
        memcpy(frame, &in[i], sizeof frame);
        speex_bits_reset(&eb);
        speex_encode_int(enc, frame, &eb);
        const int n = speex_bits_write(&eb, packet, sizeof packet);
        *bytes = n;
        speex_bits_read_from(&db, packet, n);
        speex_decode_int(dec, &db, pcm);
        out.insert(out.end(), pcm, pcm + 320);
    }
    return out;
}

// The loud tenth of the 20 ms frames goes to -20 dBFS, by at most 45 dB and never down.
static void raise_quiet(std::vector<float> &f) {
    std::vector<float> rms, mag(f.size());
    for (size_t i = 0; i + 320 <= f.size(); i += 320) {
        float e = 0;
        for (size_t j = i; j < i + 320; ++j) e += f[j] * f[j];
        rms.push_back(std::sqrt(e / 320));
    }
    if (rms.empty()) return;
    for (size_t i = 0; i < f.size(); ++i) mag[i] = std::fabs(f[i]);
    std::nth_element(rms.begin(), rms.begin() + rms.size() * 9 / 10, rms.end());
    std::nth_element(mag.begin(), mag.begin() + mag.size() * 999 / 1000, mag.end());
    const float loud = rms[rms.size() * 9 / 10], peak = mag[mag.size() * 999 / 1000];
    if (loud <= 0 || peak <= 0) return;
    const float g = std::clamp(std::min(0.1f / loud, 0.9f / peak), 1.0f, 178.0f);
    for (auto &x : f) x = std::clamp(x * g, -1.0f, 1.0f);
}

int main(int argc, char **argv) {
    if (argc < 8) return 2;
    const std::string kind = argv[2], codec = argv[3], snr = argv[4];
    const int threads = atoi(argv[5]);
    const double level = atof(argv[6]);
    const bool norm = !strcmp(argv[7], "norm");
    whisper_context *w = nullptr;
    parakeet_context *p = nullptr;
    if (kind == "parakeet") {
        FILE *file = fopen(argv[1], "rb");
        if (!file || !parakeet_engine::is_model(file)) return 4;
        p = parakeet_engine::load(file);
    } else {
        auto cp = whisper_context_default_params();
        cp.use_gpu = false;
        w = whisper_init_from_file_with_params(argv[1], cp);
    }
    if (!w && !p) return 3;
    std::mt19937 rng(7);
    std::normal_distribution<float> normal(0, 1);
    std::string line;
    while (std::getline(std::cin, line)) {
        const auto tab = line.find('\t');
        const std::string path = line.substr(0, tab), ref = line.substr(tab + 1);
        auto s = read_raw(path);
        double e = 0;
        for (auto x : s) e += double(x) * x;
        const double rms = std::sqrt(e / s.size());
        // The microphone's samples are 16-bit before the firmware multiplies them by 3.
        const double mic = 32768 * std::pow(10, level / 20) / 3;
        const double noise = snr == "none" ? 0 : mic * std::pow(10, -atof(snr.c_str()) / 20);
        for (auto &x : s) {
            const double v = std::round(std::clamp(x * mic / std::max(rms, 1.0) + noise * normal(rng), -32768.0, 32767.0));
            x = int16_t(std::clamp(v * 3, -32768.0, 32767.0));
        }
        int bytes = 0;
        if (codec != "clean") s = through_speex(s, atoi(codec.c_str()), &bytes);
        std::vector<float> f(s.size());
        for (size_t i = 0; i < s.size(); ++i) f[i] = s[i] / 32768.f;
        if (norm) raise_quiet(f);

        const auto t0 = std::chrono::steady_clock::now();
        std::string text;
        if (p) {
            std::vector<parakeet_engine::Segment> segments;
            if (parakeet_engine::transcribe(p, f.data(), int(f.size()), threads, nullptr, nullptr, segments) != 0) text = "ENGINEERROR";
            else for (auto &x : segments) text += x.text;
        } else {
            auto fp = whisper_full_default_params(WHISPER_SAMPLING_GREEDY);
            fp.n_threads = threads;
            fp.language = "en";
            fp.no_timestamps = true;
            fp.print_progress = false;
            fp.suppress_nst = true;
            if (kind == "shim") { // whisper_jni.cpp nativeTranscribe
                fp.audio_ctx = std::min(int(f.size() / 320) + 64, 1500);
                fp.temperature_inc = 0;
                fp.max_tokens = 32;
            }
            if (whisper_full(w, fp, f.data(), int(f.size())) != 0) text = "ENGINEERROR";
            else for (int i = 0; i < whisper_full_n_segments(w); ++i) {
                if (kind == "shim" && whisper_full_get_segment_no_speech_prob(w, i) > 0.6f) continue;
                text += whisper_full_get_segment_text(w, i);
            }
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::replace(text.begin(), text.end(), '\n', ' ');
        printf("%s\t%.2f\t%.0f\t%d\t%s\t%s\n", path.c_str(), f.size() / 16000.0, ms, bytes, ref.c_str(), text.c_str());
        fflush(stdout);
    }
}
