#include "parakeet_engine.h"

#include <algorithm>

namespace parakeet_engine {

namespace {

constexpr int32_t kLargestParakeetVocab = 8192 + 1;
constexpr int kSearchSamples = 10 * PARAKEET_SAMPLE_RATE;
constexpr int kQuietSamples = PARAKEET_SAMPLE_RATE / 10;
// Under 100 ms there is no word, and too few frames for the subsampling.
constexpr int kMinSamples = PARAKEET_SAMPLE_RATE / 10;

} // namespace

bool is_model(FILE *file) {
    int32_t head[2] = {0, 0};
    const bool read = fread(head, sizeof(int32_t), 2, file) == 2;
    rewind(file);
    return read && head[0] == GGML_FILE_MAGIC && head[1] > 0 && head[1] <= kLargestParakeetVocab;
}

parakeet_context *load(FILE *file) {
    parakeet_model_loader loader{};
    loader.context = file;
    loader.read = [](void *ctx, void *output, size_t read_size) -> size_t {
        return fread(output, 1, read_size, static_cast<FILE *>(ctx));
    };
    loader.eof = [](void *ctx) -> bool { return feof(static_cast<FILE *>(ctx)) != 0; };
    loader.close = [](void *) {};
    parakeet_context_params params = parakeet_context_default_params();
    params.use_gpu = false;
    return parakeet_init_with_params(&loader, params);
}

int window_end(const float *samples, int n_samples, int from) {
    if (n_samples - from <= kMaxWindowSamples) return n_samples;
    const int last = from + kMaxWindowSamples;
    int best = last;
    float quietest = -1.0f;
    for (int at = last - kSearchSamples; at + kQuietSamples <= last; at += kQuietSamples) {
        float energy = 0.0f;
        for (int i = at; i < at + kQuietSamples; ++i) energy += samples[i] * samples[i];
        if (quietest < 0.0f || energy < quietest) {
            quietest = energy;
            best = at + kQuietSamples / 2;
        }
    }
    return best;
}

int transcribe(parakeet_context *ctx, const float *samples, int n_samples, int n_threads,
               ggml_abort_callback abort, void *abort_data, std::vector<Segment> &out) {
    constexpr int kPerCenti = PARAKEET_SAMPLE_RATE / 100;
    for (int from = 0; from < n_samples;) {
        if (abort != nullptr && abort(abort_data)) return -1;
        const int end = window_end(samples, n_samples, from);
        if (end - from >= kMinSamples) {
            parakeet_full_params params = parakeet_full_default_params(PARAKEET_SAMPLING_GREEDY);
            params.n_threads = n_threads;
            params.no_context = true; // resets the decoder state the last call left
            params.abort_callback = abort;
            params.abort_callback_user_data = abort_data;
            const int rc = parakeet_full(ctx, params, samples + from, end - from);
            if (rc != 0) return rc;
            std::string text;
            for (int i = 0; i < parakeet_full_n_segments(ctx); ++i) text += parakeet_full_get_segment_text(ctx, i);
            if (!text.empty()) {
                if (text.front() != ' ') text.insert(text.begin(), ' '); // whisper's segments lead with a space
                out.push_back({from / kPerCenti, end / kPerCenti, std::move(text)});
            }
        }
        from = end;
    }
    return 0;
}

} // namespace parakeet_engine
