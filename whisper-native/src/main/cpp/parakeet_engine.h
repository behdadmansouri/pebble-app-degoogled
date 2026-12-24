// NVIDIA Parakeet TDT on the parakeet API of the pinned whisper.cpp
// submodule, for whisper_jni.cpp. No JNI and no Android here, so the same
// file builds on a Linux host.
#pragma once

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "parakeet.h"

namespace parakeet_engine {

// The longest stretch one engine call gets. The encoder's attention costs
// memory with the square of the length, so a recording is cut into windows.
constexpr int kMaxWindowSamples = 30 * PARAKEET_SAMPLE_RATE;

// One window's text; times are centiseconds from the recording's start.
struct Segment {
    int64_t t0;
    int64_t t1;
    std::string text;
};

// True when [file] holds a Parakeet model. Whisper and Parakeet files share
// the ggml magic, then both start with the vocabulary size: 51864 or more
// for every whisper model, 8192 or less for Parakeet. Leaves the file at
// its start.
bool is_model(FILE *file);

// Loads the model from [file], which the caller keeps; null on failure.
parakeet_context *load(FILE *file);

// Transcribes [samples] (16 kHz mono) window by window into [out]. Returns
// 0, or the engine's code when a call failed or [abort] answered true.
int transcribe(parakeet_context *ctx, const float *samples, int n_samples, int n_threads,
               ggml_abort_callback abort, void *abort_data, std::vector<Segment> &out);

// Where to end a window that starts at [from]: the recording's end when it
// fits, else the quietest 100 ms of the window's last 10 seconds.
int window_end(const float *samples, int n_samples, int from);

} // namespace parakeet_engine
