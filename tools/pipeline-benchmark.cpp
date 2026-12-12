// SPDX-License-Identifier: GPL-2.0-or-later
//
// Times the plugin's audio hop path without libobs: sliding window, STFT
// analysis, DPDFNet inference, STFT synthesis. The numbers are the ones the
// audio callback pays, so they can be compared with the 10 ms hop budget.
//
// usage: dpdfnet-pipeline-benchmark <model.onnx> [frames] [dump.raw]
//   frames    hops to time (default 1200, that is 12 s of audio)
//   dump.raw  write every enhanced hop as float32, for before/after diffs

#include "../src/dpdfnet-model.hpp"
#include "../src/stft.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;

static double ms_since(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start)
      .count();
}

int main(int argc, char **argv) {
  if (argc < 2) {
    std::fprintf(stderr,
                 "usage: dpdfnet-pipeline-benchmark <model.onnx> [frames] "
                 "[dump.raw]\n");
    return 2;
  }
  const int frames = argc > 2 ? std::atoi(argv[2]) : 1200;
  const char *dump_path = argc > 3 ? argv[3] : nullptr;

  try {
    const auto open_start = Clock::now();
    auto model_ptr = create_dpdfnet_model(argv[1], DpdfnetBackend::Onnx);
    auto &model = *model_ptr;
    const double open_ms = ms_since(open_start);

    StreamingStft stft(model.n_fft(), model.hop_size());
    const int n_fft = model.n_fft();
    const int hop = model.hop_size();

    // Noise plus two tones: deterministic, so every run sees one signal.
    std::vector<float> signal(static_cast<size_t>(n_fft) +
                                  static_cast<size_t>(frames) * hop,
                              0.0f);
    unsigned state = 0x12345678u;
    for (size_t i = 0; i < signal.size(); ++i) {
      state = state * 1664525u + 1013904223u;
      const float noise = (static_cast<float>(state >> 8) / 16777216.0f) - 0.5f;
      const double t = static_cast<double>(i) / 48000.0;
      signal[i] = 0.1f * noise +
                  static_cast<float>(0.04 * std::sin(2.0 * kPi * 180.0 * t)) +
                  static_cast<float>(0.02 * std::sin(2.0 * kPi * 3100.0 * t));
    }

    // Optional real material: raw mono s16le at 48 kHz, repeated or cut.
    if (const char *s16le = std::getenv("DPDFNET_BENCH_S16LE")) {
      std::ifstream file(s16le, std::ios::binary);
      if (!file)
        throw std::runtime_error("cannot read DPDFNET_BENCH_S16LE");
      const std::vector<char> bytes((std::istreambuf_iterator<char>(file)),
                                    std::istreambuf_iterator<char>());
      const size_t samples = bytes.size() / 2;
      if (samples == 0)
        throw std::runtime_error("DPDFNET_BENCH_S16LE is empty");
      const auto *words = reinterpret_cast<const int16_t *>(bytes.data());
      for (size_t i = 0; i < signal.size(); ++i)
        signal[i] = static_cast<float>(words[i % samples]) / 32768.0f;
    }

    std::vector<float> frame(static_cast<size_t>(n_fft));
    std::vector<float> out_hop;
    std::vector<float> dump;

    auto run_hop = [&](int index) {
      std::copy_n(signal.begin() + static_cast<size_t>(index) * hop, n_fft,
                  frame.begin());
      stft.analysis(frame, model.input_spectrum());
      model.enhance();
      stft.synthesis(model.output_spectrum(), out_hop);
      if (dump_path)
        dump.insert(dump.end(), out_hop.begin(), out_hop.end());
    };

    // ONNX Runtime plans its kernels on the first runs.
    for (int i = 0; i < 50; ++i)
      run_hop(i);
    model.reset();

    std::vector<double> times;
    times.reserve(static_cast<size_t>(frames));
    const auto run_start = Clock::now();
    for (int i = 0; i < frames; ++i) {
      const auto hop_start = Clock::now();
      run_hop(i);
      times.push_back(ms_since(hop_start));
    }
    const double total_ms = ms_since(run_start);

    if (dump_path) {
      std::FILE *file = std::fopen(dump_path, "wb");
      if (!file) {
        std::fprintf(stderr, "cannot write %s\n", dump_path);
        return 1;
      }
      std::fwrite(dump.data(), sizeof(float), dump.size(), file);
      std::fclose(file);
    }

    std::sort(times.begin(), times.end());
    auto at = [&](double q) {
      return times[static_cast<size_t>(q * static_cast<double>(times.size() - 1))];
    };
    double sum = 0.0;
    for (double t : times)
      sum += t;
    const double budget_ms = 1000.0 * hop / model.sample_rate();

    std::printf("model=%s\n", model.name().c_str());
    std::printf("frames=%d\n", frames);
    std::printf("open_ms=%.2f\n", open_ms);
    std::printf("mean_ms=%.4f\n", sum / times.size());
    std::printf("median_ms=%.4f\n", at(0.5));
    std::printf("p99_ms=%.4f\n", at(0.99));
    std::printf("max_ms=%.4f\n", times.back());
    std::printf("total_s=%.4f\n", total_ms / 1000.0);
    std::printf("budget_ms=%.4f\n", budget_ms);
    std::printf("realtime_factor=%.2f\n",
                (static_cast<double>(frames) * budget_ms) / total_ms);
    return 0;
  } catch (const std::exception &ex) {
    std::fprintf(stderr, "error: %s\n", ex.what());
    return 1;
  }
}
