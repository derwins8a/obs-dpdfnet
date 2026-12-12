// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include "dpdfnet-model.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <vector>

// Pure C++ AVX2+FMA runtime for dpdfnet2_48khz_hr (.fbin weight bundle).
// Eliminates ONNX Runtime graph-dispatch and Reshape/Transpose/Slice overhead
// while keeping the exact 48 kHz T=1 (10 ms hop, 40 ms lookahead) contract.
class DpdfnetFastModel final : public DpdfnetInference {
public:
  explicit DpdfnetFastModel(const std::filesystem::path &fbin_path,
                            bool quantize_h256_int8 = false);

  static bool is_supported_fbin(const std::filesystem::path &fbin_path);

  const char *backend_name() const override {
    return int8_ ? "C++ W7A8 runtime" : "C++ FP32 runtime";
  }

private:
  void run(std::vector<float> &next_state) override;
  template <bool UseAvx2> void run_impl(float *next_s);
#if defined(__x86_64__) || defined(_M_X64)
  void run_avx2(float *next_s);
#endif

  struct GruWeights {
    int dirs = 1;
    int in_dim = 0;
    int hidden = 0;
    std::vector<float> W; // [dirs, 3*H, in_dim]
    std::vector<float> R; // [dirs, 3*H, H]
    std::vector<float> B; // [dirs, 6*H]
    // Optional W7A8 quantized recurrent matrix (see load_gru)
    bool is_int8 = false;
    std::vector<int8_t> R_q;
    std::vector<float> R_scale;
  };

  struct ConvWeights {
    int out_c = 0;
    int in_c = 0;
    int kh = 0;
    int kw = 0;
    int groups = 1;
    int stride_w = 1;
    int pad_w = 0;
    std::vector<float> W;
    std::vector<float> B;
  };

  struct LinearWeights {
    int groups = 1;
    int out_dim = 0;
    int in_dim = 0;
    std::vector<float> W; // [groups, out_dim, in_dim]
    std::vector<float> B; // [groups * out_dim]
  };

  struct LayerNormWeights {
    int dim = 0;
    std::vector<float> gamma;
    std::vector<float> beta;
  };

  bool int8_ = false;
  float wnorm_ = 1.0f;
  float inv_wnorm_ = 1.0f;
  std::vector<float> erb_norm_denom_; // [481]

  // Encoder ERB convs
  ConvWeights erb_conv0_, erb_conv1_dw_, erb_conv1_pw_, erb_conv2_dw_,
      erb_conv2_pw_, erb_conv3_dw_, erb_conv3_pw_;

  // DPRNN ERB (2 blocks)
  struct DprnnBlock {
    GruWeights intra_gru;
    LinearWeights fc_intra;
    LayerNormWeights ln_intra;
    GruWeights inter_gru;
    LinearWeights fc_inter;
    LayerNormWeights ln_inter;
  };
  DprnnBlock dprnn_erb_[2];

  // Encoder DF convs
  ConvWeights df_conv0_, df_conv1_dw_, df_conv1_pw_;

  // DPRNN DF (2 blocks)
  DprnnBlock dprnn_df_[2];

  // Bottleneck + Emb GRU
  LinearWeights df_fc_emb_, erb_fc_emb_;
  LinearWeights enc_emb_lin_in_, enc_emb_lin_out_;
  GruWeights enc_emb_gru_;

  // ERB Decoder
  LinearWeights erb_dec_lin_in_, erb_dec_lin_out_, erb_dec_fc_;
  GruWeights erb_dec_gru_[2];
  ConvWeights conv3p_, convt3_0_, convt3_1_, convt3_pw_;
  ConvWeights conv2p_, convt2_0_, convt2_1_, convt2_pw_;
  ConvWeights conv1p_, convt1_0_, convt1_1_, convt1_2_, convt1_pw_;
  ConvWeights conv0p_, conv0_out_;

  // DF Decoder
  LinearWeights df_dec_lin_in_, df_dec_skip_, df_dec_out_;
  GruWeights df_dec_gru_[2];
  ConvWeights df_convp_0_, df_convp_1_;

  // Preallocated scratch buffers (zero heap allocations in run())
  std::vector<float> spec_wnorm_;     // [481 * 2]
  std::vector<float> erb_feat_;       // [481]
  std::vector<float> df_feat_;        // [2 * 96]
  std::vector<float> erb_conv_buf_;   // [3 * 480]
  std::vector<float> df_conv_buf_;    // [2 * 3 * 96]
  std::vector<float> buf_64x480_a_;   // [64 * 480]
  std::vector<float> buf_64x480_b_;   // [64 * 480]
  std::vector<float> buf_64x160_;     // [64 * 160]
  std::vector<float> buf_64x80_;      // [64 * 80]
  std::vector<float> buf_64x40_;      // [64 * 40]
  std::vector<float> buf_64x96_;      // [64 * 96]
  std::vector<float> buf_64x48_;      // [64 * 48]
  std::vector<float> buf_dprnn_a_;    // [48 * 64]
  std::vector<float> buf_dprnn_b_;    // [48 * 64]
  std::vector<float> buf_intra_out_;  // [48 * 128]
  std::vector<float> buf_gru_wx_;     // [48 * 768]
  std::vector<float> buf_gru_rh_;     // [768]
  std::vector<float> buf_emb_df_;     // [512]
  std::vector<float> buf_emb_erb_;    // [512]
  std::vector<float> buf_256_a_;      // [256]
  std::vector<float> buf_256_b_;      // [256]
  std::vector<float> buf_256_c_;      // [256]
  std::vector<float> buf_512_;        // [512]
  std::vector<float> buf_2560_;       // [2560]
  std::vector<float> buf_convt_cat_;  // [192 * 160]
  std::vector<float> buf_mask_;       // [481]
  std::vector<float> buf_df_convp_in_;// [64 * 5 * 96]
  std::vector<float> buf_df_10x96_;   // [10 * 96]
  std::vector<float> buf_df_960_;     // [960]
  std::vector<float> buf_df_coefs_;   // [5 * 96 * 2]
  std::vector<float> buf_masked_;     // [481 * 2]
};
