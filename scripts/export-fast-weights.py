#!/usr/bin/env python3
"""Export dpdfnet2_48khz_hr.onnx weights into a flat binary (.fbin) for DpdfnetFastModel."""

from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path
import numpy as np
import onnx
from onnx import numpy_helper

MAGIC = b"DPDF2BIN"
VERSION = 1


def rzn_to_zrh(arr: np.ndarray) -> np.ndarray:
    """Reorder PyTorch GRU gates (r, z, n) -> ONNX/standard (z, r, n)."""
    h = arr.shape[0] // 3
    r = arr[0:h]
    z = arr[h : 2 * h]
    n = arr[2 * h : 3 * h]
    return np.concatenate([z, r, n], axis=0)


def parse_float_list(s: str) -> np.ndarray:
    return np.array([float(x.strip()) for x in s.split(",") if x.strip()], dtype=np.float32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("input_onnx", help="Path to dpdfnet2_48khz_hr.onnx (or v_both.onnx)")
    ap.add_argument("output_fbin", help="Path to output .fbin file")
    args = ap.parse_args()

    # Load fast-graph-opt to reuse fuse_split_convs + fuse_grucells if input is raw upstream onnx
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "fast_graph_opt", Path(__file__).resolve().parent / "fast-graph-opt.py"
    )
    fgo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fgo)

    m = onnx.load(args.input_onnx)
    # Apply fusions if not already fused
    rep = []
    inits_raw = {i.name for i in m.graph.initializer}
    if "model.enc.df_conv0.1.convs.0.weight" in inits_raw:
        m = fgo.fuse_split_convs(m, rep)
    if any(n.name.endswith("/grucell/Gemm") for n in m.graph.node):
        m = fgo.fuse_grucells(m, rep)
    m = fgo.prune_dead(m, rep)

    meta = {p.key: p.value for p in m.metadata_props}
    inits = {i.name: numpy_helper.to_array(i).astype(np.float32) for i in m.graph.initializer}
    nodes_by_name = {n.name: n for n in m.graph.node}

    def get_conv(node_name: str):
        n = nodes_by_name[node_name]
        w = inits[n.input[1]]
        b = inits[n.input[2]] if len(n.input) > 2 and n.input[2] else np.zeros(w.shape[0], dtype=np.float32)
        return w, b

    def get_gru(node_name: str):
        n = nodes_by_name[node_name]
        w = inits[n.input[1]]  # [dirs, 3H, in]
        r = inits[n.input[2]]  # [dirs, 3H, H]
        b = inits[n.input[3]]  # [dirs, 6H]
        return w, r, b

    def get_matmul(node_name: str):
        n = nodes_by_name[node_name]
        w = inits[n.input[1]]
        return w

    def get_gemm(node_name: str):
        n = nodes_by_name[node_name]
        w = inits[n.input[1]]  # [out, in] (transB=1)
        b = inits[n.input[2]]
        return w, b

    def get_ln(node_name: str):
        n = nodes_by_name[node_name]
        return inits[n.input[1]], inits[n.input[2]]

    tensors: list[np.ndarray] = []

    def add(arr: np.ndarray):
        tensors.append(np.ascontiguousarray(arr, dtype=np.float32))

    # 1. Frontend constants
    wnorm = float(inits["wnorm"].item())
    inv_wnorm = float(inits["inv_wnorm"].item())
    erb_norm_eps = float(inits["/model/erb_norm/Constant_8_output_0"].reshape(-1)[0])
    # Note: /model/erb_norm/Constant_8_output_0 is [1, 1, 481] (per-bin denominator)
    erb_norm_denom = inits["/model/erb_norm/Constant_8_output_0"].reshape(481)
    add(erb_norm_denom)

    # 2. Enc ERB convs
    for cname in [
        "/model/enc/erb_conv0/erb_conv0.1/Conv",
        "/model/enc/erb_conv1/erb_conv1.0/Conv",
        "/model/enc/erb_conv1/erb_conv1.1/Conv",
        "/model/enc/erb_conv2/erb_conv2.0/Conv",
        "/model/enc/erb_conv2/erb_conv2.1/Conv",
        "/model/enc/erb_conv3/erb_conv3.0/Conv",
        "/model/enc/erb_conv3/erb_conv3.1/Conv",
    ]:
        w, b = get_conv(cname)
        add(w)
        add(b)

    # 3. dprnn_erb blocks 0, 1
    for blk in (0, 1):
        w, r, b = get_gru(f"/model/enc/dprnn_erb/blocks.{blk}/intra_gru/GRU")
        add(w); add(r); add(b)
        mw = get_matmul(f"/model/enc/dprnn_erb/blocks.{blk}/fc_intra/MatMul") # [128, 64]
        mb = inits[f"model.enc.dprnn_erb.blocks.{blk}.fc_intra.bias"]
        add(np.ascontiguousarray(mw.T)) # [64, 128] for fast row-dot GEMM
        add(mb)
        lw, lb = get_ln(f"/model/enc/dprnn_erb/blocks.{blk}/ln_intra/LayerNormalization")
        add(lw); add(lb)

        w, r, b = get_gru(f"/model/enc/dprnn_erb/blocks.{blk}/inter_gru/NativeGRU")
        add(w); add(r); add(b)
        gw, gb = get_gemm(f"/model/enc/dprnn_erb/blocks.{blk}/fc_inter/Gemm") # [64, 64]
        add(gw); add(gb)
        lw, lb = get_ln(f"/model/enc/dprnn_erb/blocks.{blk}/ln_inter/LayerNormalization")
        add(lw); add(lb)

    # 4. Enc DF convs
    for cname in [
        "/model/enc/df_conv0/df_conv0.2/Conv_Fused",
        "/model/enc/df_conv1/df_conv1.0/Conv",
        "/model/enc/df_conv1/df_conv1.1/Conv",
    ]:
        w, b = get_conv(cname)
        add(w); add(b)

    # 5. dprnn_df blocks 0, 1
    for blk in (0, 1):
        w, r, b = get_gru(f"/model/enc/dprnn_df/blocks.{blk}/intra_gru/GRU")
        add(w); add(r); add(b)
        mw = get_matmul(f"/model/enc/dprnn_df/blocks.{blk}/fc_intra/MatMul") # [128, 64]
        mb = inits[f"model.enc.dprnn_df.blocks.{blk}.fc_intra.bias"]
        add(np.ascontiguousarray(mw.T)) # [64, 128]
        add(mb)
        lw, lb = get_ln(f"/model/enc/dprnn_df/blocks.{blk}/ln_intra/LayerNormalization")
        add(lw); add(lb)

        w, r, b = get_gru(f"/model/enc/dprnn_df/blocks.{blk}/inter_gru/NativeGRU")
        add(w); add(r); add(b)
        gw, gb = get_gemm(f"/model/enc/dprnn_df/blocks.{blk}/fc_inter/Gemm") # [64, 64]
        add(gw); add(gb)
        lw, lb = get_ln(f"/model/enc/dprnn_df/blocks.{blk}/ln_inter/LayerNormalization")
        add(lw); add(lb)

    # 6. GroupedLinears + emb_gru
    def add_gl(mm_node: str, bias_name: str):
        w = get_matmul(mm_node)  # [G, in, out]
        # Transpose each group to [G, out, in] for row-dot
        add(np.ascontiguousarray(np.transpose(w, (0, 2, 1))))
        add(inits[bias_name])

    add_gl("/model/enc/df_fc_emb/df_fc_emb.0/MatMul", "model.enc.df_fc_emb.0.bias")
    add_gl("/model/enc/erb_fc_emb/erb_fc_emb.0/MatMul", "model.enc.erb_fc_emb.0.bias")
    add_gl("/model/enc/emb_gru/linear_in/linear_in.0/MatMul", "model.enc.emb_gru.linear_in.0.bias")
    w, r, b = get_gru("/model/enc/emb_gru/gru.0/NativeGRU")
    add(w); add(r); add(b)
    add_gl("/model/enc/emb_gru/linear_out/linear_out.0/MatMul", "model.enc.emb_gru.linear_out.0.bias")

    # 7. ERB decoder
    add_gl("/model/erb_dec/emb_gru/linear_in/linear_in.0/MatMul", "model.erb_dec.emb_gru.linear_in.0.bias")
    w, r, b = get_gru("/model/erb_dec/emb_gru/gru.0/NativeGRU")
    add(w); add(r); add(b)
    w, r, b = get_gru("/model/erb_dec/emb_gru/gru.1/NativeGRU")
    add(w); add(r); add(b)
    add_gl("/model/erb_dec/emb_gru/linear_out/linear_out.0/MatMul", "model.erb_dec.emb_gru.linear_out.0.bias")
    add_gl("/model/erb_dec/erb_fc_emb/erb_fc_emb.0/MatMul", "model.erb_dec.erb_fc_emb.0.bias")

    for cname in [
        "/model/erb_dec/conv3p/conv3p.0/Conv",
        "/model/erb_dec/convt3/convt3.0/convs.0/Conv",
        "/model/erb_dec/convt3/convt3.0/convs.1/Conv",
        "/model/erb_dec/convt3/convt3.1/Conv",
        "/model/erb_dec/conv2p/conv2p.0/Conv",
        "/model/erb_dec/convt2/convt2.0/convs.0/Conv",
        "/model/erb_dec/convt2/convt2.0/convs.1/Conv",
        "/model/erb_dec/convt2/convt2.1/Conv",
        "/model/erb_dec/conv1p/conv1p.0/Conv",
        "/model/erb_dec/convt1/convt1.0/convs.0/Conv",
        "/model/erb_dec/convt1/convt1.0/convs.1/Conv",
        "/model/erb_dec/convt1/convt1.0/convs.2/Conv",
        "/model/erb_dec/convt1/convt1.1/Conv",
        "/model/erb_dec/conv0p/conv0p.0/Conv",
        "/model/erb_dec/conv0_out/conv0_out.0/Conv",
    ]:
        w, b = get_conv(cname)
        add(w); add(b)

    # 8. DF decoder
    add_gl("/model/df_dec/df_gru/linear_in/linear_in.0/MatMul", "model.df_dec.df_gru.linear_in.0.bias")
    w, r, b = get_gru("/model/df_dec/df_gru/gru.0/NativeGRU")
    add(w); add(r); add(b)
    w, r, b = get_gru("/model/df_dec/df_gru/gru.1/NativeGRU")
    add(w); add(r); add(b)
    add_gl("/model/df_dec/df_skip/MatMul", "model.df_dec.df_skip.bias")

    w, b = get_conv("/model/df_dec/df_convp/df_convp.1/Concat_Grouped")
    add(w)
    w, b = get_conv("/model/df_dec/df_convp/df_convp.2/Conv")
    add(w); add(b)
    add_gl("/model/df_dec/df_out/df_out.0/MatMul", "model.df_dec.df_out.0.bias")

    # Initial state norms
    erb_init = parse_float_list(meta["erb_norm_init"])
    spec_init = parse_float_list(meta["spec_norm_init"])
    assert len(erb_init) == 481
    assert len(spec_init) == 96

    out_path = Path(args.output_fbin)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack(
            "<IIIIIIIIff",
            VERSION,
            int(meta["sample_rate"]),
            int(meta["n_fft"]),
            int(meta["hop_length"]),
            int(meta["freq_bins"]),
            int(meta.get("output_delay_hops", 4)),
            int(meta["state_size"]),
            len(tensors),
            wnorm,
            inv_wnorm,
        ))
        f.write(erb_init.tobytes())
        f.write(spec_init.tobytes())
        for t in tensors:
            f.write(struct.pack("<Q", t.size))
            f.write(t.tobytes())

    total_floats = sum(t.size for t in tensors)
    print(f"Exported {len(tensors)} tensors ({total_floats} floats, {out_path.stat().st_size / 1e6:.2f} MB) -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
