# SPDX-License-Identifier: GPL-2.0-or-later
"""Apply the fast-dpdfnet FP32 graph rewrites to a bundled DPDFNet 48 kHz model.

Ported from suyash-singh101/fast-dpdfnet (Apache-2.0) `graph_opt.py`; see
THIRD_PARTY.md. This version detects the patterns topologically instead of
relying on the hardcoded baseline node names, so it works on the bundled
frequency-major exports, and it reports every rewrite it applies or skips.

Passes (all numerically exact, no quantization):
  1. split-convolution fusion: two Conv layers reading disjoint channel slices
     of one tensor, concatenated, optionally followed by a 1x1 Conv, become a
     single Conv (or one grouped Conv) with pre-composed weights.
  2. unrolled GRUCell -> native ONNX GRU(linear_before_reset=1), with the
     [r, z, n] weights reordered to the ONNX [z, r, h] gate order.
  3. dead node and initializer pruning.

The graph I/O contract, sample rate, and metadata_props are preserved, so a
rewritten model is a drop-in replacement for the bundled one.

    python scripts/fast-graph-opt.py models/dpdfnet2_48khz_hr.onnx out.onnx
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


def _squeeze_shape(shape):
    return [d for d in shape]


def _initializers(graph):
    return {i.name: numpy_helper.to_array(i) for i in graph.initializer}


def _consumers(nodes):
    consumers = defaultdict(list)
    for n in nodes:
        for i in n.input:
            if i:
                consumers[i].append(n)
    return consumers


def _producer(nodes):
    return {o: n for n in nodes for o in n.output if o}


def _const_value(node, values):
    """Return the value of a small constant-producing node, or None."""
    if node is None:
        return None
    if node.op_type == "Constant":
        for a in node.attribute:
            if a.name == "value":
                return numpy_helper.to_array(a.t)
        return None
    if node.op_type in ("Slice", "Squeeze", "Unsqueeze"):
        return None
    if node.op_type in ("Div", "Mul", "Add", "Sub") and all(i in values for i in node.input):
        a, b = (values[i] for i in node.input[:2])
        out = {"Div": a / b, "Mul": a * b, "Add": a + b, "Sub": a - b}[node.op_type]
        return out.astype(a.dtype) if a.dtype == b.dtype else out
    return None


def _slice_params(node, values):
    """Resolve (axis, start, end) of a single-axis Slice node."""
    inputs = list(node.input)
    if len(inputs) < 3:
        return None
    starts = values.get(inputs[1])
    ends = values.get(inputs[2])
    axes = values.get(inputs[3]) if len(inputs) > 3 and inputs[3] else None
    steps = values.get(inputs[4]) if len(inputs) > 4 and inputs[4] else None
    if starts is None or ends is None:
        return None
    starts = np.atleast_1d(starts)
    ends = np.atleast_1d(ends)
    if starts.size != 1 or ends.size != 1:
        return None
    if steps is not None and np.atleast_1d(steps).ravel()[0] != 1:
        return None
    axis = 0 if axes is None else int(np.atleast_1d(axes).ravel()[0])
    return axis, int(starts.ravel()[0]), int(ends.ravel()[0])


def fuse_split_convs(model, report):
    """Fuse Conv chains that read disjoint channel slices of one tensor."""
    graph = model.graph
    nodes = list(graph.node)
    values = _initializers(graph)
    producer = _producer(nodes)
    consumers = _consumers(nodes)

    # Resolve small constant chains (the exports compute some slice bounds).
    pending = True
    while pending:
        pending = False
        for n in nodes:
            if n.output and n.output[0] in values:
                continue
            v = _const_value(n, values)
            if v is not None and n.output:
                values[n.output[0]] = v
                pending = True

    applied = []
    remove: set[str] = set()

    for concat in [n for n in nodes if n.op_type == "Concat"]:
        concat_axis = None
        for a in concat.attribute:
            if a.name == "axis":
                concat_axis = helper.get_attribute_value(a)
        convs = []
        slice_src = None
        ok = True
        for inp in concat.input:
            conv = producer.get(inp)
            if conv is None or conv.op_type != "Conv" or len(conv.input) < 2:
                ok = False
                break
            w = values.get(conv.input[1])
            if w is None:
                ok = False
                break
            data = conv.input[0]
            slice_node = producer.get(data)
            if slice_node is not None and slice_node.op_type == "Slice":
                params = _slice_params(slice_node, values)
                if params is None:
                    ok = False
                    break
                axis, start, end = params
                src = slice_node.input[0]
            else:
                axis, start, end, src = concat_axis, None, None, data
            if src is None or (slice_src is not None and src != slice_src):
                ok = False
                break
            if axis != concat_axis:
                ok = False
                break
            if len(consumers[data]) != 1:
                ok = False  # the slice feeds something else too
                break
            slice_src = src
            convs.append(dict(node=conv, weight=w, start=start, end=end))
        if not ok or len(convs) != 2:
            continue

        # All slices must be contiguous, in concat order, and cover the input.
        ordered = sorted(convs, key=lambda c: (0 if c["start"] is None else c["start"]))
        cursor = 0
        for c in ordered:
            if c["start"] is None:
                c["start"], c["end"] = 0, c["weight"].shape[1]
            if c["start"] != cursor:
                ok = False
                break
            cursor = c["end"]
        if not ok:
            continue
        total_in = cursor

        spatial = tuple(ordered[0]["weight"].shape[2:])
        if any(tuple(c["weight"].shape[2:]) != spatial for c in ordered):
            continue
        attrs = []
        for c in ordered:
            a = {x.name: helper.get_attribute_value(x) for x in c["node"].attribute}
            attrs.append((a.get("pads", [0] * (2 * len(spatial))),
                          a.get("dilations", [1] * len(spatial)),
                          a.get("strides", [1] * len(spatial)),
                          a.get("group", 1)))
        if len({tuple(map(tuple, a[:3])) for a in attrs}) != 1 or any(a[3] != 1 for a in attrs):
            continue
        pads, dilations, strides = list(attrs[0][0]), list(attrs[0][1]), list(attrs[0][2])

        # Kernel work of the pattern as written.
        conv_macs = int(sum(c["weight"].size for c in ordered))
        out_total = int(sum(c["weight"].shape[0] for c in ordered))
        tail = consumers.get(concat.output[0], [])
        pointwise = None
        if len(tail) == 1 and tail[0].op_type == "Conv" and len(tail[0].input) >= 2:
            pw_w = values.get(tail[0].input[1])
            if pw_w is not None and tuple(pw_w.shape[2:]) == (1,) * len(spatial) and \
                    pw_w.shape[1] == out_total:
                pointwise = (tail[0], pw_w)
        pointwise_macs = int(pointwise[1].size) if pointwise is not None else 0
        before = conv_macs + pointwise_macs

        tag = concat.name.strip("/").replace("/", ".") or "fused"
        weight_name = f"fast_dpdfnet.{tag}.weight"

        # Fold the pointwise Conv into one dense Conv when that is cheaper.
        dense_macs = None
        if pointwise is not None:
            dense_macs = int(pointwise[1].shape[0] * total_in * int(np.prod(spatial)))
        grouped = (len(ordered) == total_in // ordered[0]["weight"].shape[1]
                   and all(c["end"] - c["start"] == c["weight"].shape[1] for c in ordered)
                   and all((c["start"] // c["weight"].shape[1]) == i for i, c in enumerate(ordered))
                   and total_in % len(ordered) == 0
                   and total_in // len(ordered) == ordered[0]["weight"].shape[1])

        if dense_macs is not None and dense_macs < before:
            tail_node, pw_w = pointwise
            out_ch = pw_w.shape[0]
            block = np.zeros((out_total, total_in) + spatial, dtype=np.float32)
            row = 0
            for c in ordered:
                w = c["weight"]
                block[row:row + w.shape[0], c["start"]:c["end"]] = w
                row += w.shape[0]
            fused_w = np.einsum("oc,cihw->oihw", pw_w.reshape(out_ch, -1), block).astype(np.float32)
            bias = tail_node.input[2] if len(tail_node.input) > 2 and tail_node.input[2] else ""
            fused_node = helper.make_node(
                "Conv", [slice_src, weight_name] + ([bias] if bias else []),
                list(tail_node.output), name=tail_node.name + "_Fused",
                dilations=list(dilations), group=1, kernel_shape=list(spatial),
                pads=list(pads), strides=list(strides))
            for c in ordered:
                remove.update({c["node"].name, producer[c["node"].input[0]].name})
            remove.update({concat.name, tail_node.name})
            kind, group, after = "pointwise", 1, dense_macs
            anchor = tail_node.name
            replaced_output = tail_node.output[0]
        elif grouped:
            fused_w = np.concatenate([c["weight"] for c in ordered], axis=0).astype(np.float32)
            fused_node = helper.make_node(
                "Conv", [slice_src, weight_name], list(concat.output),
                name=concat.name + "_Grouped",
                dilations=list(dilations), group=len(ordered), kernel_shape=list(spatial),
                pads=list(pads), strides=list(strides))
            for c in ordered:
                remove.update({c["node"].name, producer[c["node"].input[0]].name})
            remove.add(concat.name)
            kind, group, after = "grouped", len(ordered), conv_macs + pointwise_macs
            anchor = concat.name
            replaced_output = concat.output[0]
        else:
            report.append({"pass": "fuse_split_convs", "candidate_rejected": concat.name,
                           "reason": "fusion would not reduce work"})
            continue

        graph.initializer.append(numpy_helper.from_array(fused_w, weight_name))
        applied.append(dict(
            pattern="split_conv_fusion", kind=kind, source=slice_src,
            output=replaced_output,
            replaced_weights=[c["node"].input[1] for c in ordered],
            fused_weight=weight_name, fused_shape=list(fused_w.shape),
            group=group, macs_before=before, macs_after=after))

        # Insert the fused node where the replaced output was produced so that
        # node order stays topological.
        nodes = [fused_node if n.name == anchor else n for n in nodes]

    if applied:
        del graph.node[:]
        graph.node.extend([n for n in nodes if n.name not in remove])
        _reorder_topologically(graph)
        report.append({"pass": "fuse_split_convs", "applied": applied})
    else:
        report.append({"pass": "fuse_split_convs", "applied": [], "status": "NO_MATCH"})
    return model


def _reorder_topologically(graph):
    """Stable topological sort of graph.node (ONNX requires topological order)."""
    available = {i.name for i in graph.initializer} | {i.name for i in graph.input}
    emitted, remaining = [], list(graph.node)
    while remaining:
        progressed = False
        rest = []
        for n in remaining:
            if all((not i) or i in available for i in n.input):
                emitted.append(n)
                available.update(o for o in n.output if o)
                progressed = True
            else:
                rest.append(n)
        remaining = rest
        if not progressed:
            raise RuntimeError("graph is not sortable; node order cycle")
    del graph.node[:]
    graph.node.extend(emitted)


def fuse_grucells(model, report):
    """Convert unrolled GRUCell subgraphs into native ONNX GRU nodes."""
    graph = model.graph
    nodes = list(graph.node)
    values = _initializers(graph)
    by_name = {n.name: n for n in nodes}
    consumers = _consumers(nodes)

    def rzn_to_zrh(arr):
        r, z, n_gate = np.split(arr, 3, axis=0)
        return np.concatenate([z, r, n_gate], axis=0)

    prefixes = sorted({n.name.rsplit("/grucell/", 1)[0] for n in nodes if "/grucell/" in n.name})
    applied, skipped = [], []
    remove: set[str] = set()
    insert_at: dict[str, list] = {}

    for pref in prefixes:
        need = {
            "Gemm": f"{pref}/grucell/Gemm",
            "Gemm_1": f"{pref}/grucell/Gemm_1",
            "Add_3": f"{pref}/grucell/Add_3",
            "Reshape": f"{pref}/Reshape",
            "Reshape_1": f"{pref}/Reshape_1",
        }
        if not all(k in by_name for k in need.values()):
            skipped.append({"prefix": pref, "reason": "missing nodes"})
            continue
        gemm_x, gemm_h = by_name[need["Gemm"]], by_name[need["Gemm_1"]]
        add_3, resh_in, resh_out = by_name[need["Add_3"]], by_name[need["Reshape"]], by_name[need["Reshape_1"]]
        for g in (gemm_x, gemm_h):
            attrs = {a.name: helper.get_attribute_value(a) for a in g.attribute}
            if attrs.get("transB", 0) != 1 or attrs.get("alpha", 1.0) != 1.0 or attrs.get("beta", 1.0) != 1.0:
                break
        else:
            attrs = True
        if attrs is not True:
            skipped.append({"prefix": pref, "reason": "unsupported Gemm attributes"})
            continue
        if any(i not in values for i in (gemm_x.input[1], gemm_x.input[2], gemm_h.input[1], gemm_h.input[2])):
            skipped.append({"prefix": pref, "reason": "non-constant recurrent weights"})
            continue

        w_ih_raw = values[gemm_x.input[1]]
        if w_ih_raw.shape[0] % 3 != 0:
            skipped.append({"prefix": pref, "reason": "gate rows not divisible by three"})
            continue
        hidden = w_ih_raw.shape[0] // 3
        in_dim = w_ih_raw.shape[1]

        tag = "fast_gru." + pref.strip("/").replace("/", ".")
        new_values = {
            f"{tag}.W": rzn_to_zrh(w_ih_raw)[None].astype(np.float32),
            f"{tag}.R": rzn_to_zrh(values[gemm_h.input[1]])[None].astype(np.float32),
            f"{tag}.B": np.concatenate(
                [rzn_to_zrh(values[gemm_x.input[2]]), rzn_to_zrh(values[gemm_h.input[2]])]).astype(np.float32)[None],
            f"{tag}.sh_x": np.array([1, -1, in_dim], dtype=np.int64),
            f"{tag}.sh_h": np.array([1, -1, hidden], dtype=np.int64),
            f"{tag}.sh_y": np.array([-1, hidden], dtype=np.int64),
            f"{tag}.sh_1d": np.array([-1], dtype=np.int64),
        }
        for name, arr in new_values.items():
            graph.initializer.append(numpy_helper.from_array(arr, name))

        for n in nodes:
            if n.name.startswith(f"{pref}/grucell/") or n.name in (need["Reshape"], need["Reshape_1"]):
                # Every output must be regenerated by the native GRU.
                if n.name in (need["Reshape"], need["Reshape_1"]):
                    if any(o in {g.name for g in graph.output} for o in n.output):
                        skipped.append({"prefix": pref, "reason": "reshape feeds a graph output"})
                        break
                remove.add(n.name)

        insert_at[need["Reshape_1"]] = [
            helper.make_node("Reshape", [gemm_x.input[0], f"{tag}.sh_x"], [f"{tag}.x3"], name=f"{pref}/ReshX"),
            helper.make_node("Reshape", [resh_in.input[0], f"{tag}.sh_h"], [f"{tag}.h3"], name=f"{pref}/ReshH"),
            helper.make_node("GRU",
                             [f"{tag}.x3", f"{tag}.W", f"{tag}.R", f"{tag}.B", "", f"{tag}.h3"],
                             [f"{tag}.y4", f"{tag}.hy3"], name=f"{pref}/NativeGRU",
                             hidden_size=hidden, linear_before_reset=1),
            helper.make_node("Reshape", [f"{tag}.hy3", f"{tag}.sh_y"], [add_3.output[0]], name=f"{pref}/ReshY"),
            helper.make_node("Reshape", [f"{tag}.hy3", f"{tag}.sh_1d"], [resh_out.output[0]], name=f"{pref}/ReshState"),
        ]
        applied.append(dict(prefix=pref, hidden_size=int(hidden), input_size=int(in_dim),
                            state_out=resh_out.output[0], sequence_out=add_3.output[0]))

    if applied:
        new_nodes = []
        for n in nodes:
            if n.name in insert_at:
                new_nodes.extend(insert_at[n.name])
            elif n.name not in remove:
                new_nodes.append(n)
        del graph.node[:]
        graph.node.extend(new_nodes)
        _reorder_topologically(graph)
    report.append({"pass": "fuse_grucells_to_native_gru", "applied": applied,
                   "skipped": skipped, "status": "OK" if applied else "NO_MATCH"})
    return model


def prune_dead(model, report):
    """Drop nodes and initializers that no longer reach a graph output."""
    graph = model.graph
    used = {o.name for o in graph.output}
    kept = []
    removed_nodes = 0
    changed = True
    nodes = list(graph.node)
    while changed:
        changed = False
        for n in reversed(nodes):
            if all((not o) or o not in used for o in n.output):
                nodes.remove(n)
                removed_nodes += 1
                changed = True
            else:
                used.update(i for i in n.input if i)
    del graph.node[:]
    graph.node.extend(nodes)

    kept_inits = [i for i in graph.initializer if i.name in used]
    removed_inits = len(graph.initializer) - len(kept_inits)
    del graph.initializer[:]
    graph.initializer.extend(kept_inits)
    del graph.value_info[:]
    report.append({"pass": "prune_dead", "removed_nodes": removed_nodes,
                   "removed_initializers": removed_inits})
    return model


def optimize(src, dst, report_path=None, split_convs=True, grucells=True):
    src, dst = Path(src), Path(dst)
    original = onnx.load(str(src))
    report = {"source": str(src), "source_sha256": _sha256(src), "passes": []}

    model = onnx.load(str(src))
    metadata = [p.SerializeToString() for p in model.metadata_props]
    io_before = {
        "inputs": [(i.name, onnx.TensorProto.DataType.Name(i.type.tensor_type.elem_type)) for i in model.graph.input],
        "outputs": [(o.name, onnx.TensorProto.DataType.Name(o.type.tensor_type.elem_type)) for o in model.graph.output],
        "metadata": [(p.key, p.value[:32]) for p in model.metadata_props],
    }

    if split_convs:
        model = fuse_split_convs(model, report["passes"])
    else:
        report["passes"].append({"pass": "fuse_split_convs", "status": "DISABLED"})
    if grucells:
        model = fuse_grucells(model, report["passes"])
    else:
        report["passes"].append({"pass": "fuse_grucells_to_native_gru", "status": "DISABLED"})
    model = prune_dead(model, report["passes"])

    # Restore the metadata exactly (fusion must not touch the contract).
    del model.metadata_props[:]
    for raw in metadata:
        p = model.metadata_props.add()
        p.ParseFromString(raw)
    onnx.checker.check_model(model, full_check=True)

    io_after = {
        "inputs": [(i.name, onnx.TensorProto.DataType.Name(i.type.tensor_type.elem_type)) for i in model.graph.input],
        "outputs": [(o.name, onnx.TensorProto.DataType.Name(o.type.tensor_type.elem_type)) for o in model.graph.output],
        "metadata": [(p.key, p.value[:32]) for p in model.metadata_props],
    }
    report["contract_unchanged"] = io_before == io_after
    if not report["contract_unchanged"]:
        raise SystemExit("graph I/O or metadata changed; refusing to write")
    report["nodes_before"] = len(original.graph.node)
    report["nodes_after"] = len(model.graph.node)
    report["initializers_before"] = len(original.graph.initializer)
    report["initializers_after"] = len(model.graph.initializer)

    dst.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(dst))
    onnx.checker.check_model(onnx.load(str(dst)), full_check=True)
    report["output"] = str(dst)
    report["output_sha256"] = _sha256(dst)
    report["output_bytes"] = dst.stat().st_size
    report["status"] = "OK"

    if report_path:
        Path(report_path).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return report


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--report", type=Path, default=None)
    ap.add_argument("--no-conv-fusion", action="store_true", help="skip split-convolution fusion")
    ap.add_argument("--no-gru-fusion", action="store_true", help="skip GRUCell -> native GRU fusion")
    args = ap.parse_args()
    report = optimize(args.source, args.output, args.report,
                      split_convs=not args.no_conv_fusion,
                      grucells=not args.no_gru_fusion)
    sys.exit(0 if report.get("status") == "OK" else 1)


if __name__ == "__main__":
    main()
