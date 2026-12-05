"""Display the parts of an ONNX file, with the byte range each part occupies.

An ONNX file is a single protobuf `ModelProto` message. Protobuf has no
header or magic number: the file is a sequence of fields, each a varint tag
(field number + wire type) followed by its value. The interesting fields are:

    ModelProto
      ir_version, producer_name, producer_version, domain, model_version, doc_string
      opset_import      operator sets (domain, version) the graph uses
      metadata_props    free-form key/value strings
      graph             GraphProto
        node            the operators, in topological order
        name
        initializer     TensorProto weights (dims, data_type, raw_data)
        input / output  the graph's signature: names, element types, shapes
        value_info      optional shape info for intermediate values

Parsing is done by the `onnx` package. It does not report where things sit
in the file, so `walk` below reads just the protobuf wire format (tags and
lengths) to find each field's byte range.

    uv run ./onnx_parts.py ./models/microsoft--layoutlmv3-base.onnx
    uv run ./onnx_parts.py ./models/microsoft--layoutlmv3-base.onnx --part io --part header
    uv run ./onnx_parts.py ./models/microsoft--layoutlmv3-base.onnx --part initializers --key encoder.layer.0. --hex 32
    uv run ./onnx_parts.py ./models/microsoft--layoutlmv3-base.onnx --part nodes --key MatMul --limit 0
"""

import argparse
import sys
from collections import Counter
from dataclasses import dataclass
from itertools import groupby

import onnx
from google.protobuf.message import DecodeError
from onnx import helper, numpy_helper

PARTS = ("layout", "header", "io", "nodes", "initializers")

# Field numbers from onnx.proto; names come from the generated descriptors.
MODEL_FIELDS = {f.number: f.name for f in onnx.ModelProto.DESCRIPTOR.fields}
GRAPH_FIELDS = {f.number: f.name for f in onnx.GraphProto.DESCRIPTOR.fields}
GRAPH = onnx.ModelProto.DESCRIPTOR.fields_by_name["graph"].number
RAW_DATA = onnx.TensorProto.DESCRIPTOR.fields_by_name["raw_data"].number


@dataclass
class Field:
    number: int
    start: int  # first byte of the tag
    value_start: int  # first byte of the value (after tag and length)
    end: int

    @property
    def size(self) -> int:
        return self.end - self.start


def varint(buf: bytes, pos: int) -> tuple[int, int]:
    result = shift = 0
    while True:
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if b < 0x80:
            return result, pos
        shift += 7


def walk(buf: bytes, start: int, end: int) -> list[Field]:
    """List the top-level fields of the protobuf message in buf[start:end]."""
    fields = []
    pos = start
    while pos < end:
        tag, p = varint(buf, pos)
        number, wire = tag >> 3, tag & 7
        if wire == 0:  # varint
            _, q = varint(buf, p)
        elif wire == 1:  # 64-bit
            q = p + 8
        elif wire == 2:  # length-delimited: string, bytes, sub-message, packed
            n, p = varint(buf, p)
            q = p + n
        elif wire == 5:  # 32-bit
            q = p + 4
        else:
            raise ValueError(f"unsupported wire type {wire} at {pos:#x}")
        fields.append(Field(number, pos, p, q))
        pos = q
    return fields


def by_number(fields: list[Field], number: int) -> list[Field]:
    return [f for f in fields if f.number == number]


def human(n: float) -> str:
    for unit in ("B", "KiB", "MiB", "GiB"):
        if n < 1024 or unit == "GiB":
            return f"{n} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return str(n)


def span(start: int, size: int) -> str:
    return f"[{start:#010x} .. {start + size:#010x})"


def hexdump(raw: bytes, start: int, limit: int, indent: str = "    ") -> None:
    shown = raw[:limit]
    for i in range(0, len(shown), 16):
        chunk = shown[i : i + 16]
        hexes = " ".join(f"{b:02x}" for b in chunk)
        text = "".join(chr(b) if 32 <= b < 127 else "." for b in chunk)
        print(f"{indent}{start + i:08x}  {hexes:<47}  {text}")
    if len(raw) > limit:
        print(f"{indent}... {len(raw) - limit} more bytes")


def limited(items: list, limit: int) -> tuple[list, int]:
    if limit and len(items) > limit:
        return items[:limit], len(items) - limit
    return items, 0


def more(hidden: int) -> None:
    if hidden:
        print(f"  ... {hidden} more (--limit 0 shows all)")


def dtype_name(elem_type: int) -> str:
    return helper.tensor_dtype_to_string(elem_type).removeprefix("TensorProto.").lower()


def value_type(vi: onnx.ValueInfoProto) -> str:
    t = vi.type
    if t.HasField("tensor_type"):
        tt = t.tensor_type
        dims = [d.dim_param or str(d.dim_value) if d.HasField("dim_value") or d.dim_param else "?" for d in tt.shape.dim]
        return f"{dtype_name(tt.elem_type)}[{', '.join(dims)}]"
    return t.WhichOneof("value") or "?"


@dataclass
class OnnxFile:
    path: str
    buf: bytes
    model: onnx.ModelProto
    top: list[Field]  # ModelProto fields
    graph: Field
    graph_fields: list[Field]  # GraphProto fields


def load(path: str) -> OnnxFile:
    with open(path, "rb") as fh:
        buf = fh.read()
    model = onnx.load_model_from_string(buf)
    top = walk(buf, 0, len(buf))
    graph = by_number(top, GRAPH)[0]
    return OnnxFile(path, buf, model, top, graph, walk(buf, graph.value_start, graph.end))


def show_layout(f: OnnxFile, args) -> None:
    """Every field in file order; runs of a repeated field are collapsed."""
    print(f"== layout  {span(0, len(f.buf))}  {len(f.top)} ModelProto fields")
    for number, run in groupby(f.top, key=lambda x: x.number):
        run = list(run)
        name = MODEL_FIELDS.get(number, f"field {number}")
        count = f" x{len(run)}" if len(run) > 1 else ""
        size = run[-1].end - run[0].start
        print(f"  {name + count:<26} {span(run[0].start, size)}  {human(size):>10}")
        if number != GRAPH:
            continue
        for gnum, grun in groupby(f.graph_fields, key=lambda x: x.number):
            grun = list(grun)
            gname = GRAPH_FIELDS.get(gnum, f"field {gnum}")
            gcount = f" x{len(grun)}" if len(grun) > 1 else ""
            gsize = grun[-1].end - grun[0].start
            print(f"    {gname + gcount:<24} {span(grun[0].start, gsize)}  {human(gsize):>10}")
    if args.hex:
        hexdump(f.buf, 0, args.hex)


def show_header(f: OnnxFile, args) -> None:
    """The model's scalar fields, opsets and metadata: everything but the graph."""
    m = f.model
    print("== model fields")
    for fld in f.top:
        name = MODEL_FIELDS.get(fld.number, f"field {fld.number}")
        if name in ("graph", "opset_import", "metadata_props") or not hasattr(m, name):
            continue  # graph, opsets and metadata are listed below
        value = getattr(m, name)
        text = repr(value) if isinstance(value, str) else str(value)
        print(f"  {name:<18} {text:<20} {span(fld.start, fld.size)}")
        if args.hex:
            hexdump(f.buf[fld.start : fld.end], fld.start, args.hex)

    for op, fld in zip(m.opset_import, by_number(f.top, MODEL_FIELDS_BY_NAME["opset_import"])):
        print(f"  {'opset_import':<18} {(op.domain or 'ai.onnx') + ' v' + str(op.version):<20} {span(fld.start, fld.size)}")
        if args.hex:
            hexdump(f.buf[fld.start : fld.end], fld.start, args.hex)
    for prop, fld in zip(m.metadata_props, by_number(f.top, MODEL_FIELDS_BY_NAME["metadata_props"])):
        print(f"  {'metadata':<18} {prop.key} = {prop.value!r}  {span(fld.start, fld.size)}")
        if args.hex:
            hexdump(f.buf[fld.start : fld.end], fld.start, args.hex)
    print(f"  {'graph':<18} {m.graph.name!r:<20} {span(f.graph.start, f.graph.size)}  {human(f.graph.size)}")


MODEL_FIELDS_BY_NAME = {v: k for k, v in MODEL_FIELDS.items()}
GRAPH_FIELDS_BY_NAME = {v: k for k, v in GRAPH_FIELDS.items()}


def show_io(f: OnnxFile, args) -> None:
    g = f.model.graph
    init_names = {t.name for t in g.initializer}
    for kind in ("input", "output"):
        # Old exporters also list initializers as inputs; those are weights, not the signature.
        pairs = [
            (vi, fld)
            for vi, fld in zip(getattr(g, kind), by_number(f.graph_fields, GRAPH_FIELDS_BY_NAME[kind]))
            if vi.name not in init_names
        ]
        print(f"{'' if kind == 'input' else chr(10)}== graph {kind}s  {len(pairs)}")
        width = max((len(vi.name) for vi, _ in pairs), default=0)
        for vi, fld in pairs:
            print(f"  {vi.name:<{width}}  {value_type(vi):<40} {span(fld.start, fld.size)}")
            if args.hex:
                hexdump(f.buf[fld.start : fld.end], fld.start, args.hex)


def show_nodes(f: OnnxFile, args) -> None:
    g = f.model.graph
    flds = by_number(f.graph_fields, GRAPH_FIELDS_BY_NAME["node"])
    if not flds:
        return
    size = flds[-1].end - flds[0].start
    print(f"== nodes  {span(flds[0].start, size)}  {len(flds)} nodes, {human(size)}")
    counts = Counter(n.op_type for n in g.node)
    print("  op types: " + ", ".join(f"{op} {c}" for op, c in counts.most_common()))
    pairs = list(zip(g.node, flds))
    if args.key:
        pairs = [(n, fld) for n, fld in pairs if args.key in n.name or args.key == n.op_type]
    pairs, hidden = limited(pairs, args.limit)
    width = max((len(n.name) for n, _ in pairs), default=0)
    print()
    for n, fld in pairs:
        ins = ", ".join(n.input)
        outs = ", ".join(n.output)
        print(f"  {span(fld.start, fld.size)}  {n.name:<{width}}  {n.op_type:<12} ({ins}) -> {outs}")
        if args.hex:
            hexdump(f.buf[fld.start : fld.end], fld.start, args.hex)
    more(hidden)


def show_initializers(f: OnnxFile, args) -> None:
    g = f.model.graph
    flds = by_number(f.graph_fields, GRAPH_FIELDS_BY_NAME["initializer"])
    if not flds:
        return
    size = flds[-1].end - flds[0].start
    print(f"== initializers  {span(flds[0].start, size)}  {len(flds)} tensors, {human(size)}")
    pairs = list(zip(g.initializer, flds))
    if args.key:
        pairs = [(t, fld) for t, fld in pairs if args.key in t.name]
    pairs, hidden = limited(pairs, args.limit)
    width = max((len(t.name) for t, _ in pairs), default=0)
    for t, fld in pairs:
        shape = "x".join(str(d) for d in t.dims) or "scalar"
        line = f"  {t.name:<{width}}  {dtype_name(t.data_type):<8} {shape:<14} {human(fld.size):>10}"
        if t.data_location == onnx.TensorProto.EXTERNAL:
            ext = {e.key: e.value for e in t.external_data}
            print(f"{line}  external: {ext.get('location')} @ {ext.get('offset', 0)}")
            continue
        raw = by_number(walk(f.buf, fld.value_start, fld.end), RAW_DATA)
        where = f"data {span(raw[0].value_start, raw[0].end - raw[0].value_start)}" if raw else span(fld.start, fld.size)
        flat = numpy_helper.to_array(t).ravel()
        preview = ""
        if flat.dtype.kind in "fiu" and flat.size:
            vals = ", ".join(f"{v:.4g}" for v in flat[: args.max_items])
            preview = f"  [{vals}{', ...' if flat.size > args.max_items else ''}]"
        print(f"{line}  {where}{preview}")
        if args.hex:
            hexdump(f.buf[fld.start : fld.end], fld.start, args.hex)
    more(hidden)


SHOW = {
    "layout": show_layout,
    "header": show_header,
    "io": show_io,
    "nodes": show_nodes,
    "initializers": show_initializers,
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file")
    ap.add_argument("--part", choices=PARTS, action="append", help="part to show (repeatable; default: all)")
    ap.add_argument("--key", help="only show nodes / initializers whose name contains this text (or nodes of this op type)")
    ap.add_argument("--limit", type=int, default=40, help="max nodes / initializers listed (default 40; 0 = all)")
    ap.add_argument("--max-items", type=int, default=8, help="tensor values to preview (default 8)")
    ap.add_argument("--hex", type=int, default=0, metavar="N", help="hex dump the first N bytes of each item")
    args = ap.parse_args()

    try:
        f = load(args.file)
    except (DecodeError, ValueError, IndexError) as e:
        print(f"{args.file}: not an ONNX file ({e or type(e).__name__})", file=sys.stderr)
        return 1

    print(f"{args.file}: {human(len(f.buf))}")
    for part in args.part or PARTS:
        print()
        SHOW[part](f, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
