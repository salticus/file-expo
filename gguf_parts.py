"""Display the parts of a GGUF file, with the byte range each part occupies.

A GGUF file is laid out as:

    header        magic "GGUF", version, tensor_count, kv_count
    metadata      kv_count key/value pairs
    tensor info   tensor_count entries: name, dims, type, offset
    padding       zeros up to the alignment boundary
    tensor data   the weights themselves

Parsing is done by the `gguf` package's GGUFReader; this script only lays
out what it finds.

    uv run ./gguf_parts.py ./models/granite-embedding-30m
    uv run ./gguf_parts.py ./models/granite-embedding-30m --part metadata --key tokenizer
    uv run ./gguf_parts.py ./models/granite-embedding-30m --part tensors --hex 32
"""

import argparse
import sys

import numpy as np
from gguf import GGUFReader, GGUFValueType, ReaderField

PARTS = ("header", "metadata", "tensors", "data")
HEADER_KEYS = ("GGUF.version", "GGUF.tensor_count", "GGUF.kv_count")


def field_size(field: ReaderField) -> int:
    return sum(int(p.nbytes) for p in field.parts)


def human(n: int) -> str:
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


def describe_value(field: ReaderField, max_items: int) -> str:
    """Render a field's value; long arrays are truncated."""
    vtype = field.types[0]
    if vtype != GGUFValueType.ARRAY:
        value = field.contents()
        if isinstance(value, float):
            return f"{value:.6g}"
        return repr(value) if isinstance(value, str) else str(value)

    count = len(field.data)
    elem = field.types[-1].name.lower()
    items = field.contents(slice(0, max_items))
    if elem == "string":
        items = [repr(s) for s in items]
    more = f", ... +{count - max_items}" if count > max_items else ""
    return f"{elem}[{count}] [{', '.join(map(str, items))}{more}]"


def type_name(field: ReaderField) -> str:
    names = [t.name.lower() for t in field.types]
    return names[0] if len(names) == 1 else f"{names[0]}<{names[-1]}>"


def raw_bytes(reader: GGUFReader, start: int, size: int) -> bytes:
    return reader.data[start : start + size].tobytes()


def show_header(reader: GGUFReader, args) -> None:
    fields = [reader.fields[k] for k in HEADER_KEYS]
    end = fields[-1].offset + field_size(fields[-1])
    print(f"== header  {span(0, end)}  {end} bytes")
    print(f"  {'magic':<20} 'GGUF'   {span(0, 4)}")
    for f in fields:
        print(f"  {f.name.removeprefix('GGUF.'):<20} {f.contents():<8} {span(f.offset, field_size(f))}")
    print(f"  {'byte order':<20} {'little' if reader.endianess.name == 'LITTLE' else 'big'}")
    if args.hex:
        hexdump(raw_bytes(reader, 0, end), 0, args.hex)


def show_metadata(reader: GGUFReader, args) -> None:
    kvs = [f for k, f in reader.fields.items() if not k.startswith("GGUF.")]
    if not kvs:
        return
    start = kvs[0].offset
    end = kvs[-1].offset + field_size(kvs[-1])
    print(f"== metadata  {span(start, end - start)}  {len(kvs)} keys, {human(end - start)}")
    if args.key:
        kvs = [f for f in kvs if args.key in f.name]
    width = max((len(f.name) for f in kvs), default=0)
    for f in kvs:
        size = field_size(f)
        print(f"  {f.name:<{width}}  {type_name(f):<14} {size:>8} B  {describe_value(f, args.max_items)}")
        if args.hex:
            hexdump(raw_bytes(reader, f.offset, size), f.offset, args.hex)


def show_tensors(reader: GGUFReader, args) -> None:
    tensors = reader.tensors
    if not tensors:
        return
    start = tensors[0].field.offset
    last = tensors[-1].field
    end = last.offset + field_size(last)
    print(f"== tensor info  {span(start, end - start)}  {len(tensors)} tensors, {human(end - start)}")
    if args.key:
        tensors = [t for t in tensors if args.key in t.name]
    width = max((len(t.name) for t in tensors), default=0)
    for t in tensors:
        shape = "x".join(str(int(d)) for d in t.shape)
        print(
            f"  {t.name:<{width}}  {t.tensor_type.name:<6} {shape:<14}"
            f" {human(int(t.n_bytes)):>10}  data @ {t.data_offset:#010x}"
        )
        if args.hex:
            size = field_size(t.field)
            hexdump(raw_bytes(reader, t.field.offset, size), t.field.offset, args.hex)

    pad = reader.data_offset - end
    print(f"== padding  {span(end, pad)}  {pad} bytes (alignment {reader.alignment})")


def show_data(reader: GGUFReader, args) -> None:
    size = len(reader.data) - reader.data_offset
    print(f"== tensor data  {span(reader.data_offset, size)}  {human(size)}")
    tensors = reader.tensors
    if args.key:
        tensors = [t for t in tensors if args.key in t.name]
    width = max((len(t.name) for t in tensors), default=0)
    for t in tensors:
        flat = np.asarray(t.data).ravel()
        preview = ""
        if flat.dtype.kind == "f" and flat.size:
            vals = ", ".join(f"{v:.4g}" for v in flat[: args.max_items])
            preview = f"  [{vals}{', ...' if flat.size > args.max_items else ''}]"
        print(f"  {t.name:<{width}}  {span(t.data_offset, int(t.n_bytes))}{preview}")
        if args.hex:
            hexdump(raw_bytes(reader, t.data_offset, int(t.n_bytes)), t.data_offset, args.hex)


SHOW = {"header": show_header, "metadata": show_metadata, "tensors": show_tensors, "data": show_data}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file")
    ap.add_argument("--part", choices=PARTS, action="append", help="part to show (repeatable; default: all)")
    ap.add_argument("--key", help="only show metadata keys / tensors whose name contains this text")
    ap.add_argument("--max-items", type=int, default=8, help="array elements / values to preview (default 8)")
    ap.add_argument("--hex", type=int, default=0, metavar="N", help="hex dump the first N bytes of each item")
    args = ap.parse_args()

    try:
        reader = GGUFReader(args.file)
    except ValueError as e:
        print(f"{args.file}: not a GGUF file ({e})", file=sys.stderr)
        return 1

    print(f"{args.file}: {human(len(reader.data))}")
    for part in args.part or PARTS:
        print()
        SHOW[part](reader, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
