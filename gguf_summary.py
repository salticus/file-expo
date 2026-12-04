#!/usr/bin/env python3
"""Print a summary of a GGUF model file (see specs/gguf.md).

Usage:
    uv run gguf_summary.py <file.gguf> [--max-array N] [--max-tensors N]

Sections, in file order:
    1. Filename parts (GGUF naming convention)
    2. Magic number
    3. Version
    4. Tensor count
    5. Metadata KV count
    6. Metadata KV pairs
    7. Tensor info
    8. Size of the rest of the file (tensor data)
    9. Size of the padding before the tensor data

Only the header and tensor infos are read; tensor data is never loaded, so
multi-gigabyte models are fine.
"""

import argparse
import re
import struct
import sys
from pathlib import Path

GGUF_MAGIC = b"GGUF"
DEFAULT_ALIGNMENT = 32

# Regex from specs/gguf.md, "Validating Above Naming Convention",
# with JavaScript's (?<name>...) rewritten as Python's (?P<name>...).
NAME_RE = re.compile(
    r"^(?:(?P<Sidecar>mmproj|mtp)-)?"
    r"(?P<BaseName>[A-Za-z0-9\s]*(?:(?:-(?:(?:[A-Za-z\s][A-Za-z0-9\s]*)|(?:[0-9\s]*)))*))"
    r"-(?:(?P<SizeLabel>(?:\d+x)?(?:\d+\.)?\d+[A-Za-z](?:-[A-Za-z]+(\d+\.)?\d+[A-Za-z]+)?)"
    r"(?:-(?P<FineTune>[A-Za-z0-9\s-]+))?)?"
    r"-(?:(?P<Version>v\d+(?:\.\d+)*))"
    r"(?:-(?P<Encoding>(?!LoRA|vocab)[\w_]+))?"
    r"(?:-(?P<Type>LoRA|vocab))?"
    r"(?:-(?P<Shard>\d{5}-of-\d{5}))?\.gguf$"
)

NAME_LABELS = [
    ("Sidecar", "Sidecar"),
    ("BaseName", "Base name"),
    ("SizeLabel", "Size label"),
    ("FineTune", "Fine-tune"),
    ("Version", "Version"),
    ("Encoding", "Encoding"),
    ("Type", "Type"),
    ("Shard", "Shard"),
]

# enum ggml_type (specs/gguf.md). Removed codes are kept so old files still name them.
GGML_TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 4: "Q4_2", 5: "Q4_3",
    6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K",
    12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS",
    17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S",
    22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32", 27: "I64",
    28: "F64", 29: "IQ1_M", 30: "BF16", 31: "Q4_0_4_4", 32: "Q4_0_4_8",
    33: "Q4_0_8_8", 34: "TQ1_0", 35: "TQ2_0", 36: "IQ4_NL_4_4",
    37: "IQ4_NL_4_8", 38: "IQ4_NL_8_8", 39: "MXFP4", 40: "NVFP4",
    41: "Q1_0", 42: "Q2_0", 43: "F8_E4M3",
}

# enum gguf_metadata_value_type: code -> (name, struct format or None)
UINT8, INT8, UINT16, INT16, UINT32, INT32, FLOAT32, BOOL, STRING, ARRAY, UINT64, INT64, FLOAT64 = range(13)
VALUE_TYPES = {
    UINT8: ("uint8", "B"), INT8: ("int8", "b"),
    UINT16: ("uint16", "H"), INT16: ("int16", "h"),
    UINT32: ("uint32", "I"), INT32: ("int32", "i"),
    FLOAT32: ("float32", "f"), BOOL: ("bool", "?"),
    STRING: ("string", None), ARRAY: ("array", None),
    UINT64: ("uint64", "Q"), INT64: ("int64", "q"),
    FLOAT64: ("float64", "d"),
}


class GGUFError(Exception):
    pass


class Reader:
    """Sequential reader over a binary file with a fixed byte order."""

    def __init__(self, f, endian="<"):
        self.f = f
        self.endian = endian

    @property
    def pos(self):
        return self.f.tell()

    def bytes(self, n):
        data = self.f.read(n)
        if len(data) != n:
            raise GGUFError(f"unexpected end of file at byte {self.pos} (wanted {n} more bytes)")
        return data

    def scalar(self, fmt):
        size = struct.calcsize(fmt)
        return struct.unpack(self.endian + fmt, self.bytes(size))[0]

    def u32(self):
        return self.scalar("I")

    def u64(self):
        return self.scalar("Q")

    def string(self):
        n = self.u64()
        return self.bytes(n).decode("utf-8", errors="replace")

    def value(self, vtype, max_array):
        """Read one metadata value. Arrays longer than max_array keep only their head."""
        if vtype not in VALUE_TYPES:
            raise GGUFError(f"unknown metadata value type {vtype} at byte {self.pos}")
        if vtype == STRING:
            return self.string()
        if vtype == ARRAY:
            etype = self.u32()
            n = self.u64()
            items = []
            for i in range(n):
                v = self.value(etype, max_array)
                if i < max_array:
                    items.append(v)
            return {"type": etype, "len": n, "items": items}
        return self.scalar(VALUE_TYPES[vtype][1])


def align_offset(offset, alignment):
    return offset + (alignment - (offset % alignment)) % alignment


def parse(path, max_array):
    file_size = path.stat().st_size
    with path.open("rb") as f:
        magic = f.read(4)
        if magic != GGUF_MAGIC:
            raise GGUFError(f"bad magic {magic!r}: not a GGUF file")

        # The spec gives no endian flag. A version that only makes sense
        # read big-endian is the practical tell.
        raw_version = f.read(4)
        le, be = struct.unpack("<I", raw_version)[0], struct.unpack(">I", raw_version)[0]
        endian = ">" if le > 0xFFFF and be <= 0xFFFF else "<"
        r = Reader(f, endian)
        version = be if endian == ">" else le

        tensor_count = r.u64()
        kv_count = r.u64()

        kvs = []
        for _ in range(kv_count):
            key = r.string()
            vtype = r.u32()
            kvs.append((key, vtype, r.value(vtype, max_array)))

        tensors = []
        for _ in range(tensor_count):
            name = r.string()
            n_dims = r.u32()
            dims = [r.u64() for _ in range(n_dims)]
            ttype = r.u32()
            offset = r.u64()
            tensors.append((name, dims, ttype, offset))

        end_of_infos = r.pos

    alignment = DEFAULT_ALIGNMENT
    for key, vtype, value in kvs:
        if key == "general.alignment" and isinstance(value, int) and value > 0:
            alignment = value
    data_start = align_offset(end_of_infos, alignment)

    return {
        "magic": magic,
        "endian": endian,
        "raw_version": raw_version,
        "version": version,
        "tensor_count": tensor_count,
        "kv_count": kv_count,
        "kvs": kvs,
        "tensors": tensors,
        "alignment": alignment,
        "end_of_infos": end_of_infos,
        "data_start": data_start,
        "file_size": file_size,
    }


# ---------- formatting ----------

def human_bytes(n):
    units = ["B", "KiB", "MiB", "GiB", "TiB"]
    x = float(n)
    for unit in units:
        if x < 1024 or unit == units[-1]:
            return f"{n:,} B" if unit == "B" else f"{n:,} B ({x:.2f} {unit})"
        x /= 1024


def format_value(vtype, value, max_str=80):
    if vtype == STRING:
        s = value if len(value) <= max_str else value[:max_str] + "…"
        return repr(s)
    if vtype == ARRAY:
        etype = value["type"]
        ename = VALUE_TYPES.get(etype, (f"type{etype}",))[0]
        shown = ", ".join(format_value(etype, v, max_str=24) for v in value["items"])
        more = value["len"] - len(value["items"])
        if more > 0:
            shown += f", … {more:,} more"
        return f"[{shown}]  ({value['len']:,} × {ename})"
    if vtype in (FLOAT32, FLOAT64):
        return f"{value:g}"
    return str(value)


def type_label(vtype, value):
    if vtype == ARRAY:
        ename = VALUE_TYPES.get(value["type"], (f"type{value['type']}",))[0]
        return f"array[{ename}]"
    return VALUE_TYPES[vtype][0]


def print_section(n, title):
    print(f"\n{n}. {title}")
    print("-" * (len(title) + 3))


def print_filename(path):
    print_section(1, "Filename")
    print(f"File:        {path.name}")
    m = NAME_RE.match(path.name)
    if not m:
        print("(does not follow the GGUF naming convention: "
              "needs at least BaseName-SizeLabel-Version.gguf)")
        return
    width = max(len(label) for _, label in NAME_LABELS) + 1
    for group, label in NAME_LABELS:
        value = m.group(group)
        if value is None:
            value = "—"
        elif group == "SizeLabel":
            moe = re.match(r"^(\d+)x([^-]+)", value)
            if moe:
                value += f"  ({moe[1]} experts × {moe[2]} parameters)"
        elif group == "Shard":
            num, total = value.split("-of-")
            value += f"  (shard {int(num)} of {int(total)})"
        print(f"{label + ':':<{width}}  {value}")


def print_summary(path, info, max_tensors):
    print_filename(path)

    print_section(2, "Magic number")
    m = info["magic"]
    print(f"{m.decode('ascii')!r}  bytes: {' '.join(f'0x{b:02X}' for b in m)}  "
          f"(as little-endian uint32: 0x{struct.unpack('<I', m)[0]:08X})")

    print_section(3, "Version")
    order = "big-endian" if info["endian"] == ">" else "little-endian"
    print(f"{info['version']}  ({order}; bytes: {info['raw_version'].hex(' ')})")

    print_section(4, "Tensor count")
    print(f"{info['tensor_count']:,}")

    print_section(5, "Metadata KV count")
    print(f"{info['kv_count']:,}")

    print_section(6, "Metadata KV pairs")
    if info["kvs"]:
        kw = max(len(k) for k, _, _ in info["kvs"])
        tw = max(len(type_label(t, v)) for _, t, v in info["kvs"])
        for key, vtype, value in info["kvs"]:
            print(f"{key:<{kw}}  {type_label(vtype, value):<{tw}}  {format_value(vtype, value)}")
    else:
        print("(none)")

    print_section(7, "Tensor info")
    tensors = info["tensors"]
    if tensors:
        shown = tensors if max_tensors is None else tensors[:max_tensors]
        rows = [
            (name,
             GGML_TYPES.get(ttype, f"type{ttype}"),
             " × ".join(str(d) for d in dims),
             f"{info['data_start'] + offset:,}")
            for name, dims, ttype, offset in shown
        ]
        headers = ("name", "type", "dimensions", "file offset")
        widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(headers)]
        print("  ".join(h.ljust(w) for h, w in zip(headers, widths)))
        for r in rows:
            print("  ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip())
        if len(shown) < len(tensors):
            print(f"… {len(tensors) - len(shown):,} more tensors (use --max-tensors to show more)")
    else:
        print("(none)")

    print_section(8, "Size of remaining part of the file (tensor data)")
    remaining = info["file_size"] - info["data_start"]
    print(f"{human_bytes(max(remaining, 0))}  "
          f"(bytes {info['data_start']:,} to {info['file_size']:,} of {info['file_size']:,})")
    if remaining < 0:
        print("warning: file ends before the aligned start of tensor data")

    print_section(9, "Size of padding")
    pad = info["data_start"] - info["end_of_infos"]
    src = "general.alignment" if any(k == "general.alignment" for k, _, _ in info["kvs"]) else "default"
    print(f"{pad} B  (tensor infos end at byte {info['end_of_infos']:,}; "
          f"alignment {info['alignment']} from {src})")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Summarize a GGUF model file.")
    ap.add_argument("file", type=Path, help="path to a .gguf file")
    ap.add_argument("--max-array", type=int, default=8,
                    help="array elements to show per metadata value (default 8)")
    ap.add_argument("--max-tensors", type=int, default=None,
                    help="tensor rows to show (default: all)")
    args = ap.parse_args(argv)

    if not args.file.is_file():
        sys.exit(f"error: {args.file} is not a file")
    try:
        info = parse(args.file, args.max_array)
    except GGUFError as e:
        print_filename(args.file)
        sys.exit(f"\nerror: {e}")
    print_summary(args.file, info, args.max_tensors)


if __name__ == "__main__":
    main()
