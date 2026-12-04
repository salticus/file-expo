#!/usr/bin/env python3
"""Write a tiny, valid GGUF v3 file for testing gguf_summary.py.

Usage:
    uv run testfiles/make_tiny_gguf.py [output.gguf]

Default output: testfiles/TinyStories-8x1K-Instruct-v0.1-F32.gguf
Two small F32 tensors, a handful of metadata keys, alignment 32.
"""

import struct
import sys
from pathlib import Path

ALIGNMENT = 32


def s(text):
    b = text.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def kv(key, vtype, payload):
    return s(key) + struct.pack("<I", vtype) + payload


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else (
        Path(__file__).parent / "TinyStories-8x1K-Instruct-v0.1-F32.gguf")

    tokens = ["<unk>", "<s>", "</s>", "hello", "world", "the", "a", "of", "and", "to", "in"]
    kvs = [
        kv("general.architecture", 8, s("llama")),
        kv("general.name", 8, s("TinyStories")),
        kv("general.alignment", 4, struct.pack("<I", ALIGNMENT)),
        kv("llama.context_length", 4, struct.pack("<I", 128)),
        kv("llama.rope.freq_base", 6, struct.pack("<f", 10000.0)),
        kv("tokenizer.ggml.add_bos_token", 7, struct.pack("<?", True)),
        kv("tokenizer.ggml.tokens", 9,
           struct.pack("<IQ", 8, len(tokens)) + b"".join(s(t) for t in tokens)),
    ]

    # (name, dims, data) — F32 tensors, ggml dims are innermost first.
    tensors = [
        ("token_embd.weight", [4, len(tokens)], [0.0] * (4 * len(tokens))),
        ("output_norm.weight", [4], [1.0, 1.0, 1.0, 1.0]),
    ]

    infos, blobs, offset = b"", [], 0
    for name, dims, values in tensors:
        data = struct.pack(f"<{len(values)}f", *values)
        infos += s(name) + struct.pack("<I", len(dims)) + struct.pack(f"<{len(dims)}Q", *dims)
        infos += struct.pack("<IQ", 0, offset)  # type F32, offset into tensor_data
        pad = (ALIGNMENT - len(data) % ALIGNMENT) % ALIGNMENT
        blobs.append(data + b"\0" * pad)
        offset += len(data) + pad

    header = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kvs)) + b"".join(kvs)
    head = header + infos
    head += b"\0" * ((ALIGNMENT - len(head) % ALIGNMENT) % ALIGNMENT)
    out.write_bytes(head + b"".join(blobs))
    print(f"wrote {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
