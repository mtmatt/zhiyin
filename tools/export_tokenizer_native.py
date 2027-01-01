#!/usr/bin/env python3
"""Export a HuggingFace ByteLevel-BPE `tokenizer.json` into the native mmap binary
format (`ZYTOK001`) that `rust/zhiyin-lm/src/tokenizer.rs` uses in place.

The `eos_token` of a `tokenizer_config.json` beside the input is baked in. The result
is byte for byte what the Rust JSON loader builds in memory, so both give the same
token ids; what that loader ignores (normalizers, post-processors) is ignored here too.

Format `ZYTOK001` (little-endian; every section starts at a multiple of 64):
  [0..128)   Fixed 128-byte header:
       0  magic[8]           = b"ZYTOK001"
       8  version            = u32 (1)
      12  flags              = u32 (1 = add_prefix_space, 2 = has a split pattern)
      16  vocab_size         = u32 (highest id + 1)
      20  n_merges           = u32
      24  n_added            = u32
      28  eos_token_id       = u32 (0xFFFFFFFF = none)
      32  commit_token_id    = u32 (0xFFFFFFFF = none)
      36  pattern_len        = u32
      40  byte_to_id_offset  = u64
      48  offsets_offset     = u64
      56  bytes_offset       = u64
      64  bytes_len          = u64
      72  special_offset     = u64
      80  merges_offset      = u64
      88  added_offset       = u64
      96  added_len          = u64
     104  pattern_offset     = u64
     112  source_size        = u64 (size of the tokenizer.json, to notice a stale export)
     120  total_size         = u64 (exact file size in bytes)

  merges      : {key u64 = left << 32 | right, rank u32, merged_id u32}[n_merges],
                ascending by key
  byte_to_id  : u32[256], the token of each single byte
  offsets     : u32[vocab_size + 1], token i is bytes[offsets[i]..offsets[i + 1]]
  bytes       : u8[bytes_len], the decoded tokens back to back
  special     : u8[vocab_size], 1 for special added tokens
  added       : n_added times {id u32, flags u32, len u32, UTF-8 text}, longest first;
                flags 1 = single_word, 2 = lstrip, 4 = rstrip, 8 = special
  pattern     : UTF-8 regex that splits text into words

The loader finds the export by itself beside the JSON as `tokenizer.zytok` for
`tokenizer.json`, and as `X.zytok` or `X-tokenizer.zytok` for `X-tokenizer.json`.

Usage:
  python3 tools/export_tokenizer_native.py \\
      --in  path/to/tokenizer.json \\
      --out path/to/tokenizer.zytok
"""

from __future__ import annotations

import argparse
import json
import os
import struct
from pathlib import Path

MAGIC = b"ZYTOK001"
VERSION = 1
HEADER_SIZE = 128
ALIGN = 64
NO_ID = 0xFFFFFFFF
FLAG_ADD_PREFIX_SPACE = 1
FLAG_HAS_PATTERN = 2
GPT2_PATTERN = (
    r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"
)


def _char_to_byte() -> dict[str, int]:
    """The GPT-2 ByteLevel alphabet: printable bytes stand for themselves."""
    printable = [*range(33, 127), *range(161, 173), *range(174, 256)]
    table = {chr(b): b for b in printable}
    others = (b for b in range(256) if b not in set(printable))
    table.update({chr(256 + i): b for i, b in enumerate(others)})
    return table


def _pre_tokenizer(node: dict | None) -> tuple[str | None, bool]:
    """(split pattern, add_prefix_space), by the rules of `parse_pre_tokenizer` in Rust."""
    pattern: str | None = None
    add_prefix_space = False

    def visit(node: dict) -> None:
        nonlocal pattern, add_prefix_space
        kind = node.get("type")
        if kind == "Sequence":
            for child in node.get("pretokenizers", []):
                visit(child)
        elif kind == "Split":
            pattern = node.get("pattern", {}).get("Regex", pattern)
        elif kind == "ByteLevel":
            add_prefix_space |= node.get("add_prefix_space", False)
            if node.get("use_regex") is not False and pattern is None:
                pattern = GPT2_PATTERN

    if node:
        visit(node)
    return pattern, add_prefix_space


def _configured_eos(json_path: Path) -> str | None:
    config = json_path.with_name("tokenizer_config.json")
    if not config.is_file():
        return None
    eos = json.loads(config.read_text(encoding="utf-8")).get("eos_token")
    return eos.get("content") if isinstance(eos, dict) else eos


def build_zytok(json_path: Path) -> bytes:
    source = json_path.read_bytes()
    parsed = json.loads(source)
    model = parsed["model"]
    if model["type"] != "BPE":
        raise ValueError(f"Expected a BPE model, got {model['type']}")
    vocab: dict[str, int] = model["vocab"]
    added = parsed.get("added_tokens", [])

    char_to_byte = _char_to_byte()
    byte_to_id = [0] * 256
    for char, byte in char_to_byte.items():
        if char not in vocab:
            raise ValueError(f"Vocab lacks the token of byte 0x{byte:02x}")
        byte_to_id[byte] = vocab[char]

    vocab_size = max([*vocab.values(), *(a["id"] for a in added)]) + 1
    tokens = [b""] * vocab_size
    for name, token_id in vocab.items():
        tokens[token_id] = b"".join(
            bytes([char_to_byte[c]]) if c in char_to_byte else c.encode("utf-8") for c in name
        )
    special = bytearray(vocab_size)
    for a in added:
        tokens[a["id"]] = a["content"].encode("utf-8")
        special[a["id"]] = a.get("special", False)
    offsets = [0]
    for token in tokens:
        offsets.append(offsets[-1] + len(token))

    # Of merges listed twice the last counts, as in `tokenizers`.
    merges: dict[int, tuple[int, int]] = {}
    for rank, merge in enumerate(model.get("merges", [])):
        left, right = merge.split(" ", 1) if isinstance(merge, str) else merge
        if left in vocab and right in vocab and left + right in vocab:
            merges[vocab[left] << 32 | vocab[right]] = (rank, vocab[left + right])

    added_ids: dict[str, int] = {}
    for a in added:
        added_ids.setdefault(a["content"], a["id"])

    def named(content: str) -> int:
        return added_ids.get(content, vocab.get(content, NO_ID))

    eos_id = named("<|endoftext|>")
    eos = _configured_eos(json_path)
    if eos in added_ids:
        eos_id = added_ids[eos]
    elif eos is not None and eos.encode("utf-8") in tokens:
        eos_id = tokens.index(eos.encode("utf-8"))

    added_section = bytearray()
    for a in sorted(added, key=lambda a: -len(a["content"].encode("utf-8"))):
        names = ("single_word", "lstrip", "rstrip", "special")
        flags = sum(1 << bit for bit, name in enumerate(names) if a.get(name, False))
        content = a["content"].encode("utf-8")
        added_section += struct.pack("<3I", a["id"], flags, len(content)) + content

    pattern, add_prefix_space = _pre_tokenizer(parsed.get("pre_tokenizer"))
    pattern_bytes = (pattern or "").encode("utf-8")
    token_bytes = b"".join(tokens)

    image = bytearray(HEADER_SIZE)

    def pad() -> None:
        image.extend(bytes(-len(image) % ALIGN))

    def section(data: bytes | bytearray) -> int:
        pad()
        start = len(image)
        image.extend(data)
        return start

    merges_at = section(b"".join(struct.pack("<Q2I", key, *merges[key]) for key in sorted(merges)))
    byte_to_id_at = section(struct.pack("<256I", *byte_to_id))
    offsets_at = section(struct.pack(f"<{len(offsets)}I", *offsets))
    bytes_at = section(token_bytes)
    special_at = section(special)
    added_at = section(added_section)
    pattern_at = section(pattern_bytes)
    pad()

    flags = FLAG_ADD_PREFIX_SPACE * add_prefix_space | FLAG_HAS_PATTERN * (pattern is not None)
    header = struct.pack(
        "<8s8I11Q",
        MAGIC,
        VERSION,
        flags,
        vocab_size,
        len(merges),
        len(added),
        eos_id,
        named("<|commit|>"),
        len(pattern_bytes),
        byte_to_id_at,
        offsets_at,
        bytes_at,
        len(token_bytes),
        special_at,
        merges_at,
        added_at,
        len(added_section),
        pattern_at,
        len(source),
        len(image),
    )
    assert len(header) == HEADER_SIZE
    image[:HEADER_SIZE] = header
    return bytes(image)


def export_tokenizer_native(in_path: Path, out_path: Path) -> int:
    """Write the export, replacing the file at once: others may have it mapped."""
    image = build_zytok(in_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    try:
        tmp_path.write_bytes(image)
        os.replace(tmp_path, out_path)
    finally:
        tmp_path.unlink(missing_ok=True)
    return len(image)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Export a HuggingFace tokenizer.json to the ZYTOK001 mmap format."
    )
    ap.add_argument("--in", dest="in_path", type=Path, required=True, help="Input tokenizer.json")
    ap.add_argument("--out", dest="out_path", type=Path, required=True, help="Output .zytok path")
    args = ap.parse_args()
    size = export_tokenizer_native(args.in_path, args.out_path)
    print(f"[export_tokenizer_native] Wrote {args.out_path} ({size / (1024 * 1024):.2f} MiB)")


if __name__ == "__main__":
    main()
