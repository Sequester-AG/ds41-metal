#!/usr/bin/env python3
"""
Generate `tokenizer.bin` (TOK1) and `engram_tables.bin` (ENG1) from a
DeepSeek-V4.1-Flash HuggingFace model directory.

Usage:
    python3 scripts/prepare_assets.py --model-dir /path/to/DeepSeek-V4.1-Flash-FP8
"""
import argparse
import json
import os
import struct
import numpy as np
from tokenizers import Tokenizer, Regex, normalizers


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n == p:
            return True
        if n % p == 0:
            return False
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in (2, 325, 9375, 28178, 450775, 9780504, 1795265022):
        if a % n == 0:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = pow(x, 2, n)
            if x == n - 1:
                break
        else:
            return False
    return True


def bytes_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def build_tokenizer_bin(model_dir: str, out_path: str) -> None:
    tj = json.load(open(os.path.join(model_dir, "tokenizer.json"), "r", encoding="utf-8"))
    vocab = tj["model"]["vocab"]
    added = tj.get("added_tokens", [])
    max_id = max(max(vocab.values()), max((a["id"] for a in added), default=0))
    cfg = json.load(open(os.path.join(model_dir, "config.json"), "r", encoding="utf-8"))
    vocab_size = max(cfg["text_config"]["vocab_size"], max_id + 1)

    b2u = bytes_to_unicode()
    u2b = {v: k for k, v in b2u.items()}

    id_to_raw = [b""] * vocab_size
    for tok_str, tid in vocab.items():
        if all(ch in u2b for ch in tok_str):
            id_to_raw[tid] = bytes(u2b[ch] for ch in tok_str)
        else:
            id_to_raw[tid] = tok_str.encode("utf-8")

    specials = []
    for a in added:
        tid = int(a["id"])
        content = a["content"]
        id_to_raw[tid] = content.encode("utf-8")
        specials.append((content.encode("utf-8"), tid))

    byte_to_id = [-1] * 256
    for b in range(256):
        ch = b2u[b]
        if ch in vocab:
            byte_to_id[b] = int(vocab[ch])

    merges_raw = tj["model"]["merges"]
    merges = []
    for m in merges_raw:
        if isinstance(m, str):
            a_s, b_s = m.split(" ", 1)
        else:
            a_s, b_s = m[0], m[1]
        ab_s = a_s + b_s
        if a_s in vocab and b_s in vocab and ab_s in vocab:
            merges.append((int(vocab[a_s]), int(vocab[b_s]), int(vocab[ab_s])))

    with open(out_path, "wb") as f:
        f.write(b"TOK1")
        f.write(struct.pack("<3I", vocab_size, len(merges), len(specials)))
        f.write(struct.pack("<256i", *byte_to_id))
        for raw in id_to_raw:
            f.write(struct.pack("<H", len(raw)))
            f.write(raw)
        for a_id, b_id, ab_id in merges:
            f.write(struct.pack("<3i", a_id, b_id, ab_id))
        for s_bytes, tid in specials:
            f.write(struct.pack("<Hi", len(s_bytes), tid))
            f.write(s_bytes)
    print(f"Wrote {out_path} (vocab={vocab_size}, merges={len(merges)}, specials={len(specials)})")


def build_engram_bin(model_dir: str, out_path: str) -> None:
    cfg = json.load(open(os.path.join(model_dir, "config.json"), "r", encoding="utf-8"))
    tc = cfg["text_config"]
    vocab_size = int(tc["vocab_size"])
    layer_ids = [int(x) for x in tc["engram_layer_ids"]]
    max_ngram = int(tc["engram_max_ngram_size"])
    n_heads = int(tc["engram_n_heads"])
    engram_vocab = int(tc["engram_vocab_size"])
    raw_pad = int(tc.get("engram_pad_token_id", cfg.get("pad_token_id", 2)))

    backend = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
    sentinel = "\ue000"
    norm = normalizers.Sequence([
        normalizers.NFKC(),
        normalizers.NFD(),
        normalizers.StripAccents(),
        normalizers.Lowercase(),
        normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
        normalizers.Replace(Regex(r"^ $"), sentinel),
        normalizers.Strip(),
        normalizers.Replace(sentinel, " "),
    ])
    key_to_new: dict[str, int] = {}
    token_map = [0] * vocab_size
    n_tok = backend.get_vocab_size(with_added_tokens=True)
    for tid in range(vocab_size):
        if tid < n_tok:
            text = backend.decode([tid], skip_special_tokens=False)
            if "\ufffd" in text:
                key = backend.id_to_token(tid)
            else:
                nstr = norm.normalize_str(text)
                key = nstr if nstr else text
        else:
            key = f"<unused_{tid}>"
        nid = key_to_new.get(key)
        if nid is None:
            nid = len(key_to_new)
            key_to_new[key] = nid
        token_map[tid] = nid

    comp_vocab = len(key_to_new)
    pad_id = token_map[raw_pad]

    primes_all, offsets_all, mults_all = [], [], []
    seen: set[int] = set()
    max_long = np.iinfo(np.int64).max
    mult_bound = max(1, (max_long // comp_vocab) // 2)

    for lid in layer_ids:
        layer_primes = []
        for _ in range(max_ngram - 1):
            cur = engram_vocab - 1
            for _ in range(n_heads):
                cur += 1
                while not is_prime(cur) or cur in seen:
                    cur += 1
                seen.add(cur)
                layer_primes.append(cur)
        layer_offsets = np.cumsum([0, *layer_primes[:-1]]).tolist()
        primes_all.extend(layer_primes)
        offsets_all.extend(layer_offsets)

        rng = np.random.default_rng(10007 * lid)
        vals = rng.integers(low=0, high=mult_bound, size=(max_ngram,), dtype=np.int64)
        mults_all.extend((vals * 2 + 1).tolist())

    with open(out_path, "wb") as f:
        f.write(b"ENG1")
        f.write(struct.pack("<6I", vocab_size, comp_vocab, pad_id, len(layer_ids), max_ngram, n_heads))
        f.write(struct.pack(f"<{len(layer_ids)}I", *layer_ids))
        f.write(struct.pack(f"<{vocab_size}i", *token_map))
        f.write(struct.pack(f"<{len(primes_all)}q", *primes_all))
        f.write(struct.pack(f"<{len(offsets_all)}q", *offsets_all))
        f.write(struct.pack(f"<{len(mults_all)}q", *mults_all))
    print(f"Wrote {out_path} (vocab={vocab_size}, comp_vocab={comp_vocab}, pad_id={pad_id}, layers={layer_ids})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True, help="Path to DeepSeek-V4.1-Flash model directory")
    ap.add_argument("--out-dir", default=".", help="Output directory (default: repo root)")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    build_tokenizer_bin(args.model_dir, os.path.join(args.out_dir, "tokenizer.bin"))
    build_engram_bin(args.model_dir, os.path.join(args.out_dir, "engram_tables.bin"))


if __name__ == "__main__":
    main()
