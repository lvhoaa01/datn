"""Chuẩn bị dữ liệu pretrain (dựng lần đầu cho thí nghiệm giấc ngủ): 3 miền (news = báo VietNews, forum = bình luận VOZ, wiki = Wikipedia).

Mỗi miền có train, val, test. Mỗi tài liệu được gán vào nhiều nhất một tập bằng một lần bốc thăm (seed cố định), với xác
suất tính trước từ số chữ của cả nguồn, nên mẫu trải đều cả file chứ không chỉ lấy phần đầu. VietNews dùng sẵn
train (train_0, train_1), validation_0 và test_0 của bộ dữ liệu.
Loại bỏ:
  - bài sơ khai loài của Wikipedia ("là một loài" trong 300 ký tự đầu) và bài Wikipedia dưới 20 chữ;
  - tài liệu có chung ít nhất một câu (từ 8 chữ, nguyên văn sau khi hạ chữ thường) với 8 benchmark, xét mọi tập của
    benchmark (chỉ để loại trùng, không chấm điểm gì).
VietNews đã được tách từ bằng dấu "_"; dấu này bị thay bằng khoảng trắng để model không thấy ranh giới từ.
Ghi data/pretrain_cache/<domain>_<split>_ids.npy (uint16), data/pretrain_cache/<domain>_<split>_cases.npy (uint8): các tài liệu nối nhau, [SEP] giữa
hai tài liệu; và data/pretrain_cache/meta.json.
Chạy (từ thư mục gốc của repo):
  uv run --no-project --with pyarrow --with numpy --with "tokenizers<1" python -I -u src/prep_domains.py
"""
import argparse
import csv
import glob
import json
import os
import random
import sys
import time
from array import array
from collections import Counter

import numpy as np
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ENC = os.path.join(ROOT, "tokenizer")
sys.path.insert(0, ENC)
from inspect_curated import bench_texts_all_splits, sentences  # noqa: E402
from syllable_tokenizer import SPECIALS, SyllableTokenizer  # noqa: E402

NEWS_DIR = os.path.join(ROOT, "data", "vietnews")
VOZ_CSV = os.path.join(ROOT, "data", "voz", "data.csv")
WIKI_GLOB = os.path.join(ROOT, "data", "wiki_vi", "20231101.vi", "*.parquet")
BENCH_DIR = os.path.join(ROOT, "data", "bench")
VOCAB = os.path.join(ENC, "vocab", "vocab.json")


def parquet_column(files, col):
    """Duyệt từng giá trị của một cột văn bản trong các file parquet, theo thứ tự file và row group."""
    for f in files:
        pf = pq.ParquetFile(f)
        for g in range(pf.num_row_groups):
            yield from pf.read_row_group(g, columns=[col]).column(col).to_pylist()


def news_docs(names, stats):
    """Bài báo VietNews của các file đã cho; thay dấu "_" của bộ tách từ bằng khoảng trắng."""
    for t in parquet_column([os.path.join(NEWS_DIR, n) for n in names], "article"):
        if t and t.strip():
            stats["docs_seen"] += 1
            yield t.replace("_", " ")


def forum_docs(stats):
    """Bình luận VOZ (cột texts), mỗi bình luận là một tài liệu."""
    csv.field_size_limit(10 ** 8)
    with open(VOZ_CSV, encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        col = next(r).index("texts")
        for row in r:
            if len(row) > col and row[col].strip():
                stats["docs_seen"] += 1
                yield row[col]


def wiki_docs(stats):
    """Bài Wikipedia, bỏ bài sơ khai loài và bài dưới 20 chữ."""
    for t in parquet_column(sorted(glob.glob(WIKI_GLOB)), "text"):
        if not t or not t.strip():
            continue
        stats["docs_seen"] += 1
        if "là một loài" in t[:300]:
            stats["dropped_species_stub"] += 1
            continue
        if len(t.split()) < 20:
            stats["dropped_under_20_words"] += 1
            continue
        yield t


class Encoder:
    """Token hóa theo từng chữ (cách nhau bởi khoảng trắng), có bộ nhớ đệm; kết quả giống token hóa cả văn bản."""

    def __init__(self, tk, max_cache=3_000_000):
        """tk: SyllableTokenizer; max_cache: số chữ tối đa giữ trong bộ đệm trước khi xóa."""
        self.tk, self.cache, self.max_cache = tk, {}, max_cache

    def word(self, w):
        """(ids, cases) của một chữ."""
        r = self.cache.get(w)
        if r is None:
            if len(self.cache) >= self.max_cache:
                self.cache.clear()
            ids, cases, _ = self.tk.encode(w)
            r = self.cache[w] = (ids, cases)
        return r

    def count(self, text):
        """Số token của một văn bản."""
        return sum(len(self.word(w)[0]) for w in text.split())


def estimate(make_iter, enc, sample_every):
    """Lượt 1: đếm tài liệu và chữ của cả nguồn, ước số token trên mỗi chữ từ một mẫu (mỗi sample_every tài liệu)."""
    n_docs = n_words = s_words = s_tokens = 0
    for i, t in enumerate(make_iter()):
        k = len(t.split())
        n_docs += 1
        n_words += k
        if i % sample_every == 0:
            s_words += k
            s_tokens += enc.count(t)
    tpw = s_tokens / max(1, s_words)
    return {"docs": n_docs, "words": n_words, "tokens_per_word_sample": round(tpw, 4),
            "tokens_estimated": int(n_words * tpw + n_docs)}  # cộng 1 [SEP] mỗi tài liệu


def build(make_iter, targets, est_tokens, enc, owner, seed, sep_id):
    """Lượt 2: bốc thăm gán tài liệu vào các tập theo targets (tập: số token mục tiêu), loại trùng benchmark, token hóa."""
    rng = random.Random(seed)
    names = list(targets)
    cuts, acc = [], 0.0
    for n in names:
        acc += min(1.0, targets[n] / est_tokens)
        cuts.append(acc)
    assert acc <= 1.0, f"nguồn không đủ token cho mọi tập: {targets} so với {est_tokens}"
    out = {n: {"ids": array("H"), "cases": array("B"), "docs": 0, "dropped_docs": 0, "dropped_bench": Counter()}
           for n in names}
    for t in make_iter():
        u = rng.random()
        split = next((n for n, c in zip(names, cuts) if u < c), None)
        if split is None:
            continue
        o = out[split]
        hit = {owner[s] for s in sentences(t) if s in owner}
        if hit:
            o["dropped_docs"] += 1
            o["dropped_bench"].update(hit)  # một tài liệu có thể trùng nhiều benchmark
            continue
        for w in t.split():
            ids, cases = enc.word(w)
            o["ids"].extend(ids)
            o["cases"].extend(cases)
        o["ids"].append(sep_id)
        o["cases"].append(0)
        o["docs"] += 1
    return out


def main():
    """Chuẩn bị 3 miền, ghi cache và meta.json."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-tokens", type=int, default=52_000_000)
    ap.add_argument("--eval-tokens", type=int, default=1_000_000, help="số token mục tiêu cho val và cho test")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "pretrain_cache"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tk = SyllableTokenizer.load(VOCAB)
    enc = Encoder(tk)
    sep_id, unk_id = SPECIALS.index("[SEP]"), SPECIALS.index("[UNK]")
    t0 = time.time()
    owner = {}
    for name, xs in bench_texts_all_splits(BENCH_DIR).items():
        for x in xs:
            for s in sentences(x):
                owner.setdefault(s, name)
    print("benchmark sentences", len(owner), flush=True)

    tr, ev = a.train_tokens, a.eval_tokens
    stats = {k: Counter() for k in ("news_train", "news_val", "news_test", "forum", "wiki")}
    plan = [  # (miền, khóa thống kê, hàm tạo bộ duyệt, mục tiêu theo tập, mẫu ước lượng)
        ("news", "news_train", lambda: news_docs(["train_0.parquet", "train_1.parquet"], stats["news_train"]),
         {"train": tr}, 50),
        ("news", "news_val", lambda: news_docs(["validation_0.parquet"], stats["news_val"]), {"val": ev}, 50),
        ("news", "news_test", lambda: news_docs(["test_0.parquet"], stats["news_test"]), {"test": ev}, 50),
        ("forum", "forum", lambda: forum_docs(stats["forum"]), {"val": ev, "test": ev, "train": tr}, 500),
        ("wiki", "wiki", lambda: wiki_docs(stats["wiki"]), {"val": ev, "test": ev, "train": tr}, 100),
    ]
    meta = {"vocab_size": len(tk.tokens), "specials": {s: i for i, s in enumerate(SPECIALS)}, "seed": a.seed,
            "targets": {"train_tokens": tr, "eval_tokens": ev}, "benchmark_sentences": len(owner),
            "sources": {"news": NEWS_DIR, "forum": VOZ_CSV, "wiki": WIKI_GLOB}, "domains": {}, "source_stats": {}}
    for i, (dom, key, make_iter, targets, every) in enumerate(plan):
        est = estimate(make_iter, enc, every)
        stats[key].clear()  # đếm lại ở lượt 2 cho khỏi cộng hai lần
        print(dom, key, "estimate", est, f"{time.time() - t0:.0f}s", flush=True)
        built = build(make_iter, targets, est["tokens_estimated"], enc, owner, a.seed + i, sep_id)
        meta["source_stats"][key] = {"estimate": est, **dict(stats[key])}
        for split, o in built.items():
            ids = np.frombuffer(o["ids"], dtype=np.uint16).copy()
            cases = np.frombuffer(o["cases"], dtype=np.uint8).copy()
            np.save(os.path.join(a.out, f"{dom}_{split}_ids.npy"), ids)
            np.save(os.path.join(a.out, f"{dom}_{split}_cases.npy"), cases)
            m = {"docs": o["docs"], "tokens": int(len(ids)), "tokens_per_doc": round(len(ids) / max(1, o["docs"]), 1),
                 "unk_pct": round(100 * float((ids == unk_id).mean()), 4),
                 "case_pct": {str(c): round(100 * float((cases == c).mean()), 2) for c in range(4)},
                 "dropped_bench_docs": o["dropped_docs"], "dropped_bench_by_name": dict(o["dropped_bench"])}
            meta["domains"].setdefault(dom, {})[split] = m
            print(dom, split, m, f"{time.time() - t0:.0f}s", flush=True)
    meta["seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(a.out, "meta.json"), "w", encoding="utf-8") as g:
        json.dump(meta, g, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
