"""Xem nhanh một shard của VTSNLP/vietnamese_curated_dataset: lĩnh vực, kiểu dấu, chữ khác, bài bot, trùng câu với benchmark.

Trùng câu: câu (tách theo . ! ? xuống dòng) từ 8 chữ trở lên, so khớp nguyên văn sau khi hạ chữ thường và gộp khoảng trắng,
với mọi câu của 8 benchmark (cả train, dev, test; chỉ để phát hiện trùng, không chấm điểm gì).
Chạy: python tokenizer/inspect_curated.py --shard data/vtsnlp/data/train-00000-of-00132.parquet --bench data/bench --out results/tokenizer
"""
import argparse
import csv
import json
import os
import re
import sys
import unicodedata
from collections import Counter

import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_corpus import NEW_STYLE, OLD_STYLE, PIECE, strip_diacritics, token_kind  # noqa: E402

SENT = re.compile(r"[^.!?\n]+")


def sentences(text):
    """Các câu chuẩn hóa (NFC, chữ thường, gộp khoảng trắng) có từ 8 chữ trở lên."""
    out = []
    for s in SENT.findall(unicodedata.normalize("NFC", text).lower()):
        s = " ".join(s.split())
        if len(s.split()) >= 8:
            out.append(s)
    return out


def bench_texts_all_splits(root):
    """Văn bản của 8 benchmark, mọi tập, trả dict tên -> list văn bản (chỉ dùng để dò trùng)."""
    def col(path, c):
        """Một cột văn bản của file CSV."""
        return [r[c] for r in csv.DictReader(open(path, encoding="utf-8")) if r[c]]
    out = {
        "vsfc": [x for s in ("train", "valid", "test") for x in col(os.path.join(root, "vsfc", f"UIT-VSFC_{s}.csv"), "text")],
        "vinli": [x for s in ("train", "dev", "test") for r in pq.read_table(os.path.join(root, "vinli", "data", f"{s}-00000-of-00001.parquet")).to_pylist()
                  for x in (r["sentence1"], r["sentence2"]) if x],
        "phoner": [" ".join(json.loads(line)["words"]) for s in ("train", "dev", "test")
                   for line in open(os.path.join(root, "phoner", f"{s}_syllable.json"), encoding="utf-8")],
        "vispam": col(os.path.join(root, "vispam", "ViSpamReviews.csv"), "Comment"),
        "visfd": col(os.path.join(root, "visfd", "ViSFD.csv"), "comment"),
        "absa_hotel": col(os.path.join(root, "absa_hotel", "VLSP2018-ABSA-Hotel.csv"), "Review"),
        "absa_restaurant": col(os.path.join(root, "absa_restaurant", "VLSP2018-ABSA-Restaurant.csv"), "Review"),
        "victsd": col(os.path.join(root, "victsd", "ViCTSD.csv"), "Comment"),
    }
    return out


def main():
    """Đo một shard rồi ghi results/curated_shard0.json."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", required=True)
    ap.add_argument("--bench", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t = pq.read_table(a.shard)
    texts, domains = t.column("text").to_pylist(), t.column("domain").to_pylist()
    res = {"n_docs": len(texts), "chars_total": sum(map(len, texts)),
           "domains_pct": {k: round(100 * v / len(texts), 2) for k, v in Counter(domains).most_common(25)}}
    res["doc_chars_median"] = sorted(map(len, texts))[len(texts) // 2]
    res["docs_species_stub_pct"] = round(100 * sum("là một loài" in x[:300] for x in texts) / len(texts), 2)
    res["docs_not_nfc_pct"] = round(100 * sum(not unicodedata.is_normalized("NFC", x) for x in texts) / len(texts), 2)
    kinds, old, new, other, unacc, longd = Counter(), 0, 0, Counter(), 0, 0
    for x in texts[:20000]:
        letters = dia = 0
        for p in PIECE.findall(unicodedata.normalize("NFC", x).lower()):
            k = token_kind(p)
            kinds[k] += 1
            if p.isalpha():
                letters += 1
                dia += strip_diacritics(p) != p
            if k == "vn":
                old += bool(OLD_STYLE.search(p))
                new += bool(NEW_STYLE.search(p))
            elif k == "other":
                other[p] += 1
        if letters >= 5:
            longd += 1
            unacc += dia == 0
    n = sum(kinds.values())
    res["first20k_kinds_pct"] = {k: round(100 * v / n, 2) for k, v in sorted(kinds.items())}
    res["first20k_old_style_share_pct"] = round(100 * old / max(1, old + new), 2)
    res["first20k_docs_unaccented_pct"] = round(100 * unacc / max(1, longd), 3)
    res["first20k_top_other"] = other.most_common(25)
    # trùng câu với benchmark
    bench = bench_texts_all_splits(a.bench)
    owner = {}
    for name, xs in bench.items():
        for x in xs:
            for s in sentences(x):
                owner.setdefault(s, name)
    hits, docs_hit = Counter(), 0
    for x in texts:
        h = {owner[s] for s in sentences(x) if s in owner}
        docs_hit += bool(h)
        hits.update(h)
    res["bench_sentences"] = len(owner)
    res["docs_sharing_a_bench_sentence"] = docs_hit
    res["docs_sharing_by_bench"] = dict(hits)
    with open(os.path.join(a.out, "curated_shard0.json"), "w", encoding="utf-8") as g:
        json.dump(res, g, ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "first20k_top_other"}, ensure_ascii=False, indent=1))
    print(res["first20k_top_other"][:20])


if __name__ == "__main__":
    main()
