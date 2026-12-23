"""Token hóa 3 benchmark cho linear probe, chỉ tập train và tập val (tập test không được mở ở đây).

  vsfc    UIT-VSFC cảm xúc, 3 lớp (positive, negative, neutral); train và valid; bỏ dòng không có nhãn.
  vinli   ViNLI, 4 lớp (entailment, contradiction, neutral, other); train và dev; mỗi mẫu 2 câu, token hóa riêng.
  phoner  PhoNER_COVID19 mức âm tiết, nhãn BIO theo từng chữ; train và dev. Mỗi chữ token hóa riêng, ghi vị trí
          token đầu của chữ; câu dài hơn LENGTH token được cắt thành nhiều đoạn liền nhau tại ranh giới chữ.
Câu (vsfc, vinli) dài hơn LENGTH token bị cắt bớt phần cuối; số câu bị cắt ghi trong meta.json.
Cùng tokenizer âm tiết v2 với dữ liệu pretrain (tokenizer/vocab/vocab.json).

Chạy: uv run --no-project --with pyarrow --with numpy --with "tokenizers<1" python -I src/prep_probe.py
      --bench data/bench --out data/probe
"""
import argparse
import csv
import json
import os
import pickle
import sys

import numpy as np
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "tokenizer"))
from syllable_tokenizer import SyllableTokenizer  # noqa: E402

VOCAB = os.path.join(os.path.dirname(HERE), "tokenizer", "vocab", "vocab.json")
LENGTH = 128
UNK = 1
FILES = {  # chỉ train và val; tên file test không xuất hiện ở đây
    "vsfc": {"train": "vsfc/UIT-VSFC_train.csv", "val": "vsfc/UIT-VSFC_valid.csv"},
    "vinli": {"train": "vinli/data/train-00000-of-00001.parquet", "val": "vinli/data/dev-00000-of-00001.parquet"},
    "phoner": {"train": "phoner/train_syllable.json", "val": "phoner/dev_syllable.json"},
}


def encode_text(tk, text, stats):
    """(ids, cases) của một câu, cắt còn tối đa LENGTH token; đếm câu bị cắt vào stats."""
    ids, cases, _ = tk.encode(text)
    if not ids:
        ids, cases = [UNK], [0]
    stats["sentences"] += 1
    if len(ids) > LENGTH:
        stats["truncated"] += 1
        ids, cases = ids[:LENGTH], cases[:LENGTH]
    return np.array(ids, np.uint16), np.array(cases, np.uint8)


def encode_words(tk, words, tags, stats):
    """Token hóa từng chữ của một câu PhoNER; trả các đoạn, mỗi đoạn (ids, cases, first, tags) với first[j] = vị trí
    token đầu của chữ thứ j trong đoạn. Đoạn mới bắt đầu khi thêm chữ kế tiếp sẽ vượt LENGTH token."""
    chunks, cur = [], ([], [], [], [])
    for w, t in zip(words, tags):
        ids, cases, _ = tk.encode(w)
        if not ids:
            ids, cases = [UNK], [0]
        ids, cases = ids[:LENGTH], cases[:LENGTH]
        if len(cur[0]) + len(ids) > LENGTH:
            chunks.append(cur)
            cur = ([], [], [], [])
        cur[2].append(len(cur[0]))
        cur[0].extend(ids)
        cur[1].extend(cases)
        cur[3].append(t)
    chunks.append(cur)
    stats["sentences"] += 1
    stats["split"] += len(chunks) > 1
    return [(np.array(a, np.uint16), np.array(b, np.uint8), np.array(f, np.int32), list(t)) for a, b, f, t in chunks]


def load_split(bench, task, split):
    """Danh sách mẫu thô của một task và split (train hoặc val)."""
    path = os.path.join(bench, FILES[task][split])
    if task == "vsfc":
        return [(r["text"], r["label"]) for r in csv.DictReader(open(path, encoding="utf-8")) if r["label"]]
    if task == "vinli":
        return [(r["sentence1"], r["sentence2"], r["gold_label"]) for r in pq.read_table(path).to_pylist()]
    return [(x["words"], x["tags"]) for x in map(json.loads, open(path, encoding="utf-8"))]


def build(bench, tk):
    """Token hóa cả 3 task; trả (data, meta). Nhãn đổi sang số theo thứ tự lớp lấy từ tập train."""
    data, meta = {}, {"length": LENGTH, "vocab": VOCAB, "tasks": {}}
    for task in FILES:
        raw = {s: load_split(bench, task, s) for s in ("train", "val")}
        if task == "phoner":
            classes = sorted({t for _, tags in raw["train"] for t in tags})
        else:
            classes = sorted({x[-1] for x in raw["train"]})
        cid = {c: i for i, c in enumerate(classes)}
        data[task], meta["tasks"][task] = {"classes": classes}, {"classes": classes}
        for s, rows in raw.items():
            st = {"sentences": 0, "truncated": 0, "split": 0}
            if task == "vsfc":
                seqs = [encode_text(tk, t, st) for t, _ in rows]
                out = dict(seqs=seqs, y=np.array([cid[y] for _, y in rows], np.int32))
            elif task == "vinli":
                a = [encode_text(tk, s1, st) for s1, _, _ in rows]
                b = [encode_text(tk, s2, st) for _, s2, _ in rows]
                out = dict(seqs_a=a, seqs_b=b, y=np.array([cid[y] for *_, y in rows], np.int32))
            else:
                assert all(t in cid for _, tags in rows for t in tags), "val có nhãn không có trong train"
                chunks, sent = [], []
                for k, (words, tags) in enumerate(rows):
                    for c in encode_words(tk, words, tags, st):
                        chunks.append(c)
                        sent.append(k)
                out = dict(seqs=[(c[0], c[1]) for c in chunks], first=[c[2] for c in chunks],
                           y=[np.array([cid[t] for t in c[3]], np.int32) for c in chunks],
                           sentence=np.array(sent, np.int32), n_sentences=len(rows))
            data[task][s] = out
            meta["tasks"][task][s] = {"examples": len(rows), **st}
    return data, meta


def main():
    """Đọc benchmark, token hóa, ghi data/probe/probe_data.pkl và meta.json."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(HERE), "data", "probe"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    data, meta = build(a.bench, SyllableTokenizer.load(VOCAB))
    with open(os.path.join(a.out, "probe_data.pkl"), "wb") as f:
        pickle.dump(data, f)
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(meta["tasks"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
