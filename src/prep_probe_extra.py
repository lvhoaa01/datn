"""Token hóa dữ liệu cho các phép đo thêm của linear probe (probe_extra.py), chỉ tập train và tập val (dev).
File gốc chứa cả tập test: dòng type = test bị bỏ ngay khi đọc, không token hóa và không ghi ra.

  vispam           ViSpamReviews, bình luận spam hay không (2 lớp).
  victsd           ViCTSD, chỉ dùng cột Comment; hai nhãn chấm riêng: Toxicity và Constructiveness (mỗi nhãn 2 lớp).
  visfd            ViSFD, đánh giá điện thoại; nhiều nhãn "khía cạnh#cảm xúc"; bỏ nhãn OTHERS vì không có cảm xúc.
  absa_hotel       VLSP2018 khách sạn; nhiều nhãn "khía cạnh=cảm xúc" (cảm xúc 1, 2, 3; 0 nghĩa là không nhắc tới).
  absa_restaurant  VLSP2018 nhà hàng; như khách sạn.
  vinli_bare, phoner_bare  tập val của ViNLI và PhoNER đã bị xóa hết dấu (train giữ nguyên trong probe_data.pkl).
Văn bản dài hơn LENGTH token được cắt thành nhiều đoạn liền nhau, không bỏ phần nào.

Chạy: uv run --no-project --with pyarrow --with numpy --with "tokenizers<1" python -I src/prep_probe_extra.py
      --bench data/bench --out data/probe
"""
import argparse
import csv
import json
import os
import pickle
import re
import sys
import unicodedata

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import prep_probe as pp  # noqa: E402

FILES = {"vispam": "vispam/ViSpamReviews.csv", "victsd": "victsd/ViCTSD.csv", "visfd": "visfd/ViSFD.csv",
         "absa_hotel": "absa_hotel/VLSP2018-ABSA-Hotel.csv", "absa_restaurant": "absa_restaurant/VLSP2018-ABSA-Restaurant.csv"}
TEXT = {"vispam": "Comment", "victsd": "Comment", "visfd": "comment", "absa_hotel": "Review", "absa_restaurant": "Review"}


def strip_marks(s):
    """Xóa mọi dấu tiếng Việt (dấu thanh, dấu mũ, dấu móc) và đổi đ thành d; giữ nguyên hoa thường và số chữ."""
    s = "".join(c for c in unicodedata.normalize("NFD", s) if not unicodedata.combining(c))
    return unicodedata.normalize("NFC", s.replace("đ", "d").replace("Đ", "D"))


def read_rows(bench, name):
    """Các dòng train và val của một benchmark; dòng test bị bỏ ngay tại đây."""
    out = {"train": [], "val": []}
    with open(os.path.join(bench, FILES[name]), encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["type"] in ("train", "dev"):
                out["train" if r["type"] == "train" else "val"].append(r)
    return out


def labels_of(name, r):
    """Tập nhãn của một dòng thuộc benchmark nhiều nhãn."""
    if name == "visfd":
        return {x for x in re.findall(r"\{([^}]+)\}", r["label"]) if "#" in x}
    return {f"{k}={v}" for k, v in r.items() if "#" in k and v != "0"}


def encode_chunks(tk, texts):
    """Token hóa từng văn bản rồi cắt thành các đoạn tối đa LENGTH token; trả (các đoạn, chỉ số văn bản của từng đoạn)."""
    seqs, owner = [], []
    for i, t in enumerate(texts):
        ids, cases, _ = tk.encode(t)
        if not ids:
            ids, cases = [pp.UNK], [0]
        for a in range(0, len(ids), pp.LENGTH):
            seqs.append((np.array(ids[a:a + pp.LENGTH], np.uint16), np.array(cases[a:a + pp.LENGTH], np.uint8)))
            owner.append(i)
    return seqs, np.array(owner, np.int32)


def main():
    """Đọc, token hóa và ghi data/probe/probe_extra.pkl cùng meta_extra.json."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(HERE), "data", "probe"))
    a = ap.parse_args()
    tk = pp.SyllableTokenizer.load(pp.VOCAB)
    data, meta = {}, {}
    for name in FILES:
        rows = read_rows(a.bench, name)
        multi = name in ("visfd", "absa_hotel", "absa_restaurant")
        classes = sorted({x for s in rows.values() for r in s for x in labels_of(name, r)}) if multi else None
        data[name], meta[name] = {"classes": classes}, {"classes": classes}
        for s, rs in rows.items():
            seqs, owner = encode_chunks(tk, [r[TEXT[name]] for r in rs])
            if multi:
                y = np.array([[c in labels_of(name, r) for c in classes] for r in rs], np.int32)
            elif name == "vispam":
                y = {"label": np.array([int(r["Label"]) for r in rs], np.int32)}
            else:
                y = {k: np.array([int(r[k]) for r in rs], np.int32) for k in ("Toxicity", "Constructiveness")}
            data[name][s] = dict(seqs=seqs, owner=owner, y=y)
            pos = float(y.sum(1).mean()) if multi else {k: float(v.mean()) for k, v in y.items()}
            meta[name][s] = {"examples": len(rs), "chunks": len(seqs), "tokens": int(sum(len(q[0]) for q in seqs)), "positives": pos}
    with open(os.path.join(a.out, "probe_data.pkl"), "rb") as f:
        base = pickle.load(f)
    st = {"sentences": 0, "truncated": 0, "split": 0}
    rows = pp.load_split(a.bench, "vinli", "val")
    data["vinli_bare"] = dict(seqs_a=[pp.encode_text(tk, strip_marks(r[0]), st) for r in rows],
                              seqs_b=[pp.encode_text(tk, strip_marks(r[1]), st) for r in rows], y=base["vinli"]["val"]["y"])
    cid = {c: i for i, c in enumerate(base["phoner"]["classes"])}
    chunks, sent = [], []
    for k, (words, tags) in enumerate(pp.load_split(a.bench, "phoner", "val")):
        for c in pp.encode_words(tk, [strip_marks(w) for w in words], tags, st):
            chunks.append(c)
            sent.append(k)
    data["phoner_bare"] = dict(seqs=[(c[0], c[1]) for c in chunks], first=[c[2] for c in chunks],
                               y=[np.array([cid[t] for t in c[3]], np.int32) for c in chunks], sentence=np.array(sent, np.int32))
    assert np.array_equal(np.concatenate(data["phoner_bare"]["y"]), np.concatenate(base["phoner"]["val"]["y"])), "lệch số chữ PhoNER"
    with open(os.path.join(a.out, "probe_extra.pkl"), "wb") as f:
        pickle.dump(data, f)
    json.dump(meta, open(os.path.join(a.out, "meta_extra.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for n, m in meta.items():
        print(n, len(m["classes"] or []), m["train"], m["val"])
    print("bỏ dấu:", strip_marks("Đường Nguyễn Huệ, quận 1"), "|", strip_marks("ướt đẫm"))


if __name__ == "__main__":
    main()
