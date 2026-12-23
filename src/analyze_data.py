"""Thống kê dữ liệu cho PLAN.md, ghi results/data_stats.json. Chỉ đọc train và val; không mở file test nào.

  cache     dữ liệu pretrain (data/pretrain_cache), từng miền và split: số token, số tài liệu (đếm [SEP]), phân vị độ dài
            tài liệu (token), tỉ lệ cửa sổ 128 token có chứa ranh giới tài liệu, số tài liệu trung bình mỗi cửa sổ.
  probe     dữ liệu linear probe (data/probe/probe_data.pkl): phân vị số token mỗi câu, phân bố nhãn.
  vtsnlp    corpus dự kiến cho full train (VTSNLP/vietnamese_curated_dataset), trên các shard đã tải về: số tài liệu
            và số ký tự theo cột domain.

Chạy: uv run --no-project --with numpy --with pyarrow python -I src/analyze_data.py --cache data/pretrain_cache
      --vtsnlp data/vtsnlp/data
"""
import argparse
import glob
import json
import os
import pickle
from collections import Counter

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SEP = 3
WINDOW = 128
QS = (10, 25, 50, 75, 90, 99)


def percentiles(x):
    """Phân vị, trung bình, lớn nhất của một mảng độ dài."""
    x = np.asarray(x)
    out = {f"p{q}": float(np.percentile(x, q)) for q in QS}
    out.update(mean=round(float(x.mean()), 2), max=int(x.max()), n=int(len(x)))
    return out


def cache_stats(cache):
    """Thống kê từng miền, split train và val, của cache pretrain."""
    res = {}
    for dom in ("news", "forum", "wiki"):
        for split in ("train", "val"):
            ids = np.load(os.path.join(cache, f"{dom}_{split}_ids.npy"), mmap_mode="r")
            sep = np.asarray(ids == SEP)
            where = np.flatnonzero(sep)
            lengths = np.diff(np.concatenate([[-1], where])) - 1          # số token mỗi tài liệu, không tính [SEP]
            c = np.concatenate([[0], np.cumsum(sep, dtype=np.int64)])
            n_win = len(ids) - WINDOW + 1
            in_win = c[WINDOW:WINDOW + n_win] - c[:n_win]                 # số [SEP] trong cửa sổ bắt đầu ở mỗi vị trí
            res[f"{dom}_{split}"] = dict(tokens=int(len(ids)), docs=int(len(where)), doc_tokens=percentiles(lengths),
                                         windows_with_boundary_pct=round(100 * float(np.mean(in_win > 0)), 2),
                                         docs_per_window_mean=round(float(np.mean(in_win)) + 1, 2))
    return res


def probe_stats(path):
    """Số token mỗi câu và phân bố nhãn của dữ liệu probe (train, val)."""
    with open(path, "rb") as f:
        data = pickle.load(f)
    res = {}
    for task, d in data.items():
        for split in ("train", "val"):
            x = d[split]
            if task == "vinli":
                lens = {"sentence1": [len(s[0]) for s in x["seqs_a"]], "sentence2": [len(s[0]) for s in x["seqs_b"]]}
                y = x["y"]
            elif task == "vsfc":
                lens, y = {"sentence": [len(s[0]) for s in x["seqs"]]}, x["y"]
            else:
                lens = {"chunk": [len(s[0]) for s in x["seqs"]], "words_per_chunk": [len(f) for f in x["first"]]}
                y = np.concatenate(x["y"])
            cnt = Counter(int(v) for v in y)
            res[f"{task}_{split}"] = dict(
                tokens={k: percentiles(v) for k, v in lens.items()},
                labels={d["classes"][k]: round(100 * n / len(y), 2) for k, n in sorted(cnt.items())}, n_labels=int(len(y)))
    return res


def vtsnlp_stats(folder):
    """Số tài liệu và số ký tự theo domain trên các shard VTSNLP có sẵn."""
    docs, chars, shards = Counter(), Counter(), sorted(glob.glob(os.path.join(folder, "train-*.parquet")))
    for path in shards:
        f = pq.ParquetFile(path)
        for g in range(f.num_row_groups):
            t = f.read_row_group(g, columns=["domain", "text"])
            dom = t.column("domain").to_pylist()
            n = pc.utf8_length(t.column("text")).to_numpy(zero_copy_only=False)
            for k, v in zip(dom, n):
                docs[k] += 1
                chars[k] += int(v)
    D, C = sum(docs.values()), sum(chars.values())
    rows = sorted(docs, key=lambda k: -chars[k])
    return dict(shards=[os.path.basename(s) for s in shards], docs=D, chars=C,
                by_domain=[dict(domain=k, docs=docs[k], docs_pct=round(100 * docs[k] / D, 2),
                                chars_pct=round(100 * chars[k] / C, 2), chars_per_doc=round(chars[k] / docs[k]))
                           for k in rows])


def main():
    """Tính cả ba phần, ghi results/data_stats.json."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--vtsnlp", required=True)
    ap.add_argument("--probe", default=os.path.join(ROOT, "data", "probe", "probe_data.pkl"))
    a = ap.parse_args()
    out = dict(cache=cache_stats(a.cache), probe=probe_stats(a.probe), vtsnlp=vtsnlp_stats(a.vtsnlp))
    os.makedirs(os.path.join(ROOT, "results", "analysis"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "analysis", "data_stats.json"), "w", encoding="utf-8") as g:
        json.dump(out, g, ensure_ascii=False, indent=1)
    print(json.dumps(out["cache"], indent=1)[:3000])


if __name__ == "__main__":
    main()
