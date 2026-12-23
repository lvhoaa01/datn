"""Loss MLM thấp nhất khi encoder collapse hoàn toàn (mọi vector giống nhau): khi đó mọi vị trí nhận cùng một phân phối
trên vocab, tốt nhất là tần suất token chung. Tần suất lấy từ train (3 miền trọng số bằng nhau, như lúc bốc batch),
chấm cross-entropy trên val từng miền rồi lấy trung bình, cùng cách với val_mlm_mean. Ghi results/collapse_floor.json.

Chạy: uv run --no-project --with numpy python -I src/collapse_floor.py --cache data/pretrain_cache
"""
import argparse
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DOMAINS = ("news", "forum", "wiki")


def freq(path, vocab):
    """Tần suất từng token id trong một file token."""
    c = np.bincount(np.load(path, mmap_mode="r"), minlength=vocab).astype(np.float64)
    return c / c.sum()


def main():
    """Tính cross-entropy của phân phối tần suất token trên val, ghi kết quả."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    a = ap.parse_args()
    vocab = json.load(open(os.path.join(a.cache, "meta.json")))["vocab_size"]
    q = np.mean([freq(os.path.join(a.cache, f"{d}_train_ids.npy"), vocab) for d in DOMAINS], 0)
    q = (q + 1e-9) / (q + 1e-9).sum()  # tránh log 0 với token chỉ có ở val
    ce = {d: float(-(freq(os.path.join(a.cache, f"{d}_val_ids.npy"), vocab) * np.log(q)).sum()) for d in DOMAINS}
    out = dict(val_ce_unigram=ce, val_ce_unigram_mean=float(np.mean(list(ce.values()))))
    with open(os.path.join(ROOT, "results", "analysis", "collapse_floor.json"), "w", encoding="utf-8") as g:
        json.dump(out, g, ensure_ascii=False, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
