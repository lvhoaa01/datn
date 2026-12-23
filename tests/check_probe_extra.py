"""Kiểm tra probe_extra.py: hồi quy nhiều nhãn so với scikit-learn, trung bình đoạn, micro-F1, xóa dấu, số dòng train/val."""
import csv
import json
import os
import pickle
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
import jepa  # noqa: E402
import prep_probe_extra as px  # noqa: E402
import probe  # noqa: E402
import probe_extra as pe  # noqa: E402

OK = []


def check(name, cond, info=""):
    """In và ghi nhận một phép kiểm tra."""
    OK.append(bool(cond))
    print("PASS" if cond else "FAIL", name, info, flush=True)


rng = np.random.RandomState(0)
X = rng.randn(600, 20).astype(np.float32) * rng.uniform(0.5, 3, 20) + 1
Y = (X @ rng.randn(20, 5) + rng.randn(600, 5) * 4 > 1).astype(np.int32)
for C in (0.01, 1.0, 100.0):
    m = pe.fit_multilabel(X, Y, C)
    Z = (X - m["mu"]) / m["sd"]
    W = m["w"][:100].reshape(20, 5)
    ref = np.stack([LogisticRegression(C=C, tol=1e-8, max_iter=5000).fit(Z, Y[:, k]).coef_[0] for k in range(5)], 1)
    check(f"nhiều nhãn khớp scikit-learn, C={C}", np.abs(W - ref).max() < 5e-3, f"lệch {np.abs(W - ref).max():.1e}")
P = rng.randint(0, 2, Y.shape)
check("micro-F1 khớp scikit-learn", abs(pe.micro_f1(Y, P) - f1_score(Y, P, average="micro")) < 1e-9)
cfg = jepa.default_cfg()
p = jepa.init_state({**cfg, "config": "mlm"}, probe.VOCAB_SIZE)["params"]["enc"]
fn = probe.make_featurizer(cfg["heads"], jepa.dtype_for_device())
data = pickle.load(open(os.path.join(ROOT, "data", "probe", "probe_extra.pkl"), "rb"))
s = data["absa_hotel"]["train"]
n = 40
k = int(np.searchsorted(s["owner"], n))
sub = dict(seqs=s["seqs"][:k], owner=s["owner"][:k])
got = pe.text_features(fn, p, sub, 16)
H = [np.asarray(fn(p, q[0][None].astype(np.int32), q[1][None].astype(np.int32), np.ones((1, len(q[0])), np.int32))[0])[0] for q in sub["seqs"]]
want = np.stack([np.concatenate([h for h, o in zip(H, sub["owner"]) if o == i]).mean(0) for i in range(n)])
check("vector văn bản = trung bình mọi token của các đoạn", k > n and np.abs(got - want).max() < 1e-4, f"{k} đoạn, lệch {np.abs(got - want).max():.1e}")
check("xóa dấu", px.strip_marks("Đặng Thị Ngọc Ưng ở quận 7") == "Dang Thi Ngoc Ung o quan 7")
meta = json.load(open(os.path.join(ROOT, "data", "probe", "meta_extra.json"), encoding="utf-8"))
for name, f in px.FILES.items():
    t = [r["type"] for r in csv.DictReader(open(os.path.join(ROOT, "data", "bench", f), encoding="utf-8-sig"))]
    m = meta[name]
    check(f"{name}: chỉ có train và dev", (m["train"]["examples"], m["val"]["examples"]) == (t.count("train"), t.count("dev")))
print(sum(OK), "/", len(OK))
