"""Các phép đo thêm của linear probe, dùng lại cách lấy vector, cách chọn C và hồi quy logistic của probe.py.
Danh sách phép đo và thước đo chốt ngày 2026-12-22, trước khi thấy điểm; báo cáo tất cả, dù tốt hay xấu.

Nhóm extra (vector của câu = trung bình mọi token):
  vispam, victsd_toxicity, victsd_constructiveness   2 lớp, macro-F1.
  visfd, absa_hotel, absa_restaurant                 nhiều nhãn (khía cạnh kèm cảm xúc), mỗi nhãn một hồi quy logistic
                                                     hai lớp, cùng một C; micro-F1 trên các cặp (văn bản, nhãn).
Nhóm bare (train trên văn bản có dấu, chấm trên val có dấu và val bị xóa dấu):
  vinli   accuracy.      phoner   entity F1.

Chạy: JAX_PLATFORMS=cpu uv run --no-project --with "jax==0.11.2" --with numpy --with scipy python -I src/probe_extra.py
      --group extra --ckpt results/round2/mlm_bert_s0_final.pkl --out results/extra
"""
import argparse
import json
import os
import pickle
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import jepa  # noqa: E402
import probe  # noqa: E402

BINARY = {"vispam": [("vispam", "label")], "victsd": [("victsd_toxicity", "Toxicity"), ("victsd_constructiveness", "Constructiveness")]}
MULTI = ("visfd", "absa_hotel", "absa_restaurant")


def text_features(fn, p, s, batch):
    """Vector trung bình mọi token của từng văn bản: trung bình các đoạn, trọng số là số token của đoạn."""
    x = probe.sentence_features(fn, p, s["seqs"], batch)
    n = np.array([len(q[0]) for q in s["seqs"]], np.float32)
    out = np.zeros((s["owner"][-1] + 1, x.shape[1]), np.float32)
    np.add.at(out, s["owner"], x * n[:, None])
    return out / np.bincount(s["owner"], weights=n)[:, None].astype(np.float32)


def micro_f1(y, pred):
    """F1 gộp trên mọi cặp (văn bản, nhãn)."""
    tp, fp, fn = np.sum((pred == 1) & (y == 1)), np.sum((pred == 1) & (y == 0)), np.sum((pred == 0) & (y == 1))
    return float(2 * tp / max(1, 2 * tp + fp + fn))


@jax.jit
def multilabel_objective(w, X, Y, C):
    """Tổng của K bài hồi quy logistic hai lớp độc lập (hàm mục tiêu của scikit-learn chia cho C x n), cùng một C."""
    n, D = X.shape
    K = Y.shape[1]
    W, b = w[:D * K].reshape(D, K), w[D * K:]
    z = jnp.dot(X, W, precision=jax.lax.Precision.HIGHEST) + b
    return jnp.sum(jax.nn.softplus(z) - Y * z) / n + 0.5 * jnp.sum(W * W) / (C * n)


MULTILABEL_VG = jax.jit(jax.value_and_grad(multilabel_objective))


def fit_multilabel(X, Y, C, w0=None):
    """Như probe.fit_logistic cho bài nhiều nhãn: chuẩn hóa đặc trưng rồi L-BFGS-B."""
    mu, sd = X.mean(0), X.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    Xd, Yd, Cd = jnp.asarray((X - mu) / sd, jnp.float32), jnp.asarray(Y, jnp.float32), jnp.float32(C)

    def f(w):
        """Giá trị và gradient ở dạng float64 cho scipy."""
        v, g = MULTILABEL_VG(jnp.asarray(w, jnp.float32), Xd, Yd, Cd)
        return float(v), np.asarray(g, np.float64)
    size = (X.shape[1] + 1) * Y.shape[1]
    r = minimize(f, np.zeros(size) if w0 is None else w0, jac=True, method="L-BFGS-B",
                 options=dict(maxiter=3000, gtol=1e-6, ftol=1e-10))
    return dict(mu=mu, sd=sd, w=r.x, nit=int(r.nit), K=Y.shape[1])


def predict_multilabel(m, X):
    """Nhãn 1 khi xác suất trên 0,5 (điểm trên 0)."""
    D, K = X.shape[1], m["K"]
    return (((X - m["mu"]) / m["sd"]) @ m["w"][:D * K].reshape(D, K) + m["w"][D * K:] > 0).astype(np.int32)


def select_multilabel(Xtr, Ytr, Xva):
    """Chọn C trên 10% train giữ lại theo micro-F1, train lại trên toàn bộ train; trả (dự đoán val, C, điểm giữ lại)."""
    held, scores, sols, w = probe.holdout_mask(len(Ytr)), {}, {}, None
    for C in probe.CS:
        m = fit_multilabel(Xtr[~held], Ytr[~held], C, w)
        w = sols[C] = m["w"]
        scores[C] = micro_f1(Ytr[held], predict_multilabel(m, Xtr[held]))
    best = max(probe.CS, key=lambda c: (scores[c], -c))
    return predict_multilabel(fit_multilabel(Xtr, Ytr, best, sols[best]), Xva), best, scores


def run_extra(data, fn, p, batch):
    """Chấm 6 phép đo của nhóm extra; trả dict tên phép đo thành kết quả."""
    res = {}
    for name in (*BINARY, *MULTI):
        t0, d = time.time(), data[name]
        Xtr, Xva = text_features(fn, p, d["train"], batch), text_features(fn, p, d["val"], batch)
        t1 = time.time()
        if name in MULTI:
            Ytr, Yva = d["train"]["y"], d["val"]["y"]
            pred, best, held = select_multilabel(Xtr, Ytr, Xva)
            res[name] = dict(main=micro_f1(Yva, pred), best_C=best, holdout=held)
        else:
            for task, key in BINARY[name]:
                ytr, yva = d["train"]["y"][key], d["val"]["y"][key]
                h = probe.holdout_mask(len(ytr))
                pred, best, held, _ = probe.select_and_fit(Xtr, ytr, Xva, h, lambda q: probe.macro_f1(ytr[h], q, 2), 2)
                res[task] = dict(main=probe.macro_f1(yva, pred, 2), accuracy=probe.accuracy(yva, pred), best_C=best, holdout=held)
        print(f"  {name} feat={t1 - t0:.0f}s fit={time.time() - t1:.0f}s", flush=True)
    return res


def run_bare(base, data, fn, p, batch):
    """ViNLI và PhoNER: một lớp tuyến tính train trên văn bản có dấu, chấm trên val có dấu (main) và val bỏ dấu (bare)."""
    res, t0 = {}, time.time()

    def pair(s):
        """[u, v, |u - v|, u * v] của từng cặp câu, như probe.py."""
        u, v = probe.sentence_features(fn, p, s["seqs_a"], batch), probe.sentence_features(fn, p, s["seqs_b"], batch)
        return np.concatenate([u, v, np.abs(u - v), u * v], 1)
    tr, va = base["vinli"]["train"], base["vinli"]["val"]
    X, Xv, Xb = pair(tr), pair(va), pair(data["vinli_bare"])
    h, y, yv = probe.holdout_mask(len(tr["y"])), tr["y"], va["y"]
    pred, best, _, _ = probe.select_and_fit(X, y, np.concatenate([Xv, Xb]), h, lambda q: probe.accuracy(y[h], q), len(base["vinli"]["classes"]))
    res["vinli"] = dict(main=probe.accuracy(yv, pred[:len(yv)]), bare=probe.accuracy(yv, pred[len(yv):]), best_C=best)
    print(f"  vinli {time.time() - t0:.0f}s", flush=True)
    t0 = time.time()
    d, names = base["phoner"], np.array(base["phoner"]["classes"])
    tr, va, vb = d["train"], d["val"], data["phoner_bare"]
    X, Xv, Xb = (probe.word_features(fn, p, s["seqs"], s["first"], batch) for s in (tr, va, vb))
    sent = lambda s: np.concatenate([np.full(len(q), k) for q, k in zip(s["y"], s["sentence"])])  # noqa: E731
    seqs = lambda q, w: [list(names[z]) for z in np.split(q, np.flatnonzero(np.diff(w)) + 1)]  # noqa: E731
    y, yv, w, wv = np.concatenate(tr["y"]), np.concatenate(va["y"]), sent(tr), sent(va)
    h = probe.holdout_mask(tr["n_sentences"], w)
    pred, best, _, _ = probe.select_and_fit(X, y, np.concatenate([Xv, Xb]), h,
                                            lambda q: probe.entity_f1(seqs(y[h], w[h]), seqs(q, w[h])), len(names))
    f1 = lambda q: probe.entity_f1(seqs(yv, wv), seqs(q, wv))  # noqa: E731
    res["phoner"] = dict(main=f1(pred[:len(yv)]), bare=f1(pred[len(yv):]), best_C=best)
    print(f"  phoner {time.time() - t0:.0f}s", flush=True)
    return res


def main():
    """Chấm lần lượt từng checkpoint (chỉ encoder), ghi một JSON mỗi (checkpoint, nhóm); bỏ qua file đã có."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="*", default=[], help="đường dẫn final.pkl, hoặc chữ random_init")
    ap.add_argument("--group", choices=("extra", "bare"), required=True)
    ap.add_argument("--data", default=os.path.join(os.path.dirname(HERE), "data", "probe"))
    ap.add_argument("--out", default=os.path.join(os.path.dirname(HERE), "results", "extra"))
    ap.add_argument("--batch", type=int, default=64)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    data = pickle.load(open(os.path.join(a.data, "probe_extra.pkl"), "rb"))
    base = pickle.load(open(os.path.join(a.data, "probe_data.pkl"), "rb")) if a.group == "bare" else None
    dt = jepa.dtype_for_device()
    for ck in a.ckpt:
        run = os.path.basename(ck).replace("_final.pkl", "")
        path = os.path.join(a.out, f"{run}__{a.group}.json")
        if os.path.exists(path):
            continue
        t0 = time.time()
        if run == "random_init":
            cfg = jepa.default_cfg()
            p = jepa.init_state({**cfg, "config": "mlm"}, probe.VOCAB_SIZE)["params"]["enc"]
        else:
            cfg, encs = probe.encoders_of(ck)
            p = encs[0][1]
        fn, p = probe.make_featurizer(cfg["heads"], dt), jax.device_put(p)
        res = run_extra(data, fn, p, a.batch) if a.group == "extra" else run_bare(base, data, fn, p, a.batch)
        json.dump(dict(run=run, group=a.group, dtype=str(jnp.dtype(dt)), device=str(jax.devices()[0].device_kind), tasks=res), open(path, "w"), indent=1)
        print(run, f"{time.time() - t0:.0f}s", {k: {q: round(v[q], 3) for q in ("main", "bare") if q in v} for k, v in res.items()}, flush=True)


if __name__ == "__main__":
    main()
