"""Linear probe cho encoder đã pretrain bằng jepa.py: encoder đóng băng, chỉ train một lớp tuyến tính (hồi quy logistic)
trên vector lấy ra từ encoder. Không fine-tune, nên điểm phản ánh thông tin có sẵn trong biểu diễn.

Vector lấy ra (đầu ra encoder sau LayerNorm cuối, bỏ token đệm):
  vsfc    trung bình các token của câu (D = 256); 3 lớp; điểm: accuracy và macro-F1.
  vinli   u, v = trung bình token của câu 1, câu 2 (mỗi câu chạy riêng); vector [u, v, |u - v|, u * v] (D = 1024,
          kiểu SentEval); 4 lớp; điểm: accuracy.
  phoner  vector token đầu của mỗi chữ; 21 nhãn BIO đoán độc lập từng chữ; điểm: entity F1 (đúng cả ranh giới lẫn loại,
          cách đếm của conlleval).
Mỗi checkpoint cho 1 hoặc 2 encoder: "encoder" (với JEPA và Hybrid là context encoder) và "target_encoder" (chỉ JEPA,
Hybrid). Thêm --random-init để probe encoder khởi tạo ngẫu nhiên (đúng bản step 0 của mọi cấu hình) làm mốc sàn.

Hồi quy logistic: cùng hàm mục tiêu với LogisticRegression của scikit-learn (lbfgs, phạt L2 hệ số 1/C), tự viết bằng
JAX cộng L-BFGS-B của scipy vì scikit-learn quá chậm với 167 nghìn chữ của PhoNER. Chọn C: tách cố định 10% tập train (theo câu với phoner) làm phần giữ lại, thử từng C, lấy
C có điểm tốt nhất trên phần giữ lại, rồi train lại trên toàn bộ train và chấm trên val. Đặc trưng được chuẩn hóa
(trừ trung bình, chia độ lệch chuẩn của phần dùng để train). Tập test không có trong dữ liệu đầu vào (prep_probe.py).

Chạy: uv run --no-project --with "jax==0.11.2" --with numpy --with scipy python -I probe.py
      --ckpt results_main/main_mlm_s0_final.pkl --random-init --data probe_data/probe_data.pkl --out results_probe
"""
import argparse
import functools
import json
import math
import os
import pickle
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jepa  # noqa: E402

BUCKETS = (16, 32, 64, 128)
CS = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)
TASKS = ("vsfc", "vinli", "phoner")
VOCAB_SIZE = 16759


# ---------------------------------------------------------------- encoder có mask token đệm

def attention_masked(q, k, v, heads, kmask):
    """Như jepa.attention nhưng key là token đệm (kmask = 0) bị loại khỏi softmax: kmask (B, T)."""
    B, T, d = q.shape
    dh = d // heads
    sh = lambda z: z.reshape(B, T, heads, dh)  # noqa: E731
    s = jnp.einsum("bqhd,bkhd->bhqk", sh(q), sh(k), preferred_element_type=jnp.float32) / math.sqrt(dh)
    s = jnp.where(kmask[:, None, None, :] > 0, s, -1e30)
    a = jnp.einsum("bhqk,bkhd->bqhd", jax.nn.softmax(s, -1).astype(q.dtype), sh(v))
    return a.reshape(B, T, d)


def encode_masked(p, ids, cases, kmask, heads, dt):
    """Như jepa.encode (cùng layer_norm, rope, linear) với vị trí 0..T-1 và mask token đệm; trả (B, T, D) fp32."""
    B, T = ids.shape
    pos = jnp.broadcast_to(jnp.arange(T), (B, T))

    def block(x, w):
        """Một khối pre-LN giống jepa.run_blocks, attention có mask."""
        q, k, v = jnp.split(jepa.linear(jepa.layer_norm(x, w["ln1_g"], w["ln1_b"]), w["qkv_w"], w["qkv_b"], dt), 3, -1)
        q, k = jepa.rope(q, pos, heads), jepa.rope(k, pos, heads)
        x = x + jepa.linear(attention_masked(q, k, v, heads, kmask), w["proj_w"], w["proj_b"], dt).astype(jnp.float32)
        h = jax.nn.gelu(jepa.linear(jepa.layer_norm(x, w["ln2_g"], w["ln2_b"]), w["ff1_w"], w["ff1_b"], dt),
                        approximate=False)
        return x + jepa.linear(h, w["ff2_w"], w["ff2_b"], dt).astype(jnp.float32), None
    x = (p["tok"][ids] + p["case"][cases]).astype(jnp.float32)
    x = jax.lax.scan(block, x, p["blocks"])[0]
    return jepa.layer_norm(x, p["lnf_g"], p["lnf_b"]).astype(jnp.float32)


@functools.lru_cache(maxsize=None)
def make_featurizer(heads, dt):
    """Hàm jit (p, ids, cases, kmask) thành (vector từng token (B, T, D), trung bình token thật (B, D)). Dùng lại một hàm
    cho mọi encoder cùng heads và dt, nên mỗi bucket chỉ compile một lần."""
    @jax.jit
    def fn(p, ids, cases, kmask):
        """Chạy encoder rồi lấy trung bình theo token thật."""
        h = encode_masked(p, ids, cases, kmask, heads, dt)
        m = kmask.astype(jnp.float32)[..., None]
        return h, (h * m).sum(1) / m.sum(1)
    return fn


def batches(seqs, batch):
    """Chia các câu (ids, cases) theo độ dài vào bucket 16/32/64/128, đệm bằng [PAD] = 0; mỗi lần trả
    (chỉ số câu gốc, ids, cases, kmask). Câu xếp theo độ dài nên ít đệm; chỉ số giúp trả kết quả về đúng thứ tự.
    Batch cuối của bucket thêm hàng trống cho đủ batch hàng (shape cố định, không compile lại); hàng trống có kmask 1 ở
    token đầu để không chia cho 0, và bị bỏ khi đọc kết quả vì không có trong chỉ số."""
    lens = np.array([len(s[0]) for s in seqs])
    order = np.argsort(lens, kind="stable")
    for T in BUCKETS:
        lo = BUCKETS[BUCKETS.index(T) - 1] if T != BUCKETS[0] else 0
        idx = order[(lens[order] > lo) & (lens[order] <= T)]
        for i in range(0, len(idx), batch):
            sel = idx[i:i + batch]
            ids = np.zeros((batch, T), np.int32)
            cases = np.zeros((batch, T), np.int32)
            kmask = np.zeros((batch, T), np.int32)
            kmask[len(sel):, 0] = 1
            for r, j in enumerate(sel):
                n = len(seqs[j][0])
                ids[r, :n], cases[r, :n], kmask[r, :n] = seqs[j][0], seqs[j][1], 1
            yield sel, ids, cases, kmask


def sentence_features(fn, p, seqs, batch):
    """Vector trung bình token của mỗi câu, theo đúng thứ tự seqs: (N, D) float32."""
    out = None
    for sel, ids, cases, kmask in batches(seqs, batch):
        pooled = np.asarray(fn(p, ids, cases, kmask)[1])
        out = np.zeros((len(seqs), pooled.shape[1]), np.float32) if out is None else out
        out[sel] = pooled[:len(sel)]
    return out


def word_features(fn, p, seqs, firsts, batch):
    """Vector token đầu của từng chữ, nối các đoạn theo thứ tự seqs: (tổng số chữ, D) float32."""
    per = [None] * len(seqs)
    for sel, ids, cases, kmask in batches(seqs, batch):
        h = np.asarray(fn(p, ids, cases, kmask)[0])
        for r, j in enumerate(sel):
            per[j] = h[r, firsts[j]]
    return np.concatenate(per, 0)


# ---------------------------------------------------------------- điểm

def accuracy(y, pred):
    """Tỉ lệ đoán đúng."""
    return float(np.mean(np.asarray(y) == np.asarray(pred)))


def macro_f1(y, pred, n_classes):
    """Trung bình F1 của các lớp (lớp không xuất hiện ở cả nhãn lẫn dự đoán thì bỏ qua)."""
    y, pred, fs = np.asarray(y), np.asarray(pred), []
    for c in range(n_classes):
        tp, fp, fn = np.sum((pred == c) & (y == c)), np.sum((pred == c) & (y != c)), np.sum((pred != c) & (y == c))
        if tp + fp + fn:
            fs.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(fs))


def bio_spans(tags):
    """Tập (đầu, cuối, loại) các thực thể trong một chuỗi nhãn BIO theo cách của conlleval: B-X mở thực thể mới;
    I-X mở thực thể mới nếu chữ trước không cùng loại X; O đóng thực thể."""
    spans, start, typ = set(), None, None
    for i, t in enumerate(list(tags) + ["O"]):
        kind, _, name = t.partition("-")
        if typ is not None and (t == "O" or kind == "B" or name != typ):
            spans.add((start, i, typ))
            typ = None
        if t != "O" and typ is None:
            start, typ = i, name
    return spans


def entity_f1(true_seqs, pred_seqs):
    """Entity F1 vi mô: thực thể đúng khi trùng cả ranh giới và loại."""
    tp = n_true = n_pred = 0
    for t, p in zip(true_seqs, pred_seqs):
        a, b = bio_spans(t), bio_spans(p)
        tp, n_true, n_pred = tp + len(a & b), n_true + len(a), n_pred + len(b)
    if tp == 0:
        return 0.0
    prec, rec = tp / n_pred, tp / n_true
    return float(2 * prec * rec / (prec + rec))


# ---------------------------------------------------------------- probe

def holdout_mask(n_groups, groups=None, frac=0.1, seed=0):
    """Mask bool trên các mẫu train: True = thuộc phần giữ lại (frac số nhóm, chọn cố định theo seed).
    groups[i] = nhóm của mẫu i (câu của chữ với phoner); None nghĩa là mỗi mẫu một nhóm."""
    perm = np.random.RandomState(seed).permutation(n_groups)
    held = np.zeros(n_groups, bool)
    held[perm[:max(1, int(round(frac * n_groups)))]] = True
    return held if groups is None else held[groups]


@jax.jit
def logistic_objective(w, X, y, C):
    """Hàm mục tiêu của LogisticRegression (scikit-learn, lbfgs, nhiều lớp, phạt L2 không phạt bias) chia cho C x n:
    trung bình cross-entropy + ||W||^2 / (2 C n). w = [W (D x K) trải phẳng, b (K)]; nhân ma trận độ chính xác cao nhất
    (trên TPU mặc định là bf16)."""
    n, D = X.shape
    K = w.shape[0] // (D + 1)
    W, b = w[:D * K].reshape(D, K), w[D * K:]
    z = jnp.dot(X, W, precision=jax.lax.Precision.HIGHEST) + b
    ce = jax.nn.logsumexp(z, 1) - jnp.take_along_axis(z, y[:, None], 1)[:, 0]
    return ce.mean() + 0.5 * jnp.sum(W * W) / (C * n)


LOGISTIC_VG = jax.jit(jax.value_and_grad(logistic_objective))


def fit_logistic(X, y, C, n_classes, w0=None):
    """Chuẩn hóa đặc trưng (trung bình, độ lệch chuẩn của X) rồi tìm cực tiểu hàm mục tiêu bằng L-BFGS-B của scipy,
    hàm và gradient tính bằng JAX (chạy được trên CPU và TPU). w0: điểm xuất phát (khởi động ấm), mặc định 0.
    Trả dict mu, sd, w, số vòng lặp và thông báo dừng."""
    mu, sd = X.mean(0), X.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    Xd = jnp.asarray((X - mu) / sd, jnp.float32)
    yd = jnp.asarray(y, jnp.int32)
    Cd = jnp.float32(C)

    def f(w):
        """Giá trị và gradient ở dạng float64 cho scipy."""
        v, g = LOGISTIC_VG(jnp.asarray(w, jnp.float32), Xd, yd, Cd)
        return float(v), np.asarray(g, np.float64)
    size = (X.shape[1] + 1) * n_classes
    r = minimize(f, np.zeros(size) if w0 is None else w0, jac=True, method="L-BFGS-B",
                 options=dict(maxiter=3000, gtol=1e-6, ftol=1e-10))
    return dict(mu=mu, sd=sd, w=r.x, nit=int(r.nit), message=str(r.message), K=n_classes)


def predict_logistic(m, X):
    """Lớp có điểm cao nhất theo mô hình của fit_logistic."""
    D, K = X.shape[1], m["K"]
    W, b = m["w"][:D * K].reshape(D, K), m["w"][D * K:]
    return np.argmax(((X - m["mu"]) / m["sd"]) @ W + b, 1)


def select_and_fit(Xtr, ytr, Xva, held, score_held, n_classes):
    """Thử từng C (từ nhỏ đến lớn, khởi động ấm từ nghiệm của C trước): train trên phần train không giữ lại, chấm phần
    giữ lại bằng score_held(dự đoán); lấy C tốt nhất (hòa thì lấy C nhỏ hơn), train lại trên toàn bộ train, trả
    (dự đoán val, C tốt nhất, điểm phần giữ lại theo từng C, số vòng lặp của lần train cuối)."""
    scores, sols, w = {}, {}, None
    for C in CS:
        m = fit_logistic(Xtr[~held], ytr[~held], C, n_classes, w)
        w = sols[C] = m["w"]
        scores[C] = score_held(predict_logistic(m, Xtr[held]))
    best = max(CS, key=lambda c: (scores[c], -c))
    m = fit_logistic(Xtr, ytr, best, n_classes, sols[best])
    return predict_logistic(m, Xva), best, scores, m["nit"]


def probe_task(task, d, fn, p, batch):
    """Lấy đặc trưng, chọn C, train và chấm một task; trả dict kết quả (điểm trên val)."""
    t0 = time.time()
    n_cls = len(d["classes"])
    tr, va = d["train"], d["val"]
    if task == "vsfc":
        Xtr, Xva = sentence_features(fn, p, tr["seqs"], batch), sentence_features(fn, p, va["seqs"], batch)
        ytr, yva = tr["y"], va["y"]
        held = holdout_mask(len(ytr))
        score = lambda pr: accuracy(ytr[held], pr)  # noqa: E731
    elif task == "vinli":
        def pair(s):
            """[u, v, |u - v|, u * v] của từng cặp câu."""
            u, v = sentence_features(fn, p, s["seqs_a"], batch), sentence_features(fn, p, s["seqs_b"], batch)
            return np.concatenate([u, v, np.abs(u - v), u * v], 1)
        Xtr, Xva, ytr, yva = pair(tr), pair(va), tr["y"], va["y"]
        held = holdout_mask(len(ytr))
        score = lambda pr: accuracy(ytr[held], pr)  # noqa: E731
    else:
        Xtr = word_features(fn, p, tr["seqs"], tr["first"], batch)
        Xva = word_features(fn, p, va["seqs"], va["first"], batch)
        ytr, yva = np.concatenate(tr["y"]), np.concatenate(va["y"])
        wsent_tr = np.concatenate([np.full(len(y), s) for y, s in zip(tr["y"], tr["sentence"])])
        held = holdout_mask(tr["n_sentences"], wsent_tr)
        names = np.array(d["classes"])

        def per_sentence(y, wsent):
            """Gom nhãn từng chữ thành chuỗi nhãn của từng câu (các đoạn của một câu nằm liền nhau)."""
            cut = np.flatnonzero(np.diff(wsent)) + 1
            return [list(names[s]) for s in np.split(y, cut)]
        score = lambda pr: entity_f1(per_sentence(ytr[held], wsent_tr[held]), per_sentence(pr, wsent_tr[held]))  # noqa: E731
    t1 = time.time()
    pred, best, scores, nit = select_and_fit(Xtr, ytr, Xva, held, score, n_cls)
    out = dict(task=task, n_train=int(len(ytr)), n_val=int(len(yva)), dim=int(Xtr.shape[1]), best_C=best,
               holdout=scores, final_iterations=nit, accuracy=accuracy(yva, pred), macro_f1=macro_f1(yva, pred, n_cls),
               feature_seconds=round(t1 - t0, 1), fit_seconds=round(time.time() - t1, 1))
    if task == "phoner":
        wsent_va = np.concatenate([np.full(len(y), s) for y, s in zip(va["y"], va["sentence"])])
        out["entity_f1"] = entity_f1(per_sentence(yva, wsent_va), per_sentence(pred, wsent_va))
    out["main"] = out["entity_f1"] if task == "phoner" else out["macro_f1"] if task == "vsfc" else out["accuracy"]
    return out


def majority(data):
    """Mốc đoán lớp nhiều nhất của train cho từng task (điểm trên val)."""
    res = {}
    for task in TASKS:
        d = data[task]
        ytr = np.concatenate(d["train"]["y"]) if task == "phoner" else d["train"]["y"]
        yva = np.concatenate(d["val"]["y"]) if task == "phoner" else d["val"]["y"]
        c = int(np.bincount(ytr).argmax())
        pred = np.full(len(yva), c)
        r = dict(accuracy=accuracy(yva, pred), macro_f1=macro_f1(yva, pred, len(d["classes"])))
        r["main"] = 0.0 if task == "phoner" else r["macro_f1"] if task == "vsfc" else r["accuracy"]
        res[task] = r
    return res


def encoders_of(ckpt):
    """Các encoder của một checkpoint final.pkl: [(tên, tham số)], thêm target encoder nếu có; trả kèm cfg."""
    with open(ckpt, "rb") as f:
        z = pickle.load(f)
    out = [("encoder", z["params"]["enc"])]
    if z.get("target") is not None:
        out.append(("target_encoder", z["target"]))
    return z["cfg"], out


def subsample(data, n):
    """Bản thu nhỏ của dữ liệu probe (n mẫu đầu mỗi split; với phoner là n đoạn đầu) để kiểm tra nhanh."""
    out = {}
    for task, d in data.items():
        out[task] = {"classes": d["classes"]}
        for s in ("train", "val"):
            x = d[s]
            if task == "phoner":
                k = n
                out[task][s] = dict(seqs=x["seqs"][:k], first=x["first"][:k], y=x["y"][:k],
                                    sentence=x["sentence"][:k], n_sentences=int(x["sentence"][k - 1]) + 1)
            else:
                out[task][s] = {key: v[:n] for key, v in x.items()}
    return out


def main():
    """Probe các encoder của các checkpoint đã cho trên 3 task; ghi một file JSON mỗi (run, encoder)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="*", default=[])
    ap.add_argument("--random-init", action="store_true")
    ap.add_argument("--data", default="probe_data/probe_data.pkl")
    ap.add_argument("--out", default="results_probe")
    ap.add_argument("--tasks", nargs="*", default=list(TASKS))
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--limit", type=int, default=0, help="chỉ dùng n mẫu đầu mỗi split (để kiểm tra)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    with open(a.data, "rb") as f:
        data = pickle.load(f)
    if a.limit:
        data = subsample(data, a.limit)
    json.dump(majority(data), open(os.path.join(a.out, "majority.json"), "w"), indent=1)
    dt = jepa.dtype_for_device()
    jobs = []
    for ck in a.ckpt:
        cfg, encs = encoders_of(ck)
        run = os.path.basename(ck).replace("_final.pkl", "")
        jobs += [(run, name, p, cfg) for name, p in encs]
    if a.random_init:
        cfg = jobs[0][3] if jobs else jepa.default_cfg()
        jobs.append(("random_init", "encoder", jepa.init_state({**jepa.default_cfg(), **cfg, "config": "mlm"}, VOCAB_SIZE)["params"]["enc"], cfg))
    for run, name, p, cfg in jobs:
        p = jax.device_put(p)                      # chép tham số lên thiết bị một lần, không chép lại ở mỗi batch
        fn = make_featurizer(cfg["heads"], dt)
        res = dict(run=run, encoder=name, device=str(jax.devices()[0].device_kind), jax_version=jax.__version__, dtype=str(jnp.dtype(dt)),
                   limit=a.limit, tasks={})
        for task in a.tasks:
            r = probe_task(task, data[task], fn, p, a.batch)
            res["tasks"][task] = r
            print(f"{run} {name} {task}: main={r['main']:.4f} acc={r['accuracy']:.4f} C={r['best_C']} "
                  f"feat={r['feature_seconds']}s fit={r['fit_seconds']}s", flush=True)
        json.dump(res, open(os.path.join(a.out, f"{run}__{name}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
