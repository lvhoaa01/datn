"""Kiểm tra probe.py trên CPU: encoder có mask khớp jepa.encode, token đệm không ảnh hưởng, thứ tự đặc trưng đúng,
cách đếm điểm khớp thư viện chuẩn (scikit-learn, seqeval), probe học được dữ liệu dễ và không học được nhãn ngẫu
nhiên, phần giữ lại cố định và theo câu, không dùng tập test; cuối cùng chạy thử cả quy trình trên dữ liệu thu nhỏ.
Ghi results/checks_probe.json.

Chạy: JAX_PLATFORMS=cpu uv run --no-project --with "jax==0.11.2" --with numpy --with scipy --with scikit-learn --with seqeval --with pyarrow
      python -I tests/check_probe.py
"""
import json
import os
import warnings
import pickle
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
from seqeval.metrics import f1_score as seqeval_f1
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
import jepa  # noqa: E402
import prep_probe  # noqa: E402
import probe  # noqa: E402

RESULTS = []


def check(name, ok, detail=""):
    """Ghi và in một dòng kiểm tra."""
    RESULTS.append(dict(name=name, ok=bool(ok), detail=str(detail)))
    print(("ĐẠT  " if ok else "HỎNG ") + name + (f"  [{detail}]" if detail else ""), flush=True)


def random_seqs(rng, n, lo, hi):
    """n câu ngẫu nhiên (ids, cases) độ dài trong [lo, hi]."""
    out = []
    for _ in range(n):
        L = int(rng.integers(lo, hi + 1))
        out.append((rng.integers(5, probe.VOCAB_SIZE, L).astype(np.uint16), rng.integers(0, 4, L).astype(np.uint8)))
    return out


def check_encoder():
    """Encoder có mask: khớp jepa.encode khi không có đệm; đệm không đổi vector token thật; thứ tự trả về đúng."""
    cfg = jepa.default_cfg()
    p = jepa.init_state(dict(cfg, config="mlm"), probe.VOCAB_SIZE)["params"]["enc"]
    # khởi tạo std 0.02 cho attention gần như chia đều; nhân q, k lên để mask có tác dụng thấy được
    p = dict(p, blocks=dict(p["blocks"], qkv_w=p["blocks"]["qkv_w"] * 10))
    dt, heads = jnp.float32, cfg["heads"]
    rng = np.random.default_rng(0)
    ids = jnp.asarray(rng.integers(5, probe.VOCAB_SIZE, (3, 32)))
    cases = jnp.asarray(rng.integers(0, 4, (3, 32)))
    a = jepa.encode(p, ids, cases, jnp.broadcast_to(jnp.arange(32), (3, 32)), heads, dt)
    b = probe.encode_masked(p, ids, cases, jnp.ones((3, 32), jnp.int32), heads, dt)
    check("encoder có mask, không đệm, khớp jepa.encode", float(jnp.abs(a - b).max()) < 1e-6,
          f"sai khác lớn nhất {float(jnp.abs(a - b).max()):.2e}")
    fn = probe.make_featurizer(heads, dt)
    n = 10
    k = jnp.zeros((1, 16), jnp.int32).at[:, :n].set(1)
    h_pad, m_pad = fn(p, ids[:1, :16] * k, cases[:1, :16] * k, k)
    h_ex, m_ex = fn(p, ids[:1, :n], cases[:1, :n], jnp.ones((1, n), jnp.int32))
    d1, d2 = float(jnp.abs(h_pad[:, :n] - h_ex).max()), float(jnp.abs(m_pad - m_ex).max())
    check("đệm từ 10 lên 16 token không đổi vector token thật và vector trung bình", max(d1, d2) < 1e-5,
          f"token {d1:.2e}, trung bình {d2:.2e}")
    # kiểm tra mask thật sự có tác dụng: không mask thì vector đổi rõ
    _, m_nomask = fn(p, ids[:1, :16] * k, cases[:1, :16] * k, jnp.ones((1, 16), jnp.int32))
    check("bỏ mask thì token đệm làm đổi kết quả (mask có tác dụng)", float(jnp.abs(m_nomask - m_ex).max()) > 1e-3,
          f"sai khác {float(jnp.abs(m_nomask - m_ex).max()):.2e}")
    seqs = random_seqs(rng, 50, 1, 128)
    got = probe.sentence_features(fn, p, seqs, batch=7)
    ref = np.stack([np.asarray(fn(p, s[0][None].astype(np.int32), s[1][None].astype(np.int32),
                                  np.ones((1, len(s[0])), np.int32))[1][0]) for s in seqs])
    # sai số fp32 do shape khác nhau tăng lên vì q, k đã nhân 10; tiêu chí: mỗi vector khớp đúng câu của nó, sai khác
    # nhỏ hơn 1% khoảng cách nhỏ nhất giữa hai câu khác nhau
    dist = np.linalg.norm(got[:, None] - ref[None], axis=-1)
    off = dist[~np.eye(len(seqs), dtype=bool)].min()
    check("vector câu theo batch (đủ 4 bucket, đệm) khớp chạy từng câu, đúng thứ tự",
          (dist.argmin(1) == np.arange(len(seqs))).all() and np.diag(dist).max() < 0.01 * off,
          f"sai khác lớn nhất {np.abs(got - ref).max():.2e}, khoảng cách cùng câu lớn nhất {np.diag(dist).max():.2e}, "
          f"khác câu nhỏ nhất {off:.2e}, độ dài {min(len(s[0]) for s in seqs)} đến {max(len(s[0]) for s in seqs)}")
    firsts = [np.sort(rng.choice(len(s[0]), size=min(3, len(s[0])), replace=False)).astype(np.int32) for s in seqs]
    got_w = probe.word_features(fn, p, seqs, firsts, batch=7)
    ref_w = np.concatenate([np.asarray(fn(p, s[0][None].astype(np.int32), s[1][None].astype(np.int32),
                                          np.ones((1, len(s[0])), np.int32))[0][0])[f] for s, f in zip(seqs, firsts)])
    dw = np.linalg.norm(got_w[:, None] - ref_w[None], axis=-1)
    off_w = dw[~np.eye(len(ref_w), dtype=bool)].min()
    check("vector token đầu của chữ lấy đúng vị trí, đúng thứ tự", got_w.shape == ref_w.shape and
          (dw.argmin(1) == np.arange(len(ref_w))).all() and np.diag(dw).max() < 0.01 * off_w,
          f"{got_w.shape}, sai khác lớn nhất {np.abs(got_w - ref_w).max():.2e}, khác chữ nhỏ nhất {off_w:.2e}")


def check_scores():
    """Cách đếm điểm: ví dụ tay và so với scikit-learn, seqeval."""
    sp = probe.bio_spans
    cases = [(["B-LOC", "I-LOC", "O", "B-PER"], {(0, 2, "LOC"), (3, 4, "PER")}),
             (["I-LOC", "I-LOC"], {(0, 2, "LOC")}),
             (["B-LOC", "I-PER"], {(0, 1, "LOC"), (1, 2, "PER")}),
             (["B-LOC", "B-LOC", "O"], {(0, 1, "LOC"), (1, 2, "LOC")}),
             (["O", "O"], set())]
    check("tách thực thể BIO đúng 5 ví dụ tay (kể cả I- không có B- đứng trước)",
          all(sp(t) == e for t, e in cases), [sorted(sp(t)) for t, _ in cases])
    f = probe.entity_f1([["B-LOC", "I-LOC", "O", "B-PER"]], [["B-LOC", "I-LOC", "O", "O"]])
    check("entity F1 ví dụ tay: đúng 1 trên 2 thực thể, đoán 1 thì F1 = 2/3", abs(f - 2 / 3) < 1e-9, f"{f:.4f}")
    rng = np.random.default_rng(1)
    tags = ["O", "B-LOC", "I-LOC", "B-PER", "I-PER", "B-DATE", "I-DATE"]
    T = [[tags[i] for i in rng.choice(7, rng.integers(1, 30), p=[.5, .1, .1, .1, .1, .05, .05])] for _ in range(300)]
    P = [[t if rng.random() < .8 else tags[rng.integers(7)] for t in s] for s in T]
    a, b = probe.entity_f1(T, P), seqeval_f1(T, P)
    check("entity F1 khớp seqeval trên 300 câu ngẫu nhiên", abs(a - b) < 1e-9, f"{a:.6f} và {b:.6f}")
    y, pr = rng.integers(0, 4, 500), rng.integers(0, 4, 500)
    pr[pr == 3] = 0
    a, b = probe.macro_f1(y, pr, 4), f1_score(y, pr, average="macro")
    check("macro-F1 khớp scikit-learn (có lớp không được đoán)", abs(a - b) < 1e-9, f"{a:.6f} và {b:.6f}")


def check_probe_fit():
    """Probe học được dữ liệu tách được, không học được nhãn ngẫu nhiên; phần giữ lại cố định và theo nhóm."""
    rng = np.random.default_rng(2)
    n, d = 1200, 64
    y = rng.integers(0, 3, n)
    centers = rng.normal(0, 1, (3, d))
    X = centers[y] * 2 + rng.normal(0, 1, (n, d))
    tr, va = slice(0, 1000), slice(1000, n)
    held = probe.holdout_mask(1000)
    pred, best, sc, _ = probe.select_and_fit(X[tr], y[tr], X[va], held, lambda p: probe.accuracy(y[tr][held], p), 3)
    check("dữ liệu tách được: accuracy val trên 0.95", probe.accuracy(y[va], pred) > 0.95,
          f"{probe.accuracy(y[va], pred):.3f}, C = {best}")
    yr = rng.integers(0, 3, n)
    Xr = rng.normal(0, 1, (n, d))
    pred, best, sc, _ = probe.select_and_fit(Xr[tr], yr[tr], Xr[va], held, lambda p: probe.accuracy(yr[tr][held], p), 3)
    check("nhãn ngẫu nhiên 3 lớp: accuracy val gần 1/3 (dưới 0.42)", probe.accuracy(yr[va], pred) < 0.42,
          f"{probe.accuracy(yr[va], pred):.3f}")
    # so với scikit-learn: cùng hàm mục tiêu thì cùng nghiệm
    Xs = rng.normal(0, 1, (2000, 32)) * rng.uniform(0.1, 3, 32) + rng.normal(0, 2, 32)
    ys = (Xs[:, :4] @ rng.normal(0, 1, (4, 4)) + rng.normal(0, 1.5, (2000, 4))).argmax(1)
    for C in (0.01, 1.0):
        m = probe.fit_logistic(Xs, ys, C, 4)
        Z = (Xs - m["mu"]) / m["sd"]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sk = LogisticRegression(C=C, max_iter=5000, tol=1e-10).fit(Z, ys)
        w_sk = np.concatenate([sk.coef_.T.ravel(), sk.intercept_])
        f_me = float(probe.logistic_objective(jnp.asarray(m["w"], jnp.float32), jnp.asarray(Z, jnp.float32),
                                              jnp.asarray(ys), jnp.float32(C)))
        f_sk = float(probe.logistic_objective(jnp.asarray(w_sk, jnp.float32), jnp.asarray(Z, jnp.float32),
                                              jnp.asarray(ys), jnp.float32(C)))
        agree = float(np.mean(probe.predict_logistic(m, Xs) == sk.predict(Z)))
        check(f"hồi quy logistic khớp scikit-learn với C = {C} (cùng hàm mục tiêu, cùng dự đoán)",
              abs(f_me - f_sk) < 1e-5 * max(1, abs(f_sk)) and agree >= 0.995,
              f"mục tiêu {f_me:.6f} và {f_sk:.6f}, dự đoán trùng {agree:.4f}, {m['nit']} vòng, {m['message']}")
    h1, h2 = probe.holdout_mask(1000), probe.holdout_mask(1000)
    check("phần giữ lại cố định, đúng 10%", (h1 == h2).all() and h1.sum() == 100, int(h1.sum()))
    groups = np.repeat(np.arange(50), rng.integers(1, 9, 50))
    hg = probe.holdout_mask(50, groups)
    whole = all(len(set(hg[groups == g])) == 1 for g in range(50))
    check("phoner: mỗi câu nằm trọn trong phần giữ lại hoặc phần train", whole and hg.sum() > 0,
          f"{len(set(groups[hg]))} câu giữ lại")


def check_data(path):
    """Dữ liệu probe: chỉ có train và val, không đường dẫn test; nhãn và vị trí chữ hợp lệ."""
    paths = [v for t in prep_probe.FILES.values() for v in t.values()]
    check("prep_probe chỉ đọc file train và val (không có chữ 'test' trong đường dẫn)",
          all("test" not in p for p in paths) and all(set(t) == {"train", "val"} for t in prep_probe.FILES.values()),
          paths)
    with open(path, "rb") as f:
        data = pickle.load(f)
    check("dữ liệu probe chỉ có split train và val", all(set(d) == {"classes", "train", "val"} for d in data.values()))
    ok, info = True, {}
    for task, d in data.items():
        for s in ("train", "val"):
            x = d[s]
            seqs = x["seqs"] if task != "vinli" else x["seqs_a"] + x["seqs_b"]
            lens = [len(q[0]) for q in seqs]
            ok &= max(lens) <= 128 and min(lens) >= 1
            if task == "phoner":
                ok &= all(len(f) == len(y) and (len(f) == 0 or (f[0] == 0 and f[-1] < len(q[0]) and
                          (np.diff(f) > 0).all())) for f, y, q in zip(x["first"], x["y"], x["seqs"]))
                ok &= int(np.concatenate(x["y"]).max()) < len(d["classes"])
            else:
                ok &= int(x["y"].max()) < len(d["classes"]) and len(x["y"]) == len(x["seqs" if task == "vsfc" else "seqs_a"])
            info[f"{task}_{s}"] = (len(seqs), max(lens))
    check("độ dài 1 đến 128 token, vị trí chữ tăng dần và nằm trong câu, nhãn hợp lệ", ok, info)
    return data


def check_pipeline(data):
    """Chạy cả quy trình với encoder cỡ thật khởi tạo ngẫu nhiên trên 300 mẫu đầu mỗi split; đo tốc độ lấy đặc trưng."""
    cfg = jepa.default_cfg()
    p = jepa.init_state(dict(cfg, config="mlm"), probe.VOCAB_SIZE)["params"]["enc"]
    fn = probe.make_featurizer(cfg["heads"], jnp.float32)
    small = probe.subsample(data, 300)
    ok, info = True, {}
    for task in probe.TASKS:
        r = probe.probe_task(task, small[task], fn, p, 256)
        ok &= 0.0 <= r["main"] <= 1.0 and r["best_C"] in probe.CS
        info[task] = (round(r["main"], 3), r["dim"], r["n_train"], r["feature_seconds"], r["fit_seconds"])
    check("quy trình 3 task chạy hết trên dữ liệu thu nhỏ (điểm, số chiều, số mẫu train, giây đặc trưng, giây fit)",
          ok, info)
    seqs = data["vinli"]["train"]["seqs_a"][:2000]
    probe.sentence_features(fn, p, seqs[:300], 256)
    t0 = time.time()
    probe.sentence_features(fn, p, seqs, 256)
    sec = time.time() - t0
    n_all = sum(len(d[s]["seqs"]) if t != "vinli" else 2 * len(d[s]["seqs_a"]) for t, d in data.items()
                for s in ("train", "val"))
    check("tốc độ lấy đặc trưng trên CPU (câu ViNLI)", True,
          f"{2000 / sec:.0f} câu/giây; toàn bộ {n_all} câu khoảng {n_all / (2000 / sec) / 60:.1f} phút mỗi encoder")


def main():
    """Chạy mọi kiểm tra, ghi results/checks_probe.json."""
    print("thiết bị:", jax.devices()[0])
    check_encoder()
    check_scores()
    check_probe_fit()
    data = check_data(os.path.join(ROOT, "data", "probe", "probe_data.pkl"))
    check_pipeline(data)
    os.makedirs(os.path.join(ROOT, "results", "checks"), exist_ok=True)
    json.dump(RESULTS, open(os.path.join(ROOT, "results", "checks", "checks_probe.json"), "w"), ensure_ascii=False, indent=1)
    print(f"{sum(r['ok'] for r in RESULTS)}/{len(RESULTS)} đạt")


if __name__ == "__main__":
    main()
