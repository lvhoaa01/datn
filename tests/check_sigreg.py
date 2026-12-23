"""Kiểm tra tùy chọn --sigreg của jepa.py và bản JEPA ghép cả 3 cách tối ưu trên CPU: cấu hình cũ không đổi từng bit so
với bản code trước, SIGReg khớp cách tính tay bằng numpy, phạt đúng khi collapse, target có gradient và không còn target
encoder, train tí hon chạy lại và resume đúng từng bit. Ghi results/checks_sigreg_<phần>.json.

Chạy: JAX_PLATFORMS=cpu uv run --no-project --with "jax==0.11.2" --with numpy python -I tests/check_sigreg.py
      --cache data/pretrain_cache --old <jepa.py bản trước> [--part static|overfit|learned|train]
"""
import argparse
import importlib.util
import json
import os
import shutil
import sys
import tempfile

import jax
import jax.numpy as jnp
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
import check_jepa  # noqa: E402
import jepa  # noqa: E402

RESULTS = check_jepa.RESULTS
check = check_jepa.check
W = 0.05


def eq(a, b):
    """Hai cây tham số trùng nhau từng bit."""
    la, lb = jax.tree.leaves(a), jax.tree.leaves(b)
    return len(la) == len(lb) and all(np.array_equal(x, y) for x, y in zip(la, lb))


def check_unchanged(data, old_path):
    """Không bật SIGReg thì khởi tạo, loss và gradient của mọi cấu hình trùng từng bit với bản code trước."""
    spec = importlib.util.spec_from_file_location("jepa_old", old_path)
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    vocab, mask_id = data["vocab"], data["mask_id"]
    for c in jepa.CONFIGS:
        for kw in ({}, dict(target_layers=2, target_norm="instance")) if c == "jepa" else ({},):
            cfg = dict(check_jepa.tiny_cfg(c), mlm_head="bert", **kw)
            ids, cases = check_jepa.batch_from(data, cfg)
            keys = (jax.random.PRNGKey(5), jax.random.PRNGKey(6))
            out = []
            for mod in (old, jepa):
                st = mod.init_state(cfg, vocab)
                out.append((st["params"], jax.value_and_grad(mod.total_loss, has_aux=True)(
                    st["params"], st["target"], ids, cases, keys, cfg, vocab, mask_id, jnp.float32)))
            check(f"{c} {kw or ''}: khởi tạo, loss, gradient trùng từng bit với bản trước", eq(out[0], out[1]))


def hand_sigreg(y, key):
    """SIGReg tính lại bằng numpy, từng nhóm và từng hướng, tích phân hình thang trên [-3, 3] với 33 mốc (bản gốc lấy
    [0, 3] rồi nhân đôi vì hàm dưới dấu tích phân đối xứng)."""
    a = np.asarray(jax.random.normal(key, (y.shape[-1], 256), jnp.float32), np.float64)
    a /= np.linalg.norm(a, axis=0)
    t = np.linspace(-3, 3, 33)
    tot = []
    for j in range(y.shape[1]):
        x = np.asarray(y[:, j], np.float64) @ a                          # (B, số hướng)
        for k in range(a.shape[1]):
            ecf = np.exp(1j * x[:, k][:, None] * t).mean(0)
            f = np.abs(ecf - np.exp(-t ** 2 / 2)) ** 2 * np.exp(-t ** 2 / 2)
            tot.append(y.shape[0] * np.sum((f[1:] + f[:-1]) / 2 * np.diff(t)))
    return float(np.mean(tot))


def check_statistic():
    """Giá trị SIGReg: khớp tính tay; nhỏ với phân phối chuẩn, lớn khi collapse hoàn toàn hoặc chỉ dùng ít chiều."""
    key = jax.random.PRNGKey(3)
    g = jax.random.normal(jax.random.PRNGKey(0), (128, 4, 64))
    h, c = hand_sigreg(g, key), float(jepa.sigreg_loss(g, key))
    check("SIGReg khớp cách tính tay bằng numpy", abs(h - c) < 1e-3 * abs(h), f"{h:.5f} và {c:.5f}")
    same = jnp.broadcast_to(g[:1, :1], g.shape)
    low = jnp.concatenate([g[..., :4] * 4, jnp.zeros((128, 4, 60))], -1)    # cùng tổng phương sai, chỉ 4 trên 64 chiều
    v = {n: float(jepa.sigreg_loss(x, key)) for n, x in dict(chuan=g, collapse=same, it_chieu=low, nua=g / 2).items()}
    check("thứ tự: phân phối chuẩn thấp hơn hẳn dùng 4 trên 64 chiều, và hơn hẳn collapse hoàn toàn",
          v["chuan"] * 3 < min(v["it_chieu"], v["nua"]) and v["it_chieu"] < v["collapse"],
          {k: round(x, 3) for k, x in v.items()})


def check_duplicates():
    """Mỗi câu một vector dùng chung cho mọi token: gom theo vị trí thì không bị phạt (lỗi ở lượt A), gom cả batch thì bị."""
    cfg = dict(jepa.default_cfg(), sigreg=1.0)
    n = jax.random.normal(jax.random.PRNGKey(1), (128, 32, 64))
    dup = jnp.broadcast_to(n[:, :1], n.shape)
    v = {(g, name): float(jepa.vector_loss(x, x, jax.random.PRNGKey(2), dict(cfg, sigreg_group=g))[0])
         for g in ("position", "batch") for name, x in (("khác nhau", n), ("trùng trong câu", dup))}
    check("token trùng nhau trong câu: nhóm theo vị trí không phạt, nhóm cả batch phạt nặng",
          v["position", "trùng trong câu"] < 1.5 * v["position", "khác nhau"]
          and v["batch", "trùng trong câu"] > 10 * v["batch", "khác nhau"], {f"{a}, {b}": round(x, 2) for (a, b), x in v.items()})


def token_share(st, data, cfg):
    """Phần phương sai nằm giữa các token trong cùng câu, đo trên val của news."""
    ids, cases = (jnp.asarray(x) for x in data["val"]["news"])
    h = jepa.encode(st["params"]["enc"], ids, cases, jnp.broadcast_to(jnp.arange(ids.shape[1]), ids.shape), cfg["heads"], jnp.float32)
    return float(((h - h.mean(1, keepdims=True)) ** 2).sum() / ((h - h.mean((0, 1))) ** 2).sum())


def check_learned(data, tmp):
    """Train tí hon 400 step với hai cách gom: nhóm cả batch phải giữ được khác biệt giữa các token trong câu."""
    share = {}
    for g in ("position", "batch"):
        cfg = dict(check_jepa.tiny_cfg("jepa"), steps=400, eval_every=400, batch=32, sigreg=W, sigreg_group=g)
        st, _ = jepa.train(cfg, data, os.path.join(tmp, "g_" + g), g, log=lambda x: None, save_ckpt=False)
        share[g] = round(token_share(st, data, cfg), 3)
    check("sau 400 step, nhóm cả batch giữ khác biệt giữa các token trong câu hơn hẳn nhóm theo vị trí",
          share["batch"] > 0.5 and share["batch"] > 1.5 * share["position"], share)


def check_forward(data):
    """Loss ghép đúng, target có gradient, không còn target encoder."""
    vocab, mask_id, dt = data["vocab"], data["mask_id"], jnp.float32
    keys = (jax.random.PRNGKey(5), jax.random.PRNGKey(6))
    for c in jepa.WITH_VECTOR:
        cfg = dict(check_jepa.tiny_cfg(c), mlm_head="bert", sigreg=W)
        ids, cases = check_jepa.batch_from(data, cfg)
        st = jepa.init_state(cfg, vocab)
        base = jepa.init_state(dict(cfg, sigreg=0.0), vocab)
        p, d2v = st["params"], c in jepa.WITH_D2V
        check(f"{c} + SIGReg: tham số khởi tạo như bản gốc, không có target encoder",
              st["target"] is None and eq(p, base["params"]) and base["target"] is not None)
        if d2v:
            pred, y = jepa.data2vec_forward(p, None, ids, cases, keys[0], cfg, vocab, mask_id, dt)[:2]
        else:
            pred, y = jepa.jepa_forward(p, None, ids, cases, keys[1], cfg, dt)
        check(f"{c} + SIGReg: mỗi vector target có trung bình 0, phương sai 1 theo các chiều",
              float(jnp.abs(y.mean(-1)).max()) < 1e-3 and float(jnp.abs(y.var(-1) - 1).max()) < 0.05, y.shape)
        loss, (lm, l2) = jepa.total_loss(p, None, ids, cases, keys, cfg, vocab, mask_id, dt)
        sig = float(jepa.sigreg_loss(y.reshape(-1, 1, y.shape[-1]), jax.random.fold_in(keys[0 if d2v else 1], 7)))
        want = float(lm) + (1 - W) * float(((pred - y) ** 2).mean()) + W * sig
        check(f"{c} + SIGReg: loss = MLM + (1 - W) L2 + W SIGReg", abs(float(loss) - want) < 1e-4,
              f"MLM {float(lm):.3f}, L2 {float(l2):.3f}, SIGReg {sig:.3f}, tổng {float(loss):.3f}")

        def through_target(q):
            """Loss chỉ phụ thuộc q qua target: giữ nguyên encoder và predictor ở nhánh dự đoán."""
            f = jepa.data2vec_targets(q, ids, cases, jepa.mlm_mask(keys[0], ids, cases, cfg, vocab, mask_id)[2], cfg, dt) \
                if d2v else jepa.jepa_targets(q, ids, cases, jepa.block_mask(keys[1], *ids.shape, 4, 8)[0], cfg, dt)
            return ((jax.lax.stop_gradient(pred) - f) ** 2).mean()
        g = jax.grad(through_target)(p["enc"])
        check(f"{c} + SIGReg: gradient đi qua target", max(float(jnp.abs(x).max()) for x in jax.tree.leaves(g["blocks"])) > 0)


def check_training(data, tmp):
    """SIGReg và bản ghép cả 3 cách: loss giảm, đủ số đo, chạy lại và resume đúng từng bit."""
    all3 = dict(warmup=10, target_layers=2, target_norm="instance")
    for name, c, kw in (("jepa_sigreg", "jepa", dict(sigreg=W)), ("data2vec_sigreg", "data2vec", dict(sigreg=W)),
                        ("jepa_all3", "jepa", all3)):
        cfg = dict(check_jepa.tiny_cfg(c), **kw)
        st, _ = jepa.train(cfg, data, os.path.join(tmp, name), name, log=lambda x: None, save_final=True)
        recs = [json.loads(line) for line in open(os.path.join(tmp, name, f"{name}_log.jsonl"))]
        if name != "jepa_all3":                      # instance norm học rất chậm ở cỡ tí hon: dùng check_overfit thay thế
            check(f"{name}: loss giảm trong 60 step", recs[-1]["loss"] < recs[0]["loss"],
                  f"{recs[0]['loss']:.3f} xuống {recs[-1]['loss']:.3f}")
        check(f"{name}: đánh giá có đủ số đo", {"val_jepa_mean", "erank_enc_tok", "erank_pred", "erank_target"} <= set(recs[-1]))
        out = os.path.join(tmp, name + "_resume")
        jepa.train(cfg, data, out, name, log=lambda x: None, stop_at=30)
        st2, _ = jepa.train(cfg, data, out, name, log=lambda x: None)
        check(f"{name}: resume ở step 30 cho kết quả đúng từng bit", eq(st["params"], st2["params"]))
        import pickle
        z = pickle.load(open(os.path.join(tmp, name, f"{name}_final.pkl"), "rb"))
        check(f"{name}: final.pkl {'không có' if 'sigreg' in name else 'có'} target encoder",
              (z["target"] is None) == ("sigreg" in name))


def check_overfit(data):
    """Bản ghép cả 3 cách học thuộc được một batch: cùng batch, cùng chỗ che, target đứng yên (EMA = 1), 1000 step."""
    cfg = dict(check_jepa.tiny_cfg("jepa"), steps=4000, warmup=10, target_layers=2, target_norm="instance", ema_start=1.0)
    st = jepa.init_state(cfg, data["vocab"])
    first = jax.tree.map(np.asarray, st["target"])
    fn = jepa.make_train_step(cfg, data["vocab"], data["mask_id"], jnp.float32)
    dev = [jnp.asarray(data[k]) for k in ("ids", "cases", "offsets", "sizes")]
    losses = []
    for _ in range(1000):
        st, m = fn(st, jnp.asarray(20, jnp.int32), *dev)
        losses.append(float(m[0]))
    check("jepa_all3: học thuộc được một batch khi target đứng yên", losses[-1] < 0.5 * losses[0] and eq(first, st["target"]),
          f"{losses[0]:.3f} xuống {losses[-1]:.3f}")


def main():
    """Chạy các kiểm tra, ghi results/checks_sigreg_<phần>.json."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--old", required=True)
    ap.add_argument("--part", choices=("static", "overfit", "learned", "train", "all"), default="all", help="chạy một phần để chạy song song")
    a = ap.parse_args()
    tmp = tempfile.mkdtemp(prefix="jepa_sig_")
    check_jepa.make_mini_cache(a.cache, os.path.join(tmp, "cache"))
    data = jepa.load_data(os.path.join(tmp, "cache"), 128, 20)
    if a.part in ("static", "all"):
        check_unchanged(data, a.old)
        check_statistic()
        check_duplicates()
        check_forward(data)
    if a.part in ("learned", "all"):
        check_learned(data, tmp)
    if a.part in ("overfit", "all"):
        check_overfit(data)
    if a.part in ("train", "all"):
        check_training(data, tmp)
    shutil.rmtree(tmp)
    with open(os.path.join(ROOT, "results", "checks", f"checks_sigreg_{a.part}.json"), "w", encoding="utf-8") as g:
        json.dump(RESULTS, g, ensure_ascii=False, indent=1)
    n_ok = sum(r["ok"] for r in RESULTS)
    print(f"{n_ok}/{len(RESULTS)} kiểm tra đạt")
    sys.exit(0 if n_ok == len(RESULTS) else 1)


if __name__ == "__main__":
    main()
