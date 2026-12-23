"""Kiểm tra jepa.py trên CPU (fp32) trước khi chạy TPU. Ghi kết quả vào results/checks.json.

Dùng một cache nhỏ cắt từ cache pretrain thật (data/pretrain_cache) (300 nghìn token train và 20 nghìn token val mỗi miền) và một model
tí hon, trừ kiểm tra số tham số dùng đúng cỡ thật.
Chạy: uv run --no-project --with "jax==0.11.2" --with numpy python -I tests/check_jepa.py --cache data/pretrain_cache
"""
import argparse
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import jepa  # noqa: E402

RESULTS = []


def check(name, ok, detail=""):
    """Ghi một kiểm tra và in ra."""
    RESULTS.append(dict(name=name, ok=bool(ok), detail=str(detail)))
    print(("PASS " if ok else "FAIL ") + name + (f": {detail}" if detail else ""), flush=True)


def tiny_cfg(config):
    """Model tí hon cho CPU, giữ seq len 128 và 4 block x 8 token như cấu hình thật."""
    cfg = jepa.default_cfg()
    cfg.update(config=config, d=32, heads=2, layers=2, ff=64, pred_d=16, pred_heads=2, pred_layers=1, pred_ff=32,
               batch=8, steps=60, warmup=5, lr=3e-3, eval_every=30, log_every=10, val_windows=20, eval_chunk=10,
               rank_tokens=512)
    return cfg


def make_mini_cache(src, dst):
    """Cắt cache thật thành cache nhỏ (chỉ train và val, không chép test)."""
    os.makedirs(dst, exist_ok=True)
    shutil.copy(os.path.join(src, "meta.json"), dst)
    for dom in jepa.DOMAINS:
        for split, n in (("train", 300_000), ("val", 20_000)):
            for kind in ("ids", "cases"):
                a = np.load(os.path.join(src, f"{dom}_{split}_{kind}.npy"), mmap_mode="r")[:n]
                np.save(os.path.join(dst, f"{dom}_{split}_{kind}.npy"), np.array(a))


def check_param_counts(vocab):
    """Số tham số ở cỡ thật khớp với bảng đã báo cho người dùng."""
    cfg = jepa.default_cfg()
    want = {"mlm": (7_450_880, 7_450_880), "jepa": (7_450_880, 7_913_728), "hybrid": (7_450_880, 7_913_728)}
    for c in ("mlm", "jepa", "hybrid"):  # data2vec, hybrid_data2vec: xem check_data2vec.py
        cfg["config"] = c
        st = jax.eval_shape(lambda: jepa.init_state(cfg, vocab))
        got = (jepa.count_params(st["params"]["enc"]), jepa.count_params(st["params"]))
        check(f"số tham số {c} (encoder, được train)", got == want[c], got)
    cfg["config"] = "jepa"
    st = jax.eval_shape(lambda: jepa.init_state(cfg, vocab))
    check("số tham số predictor", jepa.count_params(st["params"]["pred"]) == 462_848, jepa.count_params(st["params"]["pred"]))


def check_block_mask():
    """4 block x 8 token liền nhau, không chồng nhau, trong [0, 128); context là phần bù, tăng dần, 96 vị trí."""
    B, T, K, L = 4096, 128, 4, 8
    tgt, ctx = jepa.block_mask(jax.random.PRNGKey(0), B, T, K, L)
    tgt, ctx = np.asarray(tgt), np.asarray(ctx)
    consecutive = np.all(np.diff(tgt, axis=2) == 1)
    flat = tgt.reshape(B, -1)
    no_overlap = all(len(set(r)) == K * L for r in flat)
    in_range = flat.min() >= 0 and flat.max() < T
    complement = all(sorted(set(range(T)) - set(f)) == list(c) for f, c in zip(flat[:256], ctx[:256]))
    check("target block: liền nhau, không chồng, trong câu", consecutive and no_overlap and in_range,
          f"min {flat.min()}, max {flat.max()}")
    check("context = phần bù của target, tăng dần, đúng 96 vị trí", complement and ctx.shape == (B, 96))
    cover = np.bincount(flat.ravel(), minlength=T) / B
    check("mọi vị trí đều có lúc bị chọn làm target", cover.min() > 0,
          f"tỉ lệ bị che theo vị trí: đầu câu {cover[0]:.3f}, giữa {cover[64]:.3f}, cuối {cover[-1]:.3f}")


def check_mlm_mask(vocab, mask_id):
    """Che kiểu BERT: 19 vị trí khác nhau mỗi hàng, khoảng 80/10/10, case về 0, vị trí khác giữ nguyên."""
    cfg = jepa.default_cfg()
    B, T = 2048, 128
    ids = jax.random.randint(jax.random.PRNGKey(1), (B, T), 5, vocab)
    cases = jax.random.randint(jax.random.PRNGKey(2), (B, T), 0, 4)
    inp, c, pos, tgt = (np.asarray(x) for x in jepa.mlm_mask(jax.random.PRNGKey(3), ids, cases, cfg, vocab, mask_id))
    ids, cases = np.asarray(ids), np.asarray(cases)
    distinct = all(len(set(r)) == 19 for r in pos)
    got = np.take_along_axis(inp, pos, 1)
    f_mask = (got == mask_id).mean()
    f_same = (got == tgt).mean()
    keep = np.ones_like(ids, bool)
    np.put_along_axis(keep, pos, False, 1)
    untouched = np.array_equal(inp[keep], ids[keep]) and np.array_equal(c[keep], cases[keep])
    cases_zero = np.all(np.take_along_axis(c, pos, 1) == 0)
    check("MLM: 19 vị trí khác nhau mỗi hàng", distinct and pos.shape == (B, 19))
    check("MLM: tỉ lệ [MASK] khoảng 0.8, giữ nguyên khoảng 0.1", abs(f_mask - 0.8) < 0.01 and abs(f_same - 0.1) < 0.01,
          f"[MASK] {f_mask:.3f}, giữ nguyên {f_same:.3f}, ngẫu nhiên {1 - f_mask - f_same:.3f}")
    check("MLM: vị trí không che giữ nguyên, case ở vị trí che về 0", untouched and cases_zero)


def check_ema():
    """Ví dụ tính tay: target 0.50, encoder 0.80, m 0.999 cho 0.5003; m = 1 giữ nguyên; lịch momentum tuyến tính."""
    out = jepa.ema_update({"w": jnp.array(0.5)}, {"w": jnp.array(0.8)}, 0.999)["w"]
    check("EMA khớp ví dụ tay (0.5003)", abs(float(out) - 0.5003) < 1e-6, f"{float(out):.6f}")
    t = {"w": jnp.array([0.1, -0.7, 3.0])}
    same = jepa.ema_update(t, {"w": jnp.array([9.0, 9.0, 9.0])}, 1.0)["w"]
    check("momentum 1.0: target đứng yên", np.array_equal(np.asarray(same), np.asarray(t["w"])))
    cfg = dict(jepa.default_cfg(), steps=1000)
    m = [float(jepa.schedules(jnp.asarray(s), cfg)[1]) for s in (0, 500, 1000)]
    check("lịch momentum: 0.996, 0.998, 1.0", np.allclose(m, [0.996, 0.998, 1.0], atol=1e-6), m)


def batch_from(data, cfg, s=0):
    """Batch của step s, lấy đúng như lúc train."""
    k_data, _, _ = jepa.step_keys(cfg["seed"], s)
    return jepa.sample_batch(k_data, jnp.asarray(data["ids"]), jnp.asarray(data["cases"]), jnp.asarray(data["offsets"]),
                             jnp.asarray(data["sizes"]), cfg["batch"], cfg["length"])


def check_model(data):
    """Gradient, rò rỉ, predictor theo từng block, RoPE, khởi tạo chung, loss Hybrid."""
    vocab, mask_id, dt = data["vocab"], data["mask_id"], jnp.float32
    cfg = tiny_cfg("hybrid")
    st = jepa.init_state(cfg, vocab)
    p, tg = st["params"], st["target"]
    # target encoder được train ngẫu nhiên một chút để khác encoder, cho kiểm tra gradient có ý nghĩa
    tg = jax.tree.map(lambda x: x + 0.01 * jax.random.normal(jax.random.PRNGKey(9), x.shape), tg)
    ids, cases = batch_from(data, cfg)
    keys = (jax.random.PRNGKey(11), jax.random.PRNGKey(12))
    g_t = jax.grad(lambda t: jepa.total_loss(p, t, ids, cases, keys, cfg, vocab, mask_id, dt)[0])(tg)
    check("target encoder không nhận gradient (stop-gradient)", all(float(jnp.abs(x).max()) == 0 for x in jax.tree.leaves(g_t)))
    g_p = jax.grad(lambda q: jepa.total_loss(q, tg, ids, cases, keys, cfg, vocab, mask_id, dt)[0])(p)
    check("encoder và predictor có nhận gradient", all(float(jnp.abs(x).max()) > 0 for x in jax.tree.leaves(g_p)))

    # rò rỉ: đổi token ở vị trí target thì vector dự đoán không đổi (context không chứa target)
    B, T = ids.shape
    tgt_pos, _ = jepa.block_mask(keys[1], B, T, cfg["n_blocks"], cfg["block_len"])
    flat = tgt_pos.reshape(B, -1)
    ids2 = ids.at[jnp.arange(B)[:, None], flat].set((ids[jnp.arange(B)[:, None], flat] + 7) % vocab)
    pr1, t1 = jepa.jepa_forward(p, tg, ids, cases, keys[1], cfg, dt)
    pr2, t2 = jepa.jepa_forward(p, tg, ids2, cases, keys[1], cfg, dt)
    check("không rò rỉ: đổi token target, vector dự đoán giữ nguyên từng bit", np.array_equal(np.asarray(pr1), np.asarray(pr2)))
    check("đổi token target thì vector target đổi (target encoder thấy đủ câu)", not np.allclose(np.asarray(t1), np.asarray(t2)))

    # mask token giống nhau nhưng đầu ra khác nhau theo vị trí. Lúc khởi tạo (chuẩn 0.02) attention gần như chia đều
    # nên khác biệt rất nhỏ; nhân q, k của predictor lên 10 lần (như sau khi train) thì khác biệt phải rõ.
    pr = np.asarray(pr1).reshape(B, cfg["n_blocks"], cfg["block_len"], -1)
    d0 = np.abs(pr[:, :, 1:] - pr[:, :, :1]).max()
    _, ctx_pos0 = jepa.block_mask(keys[1], B, T, cfg["n_blocks"], cfg["block_len"])
    ctx_h0 = jepa.encode(p["enc"], jnp.take_along_axis(ids, ctx_pos0, 1), jnp.take_along_axis(cases, ctx_pos0, 1),
                         ctx_pos0, cfg["heads"], dt)
    pp = dict(p["pred"], blocks=dict(p["pred"]["blocks"], qkv_w=p["pred"]["blocks"]["qkv_w"] * 10))
    prs = np.asarray(jepa.predict(pp, ctx_h0, ctx_pos0, tgt_pos, cfg["pred_heads"], dt)).reshape(pr.shape)
    d10 = np.abs(prs[:, :, 1:] - prs[:, :, :1]).max()
    check("mask token trong một block cho đầu ra khác nhau theo vị trí (q, k gấp 10)", d10 > 1e-3,
          f"khác biệt lớn nhất: lúc khởi tạo {d0:.1e}, q và k gấp 10 lần {d10:.1e}")

    # mỗi block được đoán riêng: đoán block j một mình cho đúng kết quả như khi đoán cả 4 block
    _, ctx_pos = jepa.block_mask(keys[1], B, T, cfg["n_blocks"], cfg["block_len"])
    ctx_h = jepa.encode(p["enc"], jnp.take_along_axis(ids, ctx_pos, 1), jnp.take_along_axis(cases, ctx_pos, 1), ctx_pos,
                        cfg["heads"], dt)
    all4 = np.asarray(jepa.predict(p["pred"], ctx_h, ctx_pos, tgt_pos, cfg["pred_heads"], dt))
    one = np.asarray(jepa.predict(p["pred"], ctx_h, ctx_pos, tgt_pos[:, 2:3], cfg["pred_heads"], dt))
    L = cfg["block_len"]
    check("predictor đoán từng block độc lập (như I-JEPA)", np.allclose(all4[:, 2 * L:3 * L], one, atol=1e-6),
          f"sai khác lớn nhất {np.abs(all4[:, 2 * L:3 * L] - one).max():.2e}")

    # RoPE chỉ phụ thuộc khoảng cách: dời mọi vị trí thêm 7 thì đầu ra encoder không đổi
    pos = jnp.broadcast_to(jnp.arange(T), ids.shape)
    h1 = np.asarray(jepa.encode(p["enc"], ids, cases, pos, cfg["heads"], dt))
    h2 = np.asarray(jepa.encode(p["enc"], ids, cases, pos + 7, cfg["heads"], dt))
    check("RoPE: dời mọi vị trí thêm 7, đầu ra gần như không đổi", np.abs(h1 - h2).max() < 1e-4,
          f"sai khác lớn nhất {np.abs(h1 - h2).max():.2e}")

    # khởi tạo chung giữa các cấu hình
    s_m, s_j = jepa.init_state(tiny_cfg("mlm"), vocab), jepa.init_state(tiny_cfg("jepa"), vocab)
    same_enc = all(np.array_equal(a, b) for a, b in zip(jax.tree.leaves(s_m["params"]["enc"]), jax.tree.leaves(st["params"]["enc"])))
    same_pred = all(np.array_equal(a, b) for a, b in zip(jax.tree.leaves(s_j["params"]["pred"]), jax.tree.leaves(st["params"]["pred"])))
    tgt_copy = all(np.array_equal(a, b) for a, b in zip(jax.tree.leaves(st["target"]), jax.tree.leaves(st["params"]["enc"])))
    check("cùng khởi tạo encoder ở MLM, JEPA, Hybrid; cùng predictor ở JEPA, Hybrid", same_enc and same_pred)
    check("target encoder lúc đầu là bản sao encoder", tgt_copy)

    # loss Hybrid = loss MLM + lam * loss JEPA, tính riêng từng phần trên cùng batch và key
    cfg_h = dict(cfg, lam=0.7)
    tot, (lm, lj) = jepa.total_loss(p, tg, ids, cases, keys, cfg_h, vocab, mask_id, dt)
    lm2 = jepa.mlm_loss(p, ids, cases, keys[0], cfg, vocab, mask_id, dt)
    pr, tt = jepa.jepa_forward(p, tg, ids, cases, keys[1], cfg, dt)
    lj2 = jnp.mean((pr - tt) ** 2)
    check("loss Hybrid = MLM + lam * JEPA", abs(float(tot) - float(lm2 + 0.7 * lj2)) < 1e-5,
          f"{float(tot):.6f} so với {float(lm2 + 0.7 * lj2):.6f}")


def check_rank():
    """Effective rank: dữ liệu đẳng hướng 64 chiều gần 64; dữ liệu nằm trên một đường thẳng là 1."""
    x = np.random.default_rng(0).standard_normal((20000, 64))
    line = np.outer(np.random.default_rng(1).standard_normal(5000), np.ones(64))
    r_iso, r_line = jepa.effective_rank(jepa.cov_of(x)), jepa.effective_rank(jepa.cov_of(line))
    check("effective rank: đẳng hướng gần 64, đường thẳng bằng 1", r_iso > 60 and abs(r_line - 1) < 1e-3,
          f"{r_iso:.1f}, {r_line:.3f}")


def check_training(data, tmp):
    """Mỗi cấu hình train 60 step: loss giảm; chạy lại cho đúng từng bit; dừng giữa chừng rồi resume cho đúng từng bit."""
    for c in ("mlm", "jepa", "hybrid"):  # data2vec, hybrid_data2vec: xem check_data2vec.py
        cfg = tiny_cfg(c)
        out = os.path.join(tmp, c)
        st, summ = jepa.train(cfg, data, out, c, log=lambda x: None)
        recs = [json.loads(line) for line in open(os.path.join(out, f"{c}_log.jsonl"))]
        first, last = recs[0]["loss"], recs[-1]["loss"]
        ev = recs[-1]
        need = {"mlm": ["val_mlm_mean"], "jepa": ["val_jepa_mean", "erank_pred", "erank_target"],
                "hybrid": ["val_mlm_mean", "val_jepa_mean", "erank_pred"]}[c] + ["erank_enc_sent", "cos_enc_sent"]
        check(f"{c}: loss train giảm trong 60 step", last < first, f"{first:.3f} xuống {last:.3f}")
        check(f"{c}: đánh giá có đủ số đo", all(k in ev for k in need), {k: round(ev[k], 3) for k in need if k in ev})
        st2, _ = jepa.train(cfg, data, os.path.join(tmp, c + "_again"), c, log=lambda x: None)
        same = all(np.array_equal(a, b) for a, b in zip(jax.tree.leaves(st["params"]), jax.tree.leaves(st2["params"])))
        check(f"{c}: chạy lại cho kết quả đúng từng bit", same)
        out3 = os.path.join(tmp, c + "_resume")
        jepa.train(cfg, data, out3, c, log=lambda x: None, stop_at=30)
        st3, _ = jepa.train(cfg, data, out3, c, log=lambda x: None)
        same3 = all(np.array_equal(a, b) for a, b in zip(jax.tree.leaves(st["params"]), jax.tree.leaves(st3["params"])))
        same_t = c == "mlm" or all(np.array_equal(a, b) for a, b in zip(jax.tree.leaves(st["target"]), jax.tree.leaves(st3["target"])))
        check(f"{c}: dừng ở step 30 rồi resume, kết quả đúng từng bit", same3 and same_t)


def main():
    """Chạy mọi kiểm tra, ghi results/checks.json."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    a = ap.parse_args()
    tmp = tempfile.mkdtemp(prefix="jepa_check_")
    make_mini_cache(a.cache, os.path.join(tmp, "cache"))
    data = jepa.load_data(os.path.join(tmp, "cache"), 128, 20)
    check_param_counts(data["vocab"])
    check_block_mask()
    check_mlm_mask(data["vocab"], data["mask_id"])
    check_ema()
    check_rank()
    check_model(data)
    check_training(data, tmp)
    shutil.rmtree(tmp)
    os.makedirs(os.path.join(ROOT, "results", "checks"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "checks", "checks.json"), "w", encoding="utf-8") as g:
        json.dump(RESULTS, g, ensure_ascii=False, indent=1)
    n_ok = sum(r["ok"] for r in RESULTS)
    print(f"{n_ok}/{len(RESULTS)} kiểm tra đạt")
    sys.exit(0 if n_ok == len(RESULTS) else 1)


if __name__ == "__main__":
    main()
