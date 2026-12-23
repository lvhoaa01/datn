"""Kiểm tra cấu hình data2vec và hybrid_data2vec của jepa.py trên CPU: số tham số, vị trí che trùng cấu hình mlm, target
khớp cách tính tay, gradient đúng chỗ, loss ghép đúng, train tí hon chạy lại và resume đúng từng bit.
Ghi results/checks_data2vec.json.

Chạy: JAX_PLATFORMS=cpu uv run --no-project --with "jax==0.11.2" --with numpy python -I tests/check_data2vec.py
      --cache data/pretrain_cache
"""
import argparse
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


def eq(a, b):
    """Hai cây tham số trùng nhau từng bit."""
    return all(np.array_equal(x, y) for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b)))


def biggest(tree):
    """Trị tuyệt đối lớn nhất trong một cây."""
    return max(float(jnp.abs(x).max()) for x in jax.tree.leaves(tree))


def check_counts(vocab):
    """Cỡ thật: regression head có 256 x 512 + 512 + 512 x 256 + 256 tham số; encoder khởi tạo như cấu hình mlm."""
    want = 256 * 512 + 512 + 512 * 256 + 256
    n = {c: jepa.count_params(jax.eval_shape(lambda c=c: jepa.init_state(dict(jepa.default_cfg(), config=c, mlm_head="bert"),
                                                                        vocab))["params"])
         for c in ("mlm", "data2vec", "hybrid_data2vec")}
    check(f"hybrid_data2vec bằng mlm cộng regression head {want:,} tham số", n["hybrid_data2vec"] - n["mlm"] == want, n)
    a = jepa.init_state(check_jepa.tiny_cfg("mlm"), vocab)
    b = jepa.init_state(check_jepa.tiny_cfg("data2vec"), vocab)
    check("encoder khởi tạo y như cấu hình mlm; target encoder là bản sao",
          eq(a["params"]["enc"], b["params"]["enc"]) and eq(b["target"], b["params"]["enc"]))
    check("data2vec không có predictor Transformer và không có LM head", set(b["params"]) == {"enc", "reg"},
          sorted(b["params"]))


def hand_targets(tg, ids, cases, heads):
    """Target data2vec tính lại bằng vòng lặp từng khối: trung bình của layer norm (đầu ra FFN trước residual)."""
    pos = jnp.broadcast_to(jnp.arange(ids.shape[1]), ids.shape)
    x = tg["tok"][ids] + tg["case"][cases]
    outs = []
    for i in range(tg["blocks"]["ln1_g"].shape[0]):
        w = {k: v[i] for k, v in tg["blocks"].items()}
        q, k, v = jnp.split(jepa.layer_norm(x, w["ln1_g"], w["ln1_b"]) @ w["qkv_w"] + w["qkv_b"], 3, -1)
        x = x + jepa.attention(jepa.rope(q, pos, heads), jepa.rope(k, pos, heads), v, heads) @ w["proj_w"] + w["proj_b"]
        f = jax.nn.gelu(jepa.layer_norm(x, w["ln2_g"], w["ln2_b"]) @ w["ff1_w"] + w["ff1_b"], approximate=False) @ w["ff2_w"] + w["ff2_b"]
        x = x + f
        outs.append((f - f.mean(-1, keepdims=True)) / jnp.sqrt(f.var(-1, keepdims=True) + 1e-5))
    return sum(outs) / len(outs)


def check_forward(data):
    """Vị trí che, target, loss ghép và gradient."""
    vocab, mask_id, dt = data["vocab"], data["mask_id"], jnp.float32
    cfg = dict(check_jepa.tiny_cfg("hybrid_data2vec"), mlm_head="bert")
    ids, cases = check_jepa.batch_from(data, cfg)
    st = jepa.init_state(cfg, vocab)
    p = st["params"]
    # target encoder khác encoder để phân biệt được hai bên
    tg = jax.tree.map(lambda x: x + 0.02 * jax.random.normal(jax.random.PRNGKey(9), x.shape), st["target"])
    keys = (jax.random.PRNGKey(5), jax.random.PRNGKey(6))
    _, _, pos, tok = jepa.mlm_mask(keys[0], ids, cases, cfg, vocab, mask_id)
    pred, y, hm, tok2 = jepa.data2vec_forward(p, tg, ids, cases, keys[0], cfg, vocab, mask_id, dt)
    check("che đúng các vị trí của cấu hình mlm (19 trên 128)", pos.shape[1] == 19 and np.array_equal(tok, tok2), pos.shape)
    hand = jnp.take_along_axis(hand_targets(tg, ids, cases, cfg["heads"]), pos[..., None], 1)
    d = float(jnp.abs(hand - y).max())
    check("target khớp cách tính tay (trung bình layer norm của đầu ra FFN trước residual, câu không che)", d < 1e-4, f"{d:.1e}")
    r = p["reg"]
    ph = jax.nn.gelu(hm @ r["w1"] + r["b1"], approximate=False) @ r["w2"] + r["b2"]
    check("dự đoán khớp cách tính tay (Linear, GELU, Linear)", float(jnp.abs(ph - pred).max()) < 1e-6)
    loss, (lm, lv) = jepa.total_loss(p, tg, ids, cases, keys, cfg, vocab, mask_id, dt)
    ref = jepa.mlm_loss(p, ids, cases, keys[0], cfg, vocab, mask_id, dt)
    check("phần MLM của hybrid_data2vec bằng đúng loss của cấu hình mlm", float(lm) == float(ref), f"{float(lm):.6f}")
    check("loss tổng = loss MLM + lam x trung bình bình phương sai khác",
          abs(float(loss) - float(lm) - float(((pred - y) ** 2).mean())) < 1e-5, f"{float(loss):.4f} = {float(lm):.4f} + {float(lv):.4f}")
    g_t = jax.grad(lambda t: jepa.total_loss(p, t, ids, cases, keys, cfg, vocab, mask_id, dt)[0])(tg)
    check("target encoder không nhận gradient", biggest(g_t) == 0)
    cd = check_jepa.tiny_cfg("data2vec")
    pd = jepa.init_state(cd, vocab)["params"]
    g = jax.grad(lambda q: jepa.total_loss(q, tg, ids, cases, keys, cd, vocab, mask_id, dt)[0])(pd)
    check("data2vec: encoder và regression head đều nhận gradient",
          all(float(jnp.abs(x).max()) > 0 for x in jax.tree.leaves(g["reg"])) and biggest(g["enc"]["blocks"]) > 0)


def check_training(data, tmp):
    """Loss giảm; chạy lại và resume ở step 30 đúng từng bit; đánh giá có đủ số đo của nhánh vector."""
    for c in ("data2vec", "hybrid_data2vec"):
        cfg = dict(check_jepa.tiny_cfg(c), mlm_head="bert")
        st, _ = jepa.train(cfg, data, os.path.join(tmp, c), c, log=lambda x: None)
        recs = [json.loads(line) for line in open(os.path.join(tmp, c, f"{c}_log.jsonl"))]
        check(f"{c}: loss giảm trong 60 step", recs[-1]["loss"] < recs[0]["loss"],
              f"{recs[0]['loss']:.3f} xuống {recs[-1]['loss']:.3f}")
        want = {"val_jepa_mean", "erank_enc_tok", "erank_pred", "erank_target"} | ({"val_mlm_mean"} if c != "data2vec" else set())
        check(f"{c}: đánh giá có đủ số đo", want <= set(recs[-1]) and ("val_mlm_mean" in recs[-1]) == (c != "data2vec"))
        out = os.path.join(tmp, c + "_resume")
        jepa.train(cfg, data, out, c, log=lambda x: None, stop_at=30)
        st3, _ = jepa.train(cfg, data, out, c, log=lambda x: None)
        check(f"{c}: resume ở step 30 cho kết quả đúng từng bit",
              eq(st["params"], st3["params"]) and eq(st["target"], st3["target"]))


def main():
    """Chạy các kiểm tra, ghi results/checks_data2vec.json."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    a = ap.parse_args()
    tmp = tempfile.mkdtemp(prefix="jepa_d2v_")
    check_jepa.make_mini_cache(a.cache, os.path.join(tmp, "cache"))
    data = jepa.load_data(os.path.join(tmp, "cache"), 128, 20)
    check_counts(data["vocab"])
    check_forward(data)
    check_training(data, tmp)
    shutil.rmtree(tmp)
    with open(os.path.join(ROOT, "results", "checks", "checks_data2vec.json"), "w", encoding="utf-8") as g:
        json.dump(RESULTS, g, ensure_ascii=False, indent=1)
    n_ok = sum(r["ok"] for r in RESULTS)
    print(f"{n_ok}/{len(RESULTS)} kiểm tra đạt")
    sys.exit(0 if n_ok == len(RESULTS) else 1)


if __name__ == "__main__":
    main()
