"""Kiểm tra LM head kiểu BERT (mlm_head = "bert") của jepa.py trên CPU: mặc định vẫn cho đúng loss cũ từng bit; số tham
số thêm đúng 83.063 ở cỡ thật; encoder và predictor khởi tạo như cũ; loss khớp cách tính tay; head có gradient và
weight decay đúng chỗ; train tí hon MLM và Hybrid loss giảm, chạy lại và resume đúng từng bit. Ghi
results/checks_head.json.

Chạy: JAX_PLATFORMS=cpu uv run --no-project --with "jax==0.11.2" --with numpy python -I tests/check_head.py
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


def check_counts(vocab):
    """Cỡ thật: head kiểu BERT thêm đúng 256 x 256 + 256 + 2 x 256 + vocab tham số; encoder, predictor như cũ."""
    for c in ("mlm", "hybrid"):
        cfg = dict(jepa.default_cfg(), config=c)
        old = jax.eval_shape(lambda: jepa.init_state(cfg, vocab))["params"]
        new = jax.eval_shape(lambda: jepa.init_state(dict(cfg, mlm_head="bert"), vocab))["params"]
        extra = jepa.count_params(new) - jepa.count_params(old)
        want = 256 * 256 + 256 + 2 * 256 + vocab
        check(f"{c}: head kiểu BERT thêm đúng {want:,} tham số", extra == want, f"{extra:,}")
    cfg = check_jepa.tiny_cfg("hybrid")
    a, b = jepa.init_state(cfg, vocab)["params"], jepa.init_state(dict(cfg, mlm_head="bert"), vocab)["params"]
    check("encoder và predictor khởi tạo y như cũ khi thêm head", eq(a["enc"], b["enc"]) and eq(a["pred"], b["pred"]))
    jp = jepa.init_state(dict(check_jepa.tiny_cfg("jepa"), mlm_head="bert"), vocab)["params"]
    check("JEPA không có LM head dù đặt mlm_head = bert", "head" not in jp)
    dm = jepa.decay_mask(b)["head"]
    check("weight decay cho ma trận của head, không cho bias và LayerNorm",
          dm["w"] and not (dm["b"] or dm["bias"] or dm["ln_g"] or dm["ln_b"]))


def check_loss(data):
    """Mặc định khớp công thức cũ từng bit; head kiểu BERT khớp cách tính tay; head có gradient."""
    vocab, mask_id, dt = data["vocab"], data["mask_id"], jnp.float32
    cfg = check_jepa.tiny_cfg("mlm")
    ids, cases = check_jepa.batch_from(data, cfg)
    key = jax.random.PRNGKey(5)
    p = jepa.init_state(cfg, vocab)["params"]
    inp, c, pos, tgt = jepa.mlm_mask(key, ids, cases, cfg, vocab, mask_id)
    T = ids.shape[1]
    h = jepa.encode(p["enc"], inp, c, jnp.broadcast_to(jnp.arange(T), ids.shape), cfg["heads"], dt)
    hm = jnp.take_along_axis(h, pos[..., None], 1)
    old = -jnp.mean(jnp.take_along_axis(jax.nn.log_softmax(hm @ p["enc"]["tok"].T, -1), tgt[..., None], -1))
    got = jepa.mlm_loss(p, ids, cases, key, cfg, vocab, mask_id, dt)
    check("mặc định (tied) cho đúng loss MLM cũ", abs(float(old) - float(got)) < 1e-6, f"{float(old):.6f} và {float(got):.6f}")

    cb = dict(cfg, mlm_head="bert")
    pb = jepa.init_state(cb, vocab)["params"]
    hd = jax.tree.map(lambda x: x + 0.05 * jax.random.normal(jax.random.PRNGKey(3), x.shape), pb["head"])
    pb = dict(pb, head=hd)
    z = jax.nn.gelu(hm @ hd["w"] + hd["b"], approximate=False)
    z = (z - z.mean(-1, keepdims=True)) / jnp.sqrt(z.var(-1, keepdims=True) + 1e-5) * hd["ln_g"] + hd["ln_b"]
    hand = -jnp.mean(jnp.take_along_axis(jax.nn.log_softmax(z @ pb["enc"]["tok"].T + hd["bias"], -1), tgt[..., None], -1))
    got_b = jepa.mlm_loss(pb, ids, cases, key, cb, vocab, mask_id, dt)
    check("head kiểu BERT: loss khớp cách tính tay (Linear, GELU, LayerNorm, embedding dùng chung, bias)",
          abs(float(hand) - float(got_b)) < 1e-5, f"{float(hand):.6f} và {float(got_b):.6f}")
    g = jax.grad(lambda q: jepa.mlm_loss(q, ids, cases, key, cb, vocab, mask_id, dt))(pb)
    gh = {k: float(jnp.abs(v).max()) for k, v in g["head"].items()}
    check("mọi tham số của head đều nhận gradient", all(v > 0 for v in gh.values()), {k: f"{v:.1e}" for k, v in gh.items()})


def check_training(data, tmp):
    """MLM và Hybrid với head kiểu BERT: loss giảm, chạy lại và resume ở step 30 đúng từng bit."""
    for c in ("mlm", "hybrid"):
        cfg = dict(check_jepa.tiny_cfg(c), mlm_head="bert")
        name = f"{c}_bert"
        st, _ = jepa.train(cfg, data, os.path.join(tmp, name), name, log=lambda x: None)
        recs = [json.loads(line) for line in open(os.path.join(tmp, name, f"{name}_log.jsonl"))]
        check(f"{c}, head kiểu BERT: loss giảm trong 60 step", recs[-1]["loss"] < recs[0]["loss"],
              f"{recs[0]['loss']:.3f} xuống {recs[-1]['loss']:.3f}")
        st2, _ = jepa.train(cfg, data, os.path.join(tmp, name + "_again"), name, log=lambda x: None)
        out3 = os.path.join(tmp, name + "_resume")
        jepa.train(cfg, data, out3, name, log=lambda x: None, stop_at=30)
        st3, _ = jepa.train(cfg, data, out3, name, log=lambda x: None)
        same_t = c == "mlm" or eq(st["target"], st3["target"])
        check(f"{c}, head kiểu BERT: chạy lại và resume đúng từng bit",
              eq(st["params"], st2["params"]) and eq(st["params"], st3["params"]) and same_t)


def main():
    """Chạy các kiểm tra, ghi results/checks_head.json."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    a = ap.parse_args()
    tmp = tempfile.mkdtemp(prefix="jepa_head_")
    check_jepa.make_mini_cache(a.cache, os.path.join(tmp, "cache"))
    data = jepa.load_data(os.path.join(tmp, "cache"), 128, 20)
    check_counts(data["vocab"])
    check_loss(data)
    check_training(data, tmp)
    shutil.rmtree(tmp)
    with open(os.path.join(ROOT, "results", "checks", "checks_head.json"), "w", encoding="utf-8") as g:
        json.dump(RESULTS, g, ensure_ascii=False, indent=1)
    n_ok = sum(r["ok"] for r in RESULTS)
    print(f"{n_ok}/{len(RESULTS)} kiểm tra đạt")
    sys.exit(0 if n_ok == len(RESULTS) else 1)


if __name__ == "__main__":
    main()
