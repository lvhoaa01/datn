"""Kiểm tra hai cách tạo target mới của jepa.py trên CPU (target_layers, target_norm), cộng kiểm tra cũ vẫn đúng:
mặc định cho đúng target I-JEPA cũ từng bit; trung bình K layer khớp cách tính tay; instance norm đúng định nghĩa và
đúng ví dụ số; stop-gradient vẫn giữ; train tí hon loss giảm, chạy lại và resume đúng từng bit. Ghi
results/checks_targets.json.

Chạy: JAX_PLATFORMS=cpu uv run --no-project --with "jax==0.11.2" --with numpy python -I tests/check_targets.py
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


def tiny(config="jepa", **kw):
    """Cấu hình tí hon của check_jepa, 4 layer để trung bình nhiều layer có ý nghĩa."""
    cfg = check_jepa.tiny_cfg(config)
    cfg.update(layers=4, **kw)
    return cfg


def perturbed_target(st):
    """Target encoder lệch khỏi encoder một chút (để kiểm tra gradient có ý nghĩa)."""
    return jax.tree.map(lambda x: x + 0.01 * jax.random.normal(jax.random.PRNGKey(9), x.shape), st["target"])


def check_definitions(data):
    """Mặc định khớp công thức cũ; trung bình K layer khớp tính tay; instance norm đúng định nghĩa và ví dụ số."""
    dt = jnp.float32
    cfg = tiny()
    st = jepa.init_state(cfg, data["vocab"])
    tg = perturbed_target(st)
    ids, cases = check_jepa.batch_from(data, cfg)
    B, T = ids.shape
    pos = jnp.broadcast_to(jnp.arange(T), ids.shape)

    old = jepa.layer_norm(jepa.encode(tg, ids, cases, pos, cfg["heads"], dt))
    new = jepa.target_features(tg, ids, cases, cfg, dt)
    check("mặc định (1 layer, layer norm) cho đúng target I-JEPA cũ từng bit", np.array_equal(np.asarray(old), np.asarray(new)))

    x = tg["tok"][ids] + tg["case"][cases]
    plain = jepa.run_blocks(tg["blocks"], x, pos, cfg["heads"], dt)
    last, xs = jepa.run_blocks(tg["blocks"], x, pos, cfg["heads"], dt, collect=True)
    check("run_blocks gom đầu ra từng khối mà không đổi kết quả cuối", np.array_equal(np.asarray(plain), np.asarray(last))
          and np.array_equal(np.asarray(xs[-1]), np.asarray(last)) and xs.shape == (4, B, T, cfg["d"]), xs.shape)

    # tính tay: chạy từng khối một, layer cuối qua LayerNorm cuối, mỗi layer layer norm không tham số, trung bình
    h, outs = x.astype(jnp.float32), []
    for i in range(4):
        h = jepa.run_blocks(jax.tree.map(lambda w: w[i:i + 1], tg["blocks"]), h, pos, cfg["heads"], dt)
        outs.append(h)
    outs[-1] = jepa.layer_norm(outs[-1], tg["lnf_g"], tg["lnf_b"])
    for norm_name, norm in (("layer", jepa.layer_norm), ("instance", jepa.instance_norm)):
        for k in (2, 4):
            hand = np.mean([np.asarray(norm(o)) for o in outs[-k:]], 0)
            got = np.asarray(jepa.target_features(tg, ids, cases, dict(cfg, target_layers=k, target_norm=norm_name), dt))
            check(f"trung bình {k} layer cuối, {norm_name} norm, khớp tính tay", np.abs(hand - got).max() < 1e-5,
                  f"sai khác lớn nhất {np.abs(hand - got).max():.2e}")

    t_in = np.asarray(jepa.target_features(tg, ids, cases, dict(cfg, target_norm="instance"), dt))
    mu, sd = t_in.mean(1), t_in.std(1)
    check("instance norm: mỗi chiều có trung bình 0, độ lệch chuẩn 1 trên các token của câu",
          np.abs(mu).max() < 1e-4 and np.abs(sd - 1).max() < 1e-3,
          f"trung bình lớn nhất {np.abs(mu).max():.1e}, độ lệch chuẩn từ {sd.min():.4f} đến {sd.max():.4f}")
    t_ln = np.asarray(new)
    check("layer norm cũ: mỗi token có trung bình 0, độ lệch chuẩn 1 trên các chiều (khác instance norm)",
          np.abs(t_ln.mean(-1)).max() < 1e-4 and np.abs(t_ln.std(-1) - 1).max() < 1e-3)
    # phương sai của ví dụ là 5e-5, cùng cỡ eps = 1e-5, nên eps làm kết quả nhỏ đi: 0.01 / căn(5e-5 + 1e-5) = 1.291
    x4 = jnp.array([0.50, 0.51, 0.49, 0.50])[None, :, None]
    ex0 = np.asarray(jepa.instance_norm(x4, eps=0.0))[0, :, 0]
    ex = np.asarray(jepa.instance_norm(x4))[0, :, 0]
    check("instance norm ví dụ số: 0.50, 0.51, 0.49, 0.50 thành 0, 1.41, -1.41, 0 (eps = 0) và 0, 1.29, -1.29, 0 (eps 1e-5)",
          np.allclose(ex0, [0, 1.41421, -1.41421, 0], atol=2e-3) and np.allclose(ex, [0, 1.29099, -1.29099, 0], atol=2e-3),
          f"eps 0: {np.round(ex0, 4).tolist()}, eps 1e-5: {np.round(ex, 4).tolist()}")


def check_gradients(data):
    """Với cả hai cách mới: gradient theo target encoder bằng 0, encoder và predictor có gradient."""
    dt = jnp.float32
    for name, kw in (("trung bình 4 layer", dict(target_layers=4)), ("instance norm", dict(target_norm="instance"))):
        cfg = tiny(**kw)
        st = jepa.init_state(cfg, data["vocab"])
        p, tg = st["params"], perturbed_target(st)
        ids, cases = check_jepa.batch_from(data, cfg)
        keys = (jax.random.PRNGKey(11), jax.random.PRNGKey(12))
        f = lambda p_, t_: jepa.total_loss(p_, t_, ids, cases, keys, cfg, data["vocab"], data["mask_id"], dt)[0]  # noqa: E731
        g_t = jax.grad(f, argnums=1)(p, tg)
        g_p = jax.grad(f)(p, tg)
        zero_t = max(float(jnp.abs(x).max()) for x in jax.tree.leaves(g_t))
        enc = max(float(jnp.abs(x).max()) for x in jax.tree.leaves(g_p["enc"]))
        prd = max(float(jnp.abs(x).max()) for x in jax.tree.leaves(g_p["pred"]))
        check(f"{name}: gradient theo target encoder bằng 0, encoder và predictor có gradient",
              zero_t == 0 and enc > 0 and prd > 0, f"target {zero_t}, encoder {enc:.2e}, predictor {prd:.2e}")


def check_training(data, tmp):
    """Mỗi cách mới train 60 step: loss hữu hạn và giảm; chạy lại và resume đúng từng bit (cả target encoder)."""
    for name, kw in (("avg4", dict(target_layers=4)), ("inorm", dict(target_norm="instance"))):
        cfg = tiny(**kw)
        st, _ = jepa.train(cfg, data, os.path.join(tmp, name), name, log=lambda x: None)
        recs = [json.loads(line) for line in open(os.path.join(tmp, name, f"{name}_log.jsonl"))]
        first, last = recs[0]["loss"], recs[-1]["loss"]
        check(f"{name}: loss hữu hạn và giảm trong 60 step", np.isfinite(last) and last < first,
              f"{first:.3f} xuống {last:.3f}; erank_target {recs[-1].get('erank_target', 0):.2f}")
        st2, _ = jepa.train(cfg, data, os.path.join(tmp, name + "_again"), name, log=lambda x: None)
        out3 = os.path.join(tmp, name + "_resume")
        jepa.train(cfg, data, out3, name, log=lambda x: None, stop_at=30)
        st3, _ = jepa.train(cfg, data, out3, name, log=lambda x: None)
        eq = lambda a, b: all(np.array_equal(x, y) for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b)))  # noqa: E731
        check(f"{name}: chạy lại và resume ở step 30 đúng từng bit (cả target encoder)",
              eq(st["params"], st2["params"]) and eq(st["params"], st3["params"]) and eq(st["target"], st3["target"]))


def main():
    """Chạy các kiểm tra, ghi results/checks_targets.json."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    a = ap.parse_args()
    tmp = tempfile.mkdtemp(prefix="jepa_targets_")
    check_jepa.make_mini_cache(a.cache, os.path.join(tmp, "cache"))
    data = jepa.load_data(os.path.join(tmp, "cache"), 128, 20)
    check_definitions(data)
    check_gradients(data)
    check_training(data, tmp)
    shutil.rmtree(tmp)
    with open(os.path.join(ROOT, "results", "checks", "checks_targets.json"), "w", encoding="utf-8") as g:
        json.dump(RESULTS, g, ensure_ascii=False, indent=1)
    n_ok = sum(r["ok"] for r in RESULTS)
    print(f"{n_ok}/{len(RESULTS)} kiểm tra đạt")
    sys.exit(0 if n_ok == len(RESULTS) else 1)


if __name__ == "__main__":
    main()
