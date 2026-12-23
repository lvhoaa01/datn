"""Pretrain encoder tiếng Việt nhỏ bằng 3 cấu hình: MLM (BERT gốc), JEPA (I-JEPA gốc) và Hybrid (MLM + JEPA).

Cả 3 dùng chung một encoder (BERT nhỏ của pilot _sleep: 4 khối pre-LN, d 256, 4 head, MLP 1024, RoPE, embedding token
cộng embedding case, đầu ra dùng chung bảng embedding), chung dữ liệu (cùng các batch ở mọi step), chung optimizer.
  mlm     BERT gốc: mỗi câu che đúng round(15% x T) token rời rạc (80% [MASK], 10% token ngẫu nhiên, 10% giữ nguyên),
          encoder thấy [MASK], LM head (dùng chung embedding) đoán token ở các vị trí che; loss cross-entropy.
  jepa    I-JEPA gốc cho văn bản: chọn n_blocks target block, mỗi block block_len token liền nhau, không chồng nhau;
          context = các token còn lại (bỏ hẳn khỏi input, không có [MASK]); context encoder đọc context với RoPE theo
          vị trí gốc; predictor (predictor_embed, các khối Transformer hẹp, predictor_norm, predictor_proj) đọc vector
          context cộng mask token của TỪNG block (mỗi block một chuỗi riêng, như I-JEPA) và đoán vector ở vị trí target;
          target encoder (EMA của context encoder, stop-gradient) đọc đủ câu, đầu ra được layer norm (không tham số)
          rồi mới lấy vị trí target; loss L2 (trung bình bình phương sai khác). Sau mỗi optimizer step:
          target = m * target + (1 - m) * context encoder, m tăng tuyến tính từ ema_start lên ema_end.
  hybrid  kiểu Predict and Reconstruct: một encoder dùng chung, mỗi step chạy cả nhánh mlm và nhánh jepa trên cùng
          batch; loss = cross-entropy + lam * L2.
  data2vec         data2vec cho văn bản: encoder đọc câu có [MASK] che y như cấu hình mlm (cùng vị trí), regression head
                   (Linear d x 2d, GELU, Linear 2d x d) đoán vector ở các vị trí che; target là trung bình đầu ra FFN
                   (trước khi cộng residual) của mọi khối trong target encoder đọc đủ câu, mỗi khối qua layer norm
                   không tham số; không có predictor Transformer, không có loss token.
  hybrid_data2vec  data2vec cộng LM head trên cùng một lượt chạy encoder: loss = cross-entropy + lam * L2.
Tùy chọn --sigreg W (W > 0) áp dụng cho mọi cấu hình có nhánh vector: thay EMA và stop-gradient bằng SIGReg của LeJEPA
(arXiv 2511.08544). Target lấy từ chính encoder đang train đọc đủ câu (gradient đi qua), không có target encoder; loss của
nhánh vector = (1 - W) * L2 + W * SIGReg(target). W = 0.05 là mức bài báo khuyên dùng.
Khác code gốc của data2vec (fairseq): dùng chung learning rate, warmup và EMA với các cấu hình khác; L2 thay smooth L1
(beta 4, tức là bậc hai khi sai khác dưới 4); EMA cả embedding (bản gốc chỉ EMA các khối).
Sau pretrain chỉ giữ encoder (và target encoder) để đánh giá; predictor, regression head và LM head bỏ đi.

Kiểu số: tham số và Adam fp32; nhân ma trận bf16 trên TPU, fp32 trên CPU. Toàn bộ dữ liệu train nằm trên thiết bị,
lấy cửa sổ và che token ngay trên thiết bị (shape cố định, compile một lần). Số ngẫu nhiên của step s lấy từ
fold_in(seed, s), nên mọi cấu hình nhận đúng cùng các hàng dữ liệu và chạy lại từ checkpoint cho kết quả trùng khớp.
File này chỉ đọc train và val của các miền; tập test không được mở ở đây.

Chạy: python jepa.py --config hybrid --cache ../_sleep/cache --out results --steps 300 --run smoke_hybrid
"""
import argparse
import json
import math
import os
import pickle
import time

import jax
import jax.numpy as jnp
import numpy as np

DOMAINS = ("news", "forum", "wiki")
CONFIGS = ("mlm", "jepa", "hybrid", "data2vec", "hybrid_data2vec")
WITH_MLM = ("mlm", "hybrid", "hybrid_data2vec")                  # có LM head và loss token
WITH_VECTOR = ("jepa", "hybrid", "data2vec", "hybrid_data2vec")  # có target encoder và loss vector
WITH_PREDICTOR = ("jepa", "hybrid")                              # nhánh vector theo I-JEPA
WITH_D2V = ("data2vec", "hybrid_data2vec")                       # nhánh vector theo data2vec


def default_cfg():
    """Cấu hình mặc định: encoder và công thức train giống pilot _sleep; predictor và EMA theo I-JEPA.
    target_layers, target_norm: cách tạo vector target (xem target_features); mặc định 1, "layer" là I-JEPA gốc.
    mlm_head: "tied" (chỉ nhân với ma trận token embedding, bản đã chạy 2026-12-21) hoặc "bert" (như LM head của BERT gốc:
    Linear d x d, GELU, LayerNorm, rồi ma trận token embedding dùng chung cộng bias đầu ra).
    sigreg: trọng số W của SIGReg; 0 là tắt (dùng EMA và stop-gradient như I-JEPA, data2vec gốc).
    sigreg_group: "batch" gom mọi token target của batch vào một nhóm; "position" là bản đầu (2026-12-22, lượt A), mỗi vị trí
    che là một nhóm 128 câu, bị lỗi: không phạt khi mọi token trong một câu có cùng vector."""
    return dict(config="hybrid", seed=0, steps=300, batch=128, length=128, d=256, heads=4, layers=4, ff=1024,
                lr=1e-3, wd=0.01, warmup=30, clip=1.0, b1=0.9, b2=0.98, eps=1e-6, mlm_frac=0.15,
                n_blocks=4, block_len=8, pred_d=128, pred_heads=4, pred_layers=2, pred_ff=512,
                ema_start=0.996, ema_end=1.0, lam=1.0, eval_every=100, log_every=50, val_windows=1000,
                eval_chunk=250, rank_tokens=16384, target_layers=1, target_norm="layer", mlm_head="tied", sigreg=0.0, sigreg_group="batch")


# ---------------------------------------------------------------- tham số

def normal(key, shape, sd=0.02):
    """Khởi tạo chuẩn độ lệch sd (kiểu BERT)."""
    return jax.random.normal(key, shape, jnp.float32) * sd


def init_blocks(key, n, d, ff):
    """Tham số n khối Transformer pre-LN xếp chồng theo trục đầu: LayerNorm (nhân 1, cộng 0), ma trận chuẩn 0.02, bias 0."""
    k = jax.random.split(key, 4)
    return dict(ln1_g=jnp.ones((n, d)), ln1_b=jnp.zeros((n, d)),
                qkv_w=normal(k[0], (n, d, 3 * d)), qkv_b=jnp.zeros((n, 3 * d)),
                proj_w=normal(k[1], (n, d, d)), proj_b=jnp.zeros((n, d)),
                ln2_g=jnp.ones((n, d)), ln2_b=jnp.zeros((n, d)),
                ff1_w=normal(k[2], (n, d, ff)), ff1_b=jnp.zeros((n, ff)),
                ff2_w=normal(k[3], (n, ff, d)), ff2_b=jnp.zeros((n, d)))


def init_encoder(key, cfg, vocab):
    """Encoder: embedding token và case, các khối, LayerNorm cuối. Đầu ra MLM dùng chung bảng embedding token."""
    k = jax.random.split(key, 3)
    d = cfg["d"]
    return dict(tok=normal(k[0], (vocab, d)), case=normal(k[1], (4, d)),
                blocks=init_blocks(k[2], cfg["layers"], d, cfg["ff"]),
                lnf_g=jnp.ones(d), lnf_b=jnp.zeros(d))


def init_predictor(key, cfg):
    """Predictor kiểu I-JEPA: predictor_embed (d sang pred_d), mask token, các khối hẹp, predictor_norm, predictor_proj."""
    k = jax.random.split(key, 4)
    d, dp = cfg["d"], cfg["pred_d"]
    return dict(embed_w=normal(k[0], (d, dp)), embed_b=jnp.zeros(dp), mask_token=normal(k[1], (dp,)),
                blocks=init_blocks(k[2], cfg["pred_layers"], dp, cfg["pred_ff"]),
                norm_g=jnp.ones(dp), norm_b=jnp.zeros(dp),
                proj_w=normal(k[3], (dp, d)), proj_b=jnp.zeros(d))


def init_mlm_head(key, cfg, vocab):
    """Phần riêng của LM head kiểu BERT: Linear d x d, LayerNorm, bias đầu ra (ma trận ra token dùng chung embedding)."""
    d = cfg["d"]
    return dict(w=normal(key, (d, d)), b=jnp.zeros(d), ln_g=jnp.ones(d), ln_b=jnp.zeros(d), bias=jnp.zeros(vocab))


def init_regression_head(key, cfg):
    """Regression head của data2vec cho văn bản (head_layers = 2): Linear d x 2d, GELU, Linear 2d x d."""
    d = cfg["d"]
    k1, k2 = jax.random.split(key)
    return dict(w1=normal(k1, (d, 2 * d)), b1=jnp.zeros(2 * d), w2=normal(k2, (2 * d, d)), b2=jnp.zeros(d))


def init_state(cfg, vocab):
    """Trạng thái train ban đầu. Encoder khởi tạo từ cùng một key ở mọi cấu hình; target encoder là bản sao encoder.
    LM head kiểu BERT lấy key riêng (fold_in), nên encoder và predictor vẫn khởi tạo y như trước."""
    k_enc, k_pred = jax.random.split(jax.random.PRNGKey(cfg["seed"]))
    params = {"enc": init_encoder(k_enc, cfg, vocab)}
    if cfg["config"] in WITH_PREDICTOR:
        params["pred"] = init_predictor(k_pred, cfg)
    if cfg["config"] in WITH_D2V:
        params["reg"] = init_regression_head(k_pred, cfg)
    if cfg["config"] in WITH_MLM and cfg["mlm_head"] == "bert":
        params["head"] = init_mlm_head(jax.random.fold_in(jax.random.PRNGKey(cfg["seed"]), 2), cfg, vocab)
    zeros = jax.tree.map(jnp.zeros_like, params)
    use_ema = cfg["config"] in WITH_VECTOR and not cfg["sigreg"]           # SIGReg không cần target encoder
    target = jax.tree.map(jnp.array, params["enc"]) if use_ema else None
    return dict(params=params, m=zeros, v=jax.tree.map(jnp.zeros_like, params), target=target,
                t=jnp.zeros((), jnp.int32))


def count_params(tree):
    """Tổng số phần tử của một cây tham số."""
    return int(sum(x.size for x in jax.tree.leaves(tree)))


def decay_mask(params):
    """True cho tham số có từ 2 chiều trở lên (ma trận, embedding) như pilot; LayerNorm, bias, mask token thì không.
    Các khối xếp chồng có thêm trục đầu, nên ngưỡng là 3 chiều với lá nằm trong 'blocks'."""
    def rule(path, x):
        """Quy tắc cho một lá."""
        in_blocks = any(getattr(k, "key", None) == "blocks" for k in path)
        return x.ndim >= (3 if in_blocks else 2)
    return jax.tree_util.tree_map_with_path(rule, params)


# ---------------------------------------------------------------- model

def layer_norm(x, g=None, b=None, eps=1e-5):
    """LayerNorm theo chiều cuối, tính ở fp32; g và b None nghĩa là không có tham số (như F.layer_norm của I-JEPA)."""
    x32 = x.astype(jnp.float32)
    mu = x32.mean(-1, keepdims=True)
    var = ((x32 - mu) ** 2).mean(-1, keepdims=True)
    y = (x32 - mu) * jax.lax.rsqrt(var + eps)
    if g is not None:
        y = y * g + b
    return y.astype(x.dtype)


def rope(x, pos, heads):
    """Xoay nửa đầu và nửa sau mỗi head theo vị trí (RoPE như pilot): x (B, T, D), pos (B, T) số nguyên."""
    B, T, d = x.shape
    dh = d // heads
    inv = 1.0 / (10000.0 ** (jnp.arange(0, dh, 2, dtype=jnp.float32) / dh))
    ang = pos.astype(jnp.float32)[..., None] * inv                       # (B, T, dh/2)
    cos, sin = jnp.cos(ang)[:, :, None, :], jnp.sin(ang)[:, :, None, :]
    xh = x.reshape(B, T, heads, dh).astype(jnp.float32)
    x1, x2 = xh[..., :dh // 2], xh[..., dh // 2:]
    return jnp.concatenate([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).reshape(B, T, d).astype(x.dtype)


def attention(q, k, v, heads):
    """Attention hai chiều nhiều head, không mask: q, k, v (B, T, D); điểm attention và softmax tính ở fp32."""
    B, T, d = q.shape
    dh = d // heads
    sh = lambda z: z.reshape(B, T, heads, dh)  # noqa: E731
    s = jnp.einsum("bqhd,bkhd->bhqk", sh(q), sh(k), preferred_element_type=jnp.float32) / math.sqrt(dh)
    a = jnp.einsum("bhqk,bkhd->bqhd", jax.nn.softmax(s, -1).astype(q.dtype), sh(v))
    return a.reshape(B, T, d)


def linear(x, w, b, dt):
    """x @ w + b với đầu vào ép về kiểu dt (bf16 trên TPU); kết quả kiểu dt."""
    return x.astype(dt) @ w.astype(dt) + b.astype(dt)


def run_blocks(blocks, x, pos, heads, dt, collect=False):
    """Chạy các khối pre-LN xếp chồng bằng lax.scan: x (B, T, D) fp32 (dòng dư giữ fp32 như autocast của pilot),
    pos (B, T). collect=True: trả thêm đầu ra của từng khối, hình (số khối, B, T, D); collect="ffn": trả thêm đầu ra
    FFN của từng khối trước khi cộng residual (target của data2vec)."""
    def block(x, w):
        """Một khối: attention rồi MLP (GELU chính xác như nn.GELU), mỗi nhánh cộng dư."""
        q, k, v = jnp.split(linear(layer_norm(x, w["ln1_g"], w["ln1_b"]), w["qkv_w"], w["qkv_b"], dt), 3, -1)
        q, k = rope(q, pos, heads), rope(k, pos, heads)
        x = x + linear(attention(q, k, v, heads), w["proj_w"], w["proj_b"], dt).astype(jnp.float32)
        h = jax.nn.gelu(linear(layer_norm(x, w["ln2_g"], w["ln2_b"]), w["ff1_w"], w["ff1_b"], dt), approximate=False)
        f = linear(h, w["ff2_w"], w["ff2_b"], dt).astype(jnp.float32)
        x = x + f
        return x, (f if collect == "ffn" else x if collect else None)
    x, xs = jax.lax.scan(block, x.astype(jnp.float32), blocks)
    return (x, xs) if collect else x


def encode(p, ids, cases, pos, heads, dt):
    """Encoder: ids, cases, pos (B, T) thành vector cuối (B, T, D) sau LayerNorm cuối."""
    x = p["tok"][ids] + p["case"][cases]
    x = run_blocks(p["blocks"], x, pos, heads, dt)
    return layer_norm(x, p["lnf_g"], p["lnf_b"])


def predict(pp, ctx_h, ctx_pos, tgt_pos, heads, dt):
    """Predictor: vector context (B, C, D), vị trí context (B, C), vị trí target (B, K, L) thành vector dự đoán (B, K*L, D).

    Mỗi target block là một chuỗi riêng gồm toàn bộ context cộng L mask token của block đó (như I-JEPA), nên mask token
    của block này không nhìn thấy mask token của block khác."""
    B, C, _ = ctx_h.shape
    K, L = tgt_pos.shape[1], tgt_pos.shape[2]
    z = linear(ctx_h, pp["embed_w"], pp["embed_b"], dt).astype(jnp.float32)         # (B, C, dp)
    dp = z.shape[-1]
    z = jnp.broadcast_to(z[:, None], (B, K, C, dp))
    mt = jnp.broadcast_to(pp["mask_token"], (B, K, L, dp))
    x = jnp.concatenate([z, mt], 2).reshape(B * K, C + L, dp)
    pos = jnp.concatenate([jnp.broadcast_to(ctx_pos[:, None], (B, K, C)), tgt_pos], 2).reshape(B * K, C + L)
    x = run_blocks(pp["blocks"], x, pos, heads, dt)
    x = layer_norm(x[:, C:], pp["norm_g"], pp["norm_b"])
    out = linear(x, pp["proj_w"], pp["proj_b"], dt)                                # (B*K, L, D)
    return out.reshape(B, K * L, -1)


# ---------------------------------------------------------------- che token

def mlm_mask(key, ids, cases, cfg, vocab, mask_id):
    """Che kiểu BERT gốc, giống pilot: đúng round(mlm_frac x T) vị trí mỗi hàng; 80% [MASK], 10% token ngẫu nhiên
    (trong [5, vocab)), 10% giữ nguyên; case ở vị trí che về 0. Trả (input, case, vị trí che, token thật)."""
    B, T = ids.shape
    n = max(1, round(cfg["mlm_frac"] * T))
    k1, k2, k3 = jax.random.split(key, 3)
    pos = jax.lax.top_k(jax.random.uniform(k1, (B, T)), n)[1]
    r = jax.random.uniform(k2, (B, n))
    rnd = jax.random.randint(k3, (B, n), 5, vocab)
    tgt = jnp.take_along_axis(ids, pos, 1)
    new = jnp.where(r < 0.8, mask_id, jnp.where(r < 0.9, rnd, tgt))
    rows = jnp.arange(B)[:, None]
    return ids.at[rows, pos].set(new), cases.at[rows, pos].set(0), pos, tgt


def block_mask(key, B, T, n_blocks, block_len):
    """Chọn n_blocks target block, mỗi block block_len token liền nhau, không chồng nhau, đều trên mọi cách đặt.

    Cách làm (sao và vạch): chọn n_blocks số khác nhau trong {0, ..., T - n_blocks*block_len + n_blocks - 1}, xếp tăng
    dần thành s_j; block j bắt đầu ở s_j + (block_len - 1) * j. Trả (vị trí target (B, K, L), vị trí context (B, C)
    tăng dần), với C = T - K*L."""
    free = T - n_blocks * block_len
    idx = jnp.sort(jnp.argsort(jax.random.uniform(key, (B, free + n_blocks)), 1)[:, :n_blocks], 1)
    starts = idx + (block_len - 1) * jnp.arange(n_blocks)
    tgt_pos = starts[:, :, None] + jnp.arange(block_len)
    is_t = jnp.zeros((B, T), jnp.int32).at[jnp.arange(B)[:, None], tgt_pos.reshape(B, -1)].set(1)
    ctx_pos = jnp.argsort(is_t, 1, stable=True)[:, :free]
    return tgt_pos, ctx_pos


# ---------------------------------------------------------------- loss

def mlm_loss(p, ids, cases, key, cfg, vocab, mask_id, dt):
    """Loss MLM (cross-entropy trung bình trên vị trí che) của BERT gốc. Có p["head"] thì dùng LM head kiểu BERT."""
    hm, _, tgt = masked_hidden(p, ids, cases, key, cfg, vocab, mask_id, dt)
    return token_ce(p, hm, tgt, dt)


def masked_hidden(p, ids, cases, key, cfg, vocab, mask_id, dt):
    """Encoder đọc câu che kiểu BERT; trả (vector ở vị trí che (B, n, D), vị trí che (B, n), token thật (B, n))."""
    inp, c, pos, tgt = mlm_mask(key, ids, cases, cfg, vocab, mask_id)
    T = ids.shape[1]
    h = encode(p["enc"], inp, c, jnp.broadcast_to(jnp.arange(T), ids.shape), cfg["heads"], dt)
    return jnp.take_along_axis(h, pos[..., None], 1), pos, tgt


def token_ce(p, hm, tgt, dt):
    """LM head trên vector hm (B, n, D) rồi cross-entropy trung bình với token thật tgt (B, n)."""
    if "head" in p:
        hd = p["head"]
        hm = jax.nn.gelu(linear(hm, hd["w"], hd["b"], dt).astype(jnp.float32), approximate=False)
        hm = layer_norm(hm, hd["ln_g"], hd["ln_b"])
    logits = jnp.einsum("bnd,vd->bnv", hm.astype(dt), p["enc"]["tok"].astype(dt), preferred_element_type=jnp.float32)
    if "head" in p:
        logits = logits + p["head"]["bias"]
    return -jnp.mean(jnp.take_along_axis(jax.nn.log_softmax(logits, -1), tgt[..., None], -1))


def instance_norm(x, eps=1e-5):
    """Chuẩn hóa từng chiều theo các token của cùng một câu (trục 1), không tham số, fp32: x (B, T, D).
    Khác layer_norm (chuẩn hóa từng token theo các chiều): sau instance_norm mỗi chiều có trung bình 0, phương sai 1
    trên các token của câu, nên khác biệt nhỏ giữa các token được phóng to (như target của data2vec cho tiếng nói)."""
    x32 = x.astype(jnp.float32)
    mu = x32.mean(1, keepdims=True)
    var = ((x32 - mu) ** 2).mean(1, keepdims=True)
    return (x32 - mu) * jax.lax.rsqrt(var + eps)


def target_features(target, ids, cases, cfg, dt):
    """Vector target ở mọi vị trí (B, T, D) từ target encoder đọc đủ câu.
    target_layers = 1: đầu ra encoder (sau LayerNorm cuối) rồi chuẩn hóa; đúng I-JEPA gốc khi target_norm = "layer".
    target_layers = K > 1: lấy K layer cuối (layer cuối là đầu ra encoder sau LayerNorm cuối, các layer trước là dòng dư
    sau khối), chuẩn hóa từng layer rồi lấy trung bình (kiểu data2vec).
    target_norm: "layer" (layer norm không tham số, theo từng token) hoặc "instance" (instance_norm, theo từng chiều)."""
    B, T = ids.shape
    pos = jnp.broadcast_to(jnp.arange(T), ids.shape)
    norm = {"layer": layer_norm, "instance": instance_norm}[cfg["target_norm"]]
    if cfg["target_layers"] == 1:
        return norm(encode(target, ids, cases, pos, cfg["heads"], dt)).astype(jnp.float32)
    x = target["tok"][ids] + target["case"][cases]
    last, xs = run_blocks(target["blocks"], x, pos, cfg["heads"], dt, collect=True)
    layers = jnp.concatenate([xs[:-1], layer_norm(last, target["lnf_g"], target["lnf_b"])[None]], 0)
    k = cfg["target_layers"]
    return jnp.mean(jnp.stack([norm(h).astype(jnp.float32) for h in layers[-k:]]), 0)


def sigreg_loss(y, key, slices=256, knots=17, t_max=3.0):
    """SIGReg theo code mẫu của tác giả LeJEPA (MINIMAL.md, 256 hướng, 17 mốc trên [0, 3]), fp32.
    y (N, nhóm, D): N vector mỗi nhóm; thống kê tính theo từng nhóm và từng hướng ngẫu nhiên rồi lấy trung bình."""
    t = jnp.linspace(0.0, t_max, knots)
    step = t_max / (knots - 1)
    phi = jnp.exp(-t ** 2 / 2)
    w = jnp.full(knots, 2 * step).at[jnp.array([0, knots - 1])].set(step) * phi
    a = jax.random.normal(key, (y.shape[-1], slices), jnp.float32)
    a = a / jnp.linalg.norm(a, axis=0, keepdims=True)
    x = (y.astype(jnp.float32) @ a)[..., None] * t                       # (B, n, số hướng, số mốc)
    err = (jnp.cos(x).mean(0) - phi) ** 2 + jnp.sin(x).mean(0) ** 2
    return jnp.mean(err @ w) * y.shape[0]


def vector_loss(pred, y, key, cfg):
    """Loss nhánh vector: trả (loss dùng để train, L2). Không có SIGReg thì hai số bằng nhau."""
    l2 = jnp.mean((pred - y) ** 2)
    if not cfg["sigreg"]:
        return l2, l2
    if cfg["sigreg_group"] == "batch":
        y = y.reshape(-1, 1, y.shape[-1])
    return (1 - cfg["sigreg"]) * l2 + cfg["sigreg"] * sigreg_loss(y, jax.random.fold_in(key, 7)), l2


def jepa_targets(target, ids, cases, tgt_pos, cfg, dt):
    """Vector target: target_features (target encoder đọc đủ câu, chuẩn hóa), lấy vị trí target; stop-gradient, trừ khi
    dùng SIGReg (target là chính encoder đang train, gradient đi qua)."""
    B, T = ids.shape
    h = target_features(target, ids, cases, cfg, dt)
    y = jnp.take_along_axis(h, tgt_pos.reshape(B, -1)[..., None], 1).astype(jnp.float32)
    return y if cfg["sigreg"] else jax.lax.stop_gradient(y)


def jepa_forward(p, target, ids, cases, key, cfg, dt):
    """Nhánh JEPA: trả (vector dự đoán, vector target), cùng hình (B, K*L, D), fp32."""
    B, T = ids.shape
    tgt_pos, ctx_pos = block_mask(key, B, T, cfg["n_blocks"], cfg["block_len"])
    ctx_h = encode(p["enc"], jnp.take_along_axis(ids, ctx_pos, 1), jnp.take_along_axis(cases, ctx_pos, 1), ctx_pos,
                   cfg["heads"], dt)
    pred = predict(p["pred"], ctx_h, ctx_pos, tgt_pos, cfg["pred_heads"], dt).astype(jnp.float32)
    return pred, jepa_targets(p["enc"] if cfg["sigreg"] else target, ids, cases, tgt_pos, cfg, dt)


def data2vec_targets(target, ids, cases, pos, cfg, dt):
    """Target của data2vec ở vị trí pos (B, n): target encoder đọc đủ câu, lấy đầu ra FFN trước residual của mọi khối,
    layer norm không tham số từng khối, trung bình các khối; stop-gradient. Trả (B, n, D) fp32.
    Khi dùng SIGReg: không stop-gradient, và layer norm thêm một lần sau khi lấy trung bình (tùy chọn layer_norm_targets
    có sẵn trong code gốc), vì trung bình của 4 vector đã chuẩn hóa có phương sai nhỏ hơn 1 còn SIGReg cần phương sai 1."""
    x = target["tok"][ids] + target["case"][cases]
    p_all = jnp.broadcast_to(jnp.arange(ids.shape[1]), ids.shape)
    ffn = run_blocks(target["blocks"], x, p_all, cfg["heads"], dt, collect="ffn")[1]
    y = layer_norm(ffn).mean(0)
    if cfg["sigreg"]:
        return jnp.take_along_axis(layer_norm(y), pos[..., None], 1)
    return jax.lax.stop_gradient(jnp.take_along_axis(y, pos[..., None], 1))


def data2vec_forward(p, target, ids, cases, key, cfg, vocab, mask_id, dt):
    """Nhánh data2vec: trả (vector dự đoán, vector target, vector encoder ở vị trí che, token thật)."""
    hm, pos, tgt = masked_hidden(p, ids, cases, key, cfg, vocab, mask_id, dt)
    r = p["reg"]
    z = jax.nn.gelu(linear(hm, r["w1"], r["b1"], dt), approximate=False)
    pred = linear(z, r["w2"], r["b2"], dt).astype(jnp.float32)
    return pred, data2vec_targets(p["enc"] if cfg["sigreg"] else target, ids, cases, pos, cfg, dt), hm, tgt


def total_loss(p, target, ids, cases, keys, cfg, vocab, mask_id, dt):
    """Loss của cấu hình: trả (loss tổng, (loss MLM, loss vector)); phần không có thì bằng 0. Loss vector của JEPA và
    data2vec cùng là trung bình bình phương sai khác; ở hybrid_data2vec hai loss dùng chung một lượt chạy encoder.
    Có SIGReg thì loss tổng dùng vector_loss, còn "loss vector" trả về vẫn chỉ là L2 để so được giữa các cấu hình."""
    zero = jnp.zeros((), jnp.float32)
    if cfg["config"] in WITH_D2V:
        pred, y, hm, tgt = data2vec_forward(p, target, ids, cases, keys[0], cfg, vocab, mask_id, dt)
        obj, l_vec = vector_loss(pred, y, keys[0], cfg)
        if cfg["config"] == "data2vec":
            return obj, (zero, l_vec)
        l_mlm = token_ce(p, hm, tgt, dt)
        return l_mlm + cfg["lam"] * obj, (l_mlm, l_vec)
    l_mlm = mlm_loss(p, ids, cases, keys[0], cfg, vocab, mask_id, dt) if cfg["config"] in WITH_MLM else zero
    if cfg["config"] in WITH_PREDICTOR:
        pred, tgt = jepa_forward(p, target, ids, cases, keys[1], cfg, dt)
        obj, l_jepa = vector_loss(pred, tgt, keys[1], cfg)
    else:
        obj = l_jepa = zero
    lam = cfg["lam"] if cfg["config"] == "hybrid" else 1.0
    return l_mlm + lam * obj, (l_mlm, l_jepa)


# ---------------------------------------------------------------- dữ liệu và step

def step_keys(seed, s):
    """Ba key của step s (dữ liệu, che MLM, che JEPA), giống nhau ở mọi cấu hình."""
    base = jax.random.fold_in(jax.random.PRNGKey(seed + 1), s)
    return jax.random.fold_in(base, 0), jax.random.fold_in(base, 1), jax.random.fold_in(base, 2)


def sample_batch(key, data_ids, data_cases, offsets, sizes, B, T):
    """B cửa sổ T token: mỗi hàng bốc một miền đều nhau, rồi một vị trí bắt đầu ngẫu nhiên trong train của miền đó."""
    k1, k2 = jax.random.split(key)
    dom = jax.random.randint(k1, (B,), 0, offsets.shape[0])
    start = offsets[dom] + jax.random.randint(k2, (B,), 0, sizes[dom] - T)
    idx = start[:, None] + jnp.arange(T)
    return data_ids[idx].astype(jnp.int32), data_cases[idx].astype(jnp.int32)


def schedules(s, cfg):
    """Learning rate (warmup tuyến tính rồi giảm tuyến tính về 0, như pilot) và momentum EMA (tăng tuyến tính) ở step s."""
    sf = s.astype(jnp.float32)
    lr = cfg["lr"] * jnp.minimum(1.0, (sf + 1) / cfg["warmup"]) * jnp.maximum(0.0, 1 - sf / cfg["steps"])
    mom = cfg["ema_start"] + (cfg["ema_end"] - cfg["ema_start"]) * sf / cfg["steps"]
    return lr, mom


def ema_update(target, enc, mom):
    """target = mom * target + (1 - mom) * encoder (công thức I-JEPA)."""
    return jax.tree.map(lambda a, b: a * mom + (1.0 - mom) * b, target, enc)


def make_train_step(cfg, vocab, mask_id, dt):
    """Một step: lấy batch, tính loss và gradient, cắt chuẩn gradient, AdamW (weight decay tách rời), rồi EMA."""
    def step(state, s, data_ids, data_cases, offsets, sizes):
        """Trả trạng thái mới và (loss tổng, loss MLM, loss JEPA, chuẩn gradient)."""
        k_data, k_mlm, k_jepa = step_keys(cfg["seed"], s)
        ids, cases = sample_batch(k_data, data_ids, data_cases, offsets, sizes, cfg["batch"], cfg["length"])
        p, target = state["params"], state["target"]
        (loss, (l_mlm, l_jepa)), g = jax.value_and_grad(total_loss, has_aux=True)(
            p, target, ids, cases, (k_mlm, k_jepa), cfg, vocab, mask_id, dt)
        gn = jnp.sqrt(sum(jnp.sum(x.astype(jnp.float32) ** 2) for x in jax.tree.leaves(g)))
        g = jax.tree.map(lambda x: x * jnp.minimum(1.0, cfg["clip"] / (gn + 1e-6)), g)
        lr, mom = schedules(s, cfg)
        t = state["t"] + 1
        b1, b2 = cfg["b1"], cfg["b2"]
        m = jax.tree.map(lambda a, x: b1 * a + (1 - b1) * x, state["m"], g)
        v = jax.tree.map(lambda a, x: b2 * a + (1 - b2) * x * x, state["v"], g)
        c1, c2 = 1 - b1 ** t.astype(jnp.float32), 1 - b2 ** t.astype(jnp.float32)
        p = jax.tree.map(lambda w, a, b, dm: w - lr * ((a / c1) / (jnp.sqrt(b / c2) + cfg["eps"]) + (cfg["wd"] * w if dm else 0.0)),
                         p, m, v, decay_mask(p))
        new_target = ema_update(target, p["enc"], mom) if target is not None else None
        return dict(params=p, m=m, v=v, target=new_target, t=t), (loss, l_mlm, l_jepa, gn)
    return jax.jit(step, donate_argnums=(0,))


# ---------------------------------------------------------------- đánh giá

def effective_rank(cov):
    """Effective rank: exp(entropy) của các trị riêng chuẩn hóa của ma trận hiệp phương sai (RankMe, JEPA Paradox)."""
    lam = np.clip(np.linalg.eigvalsh(cov.astype(np.float64)), 0, None)
    p = lam / lam.sum()
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def cov_of(x):
    """Ma trận hiệp phương sai (đã trừ trung bình) của các hàng x (N, D)."""
    x = x.astype(np.float64)
    x = x - x.mean(0, keepdims=True)
    return x.T @ x / max(1, x.shape[0] - 1)


def mean_cosine(x):
    """Cosine trung bình giữa mọi cặp hàng khác nhau của x (N, D)."""
    u = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)
    s = u.sum(0)
    n = u.shape[0]
    return float((s @ s - n) / (n * (n - 1)))


class Evaluator:
    """Đánh giá trên val cố định (val_windows cửa sổ trải đều mỗi miền; mask cố định cho mọi cấu hình và mọi lần)."""

    def __init__(self, val, cfg, vocab, mask_id, dt):
        """val: dict miền -> (ids, cases) kiểu int32 (N, T)."""
        self.val, self.cfg, self.dt = val, cfg, dt
        T = cfg["length"]
        self.mlm_fn = jax.jit(lambda p, ids, cases, key: mlm_loss(p, ids, cases, key, cfg, vocab, mask_id, dt))
        self.d2v = cfg["config"] in WITH_D2V       # nhánh vector dùng mask của MLM (key 0) thay vì target block (key 1)
        self.vec_fn = jax.jit(lambda p, tg, ids, cases, key: data2vec_forward(
            p, tg, ids, cases, key, cfg, vocab, mask_id, dt)[:2] if self.d2v else jepa_forward(p, tg, ids, cases, key, cfg, dt))
        self.enc_fn = jax.jit(lambda e, ids, cases: encode(e, ids, cases, jnp.broadcast_to(jnp.arange(T), ids.shape),
                                                           cfg["heads"], dt).astype(jnp.float32))

    def chunks(self, dom):
        """Các khúc (chỉ số khúc, ids, cases) của val một miền."""
        ids, cases = self.val[dom]
        n = self.cfg["eval_chunk"]
        for i in range(0, ids.shape[0], n):
            yield i // n, jnp.asarray(ids[i:i + n]), jnp.asarray(cases[i:i + n])

    def __call__(self, state):
        """Trả dict số đo: loss MLM và JEPA theo miền, effective rank và cosine trung bình của các loại vector."""
        cfg, p, tg = self.cfg, state["params"], state["target"]
        tg = p["enc"] if tg is None else tg                      # SIGReg: target là chính encoder
        out, sent, tok, preds, tgts, tsent = {}, [], [], [], [], []
        rng = np.random.default_rng(0)
        for di, dom in enumerate(DOMAINS):
            lm, lj = [], []
            for ci, ids, cases in self.chunks(dom):
                key = jax.random.fold_in(jax.random.PRNGKey(1234 + di), ci)
                if cfg["config"] in WITH_MLM:
                    lm.append(float(self.mlm_fn(p, ids, cases, jax.random.fold_in(key, 0))))
                if cfg["config"] in WITH_VECTOR:
                    pr, tt = self.vec_fn(p, tg, ids, cases, jax.random.fold_in(key, 0 if self.d2v else 1))
                    pr, tt = np.asarray(pr), np.asarray(tt)
                    lj.append(float(((pr - tt) ** 2).mean()))
                    preds.append(pr.reshape(-1, pr.shape[-1]))
                    tgts.append(tt.reshape(-1, tt.shape[-1]))
                    tsent.append(np.asarray(self.enc_fn(tg, ids, cases)).mean(1))
                h = np.asarray(self.enc_fn(p["enc"], ids, cases))
                sent.append(h.mean(1))
                tok.append(h[:, ::8].reshape(-1, h.shape[-1]))          # 16 vị trí mỗi cửa sổ
            if lm:
                out[f"val_mlm_{dom}"] = float(np.mean(lm))
            if lj:
                out[f"val_jepa_{dom}"] = float(np.mean(lj))
        for name in ("mlm", "jepa"):
            vals = [out[f"val_{name}_{d}"] for d in DOMAINS if f"val_{name}_{d}" in out]
            if vals:
                out[f"val_{name}_mean"] = float(np.mean(vals))

        def pick(rows):
            """Lấy ngẫu nhiên tối đa rank_tokens hàng (cố định theo rng) để tính rank cho nhanh."""
            x = np.concatenate(rows)
            n = min(cfg["rank_tokens"], x.shape[0])
            return x[np.sort(rng.choice(x.shape[0], n, replace=False))]
        sent = np.concatenate(sent)
        out.update(erank_enc_sent=effective_rank(cov_of(sent)), cos_enc_sent=mean_cosine(sent),
                   erank_enc_tok=effective_rank(cov_of(pick(tok))))
        if preds:
            tsent = np.concatenate(tsent)
            out.update(erank_pred=effective_rank(cov_of(pick(preds))), erank_target=effective_rank(cov_of(pick(tgts))),
                       erank_target_enc_sent=effective_rank(cov_of(tsent)), cos_target_enc_sent=mean_cosine(tsent))
        return out


# ---------------------------------------------------------------- vào ra

def load_data(cache, length, val_windows):
    """Đọc train và val của 3 miền (không đọc test). Train nối 3 miền thành một mảng, kèm vị trí bắt đầu và độ dài
    từng miền; val: val_windows cửa sổ trải đều mỗi miền (giống pilot)."""
    meta = json.load(open(os.path.join(cache, "meta.json"), encoding="utf-8"))
    ids, cases, sizes, val = [], [], [], {}
    for dom in DOMAINS:
        a = np.load(os.path.join(cache, f"{dom}_train_ids.npy"))
        ids.append(a)
        cases.append(np.load(os.path.join(cache, f"{dom}_train_cases.npy")))
        sizes.append(len(a))
        v_ids = np.load(os.path.join(cache, f"{dom}_val_ids.npy"))
        v_cases = np.load(os.path.join(cache, f"{dom}_val_cases.npy"))
        starts = np.linspace(0, len(v_ids) - length, val_windows).astype(np.int64)
        idx = starts[:, None] + np.arange(length)
        val[dom] = (v_ids[idx].astype(np.int32), v_cases[idx].astype(np.int32))
    offsets = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int32)
    return dict(vocab=meta["vocab_size"], mask_id=meta["specials"]["[MASK]"], ids=np.concatenate(ids),
                cases=np.concatenate(cases), offsets=offsets, sizes=np.array(sizes, np.int32), val=val)


def save_pickle(path, obj):
    """Ghi pickle an toàn: ghi ra tệp tạm rồi đổi tên."""
    with open(path + ".tmp", "wb") as g:
        pickle.dump(obj, g)
    os.replace(path + ".tmp", path)


def dtype_for_device():
    """bf16 trên TPU và GPU từ Ampere, fp32 trên CPU (để kiểm tra tất định). Biến môi trường DT ép kiểu."""
    if os.environ.get("DT"):
        return jnp.dtype(os.environ["DT"]).type
    dev = jax.devices()[0]
    if dev.platform == "tpu":
        return jnp.bfloat16
    if dev.platform == "gpu" and float(getattr(dev, "compute_capability", "0") or 0) >= 8.0:
        return jnp.bfloat16
    return jnp.float32


def peak_memory_mb():
    """Bộ nhớ thiết bị cao nhất đã dùng (MB), nếu thiết bị cho biết."""
    try:
        st = jax.devices()[0].memory_stats() or {}
        return round(st.get("peak_bytes_in_use", 0) / 2 ** 20, 1)
    except Exception:  # noqa: BLE001  (CPU không có memory_stats)
        return None


def train(cfg, data, out_dir, run, log=print, save_ckpt=True, save_final=False, stop_at=None):
    """Train một cấu hình; ghi <run>_log.jsonl, <run>_summary.json, checkpoint ở mỗi lần đánh giá (tự resume).
    stop_at: dừng ngay sau step này (giả lập mất phiên, chỉ dùng khi kiểm tra resume)."""
    os.makedirs(out_dir, exist_ok=True)
    dt = dtype_for_device()
    vocab, mask_id = data["vocab"], data["mask_id"]
    ckpt = os.path.join(out_dir, f"{run}_ckpt.pkl")
    log_path = os.path.join(out_dir, f"{run}_log.jsonl")
    state, start = init_state(cfg, vocab), 0
    n_enc = count_params(state["params"]["enc"])
    n_train = count_params(state["params"])
    if save_ckpt and os.path.exists(ckpt):
        saved = pickle.load(open(ckpt, "rb"))
        assert saved["cfg"] == cfg, "cfg khác với checkpoint"
        state, start = jax.tree.map(jnp.asarray, saved["state"]), saved["step"]
        log(f"resume từ step {start}")
    elif os.path.exists(log_path):
        os.remove(log_path)
    dev = dict(ids=jnp.asarray(data["ids"]), cases=jnp.asarray(data["cases"]),
               offsets=jnp.asarray(data["offsets"]), sizes=jnp.asarray(data["sizes"]))
    step_fn = make_train_step(cfg, vocab, mask_id, dt)
    evaluator = Evaluator(data["val"], cfg, vocab, mask_id, dt)
    log(f"{run}: config {cfg['config']}, thiết bị {jax.devices()[0].platform}, kiểu {jnp.dtype(dt).name}, "
        f"tham số encoder {n_enc:,}, tham số được train {n_train:,}")
    pending, t_train, n_timed, n_mark, t_mark, compile_s = [], 0.0, 0, 0, None, None
    for s in range(start, cfg["steps"]):
        t0 = time.time()
        state, metrics = step_fn(state, jnp.asarray(s, jnp.int32), dev["ids"], dev["cases"], dev["offsets"], dev["sizes"])
        pending.append(metrics)
        if compile_s is None:                      # step đầu gồm cả thời gian compile: không tính vào tốc độ
            jax.block_until_ready(metrics)
            compile_s = time.time() - t0
            t_mark = time.time()
        else:
            n_mark += 1
        last = s + 1 == cfg["steps"]
        if (s + 1) % cfg["log_every"] == 0 or last or (s + 1) % cfg["eval_every"] == 0:
            vals = np.asarray(jax.device_get(pending))
            elapsed = time.time() - t_mark
            t_train += elapsed
            n_timed += n_mark
            lr, mom = schedules(jnp.asarray(s), cfg)
            rec = dict(step=s + 1, loss=float(vals[:, 0].mean()), loss_mlm=float(vals[:, 1].mean()),
                       loss_jepa=float(vals[:, 2].mean()), grad_norm=float(vals[:, 3].mean()), lr=float(lr),
                       momentum=float(mom), ms_per_step=round(1000 * elapsed / max(1, n_mark), 2))
            pending, n_mark = [], 0
            if (s + 1) % cfg["eval_every"] == 0 or last:
                te = time.time()
                rec.update(evaluator(state))
                rec["eval_seconds"] = round(time.time() - te, 1)
                if save_ckpt and not last:
                    save_pickle(ckpt, dict(cfg=cfg, step=s + 1, state=jax.device_get(state)))
            with open(log_path, "a") as g:
                g.write(json.dumps(rec) + "\n")
            log(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()))
            t_mark = time.time()
        if stop_at is not None and s + 1 == stop_at:
            return state, None
    summary = dict(run=run, cfg=cfg, params_encoder=n_enc, params_trained=n_train, compile_seconds=round(compile_s or 0, 1),
                   ms_per_step_train=round(1000 * t_train / max(1, n_timed), 2),
                   tokens_per_second=round(cfg["batch"] * cfg["length"] * n_timed / max(1e-9, t_train)),
                   peak_memory_mb=peak_memory_mb(), device=jax.devices()[0].device_kind, jax_version=jax.__version__)
    with open(os.path.join(out_dir, f"{run}_summary.json"), "w") as g:
        json.dump(summary, g, indent=1)
    if save_final:
        save_pickle(os.path.join(out_dir, f"{run}_final.pkl"),           # chỉ tham số và target encoder, không có Adam
                    dict(cfg=cfg, step=cfg["steps"], params=jax.device_get(state["params"]),
                         target=jax.device_get(state["target"])))
    if save_ckpt and os.path.exists(ckpt):
        os.remove(ckpt)
    log(json.dumps(summary))
    return state, summary


def main():
    """Đọc tham số dòng lệnh, nạp dữ liệu, train một cấu hình."""
    ap = argparse.ArgumentParser()
    cfg = default_cfg()
    for k, v in cfg.items():
        ap.add_argument(f"--{k.replace('_', '-')}", type=type(v), default=v)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--run", default=None)
    ap.add_argument("--no-ckpt", action="store_true")
    ap.add_argument("--save-final", action="store_true")
    a = vars(ap.parse_args())
    cfg = {k: a[k] for k in cfg}
    assert cfg["config"] in CONFIGS, cfg["config"]
    assert cfg["target_norm"] in ("layer", "instance") and 1 <= cfg["target_layers"] <= cfg["layers"], cfg
    assert cfg["mlm_head"] in ("tied", "bert"), cfg["mlm_head"]
    assert 0 <= cfg["sigreg"] < 1 and (not cfg["sigreg"] or cfg["config"] in WITH_VECTOR), cfg["sigreg"]
    assert cfg["sigreg_group"] in ("batch", "position"), cfg["sigreg_group"]
    run = a["run"] or f"{cfg['config']}_s{cfg['seed']}"
    t0 = time.time()
    data = load_data(a["cache"], cfg["length"], cfg["val_windows"])
    print(f"dữ liệu: {len(data['ids']):,} token train, {time.time() - t0:.1f} s", flush=True)
    train(cfg, data, a["out"], run, log=lambda x: print(x, flush=True), save_ckpt=not a["no_ckpt"],
          save_final=a["save_final"])


if __name__ == "__main__":
    main()
