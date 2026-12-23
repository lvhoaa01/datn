"""Tỉ lệ phương sai nằm giữa các token trong cùng câu so với tổng phương sai, và SIGReg tính theo hai cách gom nhóm."""
import os, sys, pickle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jax, jax.numpy as jnp, numpy as np, jepa
J = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/"
ids, cases = [], []
for dom in jepa.DOMAINS:
    a = np.load(f"{J}data/pretrain_cache/{dom}_val_ids.npy", mmap_mode="r"); c = np.load(f"{J}data/pretrain_cache/{dom}_val_cases.npy", mmap_mode="r")
    st = np.linspace(0, len(a) - 128, 43).astype(int)
    ids += [a[s:s+128] for s in st]; cases += [c[s:s+128] for s in st]
ids, cases = jnp.asarray(np.stack(ids)[:128].astype(np.int32)), jnp.asarray(np.stack(cases)[:128].astype(np.int32))
pos = jnp.broadcast_to(jnp.arange(128), ids.shape)
for f in ("results/round3/jepa_sigreg_batch_s0", "results/round3/data2vec_sigreg_batch_s0"):
    z = pickle.load(open(J + f + "_final.pkl", "rb")); e = jax.tree.map(jnp.asarray, z["params"]["enc"])
    h = np.asarray(jepa.encode(e, ids, cases, pos, 4, jnp.float32))
    tot = ((h - h.mean((0, 1))) ** 2).sum(-1).mean(); win = ((h - h.mean(1, keepdims=True)) ** 2).sum(-1).mean()
    y = jepa.layer_norm(jnp.asarray(h)); k = jax.random.PRNGKey(0)
    u = h / np.linalg.norm(h, axis=-1, keepdims=True); s = u.sum(1); same = float((((s * s).sum(-1) - 128) / (128 * 127)).mean())
    print(f"{f.split('/')[1]:22s} phần phương sai giữa các token trong câu {win / tot:.3f} | cos giữa token cùng câu {same:.3f} | "
          f"SIGReg theo vị trí (nhóm 128 câu) {float(jepa.sigreg_loss(y[:, ::4], k)):.2f}, theo câu (nhóm 128 token) {float(jepa.sigreg_loss(jnp.swapaxes(y, 0, 1)[:, ::4], k)):.2f}", flush=True)
