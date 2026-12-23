"""Vector token có chứa thông tin của chính token đó không: (1) thay token ở vị trí i, vector ở i đổi bao nhiêu so với hai vector bất kỳ;
(2) phần phương sai giải thích được bằng danh tính token, trừ mức ngẫu nhiên (xáo nhãn)."""
import os, sys, pickle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jax, jax.numpy as jnp, numpy as np, jepa
J = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/"
rng = np.random.default_rng(0); ids, cases = [], []
for dom in jepa.DOMAINS:
    a = np.load(f"{J}data/pretrain_cache/{dom}_val_ids.npy", mmap_mode="r"); c = np.load(f"{J}data/pretrain_cache/{dom}_val_cases.npy", mmap_mode="r")
    st = np.linspace(0, len(a) - 128, 86).astype(int)
    ids += [a[s:s+128] for s in st]; cases += [c[s:s+128] for s in st]
ids, cases = np.stack(ids)[:256].astype(np.int32), np.stack(cases)[:256].astype(np.int32)
B = len(ids); col = rng.integers(8, 120, B); rows = np.arange(B)
other = ids.copy(); other[rows, col] = ids[(rows + 7) % B, (col * 3) % 128]
diff = other[rows, col] != ids[rows, col]
pos = jnp.broadcast_to(jnp.arange(128), ids.shape)
enc = jax.jit(lambda e, i: jepa.encode(e, i, jnp.asarray(cases), pos, 4, jnp.float32))
def explained(h, lab):
    """Tỉ lệ phương sai của h (N, D) giải thích bằng nhãn lab."""
    u, inv, n = np.unique(lab, return_inverse=True, return_counts=True)
    s = np.zeros((len(u), h.shape[1])); np.add.at(s, inv, h); mu = s / n[:, None]
    return float((n[:, None] * (mu - h.mean(0)) ** 2).sum() / ((h - h.mean(0)) ** 2).sum())
RUNS = [("results/main/main_jepa_s0"), "results/round3/jepa_all3_s0", "results/round3/jepa_sigreg_s0", "results/round3/jepa_sigreg_batch_s0", "results/round3/data2vec_sigreg_batch_s0", "results/round2/data2vec_s0", "results/round2/mlm_bert_s0"]
keep = np.isin(ids.reshape(-1), np.unique(ids, return_counts=True)[0][np.unique(ids, return_counts=True)[1] >= 10]); lab = ids.reshape(-1)[keep]
for f in RUNS:
    z = pickle.load(open(J + f + "_final.pkl", "rb")); e = jax.tree.map(jnp.asarray, z["params"]["enc"])
    h, g = np.asarray(enc(e, jnp.asarray(ids))), np.asarray(enc(e, jnp.asarray(other)))
    var = ((h - h.mean((0, 1))) ** 2).sum(-1).mean()
    ch = ((h[rows, col] - g[rows, col]) ** 2).sum(-1)[diff].mean() / (2 * var)
    x = h.reshape(-1, 256)[keep]
    print(f"{f.split('/')[1]:26s} thay token tại chỗ: vector đổi {ch:.3f} | danh tính token giải thích {explained(x, lab):.3f} (xáo nhãn {explained(x, rng.permutation(lab)):.3f})", flush=True)
