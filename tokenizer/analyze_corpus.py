"""Giai đoạn 1: đo các đặc trưng tiếng Việt trên một corpus (VietNews đã tách từ bằng "_", hoặc Wikipedia văn bản thô).

Đo 4 nhóm để đặt giả thuyết cho cách tokenize, mask và mục tiêu pretrain:
  M1 chuẩn hóa: văn bản không ở dạng NFC; vị trí dấu thanh kiểu cũ (hoà, thuý) và kiểu mới (hòa, thúy).
  M2 âm tiết: tỉ lệ token là âm tiết tiếng Việt hợp lệ (kiểm tra âm đầu + vần + âm cuối), số, dấu câu, chữ khác;
     số loại âm tiết và độ phủ của top-N.
  M3 dấu: một dạng không dấu ứng với bao nhiêu dạng có dấu; H(có dấu | không dấu) khi không có ngữ cảnh;
     khôi phục dấu bằng tra bảng (chỉ âm tiết, rồi thêm một âm tiết không dấu mỗi bên), học 80% bài, chấm 20% còn lại.
  M4 liên kết âm tiết: H(âm sau | âm trước) và PMI của cặp liền nhau; với VietNews tách riêng cặp trong từ và qua ranh giới.

Chạy: python tokenizer/analyze_corpus.py --corpus vietnews --src data/vietnews --max-tokens 5000000 --out results/tokenizer
      python tokenizer/analyze_corpus.py --corpus wiki --src data/wiki_vi/20231101.vi --max-tokens 5000000 --out results/tokenizer
"""
import argparse
import glob
import json
import math
import os
import random
import re
import statistics
import unicodedata
from collections import Counter, defaultdict

import pyarrow.parquet as pq

# âm tiết hợp lệ (sau khi bỏ dấu thanh, chữ thường): âm đầu? + nguyên âm (đơn, đôi, ba) + âm cuối?
ONSET = r"(?:ngh|ng|nh|ch|gh|gi|kh|ph|qu|th|tr|[bcdđghklmnprstvx])?"
NUCLEUS = (r"(?:uyê|uyu|uya|uây|uôi|ươi|ươu|iêu|yêu|oai|oay|oeo|oao|"
           r"ia|iê|yê|ua|uô|ưa|ươ|uơ|oa|oă|oe|oo|uê|uy|uâ|ai|ao|au|ay|âu|ây|eo|êu|iu|oi|ôi|ơi|ui|ưi|ưu|"
           r"a|ă|â|e|ê|i|y|o|ô|ơ|u|ư)")
CODA = r"(?:ch|nh|ng|[cmnpt])?"
VN_SYL = re.compile(f"^{ONSET}{NUCLEUS}{CODA}$")
TONE_MARKS = {"\u0300", "\u0301", "\u0303", "\u0309", "\u0323"}     # huyền, sắc, ngã, hỏi, nặng
PIECE = re.compile(r"\d+(?:[.,:/]\d+)*%?|[^\W\d_]+|[^\w\s]|_")
# dấu thanh trên vần oa, oe, uy không có âm cuối: kiểu cũ ở nguyên âm sau, kiểu mới ở nguyên âm trước (trừ sau "q")
OLD_STYLE = re.compile(r"(?<!q)(o[àáảãạ]|o[èéẻẽẹ]|u[ỳýỷỹỵ])$")
NEW_STYLE = re.compile(r"(?<!q)([òóỏõọ]a|[òóỏõọ]e|[ùúủũụ]y)$")


def strip_diacritics(s):
    """Bỏ mọi dấu (thanh và dấu chữ), đ thành d: 'đường' -> 'duong'."""
    s = unicodedata.normalize("NFD", s.replace("đ", "d").replace("Đ", "D"))
    return unicodedata.normalize("NFC", "".join(c for c in s if unicodedata.category(c) != "Mn"))


def to_new_style(s):
    """Đổi vị trí dấu thanh kiểu cũ sang kiểu mới cho vần oa, oe, uy không âm cuối: 'hoá' -> 'hóa', 'thuỷ' -> 'thủy'."""
    if not OLD_STYLE.search(s.lower()):
        return s
    d = unicodedata.normalize("NFD", s)
    tone = next(c for c in d if c in TONE_MARKS)
    base = d.replace(tone, "")
    i = len(base) - 2                                   # nguyên âm đầu của cặp oa, oe, uy ở cuối âm tiết
    return unicodedata.normalize("NFC", base[: i + 1] + tone + base[i + 1:])


ONSETS = ["ngh", "ng", "nh", "ch", "gh", "gi", "kh", "ph", "qu", "th", "tr",
          "b", "c", "d", "đ", "g", "h", "k", "l", "m", "n", "p", "r", "s", "t", "v", "x", ""]
RIME = re.compile(f"^{NUCLEUS}{CODA}$")


def spelling_ok(onset, rime):
    """Luật chính tả c/k, g/gh, ng/ngh: 'ko', 'ngi', 'ghe' kiểu sai bị loại; 'gì' đọc là g + ì vẫn hợp lệ."""
    v = rime[0]
    if onset == "k":
        return v in "ieêy"
    if onset == "c":
        return v not in "ieêy"
    if onset in ("gh", "ngh"):
        return v in "ieê"
    if onset == "g":
        return v not in "eê"
    if onset == "ng":
        return v not in "ieê"
    return True


def is_vn_syllable(s):
    """Đúng nếu s (chữ thường, NFC) có tối đa một dấu thanh, khớp cấu trúc âm đầu + vần + âm cuối và đúng luật chính tả."""
    d = unicodedata.normalize("NFD", s)
    if sum(c in TONE_MARKS for c in d) > 1:
        return False
    base = unicodedata.normalize("NFC", "".join(c for c in d if c not in TONE_MARKS))
    if not VN_SYL.match(base):
        return False
    return any(base.startswith(o) and RIME.match(base[len(o):]) and spelling_ok(o, base[len(o):]) for o in ONSETS)


def token_kind(t, cache={}):
    """Phân loại một mảnh (chữ thường): vn (âm tiết tiếng Việt hợp lệ), num, punct, other (chữ không hợp lệ)."""
    if t not in cache:
        if t[0].isdigit():
            cache[t] = "num"
        elif not t[0].isalpha():
            cache[t] = "punct"
        else:
            cache[t] = "vn" if is_vn_syllable(t) else "other"
    return cache[t]


def cond_entropy(joint, ctx_of):
    """H(X | C) theo bits từ Counter joint[(c, x)]; ctx_of(key) trả c. Ước lượng cắm thẳng (thiên thấp khi dữ liệu thưa)."""
    nc = Counter()
    for k, v in joint.items():
        nc[ctx_of(k)] += v
    n = sum(nc.values())
    return -sum(v / n * math.log2(v / nc[ctx_of(k)]) for k, v in joint.items())


def auc(pos, neg):
    """AUC = xác suất một giá trị lấy ngẫu nhiên từ pos lớn hơn một giá trị từ neg (hòa tính nửa)."""
    allv = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    rank_sum, i = 0.0, 0
    while i < len(allv):
        j = i
        while j < len(allv) and allv[j][0] == allv[i][0]:
            j += 1
        rank_sum += (i + j + 1) / 2 * sum(1 for k in range(i, j) if allv[k][1] == 1)
        i = j
    return (rank_sum - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def load_docs(corpus, src, seed):
    """Đọc toàn bộ bài của corpus rồi xáo theo seed."""
    if corpus == "vietnews":
        files, col = sorted(glob.glob(os.path.join(src, "train_*.parquet"))), "article"
    else:
        files, col = sorted(glob.glob(os.path.join(src, "*.parquet"))), "text"
    docs = []
    for f in files:
        docs += [d for d in pq.read_table(f, columns=[col]).column(col).to_pylist() if d]
    random.Random(seed).shuffle(docs)
    return docs


def to_seq(doc, segmented):
    """Biến một bài thành list (mảnh chữ thường, loại, cùng từ với mảnh trước?). Chỉ VietNews có thông tin cùng từ."""
    seq = []
    for w in unicodedata.normalize("NFC", doc).split():
        parts = w.split("_") if segmented else [w]
        for i, p in enumerate(x for x in parts if x):
            for j, t in enumerate(PIECE.findall(p.lower())):
                seq.append((t, token_kind(t), segmented and i > 0 and j == 0))
    return seq


def main():
    """Đọc mẫu bài đến khi đủ số token, đo M1-M4, ghi results/phase1_<corpus>.json."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", choices=["vietnews", "wiki"], required=True)
    ap.add_argument("--src", required=True)
    ap.add_argument("--max-tokens", type=int, default=5_000_000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    seg = a.corpus == "vietnews"
    all_docs = load_docs(a.corpus, a.src, a.seed)
    docs, seqs, n_tok = [], [], 0
    for d in all_docs:
        s = to_seq(d, seg)
        docs.append(d)
        seqs.append(s)
        n_tok += len(s)
        if n_tok >= a.max_tokens:
            break
    res = {"corpus": a.corpus, "n_docs_total": len(all_docs), "n_docs": len(docs), "n_tokens": n_tok}
    lens = [len(d) for d in docs]
    res["doc_chars_median"] = statistics.median(lens)
    res["docs_short_lt1000_chars_pct"] = round(100 * sum(x < 1000 for x in lens) / len(lens), 2)
    res["docs_species_stub_pct"] = round(100 * sum("là một loài" in d[:300] for d in docs) / len(docs), 2)

    # M1 chuẩn hóa (trên văn bản gốc, trước NFC)
    res["m1_docs_not_nfc_pct"] = round(100 * sum(not unicodedata.is_normalized("NFC", d) for d in docs) / len(docs), 2)
    kinds, vn_count, old, new = Counter(), Counter(), Counter(), Counter()
    other_count = Counter()
    for seq in seqs:
        for t, k, _ in seq:
            kinds[k] += 1
            if k == "vn":
                vn_count[t] += 1
                if OLD_STYLE.search(t):
                    old[t] += 1
                elif NEW_STYLE.search(t):
                    new[t] += 1
            elif k == "other":
                other_count[t] += 1
    res["m1_old_style_tokens"], res["m1_new_style_tokens"] = sum(old.values()), sum(new.values())
    res["m1_old_style_share_pct"] = round(100 * sum(old.values()) / max(1, sum(old.values()) + sum(new.values())), 2)
    res["m1_top_old_style"] = old.most_common(8)
    res["m1_top_new_style"] = new.most_common(8)

    # M2 âm tiết
    res["m2_token_kinds_pct"] = {k: round(100 * v / n_tok, 2) for k, v in sorted(kinds.items())}
    res["m2_top_other"] = other_count.most_common(20)
    res["m2_vn_syllable_types"] = len(vn_count)
    freqs = sorted(vn_count.values(), reverse=True)
    tot, cum, cover = sum(freqs), 0, {}
    for i, f in enumerate(freqs, 1):
        cum += f
        for q in (0.95, 0.99, 0.999):
            if q not in cover and cum >= q * tot:
                cover[q] = i
    res["m2_types_to_cover"] = {str(q): v for q, v in cover.items()}

    # M3 dấu
    bare_of = {s: strip_diacritics(s) for s in vn_count}
    forms = defaultdict(set)
    for s in vn_count:
        forms[bare_of[s]].add(s)
    res["m3_bare_types"] = len(forms)
    res["m3_forms_per_bare_token_weighted"] = round(sum(c * len(forms[bare_of[s]]) for s, c in vn_count.items()) / tot, 2)
    res["m3_tokens_bare_unambiguous_pct"] = round(100 * sum(c for s, c in vn_count.items() if len(forms[bare_of[s]]) == 1) / tot, 2)
    uni = Counter({(bare_of[s], s): c for s, c in vn_count.items()})
    res["m3_H_full_given_bare_bits"] = round(cond_entropy(uni, lambda k: k[0]), 4)
    amb = sorted(forms, key=lambda b: -sum(vn_count[s] for s in forms[b]))[:15]
    res["m3_top_ambiguous"] = [[b, sorted(((s, vn_count[s]) for s in forms[b]), key=lambda x: -x[1])[:8]] for b in amb]
    split = int(0.8 * len(seqs))
    tri, left, unig = Counter(), Counter(), Counter()

    def ctx(seq, i):
        """Bộ ba không dấu (trước, giữa, sau); ngoài biên hoặc không phải âm tiết thì là '#'."""
        g = lambda j: bare_of[seq[j][0]] if 0 <= j < len(seq) and seq[j][1] == "vn" else "#"  # noqa: E731
        return g(i - 1), g(i), g(i + 1)
    for seq in seqs[:split]:
        for i, (s, k, _) in enumerate(seq):
            if k == "vn":
                p, b, nx = ctx(seq, i)
                tri[(p, b, nx, s)] += 1
                left[(p, b, s)] += 1
                unig[(b, s)] += 1
    best = lambda cnt, n: {k[:n]: k[n] for k, _ in sorted(cnt.items(), key=lambda kv: kv[1])}  # noqa: E731
    b_tri, b_left, b_uni = best(tri, 3), best(left, 2), best(unig, 1)
    hit = Counter()
    for seq in seqs[split:]:
        for i, (s, k, _) in enumerate(seq):
            if k != "vn":
                continue
            p, b, nx = ctx(seq, i)
            g_uni = b_uni.get((b,), b)
            hit["n"] += 1
            hit["uni"] += g_uni == s
            hit["ctx"] += (b_tri.get((p, b, nx)) or b_left.get((p, b)) or g_uni) == s
            hit["seen_tri"] += (p, b, nx) in b_tri
    res["m3_restore_acc_unigram_pct"] = round(100 * hit["uni"] / hit["n"], 2)
    res["m3_restore_acc_context_pct"] = round(100 * hit["ctx"] / hit["n"], 2)
    res["m3_heldout_trigram_seen_pct"] = round(100 * hit["seen_tri"] / hit["n"], 2)

    # M4 liên kết âm tiết (cặp hai âm tiết hợp lệ liền nhau)
    pair_in, pair_out = Counter(), Counter()
    for seq in seqs:
        for (s1, k1, _), (s2, k2, same) in zip(seq, seq[1:]):
            if k1 == "vn" and k2 == "vn":
                (pair_in if same else pair_out)[(s1, s2)] += 1
    pairs = pair_in + pair_out
    npair = sum(pairs.values())
    first, second = Counter(), Counter()
    for (s1, s2), c in pairs.items():
        first[s1] += c
        second[s2] += c

    def pmi(s1, s2):
        """PMI (bits) của cặp âm tiết liền nhau."""
        return math.log2(pairs[(s1, s2)] * npair / (first[s1] * second[s2]))
    res["m4_H_next_given_prev_bits_plugin"] = round(cond_entropy(pairs, lambda k: k[0]), 4)
    res["m4_pairs_count_ge5_pct"] = round(100 * sum(c for c in pairs.values() if c >= 5) / npair, 2)
    if seg:
        res["m4_pairs_inside_word_pct"] = round(100 * sum(pair_in.values()) / npair, 2)
        res["m4_H_next_given_prev_inside_word_bits_plugin"] = round(cond_entropy(pair_in, lambda k: k[0]), 4)
        res["m4_H_next_given_prev_across_word_bits_plugin"] = round(cond_entropy(pair_out, lambda k: k[0]), 4)
        rng = random.Random(a.seed)
        # mỗi cặp (đếm >= 5) góp tối đa 50 lần để cặp quá phổ biến không áp đảo; lấy mẫu 40000 mỗi bên
        pin = [pmi(*k) for k, c in pair_in.items() if pairs[k] >= 5 for _ in range(min(c, 50))]
        pout = [pmi(*k) for k, c in pair_out.items() if pairs[k] >= 5 for _ in range(min(c, 50))]
        pin, pout = rng.sample(pin, min(len(pin), 40000)), rng.sample(pout, min(len(pout), 40000))
        res["m4_pmi_mean_inside_word"] = round(sum(pin) / len(pin), 3)
        res["m4_pmi_mean_across_word"] = round(sum(pout) / len(pout), 3)
        res["m4_pmi_auc_inside_vs_across"] = round(auc(pin, pout), 4)
    top = sorted((k for k, c in pairs.items() if c >= 30), key=lambda k: -pmi(*k))[:20]
    res["m4_top_pmi_pairs"] = [[f"{s1} {s2}", round(pmi(s1, s2), 2), pairs[(s1, s2)],
                                round(pair_in[(s1, s2)] / pairs[(s1, s2)], 2)] for s1, s2 in top]
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, f"phase1_{a.corpus}.json"), "w", encoding="utf-8") as g:
        json.dump(res, g, ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in res.items() if "_top_" not in k}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
