"""So độ cắt vụn của các tokenizer tiếng Việt trên cùng một mẫu bài VietNews, có dấu và đã bỏ dấu.

Tokenizer: PhoBERT (fastBPE trên văn bản đã tách từ), BamiBERT, XLM-R, ViDeBERTa, ViSoBERT, BPE trong âm tiết của ta (seq2seq, chỉ khi có --ours;
tokenizer này đã bị xóa cùng thí nghiệm seq2seq, kết quả cũ còn trong results/tokenizer/tokenizers_vietnews.csv).
Chỉ số mỗi tokenizer:
  fertility: số token / số từ cách bởi dấu cách (âm tiết, số, dấu câu) của văn bản gốc.
  syllable_split_pct: % âm tiết chữ Việt bị cắt thành từ 2 mảnh (có ranh giới mảnh nằm trong âm tiết).
  both_single_pct: % âm tiết mà cả bản có dấu và bản không dấu đều là đúng 1 mảnh (hai góc nhìn khớp vị trí 1-1).
  number_pieces_mean: số mảnh trung bình của một token số.
  old_style_pieces_mean, new_style_pieces_mean: với các âm tiết dấu kiểu cũ trong mẫu (hoá, thuỷ), số mảnh trung bình
    của chính nó và của dạng kiểu mới tương ứng (hóa, thủy); PhoBERT tính trên cả từ chứa âm tiết đó.

Chạy (tokenizers<1 vì bản 1.0 đổi API): python tokenizer/compare_tokenizers.py --src data/vietnews --hf data/hf --n-docs 2000 --out results/tokenizer
"""
import argparse
import csv
import glob
import os
import random
import re
import sys
import unicodedata
from collections import Counter

import pyarrow.parquet as pq
import sentencepiece as spm
from tokenizers import Tokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # thư mục script của ta (python -I không tự thêm)
from analyze_corpus import OLD_STYLE, is_vn_syllable, to_new_style  # noqa: E402

NUM = re.compile(r"^\d[\d.,/:%-]*$")


def strip_diacritics(s):
    """Bỏ mọi dấu, đ thành d: 'Đường' -> 'Duong'."""
    s = unicodedata.normalize("NFD", s.replace("đ", "d").replace("Đ", "D"))
    return unicodedata.normalize("NFC", "".join(c for c in s if unicodedata.category(c) != "Mn"))


class FastBPE:
    """Áp BPE kiểu fastBPE/subword-nmt với bpe.codes và vocab.txt của PhoBERT; mảnh không cuối từ có hậu tố '@@'."""

    def __init__(self, codes, vocab):
        """Đọc thứ hạng các phép gộp và tập token của vocab."""
        self.rank = {}
        for i, line in enumerate(open(codes, encoding="utf-8")):
            a, b, _ = line.rstrip("\n").split(" ")
            self.rank[(a, b)] = i
        self.vocab = {line.rsplit(" ", 1)[0] for line in open(vocab, encoding="utf-8")}
        self.cache = {}

    def word(self, w):
        """Trả danh sách mảnh (chuỗi gốc, không '@@') của một từ."""
        if w in self.cache:
            return self.cache[w]
        sym = list(w[:-1]) + [w[-1] + "</w>"]
        while len(sym) > 1:
            pairs = [(self.rank.get((sym[i], sym[i + 1]), 1 << 30), i) for i in range(len(sym) - 1)]
            r, i = min(pairs)
            if r == 1 << 30:
                break
            sym = sym[:i] + [sym[i] + sym[i + 1]] + sym[i + 2:]
        sym[-1] = sym[-1][:-4]
        self.cache[w] = sym
        return sym

    def n_unk(self, w):
        """Số mảnh không có trong vocab (sẽ thành <unk>)."""
        p = self.word(w)
        return sum((x + "@@" if i < len(p) - 1 else x) not in self.vocab for i, x in enumerate(p))


def boundaries(pieces):
    """Tập vị trí ký tự nơi có ranh giới giữa hai mảnh liền nhau."""
    out, pos = set(), 0
    for p in pieces[:-1]:
        pos += len(p)
        out.add(pos)
    return out


def main():
    """Đọc mẫu bài, chạy từng tokenizer, ghi results/tokenizers_vietnews.csv."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--hf", required=True)
    ap.add_argument("--ours", default=None, help="tokenizer.json của BPE seq2seq; bỏ trống thì không so tokenizer này")
    ap.add_argument("--n-docs", type=int, default=2000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    docs = []
    for f in sorted(glob.glob(os.path.join(a.src, "train_*.parquet"))):
        docs += pq.read_table(f, columns=["article"]).column("article").to_pylist()
    random.Random(a.seed).shuffle(docs)
    seg = [unicodedata.normalize("NFC", d) for d in docs if d][: a.n_docs]

    # đếm các từ (đã tách từ) và âm tiết, bản có dấu và không dấu
    words, syls, nums = Counter(), Counter(), Counter()
    for d in seg:
        for w in d.split():
            words[w] += 1
            for s in w.split("_"):
                if s:
                    if is_vn_syllable(s.lower()):
                        syls[s] += 1
                    elif NUM.match(s):
                        nums[s] += 1
    n_ws = sum(len(d.replace("_", " ").split()) for d in seg)
    n_syl = sum(syls.values())
    rows = []

    def style_stats(n_pieces, units):
        """Số mảnh trung bình (theo tần suất) của các đơn vị dấu kiểu cũ và của bản đổi sang kiểu mới."""
        tot = sum(units.values())
        new = lambda u: "_".join(to_new_style(p) for p in u.split("_"))  # noqa: E731
        return dict(old_style_pieces_mean=sum(c * n_pieces(u) for u, c in units.items()) / tot,
                    new_style_pieces_mean=sum(c * n_pieces(new(u)) for u, c in units.items()) / tot)

    # PhoBERT: mảnh theo từ đã tách; âm tiết bị cắt nếu có ranh giới mảnh nằm trong khoảng ký tự của nó
    bpe = FastBPE(os.path.join(a.hf, "phobert_a", "bpe.codes"), os.path.join(a.hf, "phobert_a", "vocab.txt"))

    def pho_syl_stats(form):
        """Trả (số âm tiết bị cắt, số âm tiết 1 mảnh đúng nghĩa) đếm theo tần suất, với form = hàm biến đổi từ."""
        split, single = Counter(), Counter()
        for w, c in words.items():
            ww = form(w)
            b = boundaries(bpe.word(ww))
            pos = 0
            for s0, s in zip(w.split("_"), ww.split("_")):
                if s0 and is_vn_syllable(s0.lower()):
                    inside = any(pos < x < pos + len(s) for x in b)
                    split[s0] += c * inside
                    single[s0] += c * ((pos in b or pos == 0) and (pos + len(s) in b or pos + len(s) == len(ww)) and not inside)
                pos += len(s) + 1
        return split, single
    sp_full, sg_full = pho_syl_stats(lambda w: w)
    sp_bare, sg_bare = pho_syl_stats(strip_diacritics)
    n_tok_full = sum(c * len(bpe.word(w)) for w, c in words.items())
    n_tok_bare = sum(c * len(bpe.word(strip_diacritics(w))) for w, c in words.items())
    rows.append(dict(
        tokenizer="phobert", vocab_size=64000, input="word-segmented",
        fertility=n_tok_full / n_ws, fertility_bare=n_tok_bare / n_ws,
        syllable_split_pct=100 * sum(sp_full.values()) / n_syl, syllable_split_bare_pct=100 * sum(sp_bare.values()) / n_syl,
        both_single_pct=100 * sum(min(sg_full[s], sg_bare[s]) for s in syls) / n_syl,
        number_pieces_mean=sum(c * len(bpe.word(x)) for x, c in nums.items()) / sum(nums.values()),
        unk_pct=100 * sum(c * bpe.n_unk(w) for w, c in words.items()) / n_tok_full,
        unk_bare_pct=100 * sum(c * bpe.n_unk(strip_diacritics(w)) for w, c in words.items()) / n_tok_bare,
        **style_stats(lambda x: len(bpe.word(x)), {w: c for w, c in words.items()
                                                    if any(OLD_STYLE.search(p.lower()) for p in w.split("_"))})))

    # các tokenizer trên văn bản thô: âm tiết đứng sau dấu cách nên mã hóa riêng " âm_tiết" bằng mã hóa trong ngữ cảnh
    raw = [d.replace("_", " ") for d in seg]
    sp = spm.SentencePieceProcessor(model_file=os.path.join(a.hf, "visobert", "sentencepiece.bpe.model"))
    toks = {
        "bamibert": Tokenizer.from_file(os.path.join(a.hf, "bamibert", "tokenizer.json")),
        "xlmr": Tokenizer.from_file(os.path.join(a.hf, "xlmr", "tokenizer.json")),
        "videberta": Tokenizer.from_file(os.path.join(a.hf, "videberta", "tokenizer.json")),
        "visobert": sp,
    }
    if a.ours:
        toks["ours_bpe32k"] = Tokenizer.from_file(a.ours)
    for name, tk in toks.items():
        if name == "visobert":
            enc = lambda texts: [tk.encode(t, out_type=str) for t in texts]  # noqa: E731
            unk_id, vsize = tk.unk_id(), tk.get_piece_size()
            ids = lambda texts: [tk.encode(t) for t in texts]  # noqa: E731
        else:
            enc = lambda texts, tk=tk: [e.tokens for e in tk.encode_batch(texts, add_special_tokens=False)]  # noqa: E731
            ids = lambda texts, tk=tk: [e.ids for e in tk.encode_batch(texts, add_special_tokens=False)]  # noqa: E731
            vsize = tk.get_vocab_size()
            unk_id = next((tk.token_to_id(u) for u in ("<unk>", "[UNK]", "<UNK>") if tk.token_to_id(u) is not None), -1)
        # BamiBERT (byte-level, không tự thêm dấu cách) cần dấu cách đứng trước như trong câu; các tokenizer Metaspace tự thêm '▁'
        pre = " " if name == "bamibert" else ""
        n_full = sum(len(t) for t in enc(raw))
        bare_raw = [strip_diacritics(t) for t in raw]
        n_bare = sum(len(t) for t in enc(bare_raw))
        unk_full = sum(sum(i == unk_id for i in x) for x in ids(raw))
        unk_bare = sum(sum(i == unk_id for i in x) for x in ids(bare_raw))
        sl = list(syls)
        nf = [len(p) for p in enc([pre + s for s in sl])]
        nb = [len(p) for p in enc([pre + strip_diacritics(s) for s in sl])]
        nl = list(nums)
        pn = [len(p) for p in enc([pre + x for x in nl])]
        rows.append(dict(
            tokenizer=name, vocab_size=vsize, input="raw",
            fertility=n_full / n_ws, fertility_bare=n_bare / n_ws,
            syllable_split_pct=100 * sum(syls[s] for s, k in zip(sl, nf) if k > 1) / n_syl,
            syllable_split_bare_pct=100 * sum(syls[s] for s, k in zip(sl, nb) if k > 1) / n_syl,
            both_single_pct=100 * sum(syls[s] for s, k, j in zip(sl, nf, nb) if k == 1 and j == 1) / n_syl,
            number_pieces_mean=sum(nums[x] * k for x, k in zip(nl, pn)) / sum(nums.values()),
            unk_pct=100 * unk_full / n_full, unk_bare_pct=100 * unk_bare / n_bare,
            **style_stats(lambda x, pre=pre: len(enc([pre + x])[0]), {x: syls[x] for x in sl if OLD_STYLE.search(x.lower())})))
    for r in rows:
        r["embed_params_d768_M"] = r["vocab_size"] * 768 / 1e6
        for k, v in r.items():
            if isinstance(v, float):
                r[k] = round(v, 3)
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "tokenizers_vietnews.csv")
    with open(path, "w", newline="", encoding="utf-8") as g:
        w = csv.DictWriter(g, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"docs={len(seg)} ws_tokens={n_ws} vn_syllables={n_syl} numbers={sum(nums.values())}")
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
