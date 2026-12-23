"""Tokenizer theo âm tiết cho tiếng Việt (bản nháp 2).

Quy trình mã hóa:
  1. chuẩn hóa: NFC; dấu thanh kiểu mới ('hoá' thành 'hóa'); bỏ ký tự chỉ đổi hình emoji (FE0E, FE0F, ZWJ, màu da).
  2. tách đơn vị: chữ, nhóm số, từng dấu câu hoặc ký hiệu (cùng biểu thức PIECE với analyze_corpus.py).
  3. mỗi đơn vị:
     chữ: hạ chữ thường, kèm case_id (0 thường, 1 Hoa đầu, 2 HOA HẾT, 3 lẫn lộn như iPhone);
       nếu là âm tiết trong bảng (có dấu hoặc dạng không dấu) thì đúng 1 token;
       không thì cắt bằng BPE dự phòng ('ko' thành 1 token nếu đủ phổ biến, 'Trump' thành vài token).
     số: BPE dự phòng.
     một dấu câu, ký hiệu hoặc emoji: 1 token nếu có trong vocab, không thì [UNK].
  BPE dự phòng chỉ học trên các đơn vị không phải âm tiết, bảng chữ cái gồm chữ Latin, chữ số, dấu câu.
Bản bỏ dấu ở mức token: bare_ids(ids) đổi từng token sang dạng không dấu, cùng số vị trí (khớp 1-1).

Dựng vocab: python tokenizer/syllable_tokenizer.py build --curated "data/vtsnlp/data/train-*.parquet" --voz data/voz/data.csv
            --curated-units 40000000 --voz-units 20000000 --min-count 3 --bpe-size 4000 --out tokenizer/vocab
"""
import argparse
import csv
import glob
import json
import os
import random
import re
import sys
import unicodedata
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_corpus import PIECE, is_vn_syllable, strip_diacritics, to_new_style  # noqa: E402

SPECIALS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
WORD = re.compile(r"[^\W\d_]+")
EMOJI_MODIFIERS = re.compile("[\ufe0e\ufe0f\u200d\U0001F3FB-\U0001F3FF]")
EMOJI_BLOCKS = [(0x1F300, 0x1F5FF), (0x1F600, 0x1F64F), (0x1F680, 0x1F6FF), (0x1F900, 0x1F9FF),
                (0x1FA70, 0x1FAFF), (0x2600, 0x26FF), (0x2700, 0x27BF)]


def normalize(text):
    """NFC, bỏ ký tự đổi hình emoji, rồi đổi dấu thanh kiểu cũ sang kiểu mới trên từng chuỗi chữ."""
    text = EMOJI_MODIFIERS.sub("", unicodedata.normalize("NFC", text))
    return WORD.sub(lambda m: to_new_style(m.group(0)), text)


def split_pieces(text):
    """Chuẩn hóa rồi tách thành các đơn vị (giữ chữ hoa)."""
    return PIECE.findall(normalize(text))


def latin_char_ok(ch):
    """Ký tự được vào bảng chữ cái BPE dự phòng: chữ Latin (kể cả có dấu), chữ số, dấu câu, ký hiệu."""
    cat = unicodedata.category(ch)
    return unicodedata.name(ch, "").startswith("LATIN") or cat == "Nd" or cat[0] in "PS"


def emoji_list():
    """Mọi emoji đã được gán tên trong các khối emoji chính của Unicode (trừ ký tự màu da)."""
    out = []
    for a, b in EMOJI_BLOCKS:
        for cp in range(a, b + 1):
            ch = chr(cp)
            if unicodedata.name(ch, "") and unicodedata.category(ch) == "So" and not 0x1F3FB <= cp <= 0x1F3FF:
                out.append(ch)
    return out


def case_of(p):
    """0 chữ thường, 1 hoa chữ đầu, 2 hoa hết (từ 2 ký tự), 3 kiểu khác."""
    if p.islower():
        return 0
    if p.isupper():
        return 2 if len(p) > 1 else 1
    if p[0].isupper() and p[1:].islower():
        return 1
    return 3


def piece_key(p):
    """Khóa tra vocab và case_id của một đơn vị: mọi chữ đều hạ chữ thường, kiểu hoa ghi vào case_id (3 = lẫn lộn)."""
    if p.isalpha():
        return p.lower(), case_of(p)
    return p, 0


class SyllableTokenizer:
    """Vocab = đặc biệt + âm tiết + dạng không dấu + dấu câu/ký hiệu + emoji + token BPE dự phòng (+ dạng không dấu của chúng)."""

    def __init__(self, tokens, bpe_json, n_syllable_like):
        """tokens: danh sách token theo id; bpe_json: BPE dự phòng (chuỗi JSON của thư viện tokenizers)."""
        from tokenizers import Tokenizer
        self.tokens, self.bpe_json = tokens, bpe_json
        self.n_syllable_like = n_syllable_like            # các id < số này là âm tiết hoặc dạng không dấu
        self.id = {t: i for i, t in enumerate(tokens)}
        self.unk = self.id["[UNK]"]
        self.bpe = Tokenizer.from_str(bpe_json)
        self.cache = {}
        self.bare_map = [i if t in SPECIALS else self.id.get(strip_diacritics(t), i) for i, t in enumerate(tokens)]

    def piece_ids(self, p):
        """Danh sách id của một đơn vị (đã chuẩn hóa) và case_id của nó."""
        key, case = piece_key(p)
        if key not in self.cache:
            i = self.id.get(key)
            if i is not None and (i < self.n_syllable_like or len(key) == 1):
                self.cache[key] = [i]
            elif len(key) == 1 and not key.isalnum():
                self.cache[key] = [self.unk]
            else:
                self.cache[key] = [self.id.get(t, self.unk) for t in self.bpe.encode(key).tokens] or [self.unk]
        return self.cache[key], case

    def encode(self, text):
        """Trả (ids, case_ids, piece_index): piece_index[i] = số thứ tự đơn vị mà token i thuộc về."""
        ids, cases, where = [], [], []
        for k, p in enumerate(split_pieces(text)):
            pid, case = self.piece_ids(p)
            ids += pid
            cases += [case] * len(pid)
            where += [k] * len(pid)
        return ids, cases, where

    def bare_ids(self, ids):
        """Bản bỏ dấu ở mức token: cùng độ dài, mỗi token đổi sang dạng không dấu nếu có trong vocab."""
        return [self.bare_map[i] for i in ids]

    def save(self, path):
        """Ghi vocab và BPE dự phòng ra một file JSON."""
        with open(path, "w", encoding="utf-8") as g:
            json.dump({"tokens": self.tokens, "bpe": self.bpe_json, "n_syllable_like": self.n_syllable_like}, g, ensure_ascii=False)

    @classmethod
    def load(cls, path):
        """Đọc từ file JSON do save ghi."""
        d = json.load(open(path, encoding="utf-8"))
        return cls(d["tokens"], d["bpe"], d["n_syllable_like"])


def train_bpe(fallback_count, size, min_count):
    """Học BPE dự phòng (tiền tố tiếp nối '##') trên Counter các khóa không phải âm tiết; trả chuỗi JSON."""
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    keys = {k: c for k, c in fallback_count.items() if all(latin_char_ok(ch) for ch in k)}
    alphabet = sorted({ch for k in keys for ch in k})
    bpe = Tokenizer(models.BPE(unk_token="[UNK]", continuing_subword_prefix="##"))
    bpe.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    trainer = trainers.BpeTrainer(vocab_size=size, min_frequency=min_count, special_tokens=["[UNK]"],
                                  initial_alphabet=alphabet, limit_alphabet=len(alphabet),
                                  continuing_subword_prefix="##", show_progress=False)

    def texts():
        """Lặp lại mỗi khóa đúng số lần xuất hiện (chia khối để chuỗi không quá dài)."""
        for k, c in keys.items():
            while c > 0:
                n = min(c, 10000)
                yield (k + " ") * n
                c -= n
    bpe.train_from_iterator(texts(), trainer)
    return bpe.to_str(), len(alphabet)


def count_corpus(docs, max_units):
    """Đếm âm tiết (chữ thường), khóa không phải âm tiết, và ký tự đơn lẻ không phải chữ số, đến khi đủ max_units đơn vị."""
    syl, fallback, single, n, valid = Counter(), Counter(), Counter(), 0, {}
    for d in docs:
        for p in split_pieces(d.replace("_", " ")):
            n += 1
            key, case = piece_key(p)
            if key not in valid:
                valid[key] = key.isalpha() and is_vn_syllable(key)
            if valid[key]:
                syl[key] += 1
            elif len(key) == 1 and not key.isalnum():
                single[key] += 1
            else:
                fallback[key] += 1
        if n >= max_units:
            break
    return syl, fallback, single, n


def voz_comments(path, keep_prob, seed):
    """Đọc bình luận VOZ (cột văn bản đầu tiên không phải nhãn), giữ ngẫu nhiên mỗi dòng với xác suất keep_prob."""
    rng = random.Random(seed)
    csv.field_size_limit(10 ** 8)
    with open(path, encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        header = next(r)
        col = next(i for i, h in enumerate(header) if h.lower() in ("texts", "text", "comment", "comments"))
        for row in r:
            if len(row) > col and row[col] and rng.random() < keep_prob:
                yield row[col]


def curated_docs(pattern, per_shard_units, seed):
    """Văn bản từ các shard VTSNLP curated: mỗi shard đọc các row group theo thứ tự ngẫu nhiên đến khi đủ per_shard_units đơn vị."""
    import pyarrow.parquet as pq
    rng = random.Random(seed)
    for path in sorted(glob.glob(pattern)):
        pf = pq.ParquetFile(path)
        groups = list(range(pf.num_row_groups))
        rng.shuffle(groups)
        n = 0
        for g in groups:
            for t in pf.read_row_group(g, columns=["text"]).column("text").to_pylist():
                if t:
                    yield t
                    n += len(t.split())
            if n >= per_shard_units:
                break


def build(counts, min_count, bpe_size):
    """Ghép các Counter của nhiều corpus rồi dựng SyllableTokenizer; trả (tokenizer, thống kê)."""
    syl, fallback, single = Counter(), Counter(), Counter()
    for s, fb, sg in counts:
        syl, fallback, single = syl + s, fallback + fb, single + sg
    syls = [s for s, c in syl.most_common() if c >= min_count]
    bare = sorted({strip_diacritics(s) for s in syls} - set(syls))
    emojis = emoji_list()
    singles = sorted(ch for ch, c in single.items() if c >= min_count and latin_char_ok(ch) and ch not in emojis)
    bpe_json, n_alpha = train_bpe(fallback, bpe_size, min_count)
    bpe_tokens = [t for t, _ in sorted(json.loads(bpe_json)["model"]["vocab"].items(), key=lambda kv: kv[1]) if t != "[UNK]"]
    tokens, seen = [], set()
    for t in SPECIALS + syls + bare + singles + emojis + bpe_tokens:
        if t not in seen:
            seen.add(t)
            tokens.append(t)
    bpe_bare = sorted({strip_diacritics(t) for t in bpe_tokens} - seen)
    tokens += bpe_bare
    tk = SyllableTokenizer(tokens, bpe_json, len(SPECIALS) + len(syls) + len(bare))
    stats = {"vocab_size": len(tokens), "specials": len(SPECIALS), "syllables": len(syls), "bare_extra": len(bare),
             "punct_symbols": len(singles), "emojis": len(emojis), "bpe_tokens": len(bpe_tokens), "bpe_alphabet": n_alpha,
             "bpe_bare_extra": len(bpe_bare)}
    return tk, stats


def main():
    """Lệnh build: đếm trên mẫu các shard VTSNLP curated và VOZ (bình luận diễn đàn), dựng vocab."""
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build"])
    ap.add_argument("--curated", required=True, help="mẫu glob các file parquet")
    ap.add_argument("--voz", required=True)
    ap.add_argument("--curated-units", type=int, default=40_000_000)
    ap.add_argument("--voz-units", type=int, default=20_000_000)
    ap.add_argument("--min-count", type=int, default=3)
    ap.add_argument("--bpe-size", type=int, default=4000)
    ap.add_argument("--voz-keep", type=float, default=0.3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    n_shards = len(glob.glob(a.curated))
    # mỗi shard góp khoảng curated_units / số shard chữ (tách theo dấu cách); không cắt tổng để shard cuối không bị thiếu
    c1 = count_corpus(curated_docs(a.curated, a.curated_units // n_shards, 0), 10 ** 12)
    c2 = count_corpus(voz_comments(a.voz, a.voz_keep, 0), a.voz_units)
    tk, stats = build([c[:3] for c in (c1, c2)], a.min_count, a.bpe_size)
    stats["units_counted"] = {"curated": c1[3], "curated_shards": n_shards, "voz": c2[3]}
    tk.save(os.path.join(a.out, "vocab.json"))
    with open(os.path.join(a.out, "build_stats.json"), "w", encoding="utf-8") as g:
        json.dump(stats, g, ensure_ascii=False, indent=1)
    print(json.dumps(stats, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
