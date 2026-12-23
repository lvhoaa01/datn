"""Đo đặc trưng văn bản của các benchmark tiếng Việt (chỉ tập train), so với VietNews và Wikipedia.

Mỗi benchmark một dòng trong results/benchmarks_text.csv:
  kiểu dấu: số âm tiết dấu kiểu cũ (hoá) và kiểu mới (hóa); % văn bản trộn cả hai kiểu;
    % âm tiết bị cắt vụn nếu đưa vào BamiBERT (kiểu cũ) hoặc PhoBERT (kiểu mới).
  gõ không dấu: % âm tiết không mang dấu nào; % văn bản (từ 5 chữ) không có một dấu nào.
  chữ hoa: % âm tiết viết thường, hoa chữ đầu, hoa hết.
  loại mảnh: % âm tiết hợp lệ, số, dấu câu, chữ khác (teencode, chữ ngoại, viết sai).
  tokenizer: số token trên mỗi đơn vị của tokenizer âm tiết, BamiBERT, ViSoBERT; % token [UNK]; token của 'ko'.
Chạy (tokenizers<1): python tokenizer/measure_benchmarks.py --bench data/bench --vietnews data/vietnews
      --wiki data/wiki_vi/20231101.vi --vocab tokenizer/vocab --hf data/hf --out results/tokenizer
"""
import argparse
import csv
import json
import os
import sys
import unicodedata
from collections import Counter

import pyarrow.parquet as pq
import sentencepiece as spm
from tokenizers import Tokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_corpus import NEW_STYLE, OLD_STYLE, PIECE, load_docs, strip_diacritics, token_kind  # noqa: E402
from syllable_tokenizer import SyllableTokenizer, case_of  # noqa: E402


def read_csv(path, col):
    """Đọc cột văn bản của các dòng tập train trong một file CSV (cột 'type' nếu có)."""
    rows = csv.DictReader(open(path, encoding="utf-8"))
    return [r[col] for r in rows if r.get("type", "train") == "train" and r[col]]


def load_benchmarks(root):
    """Trả dict tên benchmark -> danh sách văn bản tập train."""
    out = {
        "vsfc": read_csv(os.path.join(root, "vsfc", "UIT-VSFC_train.csv"), "text"),
        "vinli": [x for r in pq.read_table(os.path.join(root, "vinli", "data", "train-00000-of-00001.parquet")).to_pylist()
                  for x in (r["sentence1"], r["sentence2"]) if x],
        "phoner": [" ".join(json.loads(line)["words"]) for line in open(os.path.join(root, "phoner", "train_syllable.json"), encoding="utf-8")],
        "vispam": read_csv(os.path.join(root, "vispam", "ViSpamReviews.csv"), "Comment"),
        "visfd": read_csv(os.path.join(root, "visfd", "ViSFD.csv"), "comment"),
        "absa_hotel": read_csv(os.path.join(root, "absa_hotel", "VLSP2018-ABSA-Hotel.csv"), "Review"),
        "absa_restaurant": read_csv(os.path.join(root, "absa_restaurant", "VLSP2018-ABSA-Restaurant.csv"), "Review"),
        "victsd": read_csv(os.path.join(root, "victsd", "ViCTSD.csv"), "Comment"),
    }
    return out


def measure(name, texts, tk, bami, viso):
    """Tính mọi chỉ số cho một danh sách văn bản."""
    kinds, cases, other = Counter(), Counter(), Counter()
    old = new = mixed = no_dia_syl = n_syl = unaccented_texts = long_texts = 0
    n_pieces = 0
    for t in texts:
        t = unicodedata.normalize("NFC", t)
        ps = PIECE.findall(t)
        n_pieces += len(ps)
        o = n = letters = letters_dia = 0
        for p in ps:
            low = p.lower()
            k = token_kind(low)
            kinds[k] += 1
            if p.isalpha():
                letters += 1
                letters_dia += strip_diacritics(low) != low
            if k == "vn":
                n_syl += 1
                cases[case_of(p)] += 1
                no_dia_syl += strip_diacritics(low) == low
                o += bool(OLD_STYLE.search(low))
                n += bool(NEW_STYLE.search(low))
            elif k == "other":
                other[low] += 1
        old, new, mixed = old + o, new + n, mixed + (o > 0 and n > 0)
        if letters >= 5:
            long_texts += 1
            unaccented_texts += letters_dia == 0
    row = {"benchmark": name, "n_texts": len(texts), "n_pieces": n_pieces}
    row.update({f"kind_{k}_pct": 100 * kinds[k] / n_pieces for k in ("vn", "num", "punct", "other")})
    row.update({"old_style": old, "new_style": new, "old_style_share_pct": 100 * old / max(1, old + new),
                "texts_mixed_style_pct": 100 * mixed / len(texts),
                "syl_fragmented_by_bamibert_pct": 100 * old / n_syl, "syl_fragmented_by_phobert_pct": 100 * new / n_syl,
                "syl_no_diacritic_pct": 100 * no_dia_syl / n_syl,
                "texts_unaccented_pct": 100 * unaccented_texts / max(1, long_texts)})
    row.update({"case_lower_pct": 100 * cases[0] / n_syl, "case_title_pct": 100 * cases[1] / n_syl, "case_upper_pct": 100 * cases[2] / n_syl})
    n_tok = n_unk = 0
    for t in texts:
        ids = tk.encode(t)[0]
        n_tok += len(ids)
        n_unk += sum(i == tk.unk for i in ids)
    row["syl_tokens_per_piece"] = n_tok / n_pieces
    row["syl_unk_pct"] = 100 * n_unk / n_tok
    row["bamibert_tokens_per_piece"] = sum(len(e.ids) for e in bami.encode_batch(texts, add_special_tokens=False)) / n_pieces
    row["visobert_tokens_per_piece"] = sum(len(x) for x in viso.encode(texts)) / n_pieces
    for k, v in row.items():
        if isinstance(v, float):
            row[k] = round(v, 3)
    return row, other.most_common(25)


def main():
    """Đo 8 benchmark (train) và hai corpus tham chiếu, ghi CSV và danh sách chữ 'khác' phổ biến."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--vietnews", required=True)
    ap.add_argument("--wiki", required=True)
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--hf", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tk = SyllableTokenizer.load(os.path.join(a.vocab, "vocab.json"))
    bami = Tokenizer.from_file(os.path.join(a.hf, "bamibert", "tokenizer.json"))
    viso = spm.SentencePieceProcessor(model_file=os.path.join(a.hf, "visobert", "sentencepiece.bpe.model"))
    sets = load_benchmarks(a.bench)
    # tham chiếu: 2000 bài VietNews và 5000 bài Wikipedia không phải sơ khai loài, lấy từ cuối danh sách đã xáo
    # (khác phần đầu đã dùng để dựng vocab)
    sets["ref_vietnews"] = [d.replace("_", " ") for d in load_docs("vietnews", a.vietnews, 0)[-2000:]]
    sets["ref_wiki"] = [d for d in load_docs("wiki", a.wiki, 0)[-20000:] if "là một loài" not in d[:300]][:5000]
    rows, tops = [], {}
    for name, texts in sets.items():
        r, top = measure(name, texts, tk, bami, viso)
        rows.append(r)
        tops[name] = top
        print(r["benchmark"], r["n_texts"], "old%", r["old_style_share_pct"], "unacc%", r["texts_unaccented_pct"],
              "other%", r["kind_other_pct"], "syl", r["syl_tokens_per_piece"], "bami", r["bamibert_tokens_per_piece"])
    with open(os.path.join(a.out, "benchmarks_text.csv"), "w", newline="", encoding="utf-8") as g:
        w = csv.DictWriter(g, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(a.out, "benchmarks_top_other.json"), "w", encoding="utf-8") as g:
        json.dump(tops, g, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
