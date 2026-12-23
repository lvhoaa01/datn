# Mô hình ngôn ngữ tiếng Việt pretrain bằng JEPA

Đồ án tốt nghiệp: xây dựng mô hình ngôn ngữ pretrain áp dụng phương pháp học tự giám sát JEPA (áp dụng I-JEPA cho văn bản),
encoder kiểu BERT. Các cấu hình được so sánh: MLM (đoán token bị che), JEPA (đoán vector của target block), data2vec và
Hybrid (MLM cộng JEPA). Đánh giá bằng linear probe trên tập val của các benchmark tiếng Việt; tập test chỉ chấm một lần ở
bước cuối.

- Kế hoạch, kiến trúc và kết quả: [docs/PLAN.md](docs/PLAN.md)
- Nhật ký từng lần chạy: [docs/NOTES.md](docs/NOTES.md)
- Khảo sát dữ liệu, tokenizer và benchmark: [docs/VI_ENCODER_NOTES.md](docs/VI_ENCODER_NOTES.md)

## Cấu trúc

Bảng 1. Thư mục của repo.

| Thư mục | Nội dung | Vào git |
|---|---|---|
| src/ | model và train (jepa.py), linear probe (probe.py, probe_extra.py), chuẩn bị dữ liệu (prep_domains.py, prep_probe.py, prep_probe_extra.py), phân tích | có |
| tests/ | các bài kiểm tra trên CPU (check_*.py) | có |
| tokenizer/ | tokenizer âm tiết (syllable_tokenizer.py), vocab (tokenizer/vocab/vocab.json), script khảo sát tokenizer | có |
| colab/ | hàng đợi chạy trên Colab TPU, script tải kết quả về, gắn runtime web (adopt.py) | có |
| docs/ | kế hoạch, nhật ký; docs/admin/ là giấy tờ | có, trừ docs/admin/ |
| results/ | log, summary, điểm probe của từng vòng; trọng số `<lần chạy>_final.pkl` | có, trừ trọng số |
| data/ | dữ liệu pretrain đã token hóa (pretrain_cache), benchmark, VTSNLP, VOZ, Wikipedia, VietNews, dữ liệu probe | không |
| archive/ | các thí nghiệm NLP đã thử trước đó | không |

Nguồn: cây thư mục của repo ngày 2026-12-23.

Trọng số chỉ có trên máy làm việc, không có trong git: cần sao lưu riêng.

## Cài đặt

```bash
uv sync
```

## Chạy (từ thư mục gốc của repo)

```bash
# Dữ liệu pretrain và dữ liệu linear probe (chỉ tập train và val của benchmark)
uv run python -I -u src/prep_domains.py
uv run python -I src/prep_probe.py --bench data/bench --out data/probe
uv run python -I src/prep_probe_extra.py --bench data/bench --out data/probe

# Train thử ngắn trên CPU
JAX_PLATFORMS=cpu uv run python -I src/jepa.py --config hybrid --cache data/pretrain_cache --out results/local --steps 300 --run smoke_hybrid

# Linear probe một checkpoint
uv run python -I src/probe.py --ckpt results/round2/mlm_bert_s0_final.pkl --data data/probe/probe_data.pkl --out results/local
uv run python -I src/probe_extra.py --group extra --ckpt results/round2/mlm_bert_s0_final.pkl --out results/local

# Kiểm tra trên CPU
JAX_PLATFORMS=cpu uv run python -I tests/check_jepa.py --cache data/pretrain_cache

# Colab TPU: mở hàng đợi trên một session đã gắn vào colab CLI, rồi tải kết quả về results/
S=<tên session> bash colab/start_round3.sh
S=<tên session> TURN="C E" bash colab/poll_round3.sh
```

src/jepa.py và src/probe.py được giữ nguyên từng byte so với bản đã chạy trên TPU (md5 a42534fa8265888f4ca312688c20bf22
và 8fcb02dd78b0343d58edd2c4b2a7b666), nên dòng "Chạy:" trong docstring của hai file này vẫn ghi đường dẫn cũ; dùng các
lệnh ở trên.
