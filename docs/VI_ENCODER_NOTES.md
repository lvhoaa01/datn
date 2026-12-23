# Ghi chép nghiên cứu: encoder tiếng Việt nhỏ, đi từ dữ liệu (cập nhật 2026-12-18)

## 1. Các công trình đi trước (đã đọc trên trang gốc)

| Model | Đơn vị đầu vào | Cách học | Dữ liệu, compute | Bài học |
|---|---|---|---|---|
| PhoBERT (EMNLP Findings 2020, arXiv 2003.00744) | tách từ RDRSegmenter (VnCoreNLP), fastBPE 64K | RoBERTa MLM, max 256 | 20GB (1GB Wiki + 19GB báo), base 135M: 4 V100, 3 tuần, 540K step | tách từ là mặc định của thế hệ đầu |
| BARTpho (arXiv 2109.09701) | bản âm tiết và bản từ | BART | như PhoBERT | bản từ hơn bản âm tiết ở cả 3 bài (tóm tắt, khôi phục hoa, khôi phục dấu câu) |
| BamiBERT (arXiv 2607.02259, 07/2026) | văn bản thô, byte-level BPE vocab 20481 (từ PhoGPT) | RoBERTa MLM, max 2048 | 129GB, 20 epoch, 8 A100 | không tách từ nhưng dữ liệu lớn vẫn hơn PhoBERT-base ở 11/15 chỉ số |
| HuTieuBERT (ACL 2026 long, 2026.acl-long.472) | âm tiết + nhãn BMES từ VnCoreNLP | gắn thêm vào PhoBERT-base: cổng trộn embedding ranh giới + ma trận bias attention cố định (alpha 0.5 trong từ, beta -0.3 khác từ, layer 1-2); MLM tiếp 2GB sách | fine-tune | POS hơn PhoBERT 3.79 / 4.10 / 0.53 điểm; sentiment +2.22; topic +1.64 |
| PhonemicBERT (arXiv 2609.21362, 09/2026, đang review) | âm tiết đổi sang IPA, tách âm đầu/vần/thanh, 1 vị trí | H-MLM (3 head đoán âm đầu, vần, thanh) | 18.54GB (corpus PhoBERT), 87.94M params, vocab 256 | ngang hoặc hơn ở 9/14; thua ViNLI (73.47 so với 78.05); mất phân biệt đồng âm; tác giả nói "competitive rather than conclusive" |

ViWordFormer (AAAI 2025, Nghia Hieu Nguyen và cộng sự): không tách từ, train từ đầu, chỉ so với kiến trúc đơn giản (Transformer, LSTM, TextCNN), chưa so với model pretrain.

Khôi phục dấu bằng n-gram 4 đạt 98.66% trên báo (repo hoang-stack/vietnamese-diacritic-restoration): dấu gần như xác định khi có ngữ cảnh.

Lưu ý: nhóm tác giả HuTieuBERT (Dinh, Vo, HCMUT/MBZUAI) cũng là tác giả "The JEPA Paradox in Language" (07/2026), nên nhiều khả năng họ đang làm JEPA cho văn bản, có thể cho tiếng Việt.

## 2. JEPA cho văn bản

- JEPA là mục tiêu học (đoán vector của encoder thầy EMA cho phần bị che), không phải kiến trúc.
- JEPA thuần thất bại trên văn bản: loss bình phương đoán trung bình của nhiều khả năng hợp lý; rank sụp (JEPA Paradox, arXiv 2607.23531).
- Sửa 2026-12-20: data2vec bản đầu (arXiv 2202.03555) chỉ đoán vector (trung bình nhiều khối của thầy EMA), không có MLM, vẫn hơn RoBERTa train lại trên GLUE; data2vec 2.0 (arXiv 2212.07525) ngang RoBERTa, nhanh 1.8 lần. Vậy đoán vector thuần không phải lúc nào cũng hỏng; T-JEPA trong JEPA Paradox (BERT-Large, 100K câu C4, EMA 0.996, predictor 6 khối d 384, che span 1-5 token) hỏng: rank val 4.66 rồi 1.57 sau step 9340.
- Các công thức khác giữ MLM: Pantagruel (tiếng Pháp, LREC 2026, data2vec 2.0 + MLM, ngang hoặc hơn CamemBERT, FlauBERT), Predict and Reconstruct (arXiv 2606.05173, 1 tác giả, 1 seed, dò tuyến tính GLUE ngang MLM, vector đều hơn, dò token thấp hơn 3-9 điểm), LLM-JEPA (ICLR 2026, cặp góc nhìn, JEPA là loss phụ).
- Hệ quả: JEPA chỉ hợp với mục tiêu có độ bất định có điều kiện thấp; đó là đại lượng đo được trên corpus.

## 3. Giai đoạn 1: đo trên hai corpus (analyze_corpus.py, mỗi corpus 5M mảnh)

Mảnh = chuỗi chữ, nhóm số, hoặc một dấu câu. Âm tiết hợp lệ = khớp cấu trúc âm đầu + vần + âm cuối, tối đa một dấu thanh, đúng luật c/k, g/gh, ng/ngh (thêm 2026-12-18 chiều, số liệu đã chạy lại).
Bản đầu (analyze_vietnews.py, đã xóa) đếm nhầm dấu phẩy, dấu chấm thành số (báo 9.95%); số đúng là 2.24%.

| Đo | VietNews | Wikipedia | Nguồn (khóa trong results/phase1_<corpus>.json) |
|---|---|---|---|
| Bài lấy mẫu / tổng | 9144 / 303686 | 23989 / 1288680 | n_docs, n_docs_total |
| Độ dài bài (trung vị, ký tự) | 1974 | 192 | doc_chars_median |
| Bài là sơ khai loài do bot tạo | 0.03% | 56.05% (12.4% số ký tự toàn bộ Wiki) | docs_species_stub_pct |
| Dấu thanh kiểu cũ (hoá) trong các âm tiết có hai cách đặt | 98.46% | 7.14% | m1_old_style_share_pct |
| Âm tiết / số / dấu câu / chữ khác | 83.49 / 2.24 / 10.59 / 3.69% | 73.92 / 3.68 / 11.99 / 10.41% | m2_token_kinds_pct |
| Loại âm tiết; số loại phủ 99% | 5845; 2344 | 6368; 2475 | m2_vn_syllable_types, m2_types_to_cover |
| Âm tiết không dấu không nhập nhằng | 2.17% | 1.17% | m3_tokens_bare_unambiguous_pct |
| H(có dấu và không dấu) | 1.08 bit | 1.03 bit | m3_H_full_given_bare_bits |
| Khôi phục dấu tra bảng: âm tiết / thêm 1 âm mỗi bên | 71.95 / 93.10% | 74.16 / 91.72% | m3_restore_acc_* |
| H(âm sau và âm trước) chung | 5.95 bit | 5.64 bit | m4_H_next_given_prev_bits_plugin |
| H trong từ / qua ranh giới (chỉ VietNews) | 2.27 / 6.64 bit | không có tách từ | m4_H_next_given_prev_*_word |
| PMI phân biệt trong từ và qua ranh giới (AUC) | 0.82 | không có | m4_pmi_auc_inside_vs_across |

Các đặc trưng ngôn ngữ (H dấu, độ khôi phục, số loại âm tiết) ổn định giữa hai lĩnh vực; đặc trưng nguồn (kiểu dấu, bài bot) thì ngược nhau.

## 4. Tokenizer (compare_tokenizers.py, 2000 bài VietNews; results/tokenizers_vietnews.csv)

| Tokenizer | Vocab | Mảnh / từ | Âm tiết bị cắt: có dấu / không dấu | Hai bản đều 1 mảnh | Mảnh: dấu kiểu cũ / kiểu mới |
|---|---|---|---|---|---|
| PhoBERT | 64000 | 0.875 | 0.54 / 34.49% | 47.40% (mảnh chứa nhiều âm tiết) | 1.06 / 3.07 (theo từ) |
| BamiBERT | 20481 | 1.044 | 1.00 / 32.53% | 66.86% | 2.00 / 1.01 |
| XLM-R | 250002 | 1.153 | 5.10 / 34.24% | 63.15% | 1.77 / 1.13 |
| ViDeBERTa | 128000 | 1.158 | 2.86 / 14.55% | 84.35% | 1.24 / 1.05 |
| ViSoBERT | 15000 | 1.071 | 0.85 / 4.11% | 95.46% | 1.16 / 1.08 |
| BPE 32k của ta | 32000 | 1.012 | 0.06 / 29.43% | 70.56% | 1.00 / 1.04 |

Bản tokenizer PhoBERT lấy từ hai repo dẫn xuất (keepitreal/vietnamese-sbert, VoVanPhuc/sup-SimCSE-VietNamese-phobert-base), trùng md5, vì repo vinai bị khóa.

Phát hiện:
- PhoBERT (học trên báo, kiểu cũ) cắt từ kiểu mới gấp 3; BamiBERT (tokenizer PhoGPT) cắt mọi âm tiết kiểu cũ thành 2. Hai SOTA khóa vào hai quy ước ngược nhau.
- Văn bản không dấu bị cắt vụn 29-34% âm tiết ở hầu hết tokenizer; ViSoBERT (mạng xã hội, có nhiều chữ không dấu) chỉ 4%.

## 5. Giả thuyết (đề xuất, người dùng quyết định)

- H1 (mạnh nhất): góc nhìn có dấu và không dấu cho JEPA. Lý do: JEPA thất bại khi mục tiêu nhiều khả năng (JEPA Paradox); dấu khi có ngữ cảnh gần như một khả năng (93% tra bảng, 98.66% n-gram). Điều kiện: tokenizer giữ 1 âm tiết 1 vị trí cho cả hai bản. Chưa thấy ai làm (Việt, Ả Rập, Hebrew; 5 lượt tìm). Gần nhất: DiVRit (Hebrew, có giám sát, không phải pretrain).
- H1b: vocab đóng theo âm tiết (khoảng 6.5k âm tiết hợp lệ + 1.9k dạng không dấu + dự phòng ký tự cho chữ ngoại, số) cho khớp vị trí 1-1, embedding nhỏ (khoảng 8.4k x d).
- H2: span theo PMI làm đơn vị mask, không cần bộ tách từ. Có PMI-Masking (ICLR 2021) và cảnh báo "Should You Mask 15%".
- H3: chuẩn hóa vị trí dấu thanh trước khi gộp corpus; đo ảnh hưởng của quy ước dấu lên PhoBERT và BamiBERT trên benchmark (việc tiếp theo: đo kiểu dấu trong từng benchmark).
- H4 (tách âm tiết theo IPA): PhonemicBERT đã làm; bỏ hoặc phải khác rõ.
- Bỏ H5 (số chỉ 2.2-3.7%).
- Dữ liệu: Wikipedia tiếng Việt 56% bài là sơ khai loài do bot; cần lọc hoặc giảm trọng số.

## 6. Benchmark (measure_benchmarks.py, chỉ tập train; results/benchmarks_text.csv, results/benchmarks_top_other.json)

Nguồn tải (data/bench/): ura-hcmut/UIT-VSFC, presencesw/vinli_4_label (bản sao; tmnam20/ViNLI bị khóa), VinAIResearch/PhoNER_COVID19 (GitHub, syllable),
visolex/ViSpamReviews, visolex/ViSFD, visolex/VLSP2018-ABSA-Hotel, visolex/VLSP2018-ABSA-Restaurant, visolex/ViCTSD.

- Kiểu dấu: benchmark trộn hai kiểu giữa các văn bản (kiểu cũ 13-56%; PhoNER 100% kiểu cũ), hầu như không trộn trong một văn bản (dưới 0.1%).
  Phần âm tiết bị cắt vụn vì sai kiểu: tối đa 0.37% (BamiBERT trên PhoNER), 0.38% (PhoBERT trên ViNLI). Ảnh hưởng điểm số chắc nhỏ; H3 là việc dọn dữ liệu, không phải đóng góp.
- Gõ không dấu: hiếm, 0-4.2% văn bản (ABSA khách sạn 4.2%, ViSpam 2.0%). Lợi ích chịu nhiễu không dấu của H1 không hiện ra trên điểm benchmark thường; phải đo bằng phép thử xóa dấu nhân tạo.
- Chữ hoa: VSFC 100% chữ thường; còn lại 84-92% thường, 7-16% hoa chữ đầu, dưới 0.7% hoa hết.
- Chữ khác (teencode, chữ ngoại): 8.1% (ViSpam), 8.5% (ViSFD); phổ biến: ko, k, đc, dc, ok, sp, shop, ship.

## 7. Tokenizer âm tiết nháp (syllable_tokenizer.py; results/syl_vocab/)

- Dựng từ 20M đơn vị VietNews + 20M Wikipedia (bỏ bài sơ khai loài), âm tiết xuất hiện từ 3 lần.
- Vocab: flag 8616 (7062 âm tiết + 619 dạng không dấu + 930 ký tự dự phòng + 5 đặc biệt); separate 14100.
- Kiểm tra: "Nguoi dan khong dong y" mã hóa ra đúng bare_ids của "Người dân không đồng ý" (khớp 1-1).
- Token trên mỗi đơn vị (ta flag / BamiBERT / ViSoBERT): VSFC 1.056/1.067/1.010; ViNLI 1.284/1.055/1.090; Wiki 1.568/1.177/1.217.
  Dài hơn do dự phòng theo ký tự: "Trump" 5 token, "2015" 4 token, "ko" 2 token.
- [UNK]: ViSpam 2.54%, ABSA nhà hàng 1.26%; 74-85% là emoji (báo và Wikipedia không có emoji).
- flag và separate gần như bằng nhau về số token (chênh tối đa 0.007), separate tốn thêm 5.5k token.
- Đề xuất (người dùng quyết): dự phòng bằng BPE nhỏ chỉ cho đơn vị không phải âm tiết; thêm emoji theo luật Unicode; chọn flag.

## 8. VTSNLP/vietnamese_curated_dataset (người dùng định hướng làm corpus pretrain cuối, 2026-12-18)

- Thẻ dataset: 12.169.131 tài liệu, 65.5GB văn bản (34.6GB parquet, 132 shard); nguồn C4-vi, OSCAR-2301 vi, Wikipedia vi, tin tức binhvq
  (cùng nguồn báo của PhoBERT); NeMo Curator: sửa Unicode, khử trùng khớp nguyên văn, lọc theo luật và theo classifier; cột domain (25 lĩnh vực).
  Thẻ không ghi license; chỉ nêu khử trùng nguyên văn (không nêu khử trùng gần giống).
- Shard 0 (inspect_curated.py; results/curated_shard0.json): 92.191 tài liệu, trung vị 2743 ký tự; bài sơ khai loài 0.55% (Wiki thô 56%);
  100% NFC; kiểu dấu cũ 6.64%; tài liệu gõ không dấu 0.08%; chữ khác 5.48% (camera, tp, vn, game, usd; ít teencode).
- Trùng câu (từ 8 chữ, nguyên văn) với 8 benchmark (mọi tập): 34 tài liệu ở shard 0 (ViNLI 18, ViSpam 12, PhoNER 2, ViCTSD 2);
  ước khoảng 4.5 nghìn trên toàn bộ: phải loại trước khi pretrain.
- 5 shard khác (20, 50, 80, 110, 131; lấy 2 row group mỗi shard, lệnh tạm không lưu): kiểu dấu cũ 0.1-13%, chữ khác 4-7.6%; có lọt trang tiếng Anh.
- Các bộ khác của VTSNLP: instruct_*, MCQ, dialog/nvidia_*_trans là dữ liệu fine-tune cho model sinh (nhiều bộ dịch máy), không hợp pretrain encoder.
  base_vanhoc_general 975MB, base_vbpl_full 584MB, base_yTe 181MB là văn bản thô theo lĩnh vực, có thể thêm cho đa dạng.

## 9. Tokenizer bản 2 (2026-12-18 16:40; results/syl_vocab/vocab.json, build_stats.json; results/benchmarks_text.csv)

- Dựng từ 8 shard curated (0, 13, 26, 39, 52, 66, 79, 92; 53.0M đơn vị) + VOZ (20.0M đơn vị). Kế hoạch là 10 shard; 105 và 118 tải xong sau, chưa dùng.
- Vocab 16.864: 10.389 âm tiết, 661 dạng không dấu, 336 dấu câu/ký hiệu, 1.727 emoji, 3.999 BPE dự phòng, 37 dạng không dấu của BPE.
- Chữ hoa theo cách flag (case_id 0 thường, 1 Hoa đầu, 2 HOA HẾT, 3 lẫn lộn).
- ko, đc, dc, k, ok, sp, mn, shop, ship, trump, iphone, 2015 đều 1 token; emoji 1 token.
- Token trên mỗi đơn vị (ta / BamiBERT / ViSoBERT): VSFC 1.018/1.067/1.010; ViNLI 1.063/1.055/1.090; ViSpam 1.144/1.309/1.049;
  ViSFD 1.026/1.098/1.011; Wiki 1.188/1.177/1.217. [UNK] tối đa 0.27% (ViSpam), 0.54% (Wiki).

- Dựng lại 2026-12-19 với đủ 10 shard (thêm 105, 118; 51.0M đơn vị curated + 20.0M VOZ): vocab 16.759 (10.279 âm tiết, 654 dạng không dấu,
  345 dấu câu/ký hiệu, 1.727 emoji, 3.999 BPE, 37 dạng không dấu của BPE). Số token trên mỗi đơn vị gần như không đổi (ViSpam 1.144 thành 1.145,
  ViSFD 1.026 thành 1.027, ABSA nhà hàng 1.032 thành 1.031); results/syl_vocab và results/benchmarks_text.csv đã ghi đè bằng bản 10 shard.
