# Pretrain encoder tiếng Việt bằng học tự giám sát JEPA: kế hoạch và tiến độ

Cập nhật 2026-12-22. Tài liệu cho thành viên nhóm theo dõi tiến độ. Mọi kết quả model là trên tập val; tập test của
các benchmark chưa được mở và chỉ chấm một lần ở giai đoạn cuối. Chi tiết từng lần chạy: [NOTES.md](NOTES.md).

## 1. Hướng nghiên cứu

Đề tài: xây dựng mô hình ngôn ngữ pretrain (encoder, kiến trúc kiểu BERT) cho tiếng Việt bằng học tự giám sát
Joint-Embedding Predictive Architecture (JEPA). Câu hỏi chính: mục tiêu JEPA (đoán vector biểu diễn của đoạn bị che)
so với mục tiêu Masked Language Modeling (MLM, đoán token bị che) cho biểu diễn tốt hơn hay kém hơn trên benchmark
tiếng Việt, và cần thay đổi gì để JEPA dùng được cho văn bản.

Các cấu hình được so sánh, cùng encoder, cùng dữ liệu, cùng batch ở mọi step. MLM, JEPA, Hybrid là ba cấu hình chính;
hai cấu hình data2vec thêm ở vòng 2 để tham chiếu:

| Cấu hình | Mô tả | Nguồn gốc |
|---|---|---|
| MLM | BERT gốc: che 15% token rời rạc, đoán token bằng LM head | Devlin và cộng sự 2019 |
| JEPA | I-JEPA gốc áp dụng cho văn bản: che 4 target block liền nhau, predictor đoán vector của target encoder (EMA) | Assran và cộng sự 2023 |
| Hybrid | train một encoder bằng cả hai mục tiêu cùng lúc, loss cộng lại (mục 3.6) | gần với Predict and Reconstruct 2026, khác biệt ở mục 3.6 |
| data2vec | che và đọc câu như BERT, nhưng đoán vector của target encoder thay vì đoán token (mục 3.7) | Baevski và cộng sự 2022 |
| Hybrid kiểu data2vec | MLM cộng data2vec, chung một lượt chạy encoder (mục 3.7) | ghép của nhóm |

Bối cảnh tài liệu: JEPA thuần trên văn bản được ghi nhận là bị collapse (bản T-JEPA trong bài JEPA Paradox 2026); data2vec
(hồi quy vector thuần) và các bản lai với MLM (Pantagruel, Predict and Reconstruct, LLM-JEPA) thì dùng được. Chưa tìm
thấy công trình JEPA nào cho tiếng Việt.

Lộ trình:

| Giai đoạn | Nội dung | Trạng thái |
|---|---|---|
| 1 | So sánh MLM, JEPA, Hybrid ở cỡ nhỏ (7,45 triệu tham số), đo collapse và linear probe | xong |
| 2 | Sửa collapse của JEPA, mỗi lần đổi đúng một yếu tố | vòng 1 (JEPA) và vòng 2 (Hybrid) xong, đang thêm seed (mục 4.4) |
| 3 | Ablation: hình dạng target block (1x32, 2x16, 4x8, 8x4), MLM cùng thời gian train với Hybrid, nhiều seed | MLM cùng thời gian train xong, 3 seed (mục 4.4); phần còn lại chưa |
| 4 | Full train cỡ base (110 đến 135 triệu tham số) trên corpus lớn, fine-tune và so với PhoBERT, ViSoBERT, BamiBERT | chưa |

## 2. Dữ liệu

### 2.1 Tokenizer

Tokenizer mức âm tiết (bản 2), vocab 16.759: 5 token đặc biệt ([PAD], [UNK], [CLS], [SEP], [MASK]), 10.279 âm tiết,
1.727 emoji, khoảng 4.000 token BPE dự phòng cho chữ không phải âm tiết (tên riêng, số, chữ nước ngoài). Văn bản được
chuẩn hóa NFC và đổi dấu thanh kiểu cũ sang kiểu mới (hoá thành hóa). Mọi chữ hạ chữ thường; kiểu chữ hoa ghi riêng
bằng case_id (0 thường, 1 Hoa đầu, 2 HOA HẾT, 3 lẫn lộn), có embedding riêng cộng vào embedding token.

Nguồn: tokenizer/vocab/build_stats.json, các khóa vocab_size, syllables, emojis, bpe_tokens.

### 2.2 Dữ liệu pretrain

Ba miền, mỗi miền khoảng 52 triệu token train và 1 triệu token val. Tài liệu được gán ngẫu nhiên vào train, val
(VietNews dùng sẵn ranh giới train, validation của bộ dữ liệu). Mọi tài liệu có câu (từ 8 chữ) trùng nguyên văn với 8
benchmark đánh giá đã bị loại trước khi token hóa.

Bảng 1. Dữ liệu pretrain theo miền (split train).

| Miền | Nguồn | Token | Tài liệu | Token [UNK] | Tài liệu bị loại vì trùng benchmark |
|---|---|---|---|---|---|
| news | VietNews, phần nội dung bài báo | 52.257.162 | 90.943 | 0,0038% | 2 |
| forum | VOZ-HSD, bình luận diễn đàn VOZ | 52.024.427 | 1.598.394 | 0,0403% | 35 |
| wiki | Wikipedia tiếng Việt 2023-11-01, bỏ bài dưới 20 chữ và bài sơ khai về loài | 51.240.032 | 95.526 | 0,5475% | 16 |
| tổng | | 155.521.621 | 1.784.863 | | 53 |

Nguồn: results/analysis/data_stats.json, khóa cache.<miền>_train, trường tokens, docs; data/pretrain_cache/meta.json, khóa
domains.<miền>.train, trường unk_pct, dropped_bench_docs.

Các nguồn không có nhãn chủ đề (VietNews chỉ có tiêu đề, tóm tắt, nội dung; Wikipedia chỉ có tiêu đề; VOZ-HSD chỉ có nhãn
HATE và CLEAN do model gán), nên phân bố được mô tả theo miền. Corpus dự kiến cho giai đoạn 4 có nhãn chủ đề (mục 2.4).

Khi train, mỗi hàng của batch chọn ngẫu nhiên một miền rồi lấy một cửa sổ 128 token liên tiếp, các tài liệu nối nhau
và ngăn bởi [SEP]. Seq len vì vậy luôn là 128; bảng dưới mô tả độ dài tài liệu gốc và số tài liệu trong một cửa sổ.

Bảng 2. Độ dài tài liệu (token, không tính [SEP]) và cửa sổ 128 token, split train.

| Miền | p10 | p50 | p90 | p99 | trung bình | cửa sổ có ranh giới tài liệu | tài liệu mỗi cửa sổ |
|---|---|---|---|---|---|---|---|
| news | 269 | 495 | 1.002 | 1.420 | 573,6 | 22,27% | 1,22 |
| forum | 6 | 21 | 68 | 174 | 31,6 | 95,25% | 4,93 |
| wiki | 45 | 131 | 1.226 | 6.171 | 535,4 | 18,31% | 1,24 |

Nguồn: results/analysis/data_stats.json, khóa cache.<miền>_train, trường doc_tokens (p10, p50, p90, p99, mean),
windows_with_boundary_pct, docs_per_window_mean.

Đọc: news và wiki phần lớn là văn bản dài, một cửa sổ thường nằm trọn trong một tài liệu; forum là bình luận ngắn (trung
vị 21 token), một cửa sổ chứa trung bình gần 5 bình luận. Mỗi lần pretrain đọc 20.000 x 128 x 128 = 327,7 triệu token,
khoảng 2,1 lượt qua dữ liệu train.

### 2.3 Benchmark đánh giá (linear probe)

Bảng 3. Benchmark dùng cho linear probe (train dùng để học lớp tuyến tính, val dùng để chấm).

| Benchmark | Bài toán | Train | Val | Token mỗi câu, p50 / p99 | Nhãn |
|---|---|---|---|---|---|
| UIT-VSFC | cảm xúc của phản hồi sinh viên, 3 lớp | 11.426 câu | 1.583 câu | 12 / 53 | positive 49,4%, negative 46,6%, neutral 4,0% |
| ViNLI | suy luận ngôn ngữ tự nhiên, 4 lớp | 24.376 cặp | 3.009 cặp | câu 1: 33 / 81; câu 2: 23 / 59 | 4 lớp, mỗi lớp 25% |
| PhoNER_COVID19 | nhận dạng thực thể mức âm tiết, 10 loại, nhãn BIO | 5.027 câu | 2.000 câu | 32 / 89 | 77,2% số chữ mang nhãn O |

Nguồn: results/analysis/data_stats.json, khóa probe.<benchmark>_train, trường tokens (p50, p99), labels; số câu từ
data/probe/meta.json. Phân bố nhãn tính trên train.

Không câu nào vượt 128 token; 5 câu PhoNER dài được tách thành 2 đoạn tại ranh giới chữ (data/probe/meta.json).

### 2.4 Corpus dự kiến cho full train (giai đoạn 4)

VTSNLP/vietnamese_curated_dataset: 12.169.131 tài liệu, 65,5 GB văn bản, gồm C4 tiếng Việt, OSCAR-2301, Wikipedia và
báo binhvq (cùng nguồn báo với PhoBERT), đã sửa Unicode, khử trùng nguyên văn và lọc chất lượng (thẻ dataset). Ước
khoảng 14 tỉ token (4,55 byte mỗi token, đo trên 1.000 tài liệu của shard 0). Mỗi tài liệu có nhãn domain (25 chủ đề).

Bảng 4. Phân bố chủ đề trên 10 shard đã tải về (10 trên 132 shard, 921.904 tài liệu), 10 chủ đề lớn nhất theo số ký tự.

| Chủ đề | Tài liệu | Ký tự |
|---|---|---|
| People_and_Society | 6,93% | 10,39% |
| Health | 7,28% | 7,39% |
| Arts_and_Entertainment | 7,71% | 7,22% |
| Books_and_Literature | 3,20% | 7,01% |
| News | 6,36% | 6,79% |
| Sports | 6,57% | 5,27% |
| Food_and_Drink | 5,56% | 5,07% |
| Sensitive_Subjects | 6,28% | 4,94% |
| Business_and_Industrial | 5,10% | 4,88% |
| Computers_and_Electronics | 4,21% | 4,52% |

Nguồn: results/analysis/data_stats.json, khóa vtsnlp.by_domain, 10 dòng đầu, trường docs_pct, chars_pct. 15 chủ đề còn lại
chiếm 36,52% số ký tự, nhỏ nhất là Online_Communities (0,47%).

Việc cần làm trước full train: loại tài liệu trùng câu với benchmark (khoảng 4.500 tài liệu, ước từ shard 0), khử trùng
với các nguồn khác (Wikipedia, báo), chuẩn hóa dấu thanh (6,64% văn bản ở shard 0 dùng kiểu cũ), đổi cách nạp dữ liệu
(14 tỉ token không vừa bộ nhớ thiết bị). Nguồn: VI_ENCODER_NOTES.md, mục 8.

## 3. Kiến trúc

Mục này đi từ nhỏ đến lớn: một khối Transformer (3.1), encoder gồm 4 khối (3.2), rồi các phần gắn quanh encoder khi
pretrain theo MLM và JEPA (3.3 đến 3.5), và cách Hybrid ghép hai mục tiêu (3.6). Encoder giống hệt nhau ở cả ba cấu hình; ba cấu hình chỉ khác phần gắn quanh
encoder và đáp án dùng để tính loss. Trong các bảng, T là số token của chuỗi đưa vào (128, hoặc 96 với context encoder
của JEPA), bỏ qua chiều batch.

### 3.1 Một khối Transformer (pre-LN)

Pre-LN là cách đặt LayerNorm (LN) ở đầu mỗi nhánh, trước attention và trước FFN; Post-LN (Transformer gốc, BERT gốc)
đặt LN sau phép cộng residual. Pre-LN có gradient ổn định hơn và train được cả khi không có warmup (Xiong và cộng sự
2020).

$$\text{Pre-LN: } h = x + \mathrm{Attn}(\mathrm{LN}(x)),\quad y = h + \mathrm{FFN}(\mathrm{LN}(h)) \qquad
\text{Post-LN: } h = \mathrm{LN}(x + \mathrm{Attn}(x)),\quad y = \mathrm{LN}(h + \mathrm{FFN}(h))$$

Bảng 5. Các thành phần của một khối (d_model 256, 4 head, FFN 1024).

| Thành phần | Vào | Ra | Tham số |
|---|---|---|---|
| LN 1 | [T, 256] | [T, 256] | 512 |
| Q, K, V (một ma trận 256 x 768) | [T, 256] | 3 x [T, 256] | 197.376 |
| self-attention 4 head, RoPE trên Q và K | 3 x [T, 256] | [T, 256] | 0 |
| output projection (256 x 256), cộng residual | [T, 256] | [T, 256] | 65.792 |
| LN 2 | [T, 256] | [T, 256] | 512 |
| FFN (256 x 1024, GELU, 1024 x 256), cộng residual | [T, 256] | [T, 256] | 525.568 |
| tổng một khối | | | 789.760 |

RoPE (rotary position embedding) đưa vị trí vào bằng cách xoay Q và K theo số thứ tự token, nên không có bảng embedding
vị trí.

### 3.2 Encoder

Bảng 6. Encoder dùng chung cho cả ba cấu hình.

| Tầng | Vào | Ra | Tham số |
|---|---|---|---|
| token embedding (16.759 x 256) | T token id | [T, 256] | 4.290.304 |
| case embedding (4 x 256), cộng vào token embedding | T case_id | [T, 256] | 1.024 |
| 4 khối Transformer (Bảng 5) | [T, 256] | [T, 256] | 3.159.040 |
| LN cuối | [T, 256] | [T, 256] | 512 |
| tổng encoder | | | 7.450.880 |

Đầu vào là T token, đầu ra là T vector, mỗi vector 256 số. Sau pretrain chỉ giữ phần này để đánh giá.

"BERT gốc" trong tài liệu này chỉ mục tiêu pretrain MLM (che 15%, 80/10/10, cross-entropy). Encoder khác BERT-base ở:
cỡ nhỏ (4 khối, d 256 so với 12 khối, d 768), Pre-LN thay Post-LN, RoPE thay embedding vị trí học được, có case
embedding, không có segment embedding và không có next sentence prediction (như RoBERTa).

### 3.3 Phần gắn quanh encoder khi pretrain

Bảng 7. So sánh MLM và JEPA khi pretrain. Hybrid ghép cả hai cột (mục 3.6).

| | MLM | JEPA |
|---|---|---|
| encoder được train bằng gradient | encoder | encoder, gọi là context encoder |
| encoder đọc gì | 128 token, trong đó 19 token bị thay (80% bằng [MASK], 10% bằng token ngẫu nhiên, 10% giữ nguyên) | 96 token nhìn thấy; 32 token bị che (4 đoạn x 8 token liền nhau) bị bỏ hẳn, không có [MASK] |
| phần gắn thêm | LM head như BERT gốc: Linear 256 x 256, GELU, LayerNorm, nhân với ma trận token embedding (weight tying), cộng bias đầu ra; thêm 83.063 tham số. Các lần chạy ở mục 4.1 đến 4.3 dùng bản cũ chỉ có phép nhân, không thêm tham số | predictor (3.4), 462.848 tham số; target encoder (3.5) |
| đầu ra ở mỗi vị trí bị che | phân phối xác suất trên 16.759 token | một vector 256 số |
| đáp án | token gốc trong dữ liệu | vector của target encoder ở vị trí đó, khi target encoder đọc cả 128 token |
| loss | cross-entropy | trung bình bình phương sai khác |
| bỏ đi sau pretrain | LM head | predictor, target encoder (giữ lại để so sánh) |

$$\mathcal{L}_{\mathrm{MLM}} = -\frac{1}{|M|}\sum_{i \in M} \log p_\theta(x_i \mid \tilde{x}), \qquad
\mathcal{L}_{\mathrm{JEPA}} = \frac{1}{32 \cdot 256}\sum_{i=1}^{32} \lVert \hat{s}_i - \mathrm{sg}(s_i) \rVert_2^2$$

với $M$ là tập vị trí bị che, $\tilde{x}$ là câu đã che, $\hat{s}_i$ là vector predictor đoán, $s_i$ là vector target,
$\mathrm{sg}$ là stop-gradient (đáp án không nhận gradient).

### 3.4 Predictor (chỉ có ở JEPA và Hybrid)

Predictor là một Transformer nhỏ (2 khối, d_model 128, 4 head, FFN 512). Nó nhận vector của 96 token context và đoán
vector của các token bị che. Mỗi đoạn bị che được đoán riêng, như I-JEPA. Với một đoạn 8 token:

Bảng 8. Predictor xử lý một đoạn bị che.

| Bước | Ra | Tham số |
|---|---|---|
| vector của 96 token context (đầu ra context encoder) | [96, 256] | |
| predictor_embed (256 x 128) | [96, 128] | 32.896 |
| nối thêm 8 mask token: cùng một vector học được, khác nhau nhờ RoPE theo vị trí của 8 token bị che | [104, 128] | 128 |
| 2 khối Transformer (d 128) | [104, 128] | 396.544 |
| lấy 8 vị trí mask, LN | [8, 128] | 256 |
| predictor_proj (128 x 256) | [8, 256] | 33.024 |

Bốn đoạn chạy song song, ghép lại được 32 vector dự đoán [32, 256]. Tổng predictor 462.848 tham số.

### 3.5 Target encoder (chỉ có ở JEPA và Hybrid)

Cùng kiến trúc với encoder (Bảng 6), đọc cả 128 token. Trọng số không train bằng gradient mà cập nhật sau mỗi step bằng
trung bình trượt mũ (EMA) của context encoder:

$$\bar{\theta}_{t+1} = m_t\,\bar{\theta}_t + (1 - m_t)\,\theta_{t+1}$$

với $\theta$ là context encoder, $\bar{\theta}$ là target encoder, momentum $m_t$ tăng tuyến tính từ 0,996 lên 1,0.
Đầu ra của target encoder qua layer norm không tham số, rồi lấy 32 vị trí bị che làm đáp án [32, 256].

Bảng 9. Số tham số và chi phí.

| Cấu hình | Tham số được train | Target encoder (EMA) | ms/step (TPU v5e-1) | So với MLM |
|---|---|---|---|---|
| MLM | 7.450.880 | không có | 10,43 | 1,00 |
| JEPA | 7.913.728 | 7.450.880 | 20,25 | 1,94 |
| Hybrid | 7.913.728 | 7.450.880 | 29,80 | 2,86 |

Nguồn: results/checks/checks.json, các dòng số tham số; results/main/main_<cấu hình>_s0_summary.json, trường
ms_per_step_train. Ô "không có": MLM không có target encoder.

### 3.6 Hybrid

Hybrid train một encoder bằng cả hai mục tiêu cùng lúc: MLM giữ encoder không collapse vì đáp án là token thật, JEPA thêm
việc đoán biểu diễn của cả đoạn liền nhau. Chỉ có một bộ trọng số encoder; mỗi step encoder chạy hai lần trên cùng một
batch, mỗi lần với một cách che.

Bảng 10. Một step của Hybrid, tính cho một câu 128 token.

| Bước | Vào | Đi qua | Ra |
|---|---|---|---|
| 1. nhánh MLM | câu gốc với 19 vị trí bị thay (Bảng 7, cột MLM) | encoder, lấy 19 vị trí che, LM head | loss MLM |
| 2. nhánh JEPA, dự đoán | câu gốc bỏ 32 token, còn 96 | encoder (cùng trọng số với bước 1), predictor | 32 vector dự đoán [32, 256] |
| 3. nhánh JEPA, đáp án | câu gốc đủ 128 token | target encoder, không tính gradient | 32 vector target [32, 256] |
| 4. loss tổng | loss MLM, loss JEPA | cộng với trọng số $\lambda = 1$ | một số |
| 5. cập nhật | loss tổng | một lần backward, gradient clipping, AdamW | encoder và predictor mới |
| 6. EMA | encoder mới | công thức EMA ở mục 3.5 | target encoder mới |

$$\mathcal{L}_{\mathrm{Hybrid}} = \mathcal{L}_{\mathrm{MLM}} + \lambda\,\mathcal{L}_{\mathrm{JEPA}}, \qquad \lambda = 1$$

Ví dụ train loss ghi ở step 20.000: 2,454 + 1 x 0,774 = 3,228. 19 vị trí che của MLM và 32 vị trí che của JEPA được chọn độc
lập. Nhánh JEPA đọc câu gốc, không thấy [MASK] của nhánh MLM.

Bảng 11. Tham số nào nhận gradient từ loss nào trong Hybrid.

| Tham số | Từ loss MLM | Từ loss JEPA |
|---|---|---|
| encoder (token embedding, case embedding, 4 khối, LN cuối) | có | có |
| phần riêng của LM head kiểu BERT (dùng từ mục 4.4) | có | không |
| predictor | không | có |
| target encoder | không | không, chỉ cập nhật bằng EMA |

Chi phí 2,86 lần MLM (Bảng 9) đến từ ba lượt chạy encoder mỗi step (bước 1, 2, 3) cộng predictor. Sau pretrain chỉ giữ
encoder, nên lúc sử dụng Hybrid có chi phí bằng MLM.

Vì sao Hybrid không collapse hoàn toàn: nếu mọi vector của encoder giống nhau thì loss JEPA có thể về 0, nhưng LM head khi đó
chỉ đoán được theo tần suất token, và loss MLM trên val khoảng 7,11. Loss tổng khoảng 7,11, cao hơn nhiều so với mức Hybrid
đạt được là 2,463 + 0,772 = 3,235, nên lời giải tầm thường không còn có lợi. Lập luận này chỉ loại complete collapse;
dimensional collapse phải đo bằng erank (mục 4.3).

Nguồn: jepa.py, hàm total_loss và make_train_step; results/main/main_hybrid_s0_log.jsonl, dòng step 20000, trường loss_mlm,
loss_jepa, loss, val_mlm_mean, val_jepa_mean; results/analysis/collapse_floor.json, trường val_ce_unigram_mean.

Bảng 12. Cách ghép hai mục tiêu so với hai công trình gần nhất.

| | Hybrid của nhóm | Predict and Reconstruct | Pantagruel (phần văn bản) |
|---|---|---|---|
| loss tổng | MLM + $\lambda$ JEPA, $\lambda = 1$ cố định | $(1-\lambda)$ MLM + $\lambda$ JEPA, $\lambda$ học được (qua sigmoid) | L2 + $\lambda$ MLM, $\lambda$ giảm tuyến tính rồi giữ nguyên |
| loss giữa hai vector | trung bình bình phương sai khác | 1 trừ cosine | khoảng cách L2 |
| loss MLM tính từ | encoder, lượt chạy riêng trên câu có [MASK] | encoder dùng chung, đọc cả câu đã che | decoder của student, không cần lượt chạy thứ hai |
| target | EMA, layer cuối | EMA, bài không nêu layer | EMA, trung bình các layer cuối |
| predictor | Transformer 2 khối, d 128 | 6 layer, d 512 | decoder convolution nhẹ |
| so với chỉ MLM | xem mục 4.2 và 4.3 | linear probe gần bằng: SST-2 67,55 so với 68,69; MNLI 50,82 so với 51,36; MRPC F1 63,09 so với 59,84 | chưa tìm thấy so sánh trực tiếp trong phần đã đọc |

Nguồn: Predict and Reconstruct (arXiv 2606.05173), mục 3.2 công thức 1 đến 8, mục 4.1, Bảng 3; Pantagruel (arXiv 2601.05911
v2), mục 3.1 và 3.2. LLM-JEPA cũng cộng loss JEPA vào loss token, nhưng cho LLM đoán token kế tiếp và trên cặp văn bản, code.

### 3.7 data2vec và Hybrid kiểu data2vec

data2vec train encoder giống MLM ở đầu vào và giống JEPA ở đáp án: encoder đọc câu có [MASK] như BERT, nhưng ở mỗi vị trí che
nó đoán vector của target encoder thay vì đoán token.

Bảng 13. data2vec khác JEPA ở đâu.

| | JEPA | data2vec |
|---|---|---|
| vị trí bị che | 4 đoạn x 8 token liền nhau (32 token) | 19 token rời rạc, đúng các vị trí của MLM |
| encoder đọc gì | 96 token còn lại, không có [MASK] | đủ 128 vị trí, token bị che được thay như BERT |
| phần dự đoán | predictor Transformer, 462.848 tham số | regression head: Linear 256 x 512, GELU, Linear 512 x 256; 262.912 tham số |
| target | đầu ra layer cuối của target encoder, layer norm | đầu ra FFN của cả 4 khối trong target encoder, layer norm từng khối, rồi lấy trung bình |
| loss | trung bình bình phương sai khác | trung bình bình phương sai khác |

Nguồn: jepa.py, các hàm jepa_forward, data2vec_forward, data2vec_targets; code gốc fairseq, examples/data2vec.

Hybrid kiểu data2vec cộng loss MLM và loss data2vec, $\lambda = 1$. Hai loss dùng chung một lượt chạy encoder trên cùng câu có
[MASK], nên mỗi step chỉ tốn 1,32 lần MLM, trong khi Hybrid tốn 2,82 lần (Bảng 17).

Khác bản gốc: learning rate, warmup và EMA dùng chung với các cấu hình khác (bản gốc: learning rate 2e-4, EMA 0,999 đến
0,9999 trong 1 triệu step); loss L2 thay smooth L1; trung bình 4 trên 4 layer (bản gốc 10 trên 12).

### 3.8 Cấu hình train chung

AdamW (beta 0,9 và 0,98, eps 1e-6, weight decay 0,01 cho ma trận và embedding), learning rate
$\eta_s = 10^{-3} \cdot \min(1, (s+1)/W) \cdot (1 - s/20000)$ với warmup $W = 2000$ (đỉnh thực tế $9 \cdot 10^{-4}$ ở step
2.000), gradient clipping 1,0, batch 128, seq len 128, 20.000 step, seed 0. Tham số và optimizer fp32, nhân ma trận
bf16. Batch của step $s$ sinh từ fold_in(seed, s) nên mọi cấu hình nhận đúng cùng dữ liệu; chạy lại hoặc resume từ
checkpoint cho kết quả trùng từng bit (kiểm trên CPU và trên TPU ở hai session khác nhau).

## 4. Kết quả

Mục 4.4 là kết quả mới nhất, dùng LM head kiểu BERT và có 3 seed cho các cấu hình chính. Mục 4.1 đến 4.3 là lần chạy đầu
(2026-12-21, seed 0, LM head cũ), giữ lại để theo dõi; không so trực tiếp số của hai nhóm mục này.

Hai thước đo dùng trong mục này:

- Effective rank (erank, RankMe): lấy 16.384 vector token val ở đầu ra encoder, tính trị riêng $\lambda_k$ của ma trận
  hiệp phương sai, $p_k = \lambda_k / \sum_j \lambda_j$, $\mathrm{erank} = \exp(-\sum_k p_k \log p_k)$. Là số chiều thực sự
  được dùng, tối đa 256; bằng 1 là collapse hoàn toàn. Không cần nhãn, đo mỗi 2.000 step.
- Linear probe: encoder đóng băng, chỉ train một lớp tuyến tính (hồi quy logistic) trên tập train của benchmark, chấm
  trên val. Vector câu là trung bình vector token; ViNLI dùng [u, v, |u - v|, u nhân v] (kiểu SentEval); PhoNER dùng
  vector token đầu của mỗi chữ. Hệ số phạt C chọn trong 0,01 đến 1.000 trên 10% train giữ lại. Mốc sàn: encoder khởi tạo
  ngẫu nhiên.

### 4.1 Pretrain

Bảng 14. Pretrain 20.000 step, giá trị ở step cuối.

| Cấu hình | val loss MLM | val loss JEPA | erank token | cos trung bình giữa vector câu |
|---|---|---|---|---|
| MLM | 2,473 | không có | 183,0 | 0,295 |
| JEPA | không có | 0,0885 | 15,0 | 0,597 |
| Hybrid | 2,463 | 0,772 | 175,6 | 0,277 |

Nguồn: results/main/main_<cấu hình>_s0_log.jsonl, dòng step 20000, trường val_mlm_mean, val_jepa_mean, erank_enc_tok,
cos_enc_sent. Ô "không có": cấu hình không có nhánh đó. Loss MLM và loss JEPA không so được với nhau.

### 4.2 Linear probe

Bảng 15. Linear probe trên val (encoder của từng cấu hình; target encoder cho số gần như trùng).

| Encoder | ViNLI accuracy | PhoNER entity F1 | UIT-VSFC macro-F1 |
|---|---|---|---|
| khởi tạo ngẫu nhiên | 0,475 | 0,345 | 0,706 |
| MLM | 0,548 | 0,734 | 0,679 |
| JEPA | 0,505 | 0,439 | 0,677 |
| Hybrid | 0,573 | 0,756 | 0,702 |

Nguồn: results/probe2/<run>__encoder.json, trường tasks.vinli.accuracy, tasks.phoner.entity_f1, tasks.vsfc.macro_f1.

Đọc: Hybrid hơn MLM ở cả 3 benchmark ở cùng số step, nhưng tốn 2,86 lần tính toán; cần một bản MLM cùng chi phí để tách
phần đóng góp của nhánh JEPA. UIT-VSFC không phân biệt được các encoder (encoder ngẫu nhiên đạt 0,706, vì cảm xúc ở bộ
này chủ yếu nằm ở từ ngữ), nên ViNLI và PhoNER là thước đo chính. Một seed pretrain; sai số do cỡ val của ViNLI khoảng
0,009.

### 4.3 Hybrid theo step

Bảng 16. Hybrid và MLM theo step, trên val.

| step | loss MLM của MLM | loss MLM của Hybrid | loss JEPA của Hybrid | erank token của MLM | erank token của Hybrid |
|---|---|---|---|---|---|
| 2.000 | 3,761 | 3,753 | 0,670 | 112,1 | 94,5 |
| 6.000 | 3,023 | 2,949 | 0,773 | 167,2 | 161,0 |
| 12.000 | 2,685 | 2,650 | 0,783 | 181,1 | 175,0 |
| 20.000 | 2,473 | 2,463 | 0,772 | 183,0 | 175,6 |

Nguồn: results/main/main_mlm_s0_log.jsonl và results/main/main_hybrid_s0_log.jsonl, dòng step 2000, 6000, 12000, 20000,
trường val_mlm_mean, val_jepa_mean, erank_enc_tok.

Đọc:

- Encoder của Hybrid không collapse: erank 175,6, gần MLM (183,0) và xa JEPA (15,0).
- Thêm nhánh JEPA không làm hại việc đoán token: loss MLM của Hybrid thấp hơn một chút ở cả 4 mốc. Phần thấp hơn này chỉ có
  với LM head cũ; với LM head kiểu BERT hai bên gần bằng nhau (mục 4.4).
- Loss JEPA của Hybrid (0,772) cao hơn của JEPA (0,0885), nhưng đó không phải là kém hơn: loss của JEPA thấp vì các vector
  target đã gần giống nhau. Loss JEPA thấp không chứng tỏ biểu diễn tốt, nên phải đọc kèm erank và linear probe.
- Nhánh JEPA trong Hybrid mới học được ít. Vector target đã qua layer norm nên đoán toàn số 0 cho loss xấp xỉ 1,0; 0,772 chỉ
  thấp hơn mức đó 23%.

### 4.4 Vòng 2 (2026-12-22): LM head kiểu BERT, các bản Hybrid, 3 seed

Mọi cấu hình train 20.000 step, trừ MLM 57.000 step. Bản này có thời gian train bằng Hybrid (10,1 và 10,0 phút), dùng để kiểm tra
Hybrid hơn MLM nhờ nhánh JEPA hay chỉ nhờ được train lâu hơn.

Bảng 17. Mọi cấu hình của vòng 2, seed 0, trên val.

| Cấu hình | ms/step | loss MLM | erank token | ViNLI accuracy | PhoNER entity F1 |
|---|---|---|---|---|---|
| khởi tạo ngẫu nhiên | | | | 0,475 | 0,346 |
| MLM | 10,66 | 2,467 | 173,5 | 0,537 | 0,743 |
| MLM, 57.000 step | 10,66 | 2,256 | 166,1 | 0,536 | 0,712 |
| Hybrid gốc | 30,05 | 2,471 | 170,5 | 0,546 | 0,751 |
| Hybrid + warmup 4.000 | 30,00 | 2,462 | 170,3 | 0,551 | 0,760 |
| Hybrid + target trung bình 4 layer | 31,02 | 2,470 | 167,3 | 0,565 | 0,768 |
| Hybrid + target instance norm | 29,98 | 2,473 | 168,7 | 0,556 | 0,755 |
| Hybrid kiểu data2vec | 14,03 | 2,496 | 175,9 | 0,553 | 0,734 |
| data2vec | 12,23 | | 40,1 | 0,489 | 0,556 |

Nguồn: results/round2/<run>_log.jsonl, dòng cuối, trường ms_per_step, val_mlm_mean, erank_enc_tok;
results/probe3/<run>__encoder.json, trường tasks.vinli.accuracy, tasks.phoner.entity_f1. Ô trống: encoder ngẫu nhiên không
train; data2vec không có LM head.

Bảng 18. Các cấu hình có 3 seed (0, 1, 2), trung bình ± độ lệch chuẩn mẫu, trên val.

| Cấu hình | ViNLI accuracy | PhoNER entity F1 | loss MLM |
|---|---|---|---|
| MLM, 57.000 step | 0,548 ± 0,011 | 0,727 ± 0,013 | 2,275 |
| Hybrid gốc | 0,554 ± 0,007 | 0,757 ± 0,005 | 2,489 |
| Hybrid + target trung bình 4 layer | 0,564 ± 0,001 | 0,756 ± 0,015 | 2,485 |

Nguồn: results/probe3 (seed 0) và results/probe4 (seed 1, 2), <run>__encoder.json, cùng các trường như Bảng 17;
results/round2/<run>_log.jsonl, dòng cuối, trường val_mlm_mean.

Đọc:

- Cùng thời gian train, Hybrid hơn MLM ở cả 3 seed trên cả hai benchmark: khoảng 0,03 trên PhoNER; trên ViNLI là 0,007 (Hybrid
  gốc, nằm trong dao động giữa các seed) và 0,017 (target trung bình 4 layer).
- Target trung bình 4 layer hơn Hybrid gốc 0,010 trên ViNLI ở cả 3 seed. Lợi thế PhoNER ở seed 0 mất khi đủ 3 seed, nên không
  xếp hạng các bản mới có 1 seed.
- MLM 57.000 step đoán token tốt hơn nhưng linear probe không tốt hơn bản 20.000 step. Chưa rõ nguyên nhân.
- data2vec không có MLM ít collapse hơn JEPA (erank 40,1 so với 15,0) nhưng còn xa MLM.
- UIT-VSFC không đưa vào bảng vì encoder ngẫu nhiên đạt 0,711, ngang các encoder đã train. Số đầy đủ ở NOTES.md, mục 11.

Chưa trả lời được:

| Câu hỏi | Cách kiểm tra | Trạng thái |
|---|---|---|
| Hybrid có hơn MLM 20.000 step không? Bản này mới có 1 seed. | thêm seed 1 và 2 cho MLM 20.000 step | vòng 3 (mục 5.4), chờ TPU |
| Dùng cả 3 cách tối ưu cùng lúc có giúp Hybrid không? | Hybrid + warmup 4.000 + target trung bình 4 layer + instance norm, 3 seed | hoãn, chờ kết quả vòng 3 |
| Hybrid kiểu data2vec có ngang Hybrid gốc với khoảng nửa thời gian train không? | thêm seed 1 và 2 | hoãn, chờ kết quả vòng 3 |
| Cách nào tốt nhất trong 3 cách tối ưu? | thêm seed 1 và 2 cho bản warmup 4.000 và bản instance norm | hoãn, chờ kết quả vòng 3 |
| $\lambda = 1$ có hợp lý không? | chạy vài giá trị $\lambda$, giữ nguyên mọi thứ khác | đề xuất |

## 5. Collapse của JEPA

### 5.1 Hiện tượng

Bảng 19. JEPA theo step.

| Lần chạy | step | erank token | cos trung bình giữa vector câu |
|---|---|---|---|
| smoke (warmup 30, 300 step) | 300 | 1,14 | 0,916 |
| chính (warmup 2.000) | 2.000 | 8,6 | 0,189 |
| chính | 6.000 | 11,4 | 0,419 |
| chính | 12.000 | 13,5 | 0,565 |
| chính | 20.000 | 15,0 | 0,597 |

Nguồn: results/smoke/smoke_jepa_log.jsonl, dòng step 300; results/main/main_jepa_s0_log.jsonl, các dòng eval; trường
erank_enc_tok, cos_enc_sent.

Hai mức collapse: complete collapse khi warmup ngắn (mọi vector gần như nằm trên một đường thẳng) và dimensional
collapse khi warmup dài (vector khác nhau nhưng chỉ dùng khoảng 15 trên 256 chiều, MLM dùng 183). Linear probe xác nhận
thông tin bị mất: PhoNER 0,439 so với 0,734 của MLM, gần mốc ngẫu nhiên (0,345) hơn là gần MLM (Bảng 15).

### 5.2 Nguyên nhân

1. Target do chính model tạo ra (target encoder là EMA của context encoder). Loss JEPA luôn có lời giải tầm thường: mọi
   token cùng một vector thì loss bằng 0. EMA, stop-gradient và predictor chỉ làm chậm quá trình này, không chặn được.
2. Với văn bản, một đoạn bị che thường có nhiều cách điền hợp lý. Với loss bình phương, dự đoán tối ưu là trung bình có
   điều kiện của các vector target ứng với các cách điền đó; loss chỉ giảm tiếp được khi các vector target này tiến lại
   gần nhau. Gradient vì vậy kéo vector của các token thay thế được cho nhau về gần nhau, làm mất dần chiều phân biệt
   (lập luận của JEPA Paradox 2026).
3. MLM không bị vì target là token thật, cố định theo dữ liệu, và đầu ra là phân phối xác suất trên vocab, biểu diễn được
   nhiều cách điền mà không phải gộp chúng. Trong Hybrid, nhánh MLM giữ encoder không sụp (erank 175,6).

### 5.3 Sửa collapse, vòng 1 (xong 2026-12-21)

Ba cách sửa rẻ lấy từ data2vec, mỗi cách chỉ khác JEPA gốc đúng một yếu tố.

Bảng 20. Vòng 1 sửa collapse, 20.000 step.

| Lần chạy | Khác JEPA gốc ở | erank token | cos câu | ViNLI accuracy | PhoNER entity F1 |
|---|---|---|---|---|---|
| JEPA gốc | không | 15,0 | 0,597 | 0,505 | 0,439 |
| warmup 4.000 | warmup 4.000 thay 2.000 | 22,5 | 0,561 | 0,499 | 0,464 |
| target trung bình 4 layer | target là trung bình đầu ra 4 khối (mỗi khối layer norm) thay vì chỉ khối cuối | 18,2 | 0,612 | 0,500 | 0,510 |
| target instance norm | target chuẩn hóa từng chiều theo các token của câu thay vì layer norm từng token | 65,5 | 0,820 | 0,483 | 0,550 |

Nguồn: results/main/main_jepa_s0_log.jsonl và results/round1/<lần chạy>_log.jsonl, dòng step 20000, trường
erank_enc_tok, cos_enc_sent; results/probe2/<lần chạy>__encoder.json, trường tasks.vinli.accuracy,
tasks.phoner.entity_f1.

Đọc: cả ba cải thiện thông tin mức token (PhoNER), mạnh nhất là instance norm, nhưng còn xa MLM (0,734); không cách nào
cải thiện thông tin mức câu (ViNLI). Instance norm bỏ thành phần chung của câu khỏi target, nên encoder dồn một thành
phần chung lớn vào mọi token mà loss không phạt (cos câu 0,820). Kết luận: các cách này chỉ làm lời giải tầm thường khó
đạt hơn, chưa xử lý nguyên nhân 2 ở mục 5.2.

### 5.4 Vòng 3: cải tiến JEPA khi đứng một mình (code xong 2026-12-22, chờ TPU)

Mục tiêu: tìm cách đoán vector tốt nhất khi không có MLM, mỗi cấu hình 3 seed. Bản thắng (trung bình ViNLI và PhoNER cao nhất)
mới được ghép với MLM thành Hybrid. JEPA gốc (target block) là gốc so sánh. Hai kiểu che khác nhau nên cặp dùng để so đoán vector
với đoán token là data2vec và MLM, vì hai bản này cùng đầu vào.

Bảng 21. Các cấu hình của vòng 3 và seed còn thiếu.

| Cấu hình | Kiểu che | Chống collapse bằng | Đã có | Còn chạy |
|---|---|---|---|---|
| MLM | rời rạc | không cần | seed 0 | seed 1, 2 |
| JEPA gốc | target block | EMA, stop-gradient | seed 0 | seed 1, 2 |
| JEPA + warmup 4.000 | target block | như trên, warmup dài hơn | seed 0 | seed 1, 2 |
| JEPA + target trung bình 4 layer | target block | như trên, target từ 4 layer | seed 0 | seed 1, 2 |
| JEPA + target instance norm | target block | như trên, target chuẩn hóa theo từng chiều | seed 0 | seed 1, 2 |
| JEPA + cả 3 cách | target block | cả ba dòng trên | chưa | seed 0, 1, 2 |
| JEPA + SIGReg | target block | SIGReg, bỏ EMA và stop-gradient | chưa | seed 0, 1, 2 |
| data2vec | rời rạc | EMA, stop-gradient | seed 0 | seed 1, 2 |
| data2vec + SIGReg | rời rạc | SIGReg, bỏ EMA và stop-gradient | chưa | seed 0, 1, 2 |

Nguồn: colab/make_queue3.py, các biến CONFIGS và TURNS.

SIGReg lấy từ LeJEPA (code mẫu của tác giả, trọng số 0,05 theo bài báo). Bài đó chỉ thử trên ảnh; ở đây áp dụng cho văn
bản. Target là chính encoder đang train đọc câu đầy đủ, nên không cần target encoder.

Các hướng đã cân nhắc:


Vòng 2 chỉ áp dụng ba cách ở mục 5.3 vào Hybrid (mục 4.4). Các hướng dưới đây đổi công thức hoặc dữ liệu vào của JEPA.

| Hướng | Ý tưởng | Nhắm vào | Tiền lệ trên văn bản |
|---|---|---|---|
| loss contrastive | vector dự đoán phải gần target của chính nó và xa target của các token khác | nguyên nhân 1, một phần nguyên nhân 2 | TaCL (2022): loss contrastive mức token, target encoder đứng yên, cộng MLM; GLUE 81,2 so với 79,8 của BERT |
| regularization chống collapse | thêm loss giữ cho các chiều đều được dùng (VICReg, SIGReg) | nguyên nhân 1 | VICReg trong JEPA Paradox: IMDB 63,12, vẫn thấp hơn BERT 81,91; chưa tìm thấy bài dùng SIGReg để pretrain encoder văn bản. SIGReg nằm trong vòng 3 |
| cặp view ít mơ hồ | context là câu không dấu, target là câu có dấu cùng vị trí; đáp án gần như duy nhất | nguyên nhân 2 | chưa rà kỹ |

## 6. Quy ước và tệp

- Không mở tập test của benchmark trong giai đoạn 1 đến 3; mọi quyết định dựa trên val.
- Mỗi so sánh chỉ khác đúng một yếu tố; tên lần chạy ghi rõ yếu tố đó.
- Môi trường: Colab TPU v5e-1, JAX 0.11.2; kết quả ghi kèm loại thiết bị và phiên bản JAX.

| Tệp | Việc |
|---|---|
| jepa.py | pretrain các cấu hình, đánh giá erank, checkpoint và resume |
| probe.py, prep_probe.py | linear probe; token hóa benchmark (chỉ train và val) |
| check_jepa.py, check_targets.py, check_probe.py, check_head.py, check_data2vec.py, check_sigreg.py | kiểm tra trên CPU (36, 15, 20, 12, 16, 36 mục, đều đạt) |
| analyze_data.py | thống kê dữ liệu của tài liệu này (results/analysis/data_stats.json) |
| collapse_floor.py | loss MLM khi encoder collapse hoàn toàn (results/analysis/collapse_floor.json) |
| colab/ | script chạy và theo dõi trên Colab |
| results/smoke, results/main, results/round1, results/round2 | log và checkpoint pretrain |
| results/probe, results/probe2, results/probe3, results/probe4 | kết quả linear probe (lần 1; lần 2 với lưới C mở rộng; vòng 2 seed 0; vòng 2 seed 1 và 2) |

## 7. Tài liệu tham khảo

- BERT: Devlin và cộng sự, 2019. [arXiv 1810.04805](https://arxiv.org/abs/1810.04805); RoBERTa: Liu và cộng sự, 2019.
  [arXiv 1907.11692](https://arxiv.org/abs/1907.11692)
- Pre-LN: Xiong và cộng sự, ICML 2020. [arXiv 2002.04745](https://arxiv.org/abs/2002.04745); RoPE: Su và cộng sự, 2021.
  [arXiv 2104.09864](https://arxiv.org/abs/2104.09864)
- I-JEPA: Assran và cộng sự, 2023. [arXiv 2301.08243](https://arxiv.org/abs/2301.08243)
- data2vec: Baevski và cộng sự, 2022. [arXiv 2202.03555](https://arxiv.org/abs/2202.03555); data2vec 2.0:
  [arXiv 2212.07525](https://arxiv.org/abs/2212.07525)
- The JEPA Paradox in Language, 2026. [arXiv 2607.23531](https://arxiv.org/abs/2607.23531)
- Predict and Reconstruct, 2026. [arXiv 2606.05173](https://arxiv.org/abs/2606.05173)
- Pantagruel, LREC 2026. [arXiv 2601.05911](https://arxiv.org/abs/2601.05911)
- LLM-JEPA, ICLR 2026. [arXiv 2509.14252](https://arxiv.org/abs/2509.14252)
- RankMe (effective rank): Garrido và cộng sự, 2023. [arXiv 2210.02885](https://arxiv.org/abs/2210.02885)
- Dimensional collapse: Jing và cộng sự, ICLR 2022. [arXiv 2110.09348](https://arxiv.org/abs/2110.09348)
- VICReg: Bardes và cộng sự, 2022. [arXiv 2105.04906](https://arxiv.org/abs/2105.04906); LeJEPA (SIGReg):
  [arXiv 2511.08544](https://arxiv.org/abs/2511.08544)
- TaCL: Su và cộng sự, Findings of NAACL 2022. [arXiv 2111.04198](https://arxiv.org/abs/2111.04198)
- SentEval: Conneau và Kiela, 2018. [arXiv 1803.05449](https://arxiv.org/abs/1803.05449)
- PhoBERT: Nguyen và Nguyen, 2020. [arXiv 2003.00744](https://arxiv.org/abs/2003.00744); BamiBERT, 2026.
  [arXiv 2607.02259](https://arxiv.org/abs/2607.02259)
- VOZ-HSD: Thanh Nguyen, Findings of ACL 2024. [ACL Anthology](https://aclanthology.org/2024.findings-acl.355)
- Dữ liệu khác: VietNews, UIT-VSFC, ViNLI, PhoNER_COVID19, Wikipedia tiếng Việt (bản 2023-11-01),
  VTSNLP/vietnamese_curated_dataset (Hugging Face).
