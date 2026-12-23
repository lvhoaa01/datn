# Ghi chép: pretrain encoder tiếng Việt bằng MLM, JEPA và Hybrid (bắt đầu 2026-12-21)

Trạng thái 2026-12-21: code xong, kiểm tra CPU 36/36 đạt, đang chạy smoke test 300 step trên Colab TPU v5e-1.
Người dùng đã duyệt: 3 cấu hình MLM (BERT gốc), JEPA (I-JEPA gốc), Hybrid; luật che cố định 4 target block x 8 token
cho bước chính, ablation số block để sau; viết code JAX, kiểm tra CPU, smoke test 300 step mỗi cấu hình.

## 1. Ba cấu hình

| Cấu hình | Che | Encoder thấy gì | Đầu ra và loss |
|---|---|---|---|
| MLM | 19 token rời rạc mỗi câu (15%), 80% [MASK], 10% token ngẫu nhiên, 10% giữ nguyên | cả câu, có [MASK] | LM head (dùng chung embedding) ở 19 vị trí, cross-entropy |
| JEPA | 4 target block x 8 token liền nhau, không chồng nhau | 96 token context, bỏ hẳn target, RoPE theo vị trí gốc | predictor đoán vector ở 32 vị trí target; target encoder (EMA) đọc đủ câu, layer norm, lấy 32 vị trí; loss L2 |
| Hybrid | cả hai cách che trên cùng batch | hai lần chạy encoder: một lần như MLM, một lần như JEPA | cross-entropy + lam x L2, lam = 1 |

Nguồn: jepa.py (docstring đầu file, các hàm mlm_mask, block_mask, total_loss).

Encoder giống pilot giấc ngủ (thí nghiệm trước đề tài, đã xóa): 4 khối pre-LN, d 256, 4 head, MLP 1024, GELU chính xác, RoPE, embedding token cộng
embedding case, LayerNorm cuối. Train: AdamW lr 1e-3, betas (0.9, 0.98), eps 1e-6, weight decay 0.01 cho tham số từ 2
chiều trở lên, cắt chuẩn gradient 1.0, warmup tuyến tính rồi giảm tuyến tính về 0, batch 128, seq len 128. Dữ liệu: 3 miền
của data/pretrain_cache trộn đều theo từng hàng (mỗi hàng bốc một miền), cùng các batch ở mọi cấu hình.

Predictor theo I-JEPA: predictor_embed (256 sang 128), 2 khối Transformer d 128 (4 head, MLP 512), predictor_norm,
predictor_proj (128 sang 256); mỗi target block là một chuỗi riêng (96 vector context cộng 8 mask token).
EMA: target = m x target + (1 - m) x encoder sau mỗi step, m tăng tuyến tính từ 0.996 lên 1.0.
Target: đầu ra target encoder được layer norm không tham số rồi mới lấy vị trí target (như code I-JEPA).
Khác bản gốc I-JEPA: loss là trung bình bình phương (bài báo dùng L2, code gốc dùng smooth L1); target block không
chồng nhau (I-JEPA cho phép chồng); tỉ lệ che nhỏ hơn nhiều (I-JEPA: mỗi block 15-20% ảnh, context trung bình 25%).

## 2. Số tham số

| Phần | MLM | JEPA | Hybrid |
|---|---|---|---|
| encoder | 7,450,880 | 7,450,880 | 7,450,880 |
| predictor | 0 | 462,848 | 462,848 |
| tổng được train | 7,450,880 | 7,913,728 | 7,913,728 |
| target encoder (EMA, không train) | 0 | 7,450,880 | 7,450,880 |

Nguồn: results/checks/checks.json, các dòng "số tham số".

## 3. Kiểm tra trên CPU (check_jepa.py, model tí hon, fp32)

| Nhóm | Kiểm tra | Kết quả |
|---|---|---|
| Số tham số | cỡ thật khớp Bảng 2 | đạt |
| Che JEPA | 4 x 8 liền nhau, không chồng, context là phần bù tăng dần 96 vị trí; mọi vị trí đều có lúc bị che (đầu câu 4.0%, giữa 27.6%) | đạt |
| Che MLM | 19 vị trí khác nhau; [MASK] 0.800, giữ nguyên 0.101, ngẫu nhiên 0.099; case về 0 | đạt |
| EMA | ví dụ tay 0.5003; m = 1 giữ nguyên; lịch 0.996, 0.998, 1.0 | đạt |
| Stop-gradient | gradient theo target encoder bằng 0 | đạt |
| Không rò rỉ | đổi token target thì vector dự đoán giữ nguyên từng bit, vector target đổi | đạt |
| Predictor | đoán từng block độc lập (sai khác 3e-8); mask token khác nhau theo vị trí khi q, k lớn (lúc khởi tạo chỉ lệch 4e-5 vì attention gần như chia đều) | đạt |
| RoPE | dời mọi vị trí thêm 7, đầu ra lệch 7e-7 | đạt |
| Khởi tạo | encoder giống nhau ở 3 cấu hình; predictor giống nhau ở JEPA, Hybrid; target lúc đầu là bản sao | đạt |
| Hybrid | loss = MLM + lam x JEPA | đạt |
| Train | loss giảm trong 60 step; chạy lại đúng từng bit; dừng ở step 30 rồi resume đúng từng bit (cả 3 cấu hình) | đạt |

Nguồn: results/checks/checks.json (36 dòng, tất cả ok = true).

Ghi chú từ lần train tí hon 60 step (chưa phải kết quả): predictor của JEPA cho effective rank 1.03, tức gần như đoán cùng
một vector cho mọi vị trí (đoán trung bình), đúng kiểu thất bại bài JEPA Paradox mô tả; cần theo dõi ở cỡ thật.

## 4. Smoke test trên Colab TPU v5e-1 (2026-12-21 10:30, 300 step, seed 0, warmup 30, chưa phải kết quả)

| Cấu hình | ms/step | token/giây | compile (s) | bộ nhớ cao nhất (MB) |
|---|---|---|---|---|
| MLM | 10.52 | 1,557,655 | 4.9 | 681.7 |
| JEPA | 20.42 | 802,332 | 11.6 | 717.7 |
| Hybrid | 29.94 | 547,287 | 14.3 | 717.7 |

Nguồn: results/smoke/smoke_<cấu hình>_summary.json, cột ms_per_step_train, tokens_per_second, compile_seconds, peak_memory_mb.

| Cấu hình | erank token step 100 / 200 / 300 | erank câu step 300 | cos câu step 300 | val loss MLM step 300 | val loss JEPA step 100 / 200 / 300 | erank predictor step 300 |
|---|---|---|---|---|---|---|
| MLM | 2.86 / 10.98 / 24.1 | 5.28 | 0.593 | 5.877 | không có | không có |
| JEPA | 1.06 / 1.09 / 1.14 | 1.11 | 0.916 | không có | 0.012 / 0.022 / 0.026 | 1.18 |
| Hybrid | 2.48 / 7.55 / 15.81 | 4.30 | 0.595 | 5.975 | 0.0118 / 0.0070 / 0.0072 | 1.21 |

Nguồn: results/smoke/smoke_<cấu hình>_log.jsonl, các dòng step 100, 200, 300; cột erank_enc_tok, erank_enc_sent,
cos_enc_sent, val_mlm_mean, val_jepa_mean, erank_pred. "Không có": cấu hình đó không có phần tương ứng.

Đọc: JEPA thuần có dấu hiệu collapse ngay từ step 100 (encoder gần như dùng 1 hướng, câu nào cũng cho vector gần giống
nhau, loss JEPA rất nhỏ nhưng tăng dần), đúng hiện tượng bài JEPA Paradox mô tả. Hybrid: MLM giữ encoder không sụp,
nhưng ở step 300 rank và val loss MLM kém MLM một chút; nhánh JEPA trong Hybrid cũng sụp (erank predictor 1.2).
Giới hạn: chỉ 300 step, learning rate về 0 ở step 300, 1 seed; target encoder với momentum từ 0.996 trở lên là trung bình
khoảng 250 step gần nhất nên ở step 300 vẫn gần bản khởi tạo.

## 5. Pretrain chính (2026-12-21 10:51 đến 11:13, TPU v5e-1, 20000 step, warmup 2000, seed 0)

Mỗi cấu hình đọc 20000 x 128 x 128 = 328 triệu token (khoảng 2.1 lượt qua 155.5 triệu token train), cùng các batch.

| Cấu hình | ms/step | val loss MLM | val loss JEPA | erank token | erank câu | cos câu | erank predictor | erank target |
|---|---|---|---|---|---|---|---|---|
| MLM | 10.43 | 2.473 | không có | 183.0 | 47.7 | 0.295 | không có | không có |
| JEPA | 20.25 | không có | 0.0885 | 15.0 | 8.0 | 0.597 | 11.6 | 14.7 |
| Hybrid | 29.80 | 2.463 | 0.772 | 175.6 | 42.7 | 0.277 | 53.6 | 174.9 |

Nguồn: results/main/main_<cấu hình>_s0_log.jsonl, dòng step 20000; ms/step từ main_<cấu hình>_s0_summary.json.

JEPA theo step (cùng nguồn, các dòng eval): erank token 8.6 (step 2000), 11.4 (6000), 13.5 (12000), 15.0 (20000);
cos câu 0.19, 0.42, 0.57, 0.60. Đọc: không sụp hẳn như smoke test (erank 1.1) mà sụp chiều (dimensional collapse,
Jing và cộng sự 2022): vector token khác nhau nhưng chỉ nằm trong khoảng 15 trên 256 hướng, trong khi MLM dùng 183;
vector câu ngày càng giống nhau. Smoke và pretrain chính khác nhau cả warmup (30 và 2000) lẫn số step (300 và 20000),
nên chưa tách được nguyên nhân; data2vec ghi nhận collapse dễ xảy ra khi learning rate lớn hoặc warmup ngắn.
Hybrid: encoder không sụp (erank 175.6); val loss MLM 2.463 so với 2.473 của MLM ở cùng step (1 seed, chưa biết nhiễu),
nhưng tốn 2.86 lần thời gian. Loss JEPA của Hybrid (0.77) cao hơn JEPA (0.09) vì target của Hybrid trải 175 hướng,
khó đoán hơn nhiều; loss JEPA thấp không có nghĩa là biểu diễn tốt.

## 6. Linear probe (code xong 2026-12-21, chưa chạy trên checkpoint thật)

prep_probe.py token hóa VSFC (train 11426, val 1583), ViNLI (train 24376, dev 3009), PhoNER (train 5027, dev 2000)
vào data/probe/; không câu nào quá 128 token; 5 câu PhoNER được tách làm 2 đoạn. probe.py: encoder đóng băng, đầu ra
sau LayerNorm cuối; VSFC trung bình token (256 chiều, macro-F1); ViNLI [u, v, |u - v|, u * v] (1024 chiều, accuracy);
PhoNER vector token đầu của mỗi chữ (256 chiều, entity F1 kiểu conlleval). Hồi quy logistic cùng hàm mục tiêu với
scikit-learn, tự viết bằng JAX cộng scipy L-BFGS-B (scikit-learn mất khoảng 70 ms mỗi vòng lặp, quá chậm cho 167 nghìn
chữ); C trong 0.01, 0.1, 1, 10 chọn trên 10% train giữ lại; điểm báo cáo trên val. Mốc: đoán lớp nhiều nhất, encoder
khởi tạo ngẫu nhiên (bản step 0). check_probe.py: 20/20 đạt (results/checks/checks_probe.json). Tốc độ lấy đặc trưng trên CPU
khoảng 490 câu/giây, toàn bộ 74811 câu khoảng 2.6 phút mỗi encoder.

## 7. Linear probe lần 1 (2026-12-21 13:25 đến 13:52, TPU v5e-1, đặc trưng bf16)

| Encoder | VSFC macro-F1 | VSFC accuracy | ViNLI accuracy | PhoNER entity F1 |
|---|---|---|---|---|
| đoán lớp nhiều nhất | 0.225 | 0.509 | 0.254 | 0.000 |
| khởi tạo ngẫu nhiên | 0.706 | 0.863 | 0.475 | 0.345 |
| MLM, encoder | 0.679 | 0.862 | 0.548 | 0.734 |
| JEPA, encoder | 0.674 | 0.812 | 0.505 | 0.439 |
| JEPA, target encoder | 0.664 | 0.814 | 0.506 | 0.435 |
| Hybrid, encoder | 0.702 | 0.873 | 0.573 | 0.756 |
| Hybrid, target encoder | 0.707 | 0.873 | 0.571 | 0.759 |

Nguồn: results/probe/<run>__<encoder>.json, trường tasks.<task>.macro_f1, accuracy, entity_f1; dòng đầu từ
results/probe/majority.json.

Đọc: JEPA chỉ hơn encoder ngẫu nhiên một chút ở ViNLI và PhoNER, kém MLM rõ (PhoNER 0.439 so với 0.734): sụp chiều làm
mất thông tin. Hybrid hơn MLM ở cả 3 task ở cùng số step, nhưng tốn 2.86 lần tính toán; chưa tách được phần nhờ nhánh
JEPA với phần nhờ thêm tính toán. VSFC không phân biệt được các encoder: encoder ngẫu nhiên đã đạt 0.706 (cảm xúc ở
VSFC chủ yếu nằm ở từ ngữ; macro-F1 phụ thuộc lớp neutral chỉ có 73 câu val).
Lưu ý: JEPA (cả hai encoder) và encoder ngẫu nhiên ở PhoNER chọn C = 10, là biên trên của lưới, điểm phần giữ lại vẫn
tăng theo C; điểm của chúng có thể thấp hơn thực tế một chút. 1 seed pretrain.

Môi trường của mọi lần chạy ngày 2026-12-21 (smoke, pretrain chính, probe): Colab TPU v5e-1 (device_kind "TPU v5 lite"),
JAX 0.11.2 (in ra khi nhận session lúc 10:20). Từ sau ngày này jepa.py và probe.py ghi thêm jax_version vào kết quả.

## 8. Vòng 1 sửa collapse của JEPA (2026-12-21 chiều, TPU v5e-1, JAX 0.11.2, 20000 step, seed 0)

Kiểm tra tái lập: chạy lại smoke JEPA 300 step trên session mới, 84 con số trong log trùng hết với log cũ (trừ thời gian):
results/round1/repro_smoke_jepa_log.jsonl so với results/smoke/smoke_jepa_log.jsonl.
Code: jepa.py thêm target_layers, target_norm (mặc định giữ I-JEPA gốc, trùng từng bit); check_targets.py 15/15,
check_jepa.py vẫn 36/36. Mỗi bản sửa chỉ khác bản JEPA gốc (main_jepa_s0) đúng một điểm.

| Lần chạy | Khác bản gốc ở | erank token | erank câu | cos câu | erank predictor | erank target | ms/step |
|---|---|---|---|---|---|---|---|
| main_jepa_s0 (gốc) | không | 15.0 | 8.0 | 0.597 | 11.6 | 14.7 | 20.25 |
| jepa_warmup4000_s0 | warmup 4000 thay 2000 | 22.5 | 12.1 | 0.561 | 18.5 | 22.2 | 20.25 |
| jepa_target_avg4_s0 | target trung bình 4 layer | 18.2 | 11.4 | 0.612 | 12.8 | 15.9 | 20.65 |
| jepa_target_instnorm_s0 | target instance norm | 65.5 | 14.9 | 0.820 | 54.6 | 81.8 | 20.24 |
| main_mlm_s0 (tham chiếu) | | 183.0 | 47.7 | 0.295 | không có | không có | 10.43 |

Nguồn: results/round1/<lần chạy>_log.jsonl và results/main/<lần chạy>_log.jsonl, dòng step 20000; ms/step từ
<lần chạy>_summary.json. Loss JEPA không đưa vào bảng vì mỗi bản dùng một định nghĩa target khác nhau.
Đọc: instance norm tăng erank token 4.4 lần nhưng cos câu lại cao (0.82): target bỏ phần chung của cả câu, nên encoder
được tự do dồn một thành phần chung lớn vào mọi token mà loss không phạt; vector câu (trung bình token) bị thành phần đó
chi phối. Probe chuẩn hóa đặc trưng (trừ trung bình) nên thành phần chung này có thể không hại probe.

Linear probe vòng 1 (lưới C 0.01 đến 1000, chạy lại cả encoder cũ cùng lần; xong 16:32):

| Encoder | ViNLI accuracy | PhoNER entity F1 | VSFC macro-F1 |
|---|---|---|---|
| khởi tạo ngẫu nhiên | 0.475 | 0.345 | 0.706 |
| MLM | 0.548 | 0.734 | 0.679 |
| Hybrid | 0.573 | 0.756 | 0.702 |
| JEPA gốc | 0.505 | 0.439 | 0.677 |
| JEPA warmup 4000 | 0.499 | 0.464 | 0.676 |
| JEPA target trung bình 4 layer | 0.500 | 0.510 | 0.652 |
| JEPA target instance norm | 0.483 | 0.550 | 0.680 |

Nguồn: results/probe2/<run>__encoder.json, trường tasks.vinli.accuracy, tasks.phoner.entity_f1, tasks.vsfc.macro_f1.
Target encoder cho số gần như trùng (cùng thư mục, file __target_encoder.json).
Đọc: cả 3 cách sửa giúp PhoNER (thông tin từng chữ), nhiều nhất là instance norm (0.439 lên 0.550), nhưng vẫn xa MLM
(0.734). Không cách nào giúp ViNLI (thông tin cả câu); instance norm còn kém đi (0.483, gần mức ngẫu nhiên 0.475), khớp
với cos câu 0.82. Lưới C mở rộng không đổi kết luận cũ: MLM, Hybrid, ngẫu nhiên trùng số cũ; JEPA gốc gần như trùng.
Kết luận vòng 1: các cách sửa rẻ của data2vec chỉ chữa một phần collapse ở mức token, không chữa mức câu, chưa chạm gốc
rễ JEPA Paradox nêu (loss bình phương ép đoán điểm trung bình của nhiều cách điền).

## 9. LM head kiểu BERT (code xong 2026-12-22 tối, chưa chạy)

Người dùng chỉ ra LM head của các lần chạy trước khác BERT gốc: bản cũ chỉ nhân với ma trận token embedding (tied, không
bias); BERT gốc có thêm Linear d x d, GELU, LayerNorm trước ma trận ra token và một bias đầu ra (83.063 tham số ở d 256,
vocab 16.759). jepa.py thêm --mlm-head bert (mặc định tied để tái lập các lần chạy cũ; head lấy key fold_in(seed, 2) nên
encoder và predictor khởi tạo như cũ). check_head.py 12/12 đạt; check_jepa.py 36/36, check_targets.py 15/15 vẫn đạt.
Đã duyệt: chạy lại MLM và Hybrid với --mlm-head bert ở lần dùng TPU tới (khoảng 4 và 10 phút), rồi probe lại.

## 10. Mốc loss MLM khi collapse hoàn toàn (2026-12-22)

collapse_floor.py: nếu mọi vector của encoder giống nhau thì LM head chỉ đoán được theo tần suất token; cross-entropy trên
val khi đó là 7,107 (news 6,991; forum 7,024; wiki 7,306). Hybrid đạt loss tổng trên val 2,463 + 0,772 = 3,235, nên lời giải
tầm thường không có lợi. Nguồn: results/analysis/collapse_floor.json. Phần Hybrid của PLAN.md (mục 3.6, 4.3) dùng số này.

## 11. Vòng 2 (bắt đầu 2026-12-22 10:28, Colab TPU v5e-1, 20.000 step, seed 0, LM head kiểu BERT)

Tám lần chạy: mlm_bert, hybrid_bert, mlm57k_bert (57.000 step, cùng thời gian train với Hybrid), hybrid_bert với từng cách
tối ưu của vòng 1 (warmup4000, avg4, instnorm), data2vec, hybrid_data2vec_bert. Hàng đợi: colab/remote_queue.py và
colab/queue_round2/*.sh; code_v1 (jepa.py md5 f862f86e) cho 6 lần đầu, code_v2 (md5 eca95025) cho 2 lần data2vec.

data2vec theo code gốc fairseq (examples/data2vec/models/data2vec_text.py): che như BERT và encoder thấy [MASK];
regression head Linear d x 2d, GELU, Linear 2d x d; target là trung bình đầu ra FFN trước residual của các khối, mỗi khối
layer norm không tham số. Khác bản gốc, để so công bằng với các cấu hình khác: learning rate, warmup, EMA dùng chung của
nhóm (bản gốc lr 2e-4, EMA 0,999 đến 0,9999 trong 1 triệu step); loss L2 thay smooth L1 beta 4; trung bình cả 4 khối (bản gốc
10 trên 12); EMA cả embedding. Bài báo: 82,7 GLUE với cách che BERT, 82,9 với che đoạn 4 token xác suất 0,35.
hybrid_data2vec: hai loss dùng chung một lượt chạy encoder trên cùng câu có [MASK].

probe.py sửa chỗ chậm: batch lẻ được thêm hàng trống cho đủ, hàm jit dùng chung cho mọi encoder. Vòng này probe lại
main_mlm_s0 và encoder ngẫu nhiên để kiểm tra điểm không đổi. Kiểm tra CPU: check_jepa 36/36, check_head 12/12,
check_targets 15/15, check_probe 20/20, check_data2vec 16/16.
Lượt 2 (seed 1 và 2 của mlm57k_bert và hybrid_bert) đã xếp hàng sau probe: queue 91 đến 94. Seed đổi cả khởi tạo và dữ liệu.
repro_smoke_jepa trùng 75 trên 75 số với log smoke 2026-12-21.

### Kết quả vòng 2 (2026-12-22, xong 13:02; val; test chưa mở)

Lượt 1, seed 0. Linear probe trên encoder; loss và erank ở step cuối.

| Cấu hình | ViNLI acc | PhoNER F1 | VSFC macro-F1 | val MLM loss | erank token | ms/step |
|---|---|---|---|---|---|---|
| random init | 0.475 | 0.346 | 0.711 | | | |
| MLM 20k | 0.537 | 0.743 | 0.719 | 2.467 | 173.5 | 10.66 |
| MLM 57k | 0.536 | 0.712 | 0.676 | 2.256 | 166.1 | 10.66 |
| Hybrid gốc | 0.546 | 0.751 | 0.693 | 2.471 | 170.5 | 30.05 |
| Hybrid warmup 4000 | 0.551 | 0.760 | 0.696 | 2.462 | 170.3 | 30.00 |
| Hybrid target trung bình 4 layer | 0.565 | 0.768 | 0.726 | 2.470 | 167.3 | 31.02 |
| Hybrid target instance norm | 0.556 | 0.755 | 0.733 | 2.473 | 168.7 | 29.98 |
| Hybrid kiểu data2vec | 0.553 | 0.734 | 0.716 | 2.496 | 175.9 | 14.03 |
| data2vec | 0.489 | 0.556 | 0.593 | | 40.1 | 12.23 |

Lượt 2, 3 seed (seed 0, 1, 2; trung bình ± độ lệch chuẩn mẫu).

| Cấu hình | ViNLI acc | PhoNER F1 | VSFC macro-F1 | val MLM loss |
|---|---|---|---|---|
| MLM 57k | 0.548 ± 0.011 | 0.727 ± 0.013 | 0.692 ± 0.016 | 2.275 |
| Hybrid gốc | 0.554 ± 0.007 | 0.757 ± 0.005 | 0.699 ± 0.006 | 2.489 |
| Hybrid target trung bình 4 layer | 0.564 ± 0.001 | 0.756 ± 0.015 | 0.726 ± 0.007 | 2.485 |

Nguồn: results/probe3 (seed 0), results/probe4 (seed 1, 2), file <run>__encoder.json, trường tasks.<task>.main;
results/round2/<run>_log.jsonl dòng cuối. Target encoder cho số gần trùng.
Đọc: cả hai bản Hybrid hơn MLM 57k ở cả 3 seed trên ViNLI và PhoNER (trung bình PhoNER hơn 0.030 và 0.029; ViNLI hơn
0.007 và 0.017). Lợi thế PhoNER của bản 4 layer so với Hybrid gốc ở seed 0 (0.017) mất khi đủ 3 seed (-0.001); ViNLI
vẫn hơn 0.010 ở cả 3 seed. MLM 20k mới có 1 seed (PhoNER 0.743, cao hơn trung bình MLM 57k), nên chưa so chắc được với nó.
Hybrid có val MLM loss thấp hơn MLM chỉ đúng với LM head tied cũ; với head bert hai bên bằng nhau (2.471 và 2.467).
probe.py bản mới so với bản cũ: ViNLI, PhoNER lệch tối đa 0.0013; VSFC lệch 0.0009 (MLM) và 0.0056 (random init).

## 12. Vòng 3 (code xong 2026-12-22 chiều, chờ TPU; không có Hybrid theo yêu cầu của người dùng)

Chín cấu hình, 21 lần chạy: xem PLAN.md mục 5.4. Thứ tự: lượt A (seed 0 của jepa_sigreg, data2vec_sigreg, jepa_all3), lượt B (seed 1,
9 cấu hình), lượt C (seed 2), probe sau mỗi lượt. Lệnh: S=<session> bash colab/start_round3.sh, rồi S=<session> bash
colab/poll_round3.sh. Dữ liệu tải lên nằm ở data/upload (md5 cc15d5dc). Kết quả về results/round3, results/probe5.
Mất phiên: chạy lại start_round3.sh, lần chạy đã có .ok được bỏ qua.

jepa.py thêm --sigreg W (mặc định 0; bản trước md5 eca95025). W > 0: bỏ target encoder, EMA, stop-gradient; target là chính encoder đọc đủ câu;
loss vector = (1 - W) L2 + W SIGReg. SIGReg theo MINIMAL.md của rbalestr-lab/lejepa: 256 hướng ngẫu nhiên, 17 mốc trên [0, 3], nhân số mẫu.
Mỗi vị trí che là một nhóm 128 vector từ 128 câu, tương ứng một view của bản gốc. W = 0,05 (bài báo; code mẫu dùng 0,02 cho Imagenette).
Khác LeJEPA: giữ predictor (hoặc regression head) vì phải đoán chỗ bị che; SIGReg đặt trên vector target, không qua projector.
data2vec + SIGReg thêm layer norm sau khi trung bình 4 layer (layer_norm_targets trong fairseq) để phương sai bằng 1.
val_jepa_mean của các bản này vẫn chỉ là L2.
Kiểm tra CPU: check_sigreg 24 + 1 + 11 mục đạt (tắt SIGReg thì mọi cấu hình trùng từng bit với bản trước); check_jepa 36, check_head 12,
check_targets 15, check_data2vec 16 vẫn đạt; 12 lệnh của hàng đợi và probe đã chạy thử trên CPU. Mục "loss giảm trong 60 step" của jepa_all3
không đạt ở model tí hon vì instance norm học chậm (riêng instance norm cũng vậy; cỡ thật giảm 0,79 xuống 0,42), thay bằng phép thử học thuộc
một batch (0,990 xuống 0,281).

### Kết quả lượt A của vòng 3 (2026-12-22 15:10, TPU v5e-1, seed 0, val)

| Cấu hình | ViNLI acc | PhoNER F1 | erank token | cos giữa token cùng câu | phần phương sai giữa các token trong câu |
|---|---|---|---|---|---|
| JEPA gốc | 0.505 | 0.439 | 15.0 | 0.841 | 0.325 |
| JEPA + cả 3 cách | 0.506 | 0.622 | 54.1 | 0.705 | 0.762 |
| JEPA + SIGReg | 0.418 | 0.179 | 18.7 | 0.982 | 0.018 |
| data2vec | 0.489 | 0.556 | 40.1 | 0.806 | 0.551 |
| data2vec + SIGReg | 0.418 | 0.331 | 36.7 | 0.924 | 0.102 |
| MLM | 0.537 | 0.743 | 173.5 | 0.417 | 0.875 |

Nguồn: results/probe5, results/probe3, results/probe2 (điểm); results/round3 và các thư mục cũ (erank); hai cột cuối đo trên 128 cửa sổ val.
Đọc: ghép cả 3 cách cộng dồn được trên PhoNER (0.439 lên 0.622), không giúp ViNLI. Hai bản SIGReg thấp hơn cả encoder ngẫu nhiên vì LỖI
THIẾT KẾ của phần áp dụng, chưa phải kết luận về SIGReg: mỗi nhóm tính SIGReg gồm 128 token của 128 câu khác nhau, nên mỗi câu chỉ cần một vector
riêng dùng chung cho mọi token là SIGReg đã thỏa (3,23 theo nhóm câu, 126,80 nếu gom theo từng câu), còn L2 thì rất dễ. Cách sửa đề xuất: gom mọi
token target của batch vào một nhóm, để token trùng nhau bị phạt.

### SIGReg đã sửa (lượt S, 2026-12-22 15:40, seed 0, sigreg_group batch, code jepa.py md5 a42534fa)

| Cấu hình | ViNLI acc | PhoNER F1 | erank token | thay token tại chỗ: vector đổi | danh tính token giải thích (mức xáo nhãn 0.029) |
|---|---|---|---|---|---|
| MLM | 0.537 | 0.743 | 173.5 | 0.369 | 0.417 |
| JEPA + cả 3 cách | 0.506 | 0.622 | 54.1 | 0.329 | 0.359 |
| data2vec | 0.489 | 0.556 | 40.1 | 0.078 | 0.246 |
| JEPA gốc | 0.505 | 0.439 | 15.0 | 0.058 | 0.221 |
| data2vec + SIGReg (gom batch) | 0.433 | 0.098 | 102.5 | 0.002 | 0.052 |
| JEPA + SIGReg (gom batch) | 0.383 | 0.023 | 148.5 | 0.002 | 0.031 |
| JEPA + SIGReg (gom theo vị trí, bản lỗi) | 0.418 | 0.179 | 18.7 | 0.001 | 0.083 |

Nguồn: results/probe5, results/round3; hai cột cuối từ analyze_token_content.py (256 cửa sổ val; cột đầu: bình phương khoảng cách trước và sau khi
thay token, chia cho 2 lần phương sai, nên 1 là đổi như hai vector bất kỳ).
Đọc: hết collapse (erank 148.5) nhưng vector không còn chứa thông tin của chính token đó. SIGReg chỉ yêu cầu vector trải đều; loss đoán vector có gradient
vào cả target nên khuyến khích target bỏ phần không đoán được từ ngữ cảnh, mà phần đó chính là token. erank cao vì vậy không đủ để đánh giá.
1 seed, W = 0.05, chưa dò W. Không chạy thêm seed (quy tắc đã thống nhất: chỉ thêm khi kết quả tốt).

### Kết quả nhiều seed của vòng 3 (tính đến 2026-12-22 16:43; val; encoder)

| Cấu hình | Số seed | ViNLI acc | PhoNER F1 | Trung bình hai benchmark |
|---|---|---|---|---|
| MLM 20k | 3 | 0.549 | 0.741 | 0.645 |
| JEPA + cả 3 cách | 3 | 0.503 | 0.653 | 0.578 |
| data2vec | 3 | 0.487 | 0.578 | 0.532 |
| JEPA + target instance norm | 2 | 0.484 | 0.569 | 0.527 |
| JEPA + target trung bình 4 layer | 2 | 0.488 | 0.444 | 0.466 |
| JEPA gốc | 2 | 0.492 | 0.415 | 0.453 |
| JEPA + warmup 4000 | 2 | 0.487 | 0.412 | 0.450 |

Nguồn: results/probe2, results/probe3 (seed 0), results/probe5. Bản thắng bước 1: JEPA + cả 3 cách (hơn data2vec ở cả 3 seed trên cả hai benchmark).
Lợi ích của warmup 4000 và trung bình 4 layer ở seed 0 không lặp lại ở seed 1; instance norm thì có.
MLM 20k đủ 3 seed: Hybrid gốc và Hybrid target trung bình 4 layer đều có PhoNER cao hơn ở cả 3 seed.
Còn thiếu seed 2: main_jepa (đang chạy lúc 16:43), jepa_warmup4000, jepa_target_avg4, jepa_target_instnorm. Hàng đợi đã được sắp lại để các cấu hình chính đủ 3 seed trước.

## 13. Linear probe trên 5 benchmark thêm (2026-12-22 tối, CPU, val, chỉ encoder)

Code: prep_probe_extra.py, probe_extra.py, check_probe_extra.py (11/11). Danh sách phép đo chốt trước khi thấy điểm. Tập test bị bỏ khi đọc.
Kết quả: results/extra/<lần chạy>__extra.json, trường main. macro-F1 cho ba cột đầu, micro-F1 cho ba cột sau. Trung bình các seed.

| Cấu hình | Số seed | ViSpam | ViCTSD độc hại | ViCTSD xây dựng | ViSFD | Khách sạn | Nhà hàng | Trung bình |
|---|---|---|---|---|---|---|---|---|
| Khởi tạo ngẫu nhiên | 1 | 0.738 | 0.515 | 0.745 | 0.541 | 0.438 | 0.566 | 0.590 |
| MLM 20k | 3 | 0.796 | 0.581 | 0.767 | 0.570 | 0.453 | 0.583 | 0.625 |
| JEPA gốc | 2 | 0.764 | 0.496 | 0.768 | 0.367 | 0.300 | 0.515 | 0.535 |
| data2vec | 3 | 0.768 | 0.513 | 0.741 | 0.395 | 0.329 | 0.539 | 0.547 |
| JEPA + cả 3 cách | 3 | 0.783 | 0.505 | 0.776 | 0.450 | 0.360 | 0.549 | 0.570 |
| Hybrid gốc | 3 | 0.798 | 0.593 | 0.766 | 0.572 | 0.464 | 0.580 | 0.629 |
| Hybrid + target trung bình 4 layer | 3 | 0.795 | 0.585 | 0.771 | 0.575 | 0.449 | 0.585 | 0.627 |

- JEPA + cả 3 cách chỉ hơn MLM 20k ở ViCTSD xây dựng (cả 3 seed, 0.003 đến 0.013); thua khởi tạo ngẫu nhiên ở 4/6 phép đo.
- Hybrid gốc hơn MLM 20k ở cả 3 seed tại ViCTSD độc hại (0.007 đến 0.014) và khách sạn (0.010 đến 0.014); bốn phép đo còn lại ngang nhau.
- Chưa làm: nhóm bare (val bỏ dấu của ViNLI và PhoNER; code đã viết, chưa chạy lần nào), MLM 57k, seed 2 của JEPA gốc.
