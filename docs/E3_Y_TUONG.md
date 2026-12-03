# Ý tưởng E3: đặc trưng ngữ nghĩa từ ontology

Bản thảo để trao đổi trong nhóm. Tài liệu mô tả hai bản E3 đang thử: nhãn trạng thái (ontology cho biết nước đang ở trạng thái nào) và dự báo theo cơ chế (ontology cho biết DO sắp đi về đâu và vì sao). Mọi số trong tài liệu là sai số trên val, tập dùng để chọn cấu hình; test của E3 chưa chấm. Mã nguồn đang nằm trong môi trường thử nghiệm của nhóm, chưa đưa vào repo. Thuật ngữ chung (mốc, thời điểm dự báo, bước dự báo, cờ điền, ...) ở [README.md](README.md) mục 2; ký hiệu của phương trình cân bằng oxy ở [03_DOMAIN_FEATURES_ANALYSIS.md](03_DOMAIN_FEATURES_ANALYSIS.md) mục 1 và 2.

## 1. Bài toán

E3 giữ nguyên mọi thứ của E1 (dữ liệu, cửa sổ 24 giờ vào và 6 giờ ra, LSTM, siêu tham số, 3 seed) và chỉ thêm cột đặc trưng ngữ nghĩa vào mỗi mốc của đầu vào. Ontology có hai cách sinh đặc trưng, ứng với hai bản E3 (Bảng 1).

**Bảng 1.** Hai bản E3.

| Bản | Ontology trả lời câu hỏi | Đặc trưng | Số cột thêm |
|---|---|---|---|
| Nhãn trạng thái | Nước đang ở trạng thái nào? | 38 lớp trạng thái, mỗi lớp là một cột 0 hoặc 1 | 38 |
| Dự báo theo cơ chế | DO sắp tăng hay giảm bao nhiêu, theo quá trình nào? | DO dự kiến sau 15 phút, 1 giờ, 3 giờ, 6 giờ | 4 |

Đồ án dự kiến báo cáo cả hai bản trên cùng điều kiện, để chỉ ra ontology giúp mô hình ở đâu và không giúp ở đâu.

## 2. Bản nhãn trạng thái

### 2.1. Ontology và bộ máy suy diễn

Ontology viết bằng OWL (một tệp RDF/XML). Mỗi mốc 15 phút là một cá thể của lớp `BuocQuanTrac`, mang các đại lượng dẫn xuất tính từ số đo và thời gian (phần trăm bão hòa oxy, độ cao mặt trời, chlorophyll trung bình 30 ngày, biên độ DO 24 giờ, ...). Luật được lưu như dữ liệu trong chính ontology: một luật (`Luat`) gồm các điều kiện (`DieuKien`), mỗi điều kiện là một đại lượng, một toán tử so sánh và một ngưỡng, hoặc là việc mốc thuộc hay không thuộc một lớp khác; khi mọi điều kiện đúng, mốc được xếp vào lớp kết luận (`ketLuan`). Mỗi luật ghi căn cứ (`canCu`) và nguồn (`nguon`). Ví dụ luật quá bão hòa:

```
L_QuaBaoHoa: ketLuan QuaBaoHoa
  dieuKien: doBaoHoaPct ge 100
  canCu: từ 100% bão hòa, trao đổi khí đổi chiều, oxy thoát từ nước ra không khí
  nguon: USGS Technical Memorandum 2011.03 (phương trình bão hòa Benson và Krause)
```

Bộ máy suy diễn dùng pyoxigraph: mỗi luật được dịch thành một câu SPARQL INSERT, kết quả ghi vào một named graph mang tên luật. Nhờ vậy mọi nhãn của mọi mốc truy được ngược về luật, ngưỡng, căn cứ và nguồn đã sinh ra nó. Kết quả của bộ máy được đối chiếu với một bản tính độc lập bằng pandas trên toàn bộ 242,496 mốc: không lệch mốc nào.

### 2.2. 38 lớp trạng thái

**Bảng 2.** Các nhóm lớp trạng thái và căn cứ của ngưỡng.

| Nhóm | Lớp | Căn cứ |
|---|---|---|
| Thời gian (9) | Ban ngày, chạng vạng, ban đêm; mặt trời mọc trong 6 giờ tới, mặt trời lặn trong 6 giờ tới; bốn giai đoạn mùa | Độ cao mặt trời -0.833 độ và -6 độ theo NOAA; giai đoạn mùa theo [01_DATASET_ANALYSIS.md](01_DATASET_ANALYSIS.md) mục 3.3 |
| Trao đổi chất (4) | Quang hợp mạnh, hô hấp đêm, quá bão hòa oxy, pH cao | Odum (1956); bão hòa 100%; pH 8.5 theo Basin Plan của vùng |
| Chế độ (6) | Nghèo, trung, phú dưỡng, tảo lam ưu thế; nước ấm, nước rất ấm | Chlorophyll trung bình 30 ngày 2.6, 7.3, 20 ug/L (Carlson); nhiệt độ trung bình 24 giờ 20 độ C (Lehman và cộng sự 2008), 25 độ C (Bouma-Gregson và cộng sự 2024) |
| Chu kỳ ngày (5) | Dao động DO yếu, vừa, mạnh; DO trên mức trung bình ngày; DO cao hơn cùng giờ hôm qua | Biên độ DO 24 giờ chia ba phần bằng nhau theo phân vị trên train (0.51 và 1.37 mg/L) |
| Kỳ vọng (14) | Cửa sổ ngày, cửa sổ đêm (mặt trời ở trên hoặc dưới chân trời suốt 6 giờ tới); 12 lớp ghép bốn loại cửa sổ (ngày, đêm, sắp bình minh, sắp hoàng hôn) với ba mức dao động | Ghép hai lớp đã có bằng luật thuộc lớp |

Nguồn: tệp ontology của môi trường thử nghiệm (39 luật; lớp giai đoạn lạnh có hai luật vì vắt qua năm mới).

### 2.3. Ví dụ và cách đưa vào mô hình

Mốc 2021-07-15 15:00 (DO 9.49 mg/L, nước 22.37 độ C) thuộc 11 lớp: ban ngày, mặt trời lặn trong 6 giờ tới, giai đoạn nóng, quang hợp mạnh, quá bão hòa oxy, nghèo dinh dưỡng, nước ấm, dao động DO vừa, DO trên mức trung bình ngày, DO cao hơn cùng giờ hôm qua, và lớp ghép sắp hoàng hôn với dao động vừa. 27 cột còn lại bằng 0.

Mỗi mốc của đầu vào mang 38 cột 0 hoặc 1 của chính nó, chuẩn hóa theo train như các biến đo. Đầu vào của một cửa sổ là 96 mốc, mỗi mốc 50 cột: 6 biến, 38 lớp, 6 cờ điền.

## 3. Bản dự báo theo cơ chế

### 3.1. Ý tưởng

Thay vì mô tả hiện tại, ontology suy ra DO sẽ thay đổi bao nhiêu trong 6 giờ tới. Bản này kết hợp hai loại suy luận: suy từ trạng thái hiện tại theo các quá trình sinh học và vật lý (P, H), và lặp lại những gì đã xảy ra ở cùng pha của chu kỳ trước (A, T). Mỗi cơ chế cho thay đổi dự kiến $\Delta_{t,j}$ của DO từ mốc $t$ (số đo mới nhất của đầu vào) đến mốc $t+j$, với $j$ = 1 đến 24 (15 phút đến 6 giờ).

**Bảng 3.** Bốn cơ chế.

| Ký hiệu | Cơ chế | Dựa vào | Cơ sở |
|---|---|---|---|
| P | Cân bằng oxy | DO, nhiệt độ, độ dẫn điện của 48 giờ qua; ánh sáng tương lai tính từ vị trí mặt trời | Phương trình (1) của Odum (1956) ở tài liệu 03 |
| A | Đồng hồ mặt trời | DO cùng giờ hôm qua | Chu kỳ ngày đêm của DO (Odum 1956) |
| T | Đồng hồ triều | DO cùng pha của ngày triều trước (24.84 giờ) | Triều đẩy khối nước qua lại trước cảm biến (Cox và cộng sự 2017); chu kỳ M2 của NOAA |
| H | Sóng ngày | DO của 1.5 ngày qua | Tách thành phần chu kỳ 24 giờ và 12 giờ của DO (Cox và cộng sự 2017) |

### 3.2. Công thức

**P, cân bằng oxy.** Hô hấp $ER_t$ và tổng quang hợp được ước lượng như er_now và gpp_now của tài liệu 03 (công thức 12, 13) nhưng trên 48 giờ qua thay cho 24 giờ; tổng quang hợp chia cho tổng ánh sáng cho hiệu suất quang hợp $\eta_t$ (mg/L mỗi giờ trên một đơn vị ánh sáng):

$$GPP^{48}_t = \left(DO_t - DO_{t-192}\right) - k \sum_{s=t-191}^{t} \bar{D}_s\thinspace \Delta t + 48\thinspace ER_t, \qquad \eta_t = \frac{GPP^{48}_t}{\sum_{s=t-191}^{t} I_s\thinspace \Delta t} \tag{1}$$

Khi mốc $t$ đã tối (ánh sáng gần 0), $\eta_t$ giữ giá trị của mốc sáng gần nhất. Sau đó chiếu phương trình cân bằng oxy về phía trước từng bước 15 phút, với ánh sáng tương lai $I_{t+j}$ tính bằng công thức thiên văn (biết trước), hệ số giữ ở giá trị tại $t$:

$$\widehat{DO}_{t,0} = DO_t, \qquad \widehat{DO}_{t,j} = \widehat{DO}_{t,j-1} + \Delta t\left[\eta_t\thinspace I_{t+j} - ER_t + k\left(C^{*}_t - \widehat{DO}_{t,j-1}\right)\right], \qquad \Delta^{P}_{t,j} = \widehat{DO}_{t,j} - DO_t \tag{2}$$

Ba số hạng trong ngoặc là quang hợp, hô hấp và trao đổi khí. $k$ = 0.0576 mỗi giờ ước lượng trên train (tài liệu 03 Bảng 4).

**A, đồng hồ mặt trời.** Trung bình thay đổi ở cùng khung giờ của hôm qua, lấy 13 độ trễ quanh 24 giờ (cách nhau 15 phút, từ 22.5 đến 25.5 giờ) để bớt nhiễu:

$$\Delta^{A}_{t,j} = \frac{1}{13}\sum_{m=-6}^{6}\left(DO_{t+j-96-m} - DO_{t-96-m}\right) \tag{3}$$

**T, đồng hồ triều.** Như (3) với độ dài ngày triều $L$ = 2 x 12.4206 giờ = 99.365 mốc (chu kỳ M2 theo NOAA); ở mốc lẻ, DO được nội suy tuyến tính giữa hai mốc kề:

$$\Delta^{T}_{t,j} = \frac{1}{13}\sum_{m=-6}^{6}\left(DO(t+j-L-m) - DO(t-L-m)\right) \tag{4}$$

**H, sóng ngày.** Khớp DO đo thật (cờ điền bằng 0) của 144 mốc gần nhất (1.5 ngày) bằng hằng số cộng hai sóng chu kỳ 24 giờ và 12 giờ, theo bình phương tối thiểu, rồi kéo dài đường khớp ra 6 giờ ($\tau_s$ là thời điểm của mốc $s$ tính bằng giờ):

$$DO_s \approx a_0 + \sum_{n=1}^{2}\left[a_n\cos\frac{2\pi n\thinspace \tau_s}{24} + b_n\sin\frac{2\pi n\thinspace \tau_s}{24}\right], \qquad \Delta^{H}_{t,j} = f(\tau_{t+j}) - f(\tau_t) \tag{5}$$

trong đó $f$ là đường khớp.

**Đặc trưng.** Trung bình đều bốn cơ chế, cộng vào DO hiện tại, lấy ở bốn tầm 15 phút, 1 giờ, 3 giờ, 6 giờ:

$$x_{t,j} = DO_t + \frac{1}{4}\left(\Delta^{P}_{t,j} + \Delta^{A}_{t,j} + \Delta^{T}_{t,j} + \Delta^{H}_{t,j}\right), \qquad j \in \lbrace 1, 4, 12, 24 \rbrace \tag{6}$$

Mọi đại lượng chỉ dùng số đo đến mốc $t$ (riêng ánh sáng tương lai là vị trí mặt trời, biết trước). Kiểm tra rò rỉ: xóa toàn bộ dữ liệu sau mốc, tính lại từ đầu, kết quả không đổi.

### 3.3. Chọn tham số

Mỗi cơ chế có vài tham số (độ dài cửa sổ của P, số ngày và độ rộng tập trễ của A và T, số sóng, số ngày và có hay không xu thế của H). 108 cấu hình được chấm trên train (25,692 mốc, cách nhau 6 mốc), không dùng val; mỗi cơ chế lấy cấu hình sai số nhỏ nhất. Cách ghép cũng chọn trên train: trung bình đều được giữ vì ba cách đặt trọng số khác (theo sai số trên train, hồi quy trên train, theo sai số 72 giờ gần nhất) chỉ giảm MAE trên train không quá 0.0016 mg/L. Bỏ bất kỳ cơ chế nào trong bốn cơ chế đều làm sai số tăng.

### 3.4. Ví dụ

Mốc 2021-07-15 15:00: DO 9.49 mg/L, DO bão hòa $C^{*}$ bằng 8.6782 mg/L (nước 22.37 độ C, độ dẫn điện 144 uS/cm).

**P.** 48 giờ qua có 74 bước đêm, $\bar{D}$ trung bình -0.264961 mg/L và $r$ trung bình -0.070811 mg/L mỗi giờ, nên $ER_t$ = 0.057569 x (-0.264961) + 0.070811 = 0.05556 mg/L mỗi giờ. DO 48 giờ trước là 9.20, tổng $\bar{D}_s\thinspace \Delta t$ là -14.153, tổng $I_s\thinspace \Delta t$ là 17.212. Theo (1): $GPP^{48}$ = (9.49 - 9.20) + 0.057569 x 14.153 + 48 x 0.05556 = 3.772 mg/L, $\eta$ = 3.772 / 17.212 = 0.2191. Bước 1 (15:15, ánh sáng 0.7363) theo (2): quang hợp 0.25 x 0.2191 x 0.7363 = 0.0403, hô hấp -0.25 x 0.05556 = -0.0139, trao đổi khí 0.25 x 0.057569 x (8.6782 - 9.49) = -0.0117; DO dự kiến 9.49 + 0.0147 = 9.505. Lặp 24 bước: DO dự kiến lúc 21:00 là 9.2525, $\Delta^{P}$ = -0.2375 (mặt trời lặn, quang hợp dừng, hô hấp và thoát khí kéo DO xuống).

**A.** Hôm qua lúc 15:00 DO là 9.36, lúc 21:00 là 9.54: độ trễ đúng 24 giờ cho +0.18; trung bình 13 độ trễ theo (3) cho $\Delta^{A}$ = +0.1985 ở bước 6 giờ.

**T.** Ngày triều trước bắt đầu lúc 2021-07-14 14:09:32; độ trễ giữa cho +0.3619, trung bình 13 độ trễ theo (4) cho $\Delta^{T}$ = +0.3443 ở bước 6 giờ.

**H.** Khớp (5) trên 1.5 ngày qua cho $a_0$ = 9.169, biên độ sóng 24 giờ 0.447 và sóng 12 giờ 0.075 mg/L; đường khớp tại 15:00 là 9.472, tại 21:00 là 9.479, nên $\Delta^{H}$ = +0.0066.

**Bảng 4.** Bốn cơ chế và đặc trưng theo (6) tại mốc 2021-07-15 15:00 (mg/L).

| Tầm | Thay đổi theo P, A, T, H | Trung bình | Đặc trưng $x_{t,j}$ | DO đo thật |
|---|---|---|---|---|
| 15 phút (15:15) | +0.0148, +0.0231, +0.0176, +0.0241 | +0.0199 | 9.51 | 9.51 |
| 1 giờ (16:00) | +0.0457, +0.0831, +0.0844, +0.0820 | +0.0738 | 9.56 | 9.53 |
| 3 giờ (18:00) | +0.0217, +0.2546, +0.2544, +0.1307 | +0.1654 | 9.66 | 9.65 |
| 6 giờ (21:00) | -0.2375, +0.1985, +0.3443, +0.0066 | +0.0780 | 9.57 | 9.52 |

Ở bước 6 giờ, P dự báo giảm còn A và T dự báo tăng. Trung bình (9.57, sai 0.05 mg/L) gần DO thật hơn P, A, T (sai 0.27, 0.17, 0.31) nhưng xa hơn H (sai 0.02). Ghép đều có lợi khi tính trên nhiều mốc, không phải ở mọi mốc.

### 3.5. Cách đưa vào mô hình

Mỗi mốc của đầu vào mang 4 cột $x_{t,1}, x_{t,4}, x_{t,12}, x_{t,24}$ tính tại chính mốc đó, chuẩn hóa theo train như các biến đo. Đầu vào của một cửa sổ là 96 mốc, mỗi mốc 16 cột: 6 biến, 4 đặc trưng, 6 cờ điền. Ngoài ra, bốn cơ chế còn tự cho một dự báo hoàn chỉnh không cần huấn luyện: DO dự báo ở bước $j$ là $x_{t,j}$ cho mọi $j$ từ 1 đến 24. Dự báo này được gọi là tri thức thuần.

## 4. Kết quả tạm trên val

**Bảng 5.** MAE (mg/L) trên val, cùng các điểm đánh giá của E1; LSTM là trung bình 3 seed.

| Cách dự báo | MAE | 15 phút | 1 giờ | 6 giờ |
|---|---|---|---|---|
| Baseline giữ nguyên DO | 0.3802 | 0.0785 | 0.1760 | 0.6206 |
| E1 | 0.2336 | 0.0996 | 0.1601 | 0.2972 |
| E2 | 0.2053 | 0.1277 | 0.1611 | 0.2508 |
| E3 nhãn trạng thái | 0.2589 | 0.1472 | 0.1876 | 0.3370 |
| E3 dự báo theo cơ chế | 0.1901 | 0.0969 | 0.1374 | 0.2508 |
| Tri thức thuần (không huấn luyện) | 0.1832 | 0.0711 | 0.1268 | 0.2420 |

Nguồn: kết quả nội bộ của môi trường thử nghiệm (bảng sai số theo biến thể, cột MAE và MAE ở bước 1, 4, 24; dòng baseline lấy từ bảng chấm các cơ chế). Chưa có trong repo.

- Bản nhãn trạng thái kém E1 ở mọi tầm. Các nhãn chỉ nhắc lại điều mô hình đã thấy từ số đo (đang là ban ngày, nước đang quá bão hòa), và làm mô hình học thuộc các năm của train nhanh hơn: epoch tốt nhất 1 đến 4, so với 6 đến 9 của E1. Khoảng 24 biến thể khác của cách gán nhãn (nhãn mờ, thời lượng trạng thái, giờ mặt trời mọc và lặn, nhúng đồ thị trạng thái thành vector, ...) đều kém E1.
- Bản dự báo theo cơ chế tốt hơn E1 ở cả bốn tầm và tốt hơn E2 ở mọi tầm trừ 6 giờ (bằng nhau). Các biến thể khác về số cơ chế và số tầm cho MAE từ 0.190 đến 0.194, chênh nhau không quá hai lần độ lệch chuẩn giữa 3 seed (0.003 đến 0.005 mg/L); bản 4 cột được chọn vì đơn giản nhất trong số đó.
- Ở bước 15 phút, baseline giữ nguyên DO (0.0785) tốt hơn mọi LSTM; chỉ tri thức thuần tốt hơn nó.
- Tri thức thuần sai ít hơn mọi LSTM: khi học trên các cột này, mạng còn thêm sai số. Trung bình của bản dự báo theo cơ chế và tri thức thuần cho MAE 0.1781 (15 phút 0.0776, 6 giờ 0.2310).
- Giá trị của P nằm ở cả mạng quá trình: trên train, chiếu đủ ba quá trình cho MAE 0.1711, còn bỏ bất kỳ quá trình nào (quang hợp, hô hấp hoặc trao đổi khí) đều kém cả baseline giữ nguyên DO (0.3019).

## 5. Ontology đang được dùng tới đâu

- Bản nhãn trạng thái chạy hoàn toàn trong ontology (luật, suy diễn, truy vết).
- Bản dự báo theo cơ chế hiện tính bằng Python; ontology chưa mô tả các quá trình và chu kỳ.
- Ontology hiện giống một bảng luật ngưỡng có phân lớp: 6 quan hệ của nó đều mô tả luật (kết luận, điều kiện, đại lượng, nguồn), chưa có quan hệ nào giữa các thông số nước, và chưa dùng các cấu trúc suy diễn của OWL 2 (chuỗi quan hệ, quan hệ bắc cầu, lớp định nghĩa bằng ràng buộc).
- Bốn cơ chế mới dùng 3 trong 6 biến (DO, nhiệt độ, độ dẫn điện) cùng thời gian; pH, độ đục, chlorophyll chưa tham gia.

## 6. Hướng tiếp theo: đồ thị quá trình bằng OWL 2

Đề xuất đưa chuỗi cơ chế vào ontology dưới dạng đồ thị quan hệ, để chính đồ thị quyết định đặc trưng nào được tính.

**Bảng 6.** Thành phần đề xuất của đồ thị.

| Thành phần | Ví dụ | Cấu trúc OWL 2 |
|---|---|---|
| Thực thể | 6 biến đo; đại lượng suy ra (DO bão hòa, ánh sáng, thiếu hụt); quá trình (quang hợp, hô hấp, trao đổi khí); chu kỳ (mặt trời 24 giờ, triều 24.84 giờ) | Lớp và phân lớp |
| Tác động có dấu | Quang hợp làm tăng DO; hô hấp làm giảm DO; trao đổi khí kéo DO về mức bão hòa | Quan hệ `tacDongLen` với hai quan hệ con `lamTang`, `lamGiam` |
| Phụ thuộc | Quang hợp phụ thuộc ánh sáng; DO bão hòa phụ thuộc nhiệt độ và độ dẫn điện | Quan hệ `phuThuoc` và quan hệ ngược `chiPhoi` |
| Ảnh hưởng gián tiếp | Nhiệt độ chi phối DO bão hòa, DO bão hòa chi phối trao đổi khí, trao đổi khí tác động lên DO, nên nhiệt độ ảnh hưởng tới DO | Chuỗi quan hệ: `chiPhoi` nối `tacDongLen` suy ra `anhHuongDen`; `anhHuongDen` bắc cầu |
| Lớp định nghĩa | Quá trình cần ánh sáng là quá trình phụ thuộc ánh sáng; bộ suy diễn tự xếp quang hợp vào lớp này và tắt nó khi suy ra 6 giờ tới là ban đêm | Lớp tương đương với giao của lớp quá trình và ràng buộc tồn tại trên `phuThuoc` |
| Công thức và nguồn | Trao đổi khí: $k\thinspace (C^{*} - DO)$, Odum (1956); $k$ ước lượng trên train | Chú thích (annotation) trên mỗi quá trình và mỗi cạnh |

Cách hoạt động dự kiến:

- Bộ suy diễn (hồ sơ OWL 2 RL, chạy bằng luật SPARQL trong pyoxigraph hoặc bằng owlrl) suy ra mọi đường đi từ một biến đo tới DO.
- OWL không tính được số, nên bộ máy đọc công thức gắn trên từng cạnh và tính theo đúng các đường đó; mỗi đường hoặc mỗi quá trình cho một thành phần của đặc trưng. Thêm hay bớt một cạnh trong ontology thì đặc trưng đổi theo, không phải sửa mã.
- Kết quả phải khớp từng ô với bản Python hiện có trước khi dùng.
- Bỏ lần lượt từng cạnh để đo đóng góp của từng quan hệ, giống phép bỏ từng quá trình ở mục 4.
- Các cạnh mới đáng thử (cần nguồn cho từng cạnh): nhiệt độ làm thay đổi tốc độ hô hấp; độ đục làm giảm ánh sáng trong nước; chlorophyll cho biết sinh khối tảo, quyết định cả quang hợp và hô hấp; pH tăng khi tảo hút CO2, là dấu hiệu quang hợp đang diễn ra. Rủi ro: P đã ước lượng hiệu suất quang hợp từ DO của 48 giờ qua, nên ảnh hưởng của tảo và độ đục có thể đã nằm sẵn trong đó. Sẽ chấm trên train trước, không cần huấn luyện, rồi mới đưa vào LSTM.

Câu hỏi cần thống nhất trong nhóm:

1. Tên lớp và tên quan hệ có thống nhất được với phần ontology đang xây không?
2. Dùng hồ sơ OWL 2 nào và công cụ suy diễn nào (luật SPARQL trong pyoxigraph hay owlrl)?
3. Ai tìm nguồn cho các cạnh mới ở trên?

## 7. Tài liệu tham khảo

1. Bouma-Gregson, K., Bosworth, D. H., Flynn, T. M., và cộng sự (2024). Delta Blue(green)s: The effect of drought and drought-management actions on Microcystis in the Sacramento-San Joaquin Delta. San Francisco Estuary and Watershed Science, 22(1). https://doi.org/10.15447/sfews.2024v22iss1art2
2. Carlson, R. E. (1977). A trophic state index for lakes. Limnology and Oceanography, 22, 361-369.
3. Carlson, R. E., and Simpson, J. (1996). A Coordinator's Guide to Volunteer Lake Monitoring Methods. North American Lake Management Society. Bảng trạng thái dinh dưỡng trích tại https://www.nalms.org/secchidipin/monitoring-methods/trophic-state-equations/
4. Central Valley Regional Water Quality Control Board (2019). The Water Quality Control Plan (Basin Plan) for the Sacramento River Basin and the San Joaquin River Basin, trang 3-8. https://www.waterboards.ca.gov/rwqcb5/water_issues/basin_plans/sacsjr_201902.pdf
5. Cox, T. J. S., van Beusekom, J. E. E., and Soetaert, K. (2017). Tune in on 11.57 uHz and listen to primary production. Biogeosciences, 14, 5271-5280. https://doi.org/10.5194/bg-14-5271-2017
6. Hornberger, G. M., and Kelly, M. G. (1975). Atmospheric reaeration in a river using productivity analysis. Journal of the Environmental Engineering Division, 101(5), 729-739.
7. Lehman, P. W., Boyer, G., Satchwell, M., and Waller, S. (2008). The influence of environmental conditions on the seasonal variation of Microcystis cell density and microcystins concentration in San Francisco Estuary. Hydrobiologia, 600, 187-204. https://doi.org/10.1007/s10750-007-9231-x
8. NOAA Center for Operational Oceanographic Products and Services (CO-OPS). Harmonic Constituents, trạm 9415102 Martinez-Amorco Pier, CA. https://tidesandcurrents.noaa.gov/harcon.html?id=9415102
9. NOAA Global Monitoring Division (không ghi năm). General Solar Position Calculations. https://gml.noaa.gov/grad/solcalc/solareqns.PDF
10. Odum, H. T. (1956). Primary production in flowing waters. Limnology and Oceanography, 1(2), 102-117.
11. U.S. Geological Survey (2011). Change to solubility equations for oxygen in water. Office of Water Quality Technical Memorandum 2011.03. https://water.usgs.gov/water-resources/memos/documents/WQ.2011.03.pdf
