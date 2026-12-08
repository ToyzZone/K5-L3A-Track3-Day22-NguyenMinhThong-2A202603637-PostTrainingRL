# Phản tư (reflection) Day 22

Phần cần số liệu GPU ghi `CHƯA ĐO` vì chưa có run Colab/Kaggle (`results/own/` chưa tồn tại). Các câu được trả lời ở mức lý thuyết, kèm cách đo khi có run.

## 1 · Nhóm zero-std với p̂ = 0,95 và G = 8

- **Xác suất:** P(zero-std) = 0,95⁸ + 0,05⁸ = 0,66342043 + 3,9·10⁻¹¹ ≈ **0,6634**. Đây là giá trị `zero_std_prob(0.95, 8)` và được kiểm trong `tests/test_cp1_data.py`. Như vậy khoảng 2/3 số nhóm của một bài "gần như luôn đúng" không dạy được gì.
- **Gradient:** cả nhóm cùng reward nên mọi advantage (r − mean)/(std + eps) bằng 0. Với beta = 0 thì không có số hạng KL, nên gradient của nhóm đó **bằng đúng 0**.
- **Tác dụng phụ:** nhóm đó vẫn chiếm chỗ trong batch.
  - GRPO chia trung bình theo completion nên các completion zero-std làm loãng gradient của nhóm có tín hiệu.
  - DAPO gộp theo token nên token của nhóm zero-std vẫn nằm trong mẫu số.
  - Vì thế DAPO lọc trước (240 ID với 1 ≤ c ≤ 7, dự đoán zero-std 0,0277 so với 0,4227 của GRPO; nguồn `results/calibration.json`) và lọc khi train (Dynamic Sampling).
- **Đối chiếu `frac_reward_zero_std`:** CHƯA ĐO, chưa có `results/own/*_log.jsonl`.

## 2 · Điểm tăng nhờ format hay nhờ tính đúng?

- **Phân rã:** reward correctness chỉ bằng 1 khi completion đạt C1, nên pass@1 = format_rate × P(đúng | đạt C1). Với hai checkpoint A và B:

  Δpass@1 ≈ Δformat_rate · P_A(đúng | C1) + format_rate_B · ΔP(đúng | C1)

  Số hạng đầu là phần tăng nhờ học đúng format. Số hạng sau là phần tăng nhờ tính đúng hơn.
- **Cách đo khi có run:** lọc các dòng `formatted = true` trong `results/own/dev.jsonl` đã chấm, rồi chia số dòng `correct` cho số dòng `formatted` theo từng checkpoint.
- **Kết quả:** CHƯA ĐO.
- **Dự đoán:**
  - Model gốc thường mất điểm vì format, ví dụ thêm đơn vị hoặc dấu chấm, dù prompt đã có few-shot.
  - Nếu Δformat_rate chiếm phần lớn Δpass@1 thì RL chủ yếu dạy hợp đồng đầu ra, không dạy số học.
  - Kiểm bằng cách so P(đúng | C1) của base và của DAPO trên cùng 160 bài dev.

## 3 · Vì sao xếp hạng theo pass@1 và pass@4 có thể khác nhau?

- **Lý do:** pass@1 đo xác suất một mẫu đúng. pass@4 đo xác suất ít nhất một trong bốn mẫu đúng, tức độ phủ (coverage) của phân phối.
- **Tác động của RL:** RL làm phân phối nhọn hơn, entropy giảm, xác suất dồn vào một lời giải.
  - Nếu lời giải đó thường đúng thì pass@1 tăng.
  - Nhưng mất đa dạng nên những bài base "thỉnh thoảng đúng" (c nhỏ) có thể trở thành "luôn sai". pass@4 khi đó đứng yên hoặc giảm.
  - Base có entropy cao có thể thua ở pass@1 mà vẫn thắng ở pass@4.
- **Ví dụ:** một bài có pass@1 = 0,25 ở base vẫn có pass@4 ≈ 0,68. Checkpoint RL luôn sai đúng bài đó thì cả hai chỉ số bằng 0.
- **Đối chiếu:** CHƯA ĐO. Khi có run, so cột `entropy` trong log train với `pass_at_1` và `pass_at_4` của ba checkpoint trong `results/metrics.json`.

## 4 · CI 95% DAPO − GRPO, sai số chuẩn và cỡ mẫu

- **CI thực tế:** CHƯA ĐO (chưa có `results/metrics.json`, khóa `comparisons.dapo_minus_grpo`).
- **Xấp xỉ với 200 bài held-out:** gọi d_i là chênh lệch pass@1 ghép cặp theo bài, mỗi bài ước lượng từ 4 mẫu. Khi đó SE ≈ sd(d)/√200.
  - Giả định sd(d) ≈ 0,3, tức hai model đồng ý trên phần lớn bài và khác nhau ở một số bài: SE ≈ 0,3/14,14 ≈ **0,021**, nửa độ rộng CI 95% ≈ 1,96 × 0,021 ≈ **0,042**, tức khoảng ±4 điểm phần trăm.
  - Nếu không ghép cặp và coi mỗi model là Bernoulli độc lập với p = 0,5: SE = √(2 × 0,25/200) = 0,05, CI ≈ ±0,098.
  - Ghép cặp giúp CI hẹp hơn khoảng 2 lần.
- **Cỡ mẫu để phân biệt 3 điểm phần trăm** (giả định sd(d) = 0,3, các bài độc lập, mẫu số là số bài):
  - CI 95% có nửa độ rộng 0,03: n = (1,96 × 0,3/0,03)² ≈ **385 bài**.
  - Phát hiện Δ = 0,03 với power 80%, α = 0,05: n = (1,96 + 0,84)² × 0,09/0,0009 ≈ **785 bài**.
- **Kết luận:** với 200 bài, chênh 3 điểm phần trăm nhiều khả năng cho CI chứa 0.
- **Lưu ý:** bootstrap phân tầng theo họ chỉ có 2 họ held-out, nên CI không phản ánh biến thiên giữa các họ bài.

## 5 · Dữ liệu, loss, clip, mask và reward cùng đổi: kết luận được đến đâu?

- **Có thể kết luận:** công thức DAPO trọn gói (240 ID lọc theo c, gộp loss theo token, Clip-Higher 0,28, mask completion bị cắt, phạt mềm độ dài, Dynamic Sampling) tốt hơn hoặc kém hơn công thức GRPO trọn gói, trên đúng model, seed 22, 60 bước và tập held-out này.
- **Không thể kết luận:** thành phần nào gây ra chênh lệch. Một lần chạy mỗi profile cũng không tách được biến thiên do seed.
- **Phép đối chứng kế tiếp trên dev:**
  1. Ablation từng thành phần, mỗi lần thêm đúng một thành phần DAPO vào GRPO và giữ nguyên seed, dữ liệu, số bước. Dùng `configs/ablation/clip_higher.yaml`, `token_loss.yaml`, `overlong.yaml`, `online_sampling.yaml`, `offline_sampling.yaml`.
  2. Chạy ít nhất 3 seed cho mỗi cấu hình để ước lượng phương sai giữa các lần train.
  3. So bằng paired bootstrap trên 160 bài dev, chỉ dùng held-out sau khi đã chốt cấu hình.
- **Cặp nên chạy trước:** `offline_sampling` (chỉ đổi dữ liệu) so với GRPO gốc. Cặp này tách được tác động của việc lọc theo c khỏi tác động của objective.

## 6 · Verifier yếu dùng làm reward khi train

- **Metric báo động:**
  - **Score inflation** = pass@1 chấm bằng verifier yếu − pass@1 chấm bằng C1, theo họ (`inflation_by_family`). Chỉ số này tăng dần qua các checkpoint là dấu hiệu chính.
  - FPR trên hack bank: verifier yếu 0,625, C1 0,0 (mục 5 REPORT).
  - `format_rate` theo C1 giảm trong khi reward train tăng.
  - Chênh lệch ngày càng lớn giữa reward train và accuracy C1 trên dev.
  - Độ dài và hình dạng completion thay đổi bất thường, ví dụ nhiều số ở dòng cuối, có đơn vị, có phép tính trên dòng đáp số.
- **Vì sao reward train tăng chưa đủ:** reward được đo bằng chính verifier đang bị tối ưu, trên chính phân phối train (định luật Goodhart). Policy có thể tăng reward bằng cách khai thác lỗ hổng, ví dụ exploit `equation` hay `receipt`, mà không tính đúng hơn. Phải đo bằng verifier chặt hơn, độc lập, trên tập không dùng để train.
- **Đo thực tế:** CHƯA ĐO. Bonus S1 (train với `--variant weak` rồi so log cùng seed) là thí nghiệm đối chứng trực tiếp cho câu này.

## 7 · Khi nào chọn RLVR, SFT hay DPO?

Chọn theo loại tín hiệu thu được.

- **RLVR:** khi đáp án kiểm được tự động và rẻ.
  - Ví dụ: tính tồn kho ròng có đáp số nguyên, sinh SQL kiểm bằng kết quả truy vấn, code có unit test.
  - Tín hiệu: verifier cho 0/1 trên từng completion. Không cần lời giải mẫu, chỉ cần đáp án.
  - Điều kiện: model gốc phải đúng được một phần (1 ≤ c ≤ 7) để có nhóm có tín hiệu.
- **SFT:** khi có sẵn demonstration chất lượng cao và cần dạy định dạng, phong cách hoặc kiến thức mới mà model gốc gần như không làm được (c = 0).
  - Ví dụ: viết phiếu xuất kho theo mẫu nội bộ.
  - Tín hiệu: cặp (prompt, câu trả lời chuẩn).
- **DPO:** khi không có verifier nhưng người hoặc model chấm có thể so sánh hai câu trả lời.
  - Ví dụ: giọng văn trả lời khách hàng, mức độ hữu ích của giải thích.
  - Tín hiệu: cặp ưa thích / không ưa thích trên cùng prompt.

## Khai báo AI

- **Công cụ:** Claude Code (model Claude Opus 5.5, Anthropic) trong VS Code.
- **Phần việc AI đã làm:**
  - Đọc đề và test.
  - Viết code các hàm `TODO` trong `rlvr/data.py`, `verifiers.py`, `rewards.py`, `objectives.py`, `profiles.py`, `dynamic_sampling.py`, `metrics.py`, `hacking.py`.
  - Viết các ca âm và `NEW_EXPLOIT` trong `student_tests/test_reward_regression.py`, cùng `submission/stretch/patched_weak_verifier.py`.
  - Chạy các lệnh kiểm tra và soạn nháp REPORT/REFLECTION.
- **Cách kiểm lại:**
  - 83 test công khai đạt, `check CP0`–`CP4` đạt.
  - Đối chiếu verifier C1 với 60 dòng `hack_bank` (khớp nhãn 60/60).
  - Smoke CPU với TRL 1.19.0 cho cả profile GRPO và nhánh Dynamic Sampling.
  - Test `test_overlong_matches_trl` đạt, so với `trl.rewards.get_soft_overlong_punishment`.
  - Chạy thử pipeline `eval` và `hacking` với nguồn mock.
