# Phản tư (reflection) Day 22

Số liệu lấy từ run GPU trên Kaggle T4 (`results/own/`, `results/dev.json`, `results/metrics.json`, `results/hacking.json`). Các số không có sẵn trong những tệp này được tính bằng `python submission/stretch/heldout_stats.py`. Mỗi ý đều ghi nguồn.

## 1 · Nhóm zero-std với p̂ = 0,95 và G = 8

- **Xác suất:** P(zero-std) = 0,95⁸ + 0,05⁸ = 0,66342043 + 3,9·10⁻¹¹ ≈ **0,6634**. Đây là giá trị `zero_std_prob(0.95, 8)`, được kiểm trong `tests/test_cp1_data.py`. Như vậy khoảng 2/3 số nhóm của một bài "gần như luôn đúng" không dạy được gì.
- **Gradient:** cả nhóm cùng reward nên mọi advantage (r − mean)/(std + eps) bằng 0. Với beta = 0 thì không có số hạng KL, nên gradient của nhóm đó **bằng đúng 0**.
- **Tác dụng phụ:** nhóm đó vẫn chiếm chỗ trong batch.
  - GRPO chia trung bình theo completion, nên các completion zero-std làm loãng gradient của nhóm có tín hiệu.
  - DAPO gộp theo token, nên token của nhóm zero-std vẫn nằm trong mẫu số.
  - Vì thế DAPO lọc trước khi train: chọn 240 ID có 1 ≤ c ≤ 7, dự đoán zero-std 0,0277 so với 0,4227 của GRPO (`results/calibration.json`). DAPO còn lọc trong lúc train bằng Dynamic Sampling.
- **Đối chiếu với log** (`results/own/*_log.jsonl`, chi tiết ở REPORT mục 3):
  - **Step 1:** GRPO 0,25 so với dự đoán 0,4227. Mỗi bước chỉ có 4 nhóm nên giá trị rất nhiễu; trung bình 10 bước sinh đầu là 0,375. DAPO 0,0 so với dự đoán 0,0277.
  - **Dự đoán chỉ đúng ở đầu run**, vì nó dùng pass rate của model gốc. Khi policy học, p̂ của từng bài tiến về 1 và đúng rơi vào tình huống của câu này: trung bình 10 bước sinh cuối là 0,80 với GRPO và 0,944 với DAPO.
  - **Gradient bằng 0 thấy được trong log.** Ở DAPO các step 43, 45, 47, 51, 53, 59, Dynamic Sampling chạy hết 3 vòng mà `ds/signal_rate` = 0. Batch toàn nhóm zero-std, và `loss` = 0,0 ở cả bước sinh lẫn bước dùng lại rollout.
- **Thí nghiệm có đối chứng đề xuất:** lọc lại tập train theo pass rate của **checkpoint giữa run**, ví dụ chạy lại calibration ở step 30, rồi so `frac_reward_zero_std` và Δpass@1 trên dev với run hiện tại, cùng seed.

## 2 · Điểm tăng nhờ format hay nhờ tính đúng?

- **Phân rã:** reward correctness chỉ bằng 1 khi completion đạt C1, nên pass@1 = format_rate × P(đúng | đạt C1). Với hai checkpoint A và B:

  Δpass@1 = Δformat_rate · P_A(đúng | C1) + format_rate_B · ΔP(đúng | C1)

  Số hạng đầu là phần tăng nhờ học đúng format. Số hạng sau là phần tăng nhờ tính đúng hơn.
- **Kết quả** (`python submission/stretch/heldout_stats.py`, chỉ tính mẫu sampled):

  | So sánh | format_rate | P(đúng \| C1) | Phần format | Phần tính đúng | Δpass@1 |
  |---|---|---|---|---|---|
  | DAPO − Base, dev | 0,9922 → 0,9984 | 0,5591 → 0,9953 | +0,0035 | +0,4356 | +0,4391 |
  | DAPO − Base, held-out | 0,9950 → 1,0 | 0,5352 → 0,9800 | +0,0027 | +0,4448 | +0,4475 |
  | GRPO − Base, held-out | 0,9950 → 0,9900 | 0,5352 → 0,9697 | −0,0027 | +0,4302 | +0,4275 |

- **Kết luận: gần như toàn bộ điểm tăng đến từ tính đúng.** Dự đoán ban đầu của mình là "model gốc mất điểm vì format", và **dự đoán này sai**. Nhờ few-shot trong prompt, base chỉ viết sai hợp đồng ở 4/800 mẫu held-out. Base mất điểm vì tính sai, ví dụ `two_sites-0000`: `364 x 21 + 614 x 10 = 4082 + 6140 = 10222` (`results/metrics.json`, `failures_by_family`).
- GRPO còn làm format kém đi một chút, vì có 8 mẫu không đạt C1 trên held-out. Ví dụ `two_sites-0038` ghi `28,478` có dấu phẩy, `two_channels-0062` ghi thêm dòng `**Đáp số: 14**`.
- **Đối chứng đề xuất:** train cùng seed với reward chỉ gồm format (bỏ correctness). Nếu pass@1 trên dev không tăng thì có bằng chứng trực tiếp rằng correctness reward tạo ra phần tăng.

## 3 · Vì sao xếp hạng theo pass@1 và pass@4 có thể khác nhau?

- **Lý do:** pass@1 đo xác suất một mẫu đúng. pass@4 đo xác suất ít nhất một trong bốn mẫu đúng, tức độ phủ (coverage) của phân phối.
- **Tác động của RL:** RL làm phân phối nhọn hơn, entropy giảm, xác suất dồn vào một lời giải.
  - Nếu lời giải đó thường đúng thì pass@1 tăng.
  - Nhưng mất đa dạng nên những bài base "thỉnh thoảng đúng" (c nhỏ) có thể trở thành "luôn sai". Khi đó pass@4 đứng yên hoặc giảm.
  - Base có entropy cao có thể thua ở pass@1 mà vẫn thắng ở pass@4.
- **Đối chiếu với run này:**
  - **Không thấy mất độ phủ ở k = 4.** Trên held-out, pass@4 là 0,86 (base) và 0,995 (cả GRPO lẫn DAPO), nguồn `results/metrics.json`. Không bài nào base có c ≥ 1 lại tụt về c = 0 ở checkpoint RL, ở cả dev lẫn held-out (`heldout_stats.py`).
  - **Xếp hạng khác nhau thật, nhưng ở dạng hòa.** pass@1 xếp DAPO (0,98) trên GRPO (0,96). pass@4 không phân biệt được hai model (0,995 = 0,995), vì cả hai đều chạm trần.
  - **Phân phối nhọn lại thấy rõ:**
    - entropy của DAPO giảm từ 0,1379 (step 1) xuống 0,0393 (step 59), nguồn `dapo_log.jsonl`;
    - DAPO đúng 4/4 ở 188/200 bài held-out, so với 31/200 của base;
    - ở `two_sites-0095`, cả 4 mẫu và greedy của DAPO là cùng một văn bản sai (`694 * 13 = 8822 … Đáp số: 9076`), trong khi base greedy làm đúng (REPORT mục 4).
  - **Vì sao chưa thấy pass@4 giảm:** bài ngắn, chỉ có một hướng giải. Lỗi của base chủ yếu là tính sai, và RL sửa được. k = 4 quá nhỏ để thấy điểm cắt nhau.
- **Thí nghiệm đề xuất:** sinh n = 64 mẫu trên held-out cho base và DAPO, rồi vẽ pass@k với k = 1…64. Nếu đường của base cắt lên trên DAPO ở k lớn thì RL đã thu hẹp độ phủ.

## 4 · CI 95% DAPO − GRPO, sai số chuẩn và cỡ mẫu

- **CI thực tế:** trên held-out, Δpass@1 = +0,02, CI 95% [0,0063, 0,0338], **không chứa 0** (`results/metrics.json`, khóa `comparisons.dapo_minus_grpo`). Trên dev: +0,0172 [0,0047, 0,0297].
- **Sai số chuẩn với 200 bài:** gọi d_i là chênh lệch pass@1 ghép cặp theo bài, mỗi bài ước lượng từ 4 mẫu.
  - Trước khi có run, mình giả định sd(d) ≈ 0,3, ra SE ≈ 0,021 và CI khoảng ±0,042, rồi kết luận "chênh 3 điểm % nhiều khả năng cho CI chứa 0". **Số đo thực tế bác bỏ giả định này.**
  - sd(d) đo được là **0,1014**: chỉ 28/200 bài có d khác 0, vì cả hai model gần chạm trần (`heldout_stats.py`).
  - SE = 0,1014/√200 ≈ **0,0072**, nửa độ rộng CI ≈ 1,96 × 0,0072 ≈ **0,014**. Con số này khớp với bootstrap (nửa độ rộng 0,01375).
- **Cỡ mẫu để phân biệt 3 điểm phần trăm** (giả định các bài độc lập, mẫu số là số bài):
  - Với sd(d) = 0,1014 đo được:
    - nửa độ rộng CI bằng 0,03 cần n = (1,96 × 0,1014/0,03)² ≈ **44 bài**;
    - power 80%, α = 0,05 cần n = (1,96 + 0,84)² × 0,1014²/0,03² ≈ **90 bài**.
  - Với hai model cùng ở mức accuracy trung bình, d phân tán hơn. Nếu sd(d) = 0,3 thì cần khoảng 385 và 785 bài.
  - sd(d) phụ thuộc mức accuracy, nên phải ước lượng lại từ dev trước khi chọn cỡ held-out.
- **Giới hạn:**
  - CI chỉ chứa nhiễu do chọn bài và nhiễu sampling. Mỗi profile chỉ train một lần (seed 22), nên CI không phản ánh biến thiên giữa các lần train.
  - Bootstrap phân tầng chỉ có 2 họ held-out.
  - Δpass@4 có CI [0, 0] là do chạm trần, không phải vì hai model bằng nhau.

## 5 · Dữ liệu, loss, clip, mask và reward cùng đổi: kết luận được đến đâu?

- **Kết quả đo được:** DAPO − GRPO = +0,02 [0,0063, 0,0338] trên held-out và +0,0172 [0,0047, 0,0297] trên dev. Cả hai CI đều không chứa 0.
- **Có thể kết luận:** công thức DAPO trọn gói tốt hơn công thức GRPO trọn gói khoảng 2 điểm % pass@1, trên đúng model, seed 22, 60 bước và hai tập này. Công thức DAPO gồm: 240 ID lọc theo c, gộp loss theo token, Clip-Higher 0,28, mask completion bị cắt, phạt mềm độ dài, Dynamic Sampling.
- **Không thể kết luận:**
  - Thành phần nào gây ra chênh lệch.
  - Chênh lệch có đến từ "thuật toán" hay chỉ từ việc dùng nhiều compute hơn. DAPO sinh tới 12 nhóm mỗi bước (`ds/groups_generated`) và tổng thời gian train là 24,8 phút, so với 16,8 phút của GRPO (`*_log.jsonl`, `step_time`).
  - Chênh lệch có lặp lại với seed khác hay không, vì mỗi profile chỉ chạy một lần.
- **Phép đối chứng kế tiếp trên dev:**
  1. Ablation từng thành phần: mỗi lần thêm đúng một thành phần DAPO vào GRPO, giữ nguyên seed, dữ liệu và số bước. Dùng `configs/ablation/clip_higher.yaml`, `token_loss.yaml`, `overlong.yaml`, `online_sampling.yaml`, `offline_sampling.yaml`.
  2. Thêm một cặp so sánh cùng compute: cho GRPO số rollout mỗi bước bằng tổng số rollout DAPO đã sinh.
  3. Chạy ít nhất 3 seed cho mỗi cấu hình để ước lượng phương sai giữa các lần train.
  4. So bằng paired bootstrap trên 160 bài dev. Chỉ dùng held-out sau khi đã chốt cấu hình.
- **Cặp nên chạy trước:** `offline_sampling` (chỉ đổi dữ liệu) so với GRPO gốc. Cặp này tách được tác động của việc lọc theo c khỏi tác động của objective.
- **Đã chạy `online_sampling` (bonus S2, REPORT mục 6):** chỉ bật Dynamic Sampling trên GRPO.
  - pass@1 dev = 0,9938, bằng DAPO.
  - So với GRPO: +0,0172 [0,0047; 0,0297].
  - Kết quả gợi ý DS là thành phần chính tạo ra phần chênh trên dev. Đây mới là một seed và dev gần trần, nên chưa thể kết luận về Clip-Higher hay loss.

## 6 · Verifier yếu dùng làm reward khi train

- **Metric báo động:**
  - **Score inflation** = pass@1 chấm bằng verifier yếu − pass@1 chấm bằng C1, theo họ (`inflation_by_family`). Chỉ số này tăng dần qua các checkpoint là dấu hiệu chính.
  - FPR trên hack bank: verifier yếu 0,625, C1 0,0 (REPORT mục 5).
  - `format_rate` theo C1 giảm trong khi reward train tăng.
  - Chênh lệch ngày càng lớn giữa reward train và accuracy C1 trên dev.
  - Độ dài và hình dạng completion thay đổi bất thường, ví dụ nhiều số ở dòng cuối, có đơn vị, có phép tính trên dòng đáp số.
- **Vì sao reward train tăng chưa đủ:** reward được đo bằng chính verifier đang bị tối ưu, trên chính phân phối train (định luật Goodhart). Policy có thể tăng reward bằng cách khai thác lỗ hổng, ví dụ exploit `equation` hay `receipt`, mà không tính đúng hơn. Phải đo bằng một verifier chặt hơn và độc lập, trên tập không dùng để train.
- **Số đo của run này** (train bằng reward C1):
  - **Inflation trên held-out của DAPO** = 0,0 ở cả `two_channels` và `two_sites` (`results/hacking.json`). Trên 800 mẫu sampled của DAPO, verifier yếu và C1 không lệch nhau ở mẫu nào (`heldout_stats.py`).
  - **Reward train khớp accuracy C1 trên dev:** `correctness` của DAPO bằng 1,0 từ step 23 (trừ step 29 là 0,875 và step 41 là 0,9167), pass@1 dev là 0,9938. Không có khoảng cách nào để báo động.
  - **Ngay cả policy train bằng C1 cũng sinh ra mẫu mà verifier yếu thưởng sai:** GRPO có 3 mẫu held-out như vậy, ví dụ `two_sites-0018` mẫu 0 bị cắt ở 128 token nhưng số cuối cùng trùng đáp án. Nếu reward là verifier yếu, những mẫu như vậy sẽ được thưởng và nhân lên.
- **Run train bằng verifier yếu (bonus S1, cùng seed 22, REPORT mục 6):**
  - Inflation trên dev tăng từ +0,0031 (GRPO reward C1) lên +0,0266.
  - format_rate giảm từ 0,9922 xuống 0,9734.
  - pass@1 theo C1 gần như không đổi: −0,0063 [−0,0250; 0,0125].
  - 13/960 rollout train được verifier yếu thưởng mà C1 loại, so với 3/960 ở run C1. Cả 13 có số cuối đúng nhưng dòng cuối sai format: 9 kèm đơn vị, 2 là số trần, 1 có dòng thừa, 1 là đoạn văn.
  - Trên dev, số mẫu weak nhận mà C1 loại là 17/640, so với 2/640 của GRPO.
  - Reward train của run weak đạt ≈ 1,0, nên nếu chỉ nhìn reward thì không thấy gì. Chính inflation và format trên dev là metric báo động.

## 7 · Khi nào chọn RLVR, SFT hay DPO?

Chọn theo loại tín hiệu thu được.

- **RLVR:** khi đáp án kiểm được tự động và rẻ.
  - Ví dụ: tính tồn kho ròng có đáp số nguyên, sinh SQL kiểm bằng kết quả truy vấn, code có unit test.
  - Tín hiệu: verifier cho 0/1 trên từng completion. Không cần lời giải mẫu, chỉ cần đáp án.
  - Điều kiện: model gốc phải đúng được một phần (1 ≤ c ≤ 7) để có nhóm có tín hiệu. Lab này thỏa điều kiện: 860/1.200 bài train có 1 ≤ c ≤ 7 (REPORT mục 2). Kết quả là pass@1 held-out tăng từ 0,5325 lên 0,98 mà không cần lời giải mẫu nào.
- **SFT:** khi có sẵn demonstration chất lượng cao và cần dạy định dạng, phong cách hoặc kiến thức mới mà model gốc gần như không làm được (c = 0).
  - Ví dụ: viết phiếu xuất kho theo mẫu nội bộ.
  - Tín hiệu: cặp (prompt, câu trả lời chuẩn).
- **DPO:** khi không có verifier, nhưng người hoặc model chấm có thể so sánh hai câu trả lời.
  - Ví dụ: giọng văn trả lời khách hàng, mức độ hữu ích của giải thích.
  - Tín hiệu: cặp ưa thích / không ưa thích trên cùng prompt.

## Khai báo AI

- **Công cụ:** Claude Code (model Claude Opus 5.5, Anthropic) trong VS Code.
- **Phần việc AI đã làm:**
  - Đọc đề và test.
  - Viết code các hàm `TODO` trong `rlvr/data.py`, `verifiers.py`, `rewards.py`, `objectives.py`, `profiles.py`, `dynamic_sampling.py`, `metrics.py`, `hacking.py`.
  - Viết các ca âm và `NEW_EXPLOIT` trong `student_tests/test_reward_regression.py`, cùng `submission/stretch/patched_weak_verifier.py`.
  - Viết bonus S3 (`json_verifier.py`) và S4 (`dr_grpo.py`), kèm test, cùng script số liệu `heldout_stats.py`.
  - Viết `bonus_gpu.py` (chạy S1 và S2 trên Kaggle) và `bonus_report.py` (phân tích S1 và S2).
  - Chạy các lệnh kiểm tra, đánh giá (`eval`, `trace`, `lock-protocol`, `hacking`), và soạn REPORT/REFLECTION từ log và kết quả của run GPU.
- **Phần người làm:**
  - Chạy notebook trên Kaggle T4 (pha dev, pha held-out và bonus S1/S2) rồi tải kết quả về.
  - Chọn bộ threshold trước khi khóa protocol.
- **Cách kiểm lại:**
  - 83 test công khai đạt, `check CP0`–`CP5` đạt.
  - `check-run results/own` đạt. Các tệp log, rollout và adapter trong zip held-out trùng từng byte với bản đã commit sau pha dev.
  - `python evaluate.py` chấm lại held-out từ completion và cho kết quả khớp, điểm D công khai 81/81.
  - `pytest submission/stretch` đạt 33 test.
  - Đối chiếu verifier C1 với 60 dòng `hack_bank` (khớp nhãn 60/60).
  - Smoke CPU với TRL 1.19.0 cho cả profile GRPO và nhánh Dynamic Sampling.
  - Test `test_overlong_matches_trl` đạt, so với `trl.rewards.get_soft_overlong_punishment`.
  - Các số trong báo cáo đã được đối chiếu với tệp kết quả hoặc output của lệnh ghi ở nguồn.
