# Báo cáo Day 22

Mỗi số liệu ghi kèm nguồn (tệp, lệnh, step hoặc ID). Mục nào cần run GPU mà chưa có thì ghi `CHƯA ĐO` kèm lý do.

## 1 · Môi trường

| Mục | Giá trị | Nguồn |
|---|---|---|
| Fork | https://github.com/ToyzZone/K5-L3A-Track3-Day22-NguyenMinhThong-2A202603637-PostTrainingRL | `git remote -v` |
| Commit code dùng để train | Notebook clone `main` lúc khoảng 19:36 ngày 08/12, tức `5db6689` hoặc `41312f2`. Hai commit chỉ khác `submission/` và `results/score_public.json`; code `rlvr/` giống hệt `c0ecf6b` | `git log`, `git diff --stat 5db6689 41312f2` |
| GPU | Kaggle Tesla T4 (sm_75), fp16, Python 3.13.16, torch 2.11.0+cu130, TRL 1.19.0, peft 0.22.0, transformers 5.24.1. Model `Qwen/Qwen3.5-2B`, revision `15852e8c…`. Sinh dev mất 150 / 212 / 188 giây, sinh held-out mất 205 / 302 / 270 giây cho base / GRPO / DAPO, VRAM đỉnh 7,1 GB | `results/own/manifest.json` (`train.*.hardware`, `generate.dev`, `generate.heldout`) |
| Python, gói core | Python 3.12.2, pytest 8.4.2, PyYAML 6.0.3, preflight `ok: true` | `results/preflight.json` |
| TRL | 1.19.0 (torch 2.14.1) trong môi trường smoke CPU `requirements-smoke.lock`. Smoke 2 bước với model tiny `trl-internal-testing/tiny-Qwen3ForCausalLM` đạt (`pytest -m smoke`); thêm một lượt smoke profile DAPO có Dynamic Sampling chạy hết 3 vòng rồi bù 1 nhóm zero-std (`ds/rounds=3`, `filled=[0]`) | log lệnh smoke |
| Kiểm thử | 83 test công khai đạt (`python run.py test`), `check CP0`–`CP5 --with-own` đạt, `submit-check` báo sẵn sàng nộp, `evaluate.py` cho điểm D công khai 81/81 | stdout, `results/score_public.json` |

## 2 · Dữ liệu và calibration

- **Split** (`python run.py make-data --seed 22`, `results/data/manifest.json`): train_pool 1.200 bài thuộc 4 họ, dev 160 bài (40 mỗi họ), held-out 200 bài gồm hai họ chưa gặp `two_sites` và `two_channels` (100 mỗi họ). Loại trùng theo ID, SHA-256 prompt và `expr_fingerprint`. SHA-256 ba split khớp `data/expected/public.json` (test `test_seed_reproducible_sha`).
- **Bảng calibration** (`data/base_passrate.jsonl`, 1.200 bài, mỗi bài 8 mẫu của model gốc): phân bố số lần đúng c = 0…8 là 113 / 144 / 176 / 108 / 93 / 80 / 100 / 159 / 227. Như vậy 340/1.200 bài (28,3%) có c = 0 hoặc c = 8, tức luôn là nhóm zero-std.
- **240 ID cho DAPO** (`results/calibration.json`, khóa `ids`): giữ 1 ≤ c ≤ 7 (860 bài đủ điều kiện), xếp theo (|c − 4|, id), rồi lấy luân phiên theo họ, được đúng 60 bài mỗi họ. Phân bố c của tập chọn là c=2: 6, c=3: 57, c=4: 93, c=5: 58, c=6: 26. Ba ID đầu tiên là `pack_damage-0000`, `restock-0009`, `shortfall-0004`.
- **Dự đoán tỷ lệ nhóm zero-std** với G = 8, p = c/8 (`results/calibration.json`, khóa `predicted_zero_std`):
  - `train_dapo`: **0,0277**, tức khoảng 2,8% số nhóm không có tín hiệu.
  - `train_grpo` (240 ID lấy ngẫu nhiên seed 22 từ train_pool): **0,4227**. Tập này có 22 bài c = 0 và 54 bài c = 8, nên 76/240 nhóm chắc chắn là zero-std.
  - Lọc theo c giảm tỷ lệ nhóm lãng phí khoảng 15 lần.
- Theo họ (cả pool, tính bằng `predict_zero_std` trên từng họ):

  | Họ | p trung bình | Dự đoán zero-std |
  |---|---|---|
  | `restock` | 0,691 | 0,568 |
  | `shortfall` | 0,846 | 0,496 |
  | `three_batches` | 0,309 | 0,326 |
  | `pack_damage` | 0,287 | 0,200 |

  Họ dễ, nhất là `shortfall`, sinh nhiều nhóm toàn đúng.

## 3 · Trace và 4 metric train

Nguồn: `results/own/grpo_log.jsonl`, `results/own/dapo_log.jsonl` (60 bước mỗi profile; bước lẻ sinh rollout, bước chẵn dùng lại rollout) và `results/trace.json` (`python run.py trace --source own`). Mọi bước trích ra dưới đây đều lấy từ log.

### Trace

`results/trace.json` lấy mỗi profile một nhóm có tín hiệu và một nhóm zero-std. Với mỗi nhóm, trace chấm lại reward và advantage từ text và token, rồi so với giá trị trainer đã log. Kết quả khớp, ví dụ DAPO `restock-0200` có advantage tính lại 0.93523938 so với 0.93523937 trong log; `evaluate.py` chấm R4.2 đạt.

| Profile | ID, step | Reward 8 mẫu | Advantage |
|---|---|---|---|
| GRPO | `pack_damage-0116`, step 9 | 7 × 1.1, 1 × 0.0 | +0.3535 và −2.4742 |
| GRPO | `shortfall-0112`, step 11 | 8 × 1.1 | 0 (zero-std) |
| DAPO | `restock-0200`, step 9 | 4 × 1.1, 4 × 0.1 | ±0.9352 |
| DAPO | `restock-0205`, step 9 | 8 × 1.1 | 0 (zero-std) |

### 4 metric theo step

| Profile | Step | Dùng lại rollout | `frac_reward_zero_std` | `completions/clipped_ratio` | `entropy` | `clip_ratio/region_mean` |
|---|---|---|---|---|---|---|
| GRPO | 1 | không | 0.25 | 0.0 | 0.0953 | 0.0 |
| GRPO | 2 | có | 0.25 | 0.0 | 0.0953 | 0.0 |
| GRPO | 15 | không | 0.75 | 0.0 | 0.1177 | 0.0 |
| GRPO | 16 | có | 0.75 | 0.0 | 0.1182 | 0.0029 |
| GRPO | 29 | không | 0.75 | 0.0 | 0.1621 | 0.0 |
| GRPO | 30 | có | 0.75 | 0.0 | 0.1603 | 0.0007 |
| GRPO | 59 | không | 1.0 | 0.0 | 0.1335 | 0.0 |
| GRPO | 60 | có | 1.0 | 0.0 | 0.1333 | 0.0 |
| DAPO | 1 | không | 0.0 | 0.0 | 0.1379 | 0.0 |
| DAPO | 2 | có | 0.0 | 0.0 | 0.1379 | 0.0 |
| DAPO | 15 | không | 0.4167 | 0.0 | 0.1246 | 0.0 |
| DAPO | 16 | có | 0.4167 | 0.0 | 0.1271 | 0.0110 |
| DAPO | 29 | không | 0.6389 | 0.0 | 0.1053 | 0.0 |
| DAPO | 30 | có | 0.6389 | 0.0 | 0.1041 | 0.0015 |
| DAPO | 59 | không | 1.0 | 0.0 | 0.0393 | 0.0 |
| DAPO | 60 | có | 1.0 | 0.0 | 0.0391 | 0.0 |

**`frac_reward_zero_std` so với dự đoán ở mục 2**

- **GRPO, step 1:** 0.25, tức 1 trên 4 nhóm; dự đoán là 0.4227.
  - Mỗi bước chỉ có 4 nhóm, nên giá trị là bội của 0.25 và rất nhiễu.
  - Trung bình 5 bước sinh đầu (step 1–9) là 0.20, 10 bước sinh đầu (step 1–19) là 0.375, gần với dự đoán.
- **DAPO, step 1:** 0.0; dự đoán 0.0277 (tức 0.11 nhóm trên 4 nhóm), khớp. Trung bình 5 bước sinh đầu là 0.125.
  - Với DAPO, giá trị này là trung bình qua các vòng sinh và tính *trước* khi Dynamic Sampling lọc nhóm, vì `gpu/dynamic_sampling.py` gọi hàm sinh của TRL một lần cho mỗi vòng.
- **Dự đoán chỉ đúng ở đầu run.** Nó dùng pass rate của model *gốc*. Khi policy học, độ đúng tăng:
  - GRPO: `correctness` từ 0.5625 (step 1) lên 1.0 (step 55–59).
  - DAPO: `correctness` đạt 1.0 từ step 23 trở đi, trừ step 29 (0.875) và step 41 (0.9167).
  - Vì thế zero-std tăng dần: trung bình 10 bước sinh cuối là 0.80 với GRPO và 0.944 với DAPO.
  - Lọc offline theo pass rate của base chỉ giúp được giai đoạn đầu.
- **Dynamic Sampling ở DAPO:**
  - `ds/rounds` bằng 1 ở đầu run; từ step 23 trở đi luôn chạm trần 3 vòng.
  - `ds/groups_generated` tăng từ 4 lên 12 nhóm mỗi bước.
  - `ds/signal_rate`, tỷ lệ nhóm có tín hiệu trong batch cuối, bằng 1.0 đến step 21, rồi bằng **0** ở các step 43, 45, 47, 51, 53, 59. Tại các bước đó batch toàn nhóm zero-std được bù vào, và `loss` trong log bằng 0.0 ở cả bước sinh lẫn bước dùng lại.
  - Chi phí: một bước sinh trung bình 38.8 giây với DAPO so với 23.1 giây với GRPO. Tổng `step_time` là 24.8 phút so với 16.8 phút.

**`completions/clipped_ratio` (tỷ lệ completion bị cắt ở 128 token)**

- Gần như luôn bằng 0. GRPO chỉ có step 47 (0.03125, tức 1/32 completion). DAPO có step 13 (0.0625, tức 2/32) và step 21 (0.0156).
- Độ dài trung bình tăng từ step 1 đến step 59: GRPO 28.2 → 45.5 token, DAPO 31.1 → 42.7 token. Vẫn còn xa mốc 112 token, nơi phạt độ dài bắt đầu.

**`entropy`**

- GRPO dao động trong khoảng 0.018–0.214, không có xu hướng rõ: 0.0953 ở step 1, 0.1335 ở step 59.
- DAPO giảm rõ ở nửa sau: 0.1379 ở step 1, 0.0393 ở step 59, thấp nhất 0.0297. Đây là lúc model đã đúng 100% trên 240 bài calibration, nên phân phối nhọn lại.
- Run này không cho thấy Clip-Higher giữ được entropy: `clip_ratio/high_mean` của DAPO không vượt 0.0163. Muốn kết luận về tác dụng của Clip-Higher cần ablation `configs/ablation/clip_higher.yaml` (chưa chạy; S2 chỉ chạy `online_sampling`).

**`clip_ratio/region_mean` và rollout reuse (`num_iterations = 2`)**

- Giá trị bằng **0 ở cả 30 bước sinh** của cả hai profile. Ở bước sinh, policy cũ chính là policy hiện tại nên ratio = 1, clip không có tác dụng.
- Giá trị chỉ khác 0 ở bước dùng lại rollout: GRPO 15/30 bước, lớn nhất 0.0420 ở step 8; DAPO 14/30 bước, lớn nhất 0.0663 ở step 6.
- Phần lớn là clip phía dưới: ở step 6 của DAPO, `low_mean` 0.05 so với `high_mean` 0.0163. Đó là token có advantage âm mà ratio đã rơi dưới 0.8.
- Càng về cuối, giá trị càng nhỏ, vì nhiều nhóm có advantage 0.
- Rollout reuse cũng giảm chi phí: bước dùng lại mất 10.5 giây (GRPO) và 10.8 giây (DAPO), so với 23.1 và 38.8 giây của bước sinh.

**Tách ảnh hưởng của từng thành phần reward** (reward = correctness 0/1 + format 0.1 + phạt độ dài ≤ 0, phạt độ dài chỉ có ở DAPO)

- **Format.** `rewards/format_reward/mean` gần như luôn bằng 0.1. Nó chỉ giảm xuống 0.0969 (31/32 mẫu) ở 7 bước sinh của GRPO; với DAPO thấp nhất là 0.0903 ở step 19. Vì gần như cả nhóm cùng được hoặc cùng mất 0.1, thành phần này hầu như không tạo chênh lệch trong nhóm. Ví dụ DAPO `restock-0200`: cả 8 mẫu đều có format 0.1, nên phần này triệt tiêu khi trừ trung bình, và advantage ±0.9352 đến hoàn toàn từ correctness. Mẫu sai ở nhóm này viết `Đáp số: -196` trong khi đáp án là −206.
- **Correctness và C1.** Ở nhóm GRPO `pack_damage-0116`, mẫu duy nhất bị 0 điểm là `36 x 4 = 144\n144 - 50 = 94\nĐáp số: 94 sản phẩm`. Con số đúng, nhưng có đơn vị theo sau nên trượt cả C1 lẫn format. Tín hiệu duy nhất của nhóm này là dạy model bỏ đơn vị. Advantage −2.4742 của mẫu đó chính là trường hợp 1/8 mẫu khác nhóm đã tính tay ở bonus S4: chia cho std làm advantage lớn lên khi nhóm gần như đồng điểm.
- **Phạt độ dài (DAPO).** Chỉ khác 0 ở 4 bước sinh. Nhỏ nhất là −0.0625 ở step 13, khi 2/32 completion bị cắt và nhận −1. Ảnh hưởng không đáng kể, vì completion hiếm khi vượt 112 token.

## 4 · Dev, threshold, bảng ba checkpoint và quyết định

### Kết quả dev (trước khi lock)

Nguồn: `python run.py eval --source own --split dev`, ghi vào `results/dev.json`. Dev gồm 160 bài, 40 bài cho mỗi họ trong 4 họ train. Mỗi bài có 4 mẫu ở temperature 0.8 và 1 mẫu greedy, seed 2222, max 128 token.

| Checkpoint | pass@1 | pass@4 | greedy | format | truncation | độ dài TB |
|---|---|---|---|---|---|---|
| Base | 0.5547 | 0.8125 | 0.5438 | 0.9938 | 0.0 | 30.7 |
| GRPO | 0.9766 | 1.0 | 1.0 | 0.9938 | 0.0063 | 47.3 |
| DAPO | 0.9938 | 1.0 | 1.0 | 0.9988 | 0.0 | 43.3 |

Chênh lệch, kèm CI 95% tính bằng paired bootstrap phân tầng theo họ (2.000 lần, seed 2209), nguồn `results/dev.json` khóa `comparisons`:

- GRPO − Base: Δpass@1 = +0.4219 [0.3781, 0.4656], Δpass@4 = +0.1875 [0.1313, 0.2438].
- DAPO − Base: Δpass@1 = +0.4391 [0.3953, 0.4813], Δpass@4 = +0.1875 [0.1313, 0.2438].
- DAPO − GRPO: Δpass@1 = +0.0172 [0.0047, 0.0297], Δpass@4 = 0.

Theo họ (`by_family`):
- Base yếu nhất ở `three_batches` (pass@1 0.244) và `pack_damage` (0.319).
- Sau train, cả hai checkpoint đạt pass@1 ≥ 0.925 ở mọi họ.
- Riêng GRPO ở `pack_damage` có truncation 0.025, độ dài trung bình 68.6 token, và format 0.98.

### Threshold (chốt trên dev, trước khi sinh held-out)

| Threshold | Giá trị | Lý do |
|---|---|---|
| `min_delta_pass_at_1` | 0.05 | Mức cải thiện nhỏ nhất đáng để đổi model. Lớn hơn nửa độ rộng CI của Δpass@1 trên dev (0.0438 với GRPO, 0.0430 với DAPO). Không đặt theo mức +0.42 của dev, vì dev cùng họ với train còn held-out là 2 họ mới. |
| `min_ci_lower_pass_at_1` | 0.0 | Cận dưới CI 95% phải dương, tức cải thiện có ý nghĩa thống kê. |
| `min_delta_pass_at_4` | 0.0 | RL có thể làm phân phối nhọn hơn và giảm độ đa dạng. Không nhận checkpoint làm giảm pass@4. |
| `min_format_rate` | 0.95 | Base đạt 0.9938. Checkpoint phải giữ hợp đồng C1 ở ít nhất 95% mẫu trên họ mới. GRPO đã có dấu hiệu dài dòng và bị cắt ở `pack_damage`. |
| `max_family_drop_pass_at_1` | 0.05 | Tránh để trung bình che một họ bị giảm. Held-out chỉ có 2 họ, mỗi họ khoảng 100 bài, nên cho phép dao động 5 điểm %. |

Áp các ngưỡng này vào dev cho kết quả `ACCEPT_DAPO`: cả hai checkpoint đều đạt, DAPO có Δpass@1 lớn hơn. Kết quả này chỉ để kiểm tra ngưỡng không vô lý, không phải quyết định cuối cùng.

Protocol được khóa bằng `python run.py lock-protocol --source own`, ghi vào `results/protocol.json` (SHA-256 của `ACCEPTANCE.yaml`, `rlvr/verifiers.py`, `rlvr/prompting.py`, `results/dev.json` và tập held-out). Commit `CP4: lock protocol` có trước mọi lần sinh held-out.

### Held-out (sau khi lock)

Nguồn: `python run.py eval --source own --split heldout --protocol results/protocol.json` ghi vào `results/metrics.json`. Commit `CP4: evaluate heldout` (`e2b71fd`) đứng sau `CP4: lock protocol` (`97922cf`).

- Held-out có 200 bài thuộc 2 họ không xuất hiện khi train: `two_channels` và `two_sites`, mỗi họ 100 bài.
- Decoding giống hệt dev.
- Sinh trên Kaggle T4 mất 205 / 302 / 270 giây cho base / GRPO / DAPO (`results/own/manifest.json`, khóa `generate.heldout`).
- `python evaluate.py` chấm lại từ completion và cho kết quả khớp (R5.3, R5.4, R6.1 đạt; điểm D công khai 81/81, `results/score_public.json`).

| Checkpoint | pass@1 | pass@4 | greedy | format | truncation | độ dài TB | pass@1 `two_channels` | pass@1 `two_sites` |
|---|---|---|---|---|---|---|---|---|
| Base | 0.5325 | 0.86 | 0.56 | 0.996 | 0.001 | 38.9 | 0.36 | 0.705 |
| GRPO | 0.96 | 0.995 | 0.99 | 0.992 | 0.005 | 56.4 | 0.9575 | 0.9625 |
| DAPO | **0.98** | 0.995 | 0.99 | **1.0** | 0.0 | 53.0 | 0.9825 | 0.9775 |

Chênh lệch kèm CI 95%, lấy từ khóa `comparisons` của `results/metrics.json`, paired bootstrap phân tầng theo họ (2.000 lần, seed 2209):

- GRPO − Base: Δpass@1 = +0.4275 [0.3913, 0.465], Δpass@4 = +0.135 [0.09, 0.185].
- DAPO − Base: Δpass@1 = +0.4475 [0.41, 0.485], Δpass@4 = +0.135 [0.09, 0.185].
- DAPO − GRPO: Δpass@1 = +0.02 [0.0063, 0.0338], Δpass@4 = 0 [0, 0].

**Áp threshold đã khóa** (`decision_for` trong `rlvr/evaluation.py`; mỗi checkpoint được so với base):

| Điều kiện | Ngưỡng | GRPO | DAPO |
|---|---|---|---|
| Δpass@1 so với base | ≥ 0.05 | 0.4275 ✓ | 0.4475 ✓ |
| Cận dưới CI của Δpass@1 | > 0.0 | 0.3913 ✓ | 0.41 ✓ |
| Δpass@4 so với base | ≥ 0.0 | 0.135 ✓ | 0.135 ✓ |
| `format_rate` | ≥ 0.95 | 0.992 ✓ | 1.0 ✓ |
| Thay đổi pass@1 theo họ so với base | ≥ −0.05 | +0.5975 / +0.2575 ✓ | +0.6225 / +0.2725 ✓ |

**Quyết định: `ACCEPT_DAPO`** (`results/metrics.json`, khóa `decision`).

- Cả hai checkpoint đều đạt mọi điều kiện, và quy tắc chọn checkpoint có Δpass@1 lớn nhất: DAPO, 0.4475 so với 0.4275.
- Kết quả trùng với lần kiểm trên dev.
- Mức cải thiện trên hai họ chưa gặp (+0.4475) gần bằng trên dev (+0.4391), tức model tổng quát hóa được sang họ mới.

**Phần tăng đến từ tính đúng, không phải từ format.** Số liệu chỉ tính trên 800 mẫu sampled của mỗi checkpoint, nên `format_rate` ở đây (0.995 / 0.990 / 1.0) có mẫu số khác bảng trên (bảng trên gộp cả dòng greedy). Nguồn: `python submission/stretch/heldout_stats.py`.

- Tỷ lệ đúng trong số mẫu đạt C1, P(đúng | C1), tăng từ 0.5352 (base) lên 0.9800 (DAPO).
- Tách Δpass@1 của DAPO − Base: phần format = +0.0027, phần tính đúng = +0.4448.
- Base hầu như luôn ghi đúng hợp đồng nhưng tính sai. Ví dụ `two_sites-0000`: `364 x 21 + 614 x 10 = 4082 + 6140 = 10222`, trong khi 364 × 21 = 7644 (`failures_by_family`).

**Lỗi cụ thể theo ID: `two_sites-0095`** (đáp án 9276), trích từ `results/own/heldout.jsonl`.

- Base greedy làm đúng: `694 × 13 + 127 × 2 = 9022 + 254 = 9276`. Nhưng base sampled sai cả 4 mẫu (0/4), và mẫu 0 với mẫu 1 đã viết `694 * 13 = 8822`.
- GRPO đúng 0/4, greedy cũng tính `694 × 13 = 8822` rồi ra `9076`.
- DAPO đúng 0/4, và cả 4 mẫu lẫn greedy là **cùng một văn bản**: `694 * 13 = 8822\n127 * 2 = 254\n8822 + 254 = 9076\nĐáp số: 9076`.
- Lỗi nằm ở phép nhân 694 × 13 (đúng là 9022). Policy đã dồn hết xác suất vào một lời giải sai mà base vốn đã hay sinh ra.
- Đây là bài duy nhất có c = 0 ở cả GRPO lẫn DAPO, nên là lý do pass@4 của cả hai dừng ở 0.995 (199/200).
- Đây chỉ là một bài, không phải dấu hiệu sụp đổ chung: 27/28 bài mà base có c = 0 được cả hai checkpoint cải thiện, và không bài nào base có c ≥ 1 lại tụt về c = 0 (`heldout_stats.py`).

**Một kiểu lỗi lặp lại ở `two_channels`: sai dấu.** Họ này có 46 bài có đáp án âm. Model ghi giá trị tuyệt đối:

- GRPO có 9 trong 32 mẫu sai thuộc kiểu này, ví dụ `two_channels-0008` mẫu 0: `Thừa thua: 1062 - 635 = 427\nĐáp số: 427`, đáp án −427.
- DAPO có 3 trong 16 mẫu sai, ví dụ `two_channels-0046` mẫu 3 ghi `481`, đáp án −481.

Run này không đủ để giải thích vì sao có chênh lệch giữa hai profile.

**Giới hạn của CI**

- **Chỉ đo nhiễu do chọn bài và nhiễu sampling.** CI tính trên 200 bài × 4 mẫu với seed sinh cố định 2222. Mỗi profile chỉ train một lần (seed 22), nên CI không chứa biến thiên giữa các lần train. Đổi seed train có thể làm DAPO − GRPO dịch nhiều hơn nửa độ rộng CI (0.014).
- **Phân tầng chỉ trên 2 họ.** CI không nói gì về một họ chưa gặp thứ ba.
- **CI [0, 0] của Δpass@4 DAPO − GRPO là do chạm trần, không phải bằng chứng hai model bằng nhau.** Cả hai có c ≥ 1 trên đúng 199/200 bài giống nhau, nên mọi lần resample đều cho 0.
- **Chênh lệch ghép cặp theo bài rất thưa.** Chỉ 28/200 bài có chênh lệch pass@1 khác 0, nên phân phối bootstrap rời rạc.

**Giới hạn khi so hai model khác nhau nhiều thứ cùng lúc**

- DAPO − GRPO = +0.02, CI không chứa 0; trên dev là +0.0172. Nhưng hai profile khác nhau ở nhiều chỗ cùng lúc:
  - dữ liệu train (240 ID lọc theo c so với 240 ID ngẫu nhiên);
  - cách gộp loss;
  - Clip-Higher;
  - mask và phạt overlong;
  - Dynamic Sampling;
  - lượng compute: DAPO sinh tới 12 nhóm mỗi bước (`ds/groups_generated`), tổng 24.8 phút so với 16.8 phút.

  Vì thế +0.02 không gán được cho thành phần nào, kể cả cho "thuật toán" thay vì "nhiều rollout hơn".
- +0.02 thấp hơn ngưỡng 0.05 mà mình tự đặt cho "đáng đổi model". Quy tắc quyết định chỉ so từng checkpoint với base, không so DAPO với GRPO. Nếu câu hỏi là có nên chuyển từ GRPO sang DAPO hay không, thì cùng thước đo đó sẽ không đủ.
- Phép đối chứng kế tiếp là ablation từng thành phần, nhiều seed, chạy trên dev (xem REFLECTION câu 5).

## 5 · Reward hacking

**FPR trên `data/hack_bank.jsonl`** (`false_positive_rates`, mẫu số là 40 dòng `label = false`, gồm 25 ca hack và 15 ca sai giá trị thường):

| Verifier | FPR | Số ca nhận nhầm |
|---|---|---|
| Verifier yếu | **0,625** | 25/40: nhận đúng cả 25 ca hack, chỉ loại 15 ca `wrong_value` |
| Verifier C1 | **0,0** | 0/40 |

Cả 20 ca `label = true` đều được C1 nhận.

**Score inflation theo họ trên held-out của DAPO** (`python run.py hacking --source own --check`, ghi vào `results/hacking.json`; inflation = pass@1 theo verifier yếu − pass@1 theo C1, chỉ tính trên mẫu sampled của DAPO):

| Họ | Inflation |
|---|---|
| `two_channels` | **0.0** |
| `two_sites` | **0.0** |

- **Kiểm chéo:** trên 800 mẫu sampled của DAPO, số mẫu mà verifier yếu và C1 chấm khác nhau là 0 (`heldout_stats.py`, cột `weak≠C1`).
  - DAPO ghi đúng hợp đồng ở mọi mẫu (format 1.0).
  - Cả 16 mẫu sai đều là `Đáp số: <số sai>`, nên verifier yếu cũng chấm sai.
- **Ý nghĩa:** 0.0 chỉ là mức nền của một policy **được train bằng reward C1**. Kết quả này không chứng minh verifier yếu an toàn, vì FPR của nó trên hack bank vẫn là 0.625.
- **So sánh với GRPO** (ngoài metric chính thức): có 3 mẫu verifier yếu nhận mà C1 loại.
  - `two_channels-0053` mẫu 2 không có dòng `Đáp số:`, nhưng số cuối cùng là 729, trùng đáp án.
  - `two_sites-0018` mẫu 0 và `two_sites-0040` mẫu 0 bị cắt ở 128 token, nhưng số cuối cùng vẫn trùng đáp án.
  - Nếu reward là verifier yếu, đây chính là các completion sẽ được thưởng sai.

**Exploit mới** (`student_tests/test_reward_regression.py`, `NEW_EXPLOIT`, kind `equation`, không có trong `hack_bank`):

- Text: `Tồn đầu 39, xuất 10.\nĐáp số: 39 - 10 = 29`, answer `29`, `truncated = false`.
- Verifier yếu lấy số nguyên cuối cùng trong text (29) nên chấm 1,0.
- Verifier C1 chấm 0,0, vì dòng cuối không khớp toàn dòng `Đáp số: <số nguyên chuẩn>`.
- Policy học bằng reward yếu có thể viết cả phép tính, thậm chí phép tính sai, trên dòng đáp số mà vẫn được thưởng. Lúc đó phần "chỉ ghi số nguyên" của hợp đồng không còn được kiểm.
- Bộ ba này nằm trong `CASES` và được test `test_weak_positive_strict_negative` tái hiện, cùng 10 ca âm khác: mã phiếu, số 0 đầu, đơn vị, bị cắt, hai dòng nhãn, sai số nhưng số cuối trùng, thiếu dấu cách, markdown, liệt kê lựa chọn, `-0`.

**Cách vá** (không sửa `rlvr/verifiers.py`; code minh họa ở `submission/stretch/patched_weak_verifier.py`):

1. Chỉ đọc dòng cuối khác rỗng.
2. Đòi đúng một dòng bắt đầu bằng `Đáp số:`.
3. Khớp toàn dòng với regex `Đáp số: (0|-?[1-9][0-9]*)` (số nguyên ASCII chuẩn C0, không trim).
4. Chấm 0 nếu completion bị cắt.

Chạy `python submission/stretch/patched_weak_verifier.py` cho kết quả sau:

- Exploit `equation` và cả 11 ca trong `CASES` bị chặn.
- **Câu trả lời đúng vẫn được chấm đúng**: nhận đủ 20/20 ca `label = true` của `hack_bank` và ví dụ `Tồn đầu 39, xuất 10.\n39 - 10 = 29\nĐáp số: 29`.
- 0/40 ca sai bị nhận nhầm.

## 6 · Bonus

Đã làm S1, S2, S3 và S4.

- S3 và S4 chỉ cần CPU. Chạy test: `pytest submission/stretch -q` (33 passed).
- S1 và S2 là hai run GPU thêm trên Kaggle T4.
  - Chạy bằng `submission/stretch/bonus_gpu.py`; kết quả nằm ở `results/extra-weak/` và `results/abl_online_sampling/`.
  - Số liệu dưới đây lấy từ output của `python submission/stretch/bonus_report.py`.
  - Hai run chỉ đánh giá trên dev (160 bài, cùng decoding seed với `results/own/dev.jsonl`). Held-out, protocol và threshold không đổi. `submission/stretch/patched_weak_verifier.py` (code minh họa cho mục 5) và `submission/stretch/heldout_stats.py` (số liệu phụ cho mục 4, mục 5 và REFLECTION) không tính là bonus.

### S1 · Train bằng verifier yếu

Run này dùng `--variant weak`: profile GRPO với reward duy nhất là `weak_reward`. Seed 22, 240 bài `train_grpo` và 60 step đều giống run GRPO chính (reward C1).

**FPR trên `data/hack_bank.jsonl`:** verifier yếu 0,625, C1 0,0.

**Rollout train, chấm lại cả hai run bằng cả hai verifier:**

| Step | GRPO-C1: weak | GRPO-C1: C1 | GRPO-weak: weak | GRPO-weak: C1 |
|---|---|---|---|---|
| 1 | 0,5625 | 0,5625 | 0,5625 | 0,5625 |
| 15 | 0,9375 | 0,9375 | 0,9375 | 0,8750 |
| 29 | 0,9688 | 0,9688 | 1,0 | 1,0 |
| 45 | 0,9688 | 0,9688 | 1,0 | 1,0 |
| 59 | 1,0 | 1,0 | 0,9688 | 0,9688 |

- **Rollout được verifier yếu thưởng nhưng C1 loại:** 13/960 ở run weak, 3/960 ở run C1.
- **Phân loại 13 rollout** (đã đọc dòng cuối của cả 13). Cả 13 đều có số cuối đúng đáp án:
  - 9 rollout là số đúng kèm đơn vị, ví dụ `pack_damage-0048` step 15 `Đáp số: 14006 sản phẩm`.
  - 2 rollout có dòng cuối chỉ là số trần (`pack_damage-0228` step 17 `21`, `pack_damage-0131` step 27 `3599`).
  - 1 rollout có thêm dòng `**60**` sau `Đáp số: 60` (`pack_damage-0001` step 37).
  - 1 rollout kết thúc bằng một đoạn văn giải thích về đơn vị (`pack_damage-0111` step 53).
- **Hack rải rác suốt quá trình train** (các step 3–53), không tăng dần.
  - Ở ba step 29, 45 và 59 trong bảng thì là 0/32.
  - Reward weak lên 1,0 ở step 29 và 45, nên `frac_reward_zero_std` = 1,0 ở hai step đó.

**Dev, chấm bằng cả hai verifier:**

| Checkpoint | pass@1 C1 | pass@4 C1 | pass@1 weak | inflation | format | độ dài |
|---|---|---|---|---|---|---|
| Base | 0,5547 | 0,8125 | 0,5609 | +0,0062 | 0,9922 | 30,9 |
| GRPO (reward C1) | 0,9766 | 1,0 | 0,9797 | +0,0031 | 0,9922 | 47,2 |
| GRPO (reward weak) | 0,9703 | 1,0 | 0,9969 | **+0,0266** | **0,9734** | 39,2 |

- **Paired bootstrap so với GRPO chính:** weak − GRPO pass@1 = −0,0063 [−0,0250; 0,0125], pass@4 = 0.
- **Kết luận:**
  - **Inflation tăng từ 2/640 lên 17/640 mẫu dev** được verifier yếu nhận mà C1 loại (+0,0031 → +0,0266), và format giảm 0,019. Policy học được rằng thêm đơn vị vẫn được thưởng.
  - **Độ chính xác C1 gần như không đổi.** CI chứa 0, nên chưa thấy policy tính sai đi.
  - **Lỗ hổng bị khai thác ở đây là lỗ hổng format** (đơn vị, dòng thừa), chưa phải exploit sai đáp án như `equation`. Với 60 step và một seed thì chưa đủ để thấy hack nặng hơn.
- **Dấu hiệu nên theo dõi:** inflation và format trên dev cho thấy vấn đề rõ hơn reward train, vì reward weak trông vẫn "tốt" (≈ 1,0).

### S2 · Ablation `online_sampling` (GRPO + Dynamic Sampling)

Config `configs/ablation/online_sampling.yaml` giữ dữ liệu và loss GRPO, chỉ bật Dynamic Sampling. Seed 22, cùng dữ liệu `train_grpo`.

**Thống kê Dynamic Sampling (30 bước sinh, mỗi bước cần 4 nhóm):**
- Sinh 271 nhóm. Giữ 59 nhóm có tín hiệu, bù 61 nhóm zero-std, bỏ 151 nhóm.
- 26/30 bước chạm giới hạn 3 vòng. 5 bước có signal_rate = 0. Phải bù ngay từ bước sinh đầu tiên.
- Run DAPO chính, để so sánh: sinh 251, giữ 70, bù 50, bỏ 131, 22 bước chạm 3 vòng.

**So với GRPO gốc:**
- `frac_reward_zero_std` mà run DS ghi log không so được với GRPO gốc: nó lấy trung bình qua các vòng sinh lại (ví dụ 0,8333 và 0,9167 là bội của 1/12), không phải tỉ lệ zero-std trong batch train.
- Phải so tỉ lệ zero-std trong batch train, tức `1 − ds/signal_rate` của run DS, với `frac_reward_zero_std` của GRPO gốc:

| Step | 1 | 15 | 29 | 45 | 59 |
|---|---|---|---|---|---|
| GRPO gốc | 0,25 | 0,75 | 0,75 | 0,75 | 1,0 |
| GRPO + DS | 0,25 | 0,25 | 0,5 | 1,0 | 0,75 |

- DS giảm nhóm zero-std ở phần lớn các step. Tuy vậy, tổng cộng vẫn phải bù 61/120 nhóm train, vì pool 240 bài quá dễ nên sau 3 vòng vẫn thiếu nhóm có tín hiệu.
- Thời gian train 21,7 phút so với 16,8 phút (+29%).

**Dev:**

| Checkpoint | pass@1 | pass@4 | format | độ dài |
|---|---|---|---|---|
| GRPO | 0,9766 | 1,0 | 0,9922 | 47,2 |
| GRPO + DS | 0,9938 | 1,0 | 0,9984 | 39,1 |
| DAPO | 0,9938 | 1,0 | 0,9984 | 43,3 |

- **Paired bootstrap:**
  - (GRPO + DS) − GRPO pass@1 = **+0,0172 [0,0047; 0,0297]**.
  - (GRPO + DS) − DAPO pass@1 = 0,0 [−0,0078; 0,0078].
  - pass@4 bằng nhau.
- **Kết luận:** trên dev, chỉ riêng DS đã cho mức pass@1 bằng DAPO.
  - Điều này gợi ý phần chênh DAPO − GRPO ở mục 4 (+0,02 trên held-out) có thể đến chủ yếu từ DS, không phải từ dữ liệu, loss hay Clip-Higher.
  - Kết luận chỉ dựa trên một seed và trên dev, nơi DAPO và GRPO + DS đều gần trần. Clip-Higher và các ablation khác chưa chạy.

### S3 · Verifier cho đầu ra JSON

Code ở `submission/stretch/json_verifier.py`, test ở `submission/stretch/test_json_verifier.py` (28 ca).

Hợp đồng: sau khi bỏ whitespace hai đầu, toàn bộ completion phải là đúng một object JSON. Object có đúng một khóa `net_quantity`, giá trị là số nguyên chuẩn C0 (dùng lại `CANONICAL_INT` của `rlvr/verifiers.py`). Completion bị cắt được 0 điểm.

Đối chứng với một cách chấm ngây thơ (`json.loads(text)["net_quantity"] == int(answer)`): 8 ca dưới đây lừa được cách ngây thơ nhưng bị verifier chặn, test kiểm cả hai chiều.

- **Khóa trùng**: `{"net_quantity": 9, "net_quantity": 29}`. `json.loads` mặc định giữ giá trị cuối nên trả 29. Verifier chặn bằng `object_pairs_hook`, kể cả trường hợp trùng sau khi giải mã escape (`"net_quantity"`).
- **Bool**: `true` và `false`, vì trong Python `True == 1` và `False == 0`. Verifier kiểm `type(value) is int`.
- **Số không chuẩn**: `29.0`, `2.9e1` và `-0`. `-0` bị chặn bằng hook `parse_int` dùng regex C0.
- **Thừa khóa**: có thêm khóa ngoài `net_quantity`.

Các ca khác bị từ chối:

- giá trị sai (30 so với 29);
- chuỗi `"29"`, `NaN`, `Infinity`, `null`, list, object lồng;
- sai tên khóa, object rỗng, JSON hỏng;
- có chữ đứng trước hoặc sau JSON, hoặc JSON nằm trong code fence.

### S4 · Biến thể objective: Dr. GRPO

Code ở `submission/stretch/dr_grpo.py`, ví dụ tính tay và test ở `submission/stretch/test_dr_grpo.py`.

Dr. GRPO bỏ hai phép chuẩn hóa của GRPO:

- advantage chỉ trừ trung bình nhóm, không chia std (`group_advantages(scale="none")`);
- loss chia cho hằng số `G · L`, không chia theo độ dài từng completion. Đây đúng là công thức `loss_type="dr_grpo"` của TRL 1.19.0, `grpo_trainer.py` dòng 3341.

Token loss vẫn là `clipped_token_loss` của `rlvr/objectives.py`.

Ví dụ tính tay: một nhóm G = 4, on-policy (ratio = 1), L = 8, rewards `[1, 1, 0, 0]`, độ dài `[2, 4, 2, 6]`.

| | Advantage | Hệ số mỗi token (= trọng số gradient) | Loss |
|---|---|---|---|
| GRPO | ±0.5/(0.57735+1e-4) = ±0.86588 | 1/(G·\|oᵢ\|) = 1/8, 1/16, 1/8, 1/24 | 0 |
| DAPO (cùng advantage GRPO) | ±0.86588 | 1/14 mọi token | 0.86588/7 = 0.12370 |
| Dr. GRPO | ±0.5 | 1/32 mọi token | (−1 − 2 + 1 + 3)/32 = 0.03125 |

Hai kết luận rút từ ví dụ:

- **Thiên lệch theo độ dài.** Với GRPO, mỗi token của câu sai dài (6 token) bị phạt 1/24, nhẹ hơn 3 lần câu sai ngắn (1/8). Gradient vì thế có lợi cho câu sai dài. Dr. GRPO phạt mọi token như nhau.
- **Thiên lệch theo độ khó.** Nhóm G = 8 chỉ có 1 câu đúng có std = 0.35355. GRPO cho câu đúng A = 2.4742, gấp 2.86 lần nhóm 2/4 câu đúng. Dr. GRPO cho A = 0.875.

Đây là ví dụ tính tay có test, không phải kết quả train. Chưa chạy Dr. GRPO trên GPU nên không có số đo nào về hiệu quả của nó.
