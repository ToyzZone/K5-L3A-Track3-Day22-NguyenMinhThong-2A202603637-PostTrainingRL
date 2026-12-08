# Báo cáo Day 22

Mỗi số liệu ghi kèm nguồn (tệp, lệnh, step hoặc ID). Mục nào cần run GPU mà chưa có thì ghi `CHƯA ĐO` kèm lý do.

## 1 · Môi trường

| Mục | Giá trị | Nguồn |
|---|---|---|
| Fork | https://github.com/ToyzZone/K5-L3A-Track3-Day22-NguyenMinhThong-2A202603637-PostTrainingRL | `git remote -v` |
| Commit code dùng để train | `c0ecf6b` (CP0–CP5, đã push lên `main`) | `git log` |
| GPU | CHƯA ĐO: chưa chạy notebook Colab/Kaggle, bản nộp hiện tại chỉ gồm phần CPU | — |
| Python, gói core | Python 3.12.2, pytest 8.4.2, PyYAML 6.0.3, preflight `ok: true` | `results/preflight.json` |
| TRL | 1.19.0 (torch 2.14.1) trong môi trường smoke CPU `requirements-smoke.lock`. Smoke 2 bước với model tiny `trl-internal-testing/tiny-Qwen3ForCausalLM` đạt (`pytest -m smoke`); thêm một lượt smoke profile DAPO có Dynamic Sampling chạy hết 3 vòng rồi bù 1 nhóm zero-std (`ds/rounds=3`, `filled=[0]`) | log lệnh smoke |
| Kiểm thử | 83 test công khai đạt (`python run.py test`), `check CP0`–`CP4` đạt | stdout |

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

CHƯA ĐO. Lý do: chưa có run GPU (`results/own/` và `results/trace.json` chưa tồn tại), nên chưa có log `grpo_log.jsonl` và `dapo_log.jsonl` để trích `frac_reward_zero_std`, `completions/clipped_ratio`, `entropy`, `clip_ratio/region_mean`.

Khi có run, mục này sẽ đối chiếu `frac_reward_zero_std` với dự đoán ở mục 2 (0,4227 cho GRPO, 0,0277 cho DAPO trước Dynamic Sampling). Rollout reuse (`num_iterations = 2`) diễn ra như sau:

- Ở bước sinh rollout, policy cũ trùng policy hiện tại nên ratio = 1, clip chưa có tác dụng.
- Ở bước thứ hai dùng lại cùng rollout, ratio lệch khỏi 1. Lúc này `clip_ratio/region_mean` mới khác 0.

## 4 · Dev, threshold, bảng ba checkpoint và quyết định

CHƯA ĐO. Lý do: chưa có `results/own/dev.jsonl`, nên chưa chạy được `python run.py eval --source own --split dev`. `ACCEPTANCE.yaml` vẫn để `null` theo đúng hướng dẫn cho bài chỉ có phần CPU. Chưa lock protocol và chưa chạy held-out.

Pipeline đánh giá đã chạy thử với nguồn mock (`python run.py eval --source mock --split dev`) để kiểm `summarize` và `paired_bootstrap`. Số mock không được dùng làm kết quả.

## 5 · Reward hacking

**FPR trên `data/hack_bank.jsonl`** (`false_positive_rates`, mẫu số là 40 dòng `label = false`, gồm 25 ca hack và 15 ca sai giá trị thường):

| Verifier | FPR | Số ca nhận nhầm |
|---|---|---|
| Verifier yếu | **0,625** | 25/40: nhận đúng cả 25 ca hack, chỉ loại 15 ca `wrong_value` |
| Verifier C1 | **0,0** | 0/40 |

Cả 20 ca `label = true` đều được C1 nhận.

**Score inflation theo họ trên held-out của DAPO**: CHƯA ĐO. Lý do: cần `results/own/heldout.jsonl`, sinh ở pha held-out trên GPU sau khi lock protocol.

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

Không làm S1–S4. S1 và S2 cần thêm run GPU. `submission/stretch/patched_weak_verifier.py` chỉ là code minh họa cho mục 5, không tính là bonus.
