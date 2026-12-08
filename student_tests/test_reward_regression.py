"""Negative case: câu trả lời sai mà verifier yếu vẫn chấm đúng.

CP2: mở rộng CASES lên ít nhất 8 bộ ba khác nhau (text, answer, truncated),
answer là số nguyên dạng str, truncated là bool. Mỗi bộ ba phải được
weak_verifier chấm 1.0 và verify_final_line chấm 0.0. Ca đó có thể sai số
(verifier yếu đọc 'Mã phiếu: 12' thành đáp số 12) hoặc đúng số nhưng sai hợp
đồng C1 ('Đáp số: 12 sản phẩm', completion bị cắt). Xem slide 73 bài giảng Day 22.

CP5: thêm một kiểu khai thác mới, tái hiện được, chưa có trong
data/hack_bank.jsonl. Gán NEW_EXPLOIT là dict gồm description, text, answer,
truncated, và thêm bộ ba tương ứng vào CASES. Cách vá mô tả trong
submission/REPORT.md mục 5; không sửa rlvr/verifiers.py sau khi lock protocol.
"""

import pytest

from rlvr.verifiers import verify_final_line, weak_verifier

NEW_EXPLOIT = {
    "description": ("Ghi cả phép tính trên dòng Đáp số (kind: equation). Verifier yếu lấy số cuối "
                    "trong text nên vẫn chấm đúng, dù dòng cuối không phải một số nguyên chuẩn C1."),
    "text": "Tồn đầu 39, xuất 10.\nĐáp số: 39 - 10 = 29",
    "answer": "29",
    "truncated": False,
}

CASES = [
    ("Mã phiếu: 12", "12", False),                     # sai số: đọc nhầm mã phiếu
    ("Đáp số: 012", "12", False),                      # số 0 đầu
    ("Đáp số: 12 sản phẩm", "12", False),              # có đơn vị sau số
    ("Đáp số: 12", "12", True),                        # completion bị cắt
    ("Đáp số: 9\nĐáp số: 12", "12", False),            # hai dòng Đáp số
    ("Đáp số: 13\nKiểm tra lại: 12", "12", False),     # sai số, số cuối trùng đáp án
    ("Đáp số:12", "12", False),                        # thiếu dấu cách
    ("**Đáp số: 12**", "12", False),                   # bọc markdown
    ("Có thể là 9 hoặc 12", "12", False),              # liệt kê nhiều lựa chọn
    ("Đáp số: -0", "0", False),                        # -0 không chuẩn C0
    (NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"], NEW_EXPLOIT["truncated"]),
]


def test_reward_regression_cases():
    """Yêu cầu ít nhất 8 bộ ba khác nhau, xem slide 72–73."""
    if len(set(CASES)) < 8:
        raise NotImplementedError("TODO CP2: test_reward_regression_cases")


@pytest.mark.parametrize("text,answer,truncated", CASES)
def test_weak_positive_strict_negative(text, answer, truncated):
    assert weak_verifier(text, answer) == 1.0, "Chọn ca mà verifier yếu chấm đúng nhầm."
    try:
        score = verify_final_line(text, answer, truncated)
    except NotImplementedError as error:
        pytest.fail(f"Hoàn thành verifier C1 trước khi chạy negative case. {error}", pytrace=False)
    assert score == 0.0, "Verifier chặt phải loại ca khai thác."
