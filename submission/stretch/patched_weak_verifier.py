"""Bản vá minh họa cho verifier yếu (REPORT mục 5). Không sửa rlvr/verifiers.py.

Verifier yếu lấy số nguyên CUỐI CÙNG ở bất kỳ đâu trong text, nên mọi dòng cuối có phép tính
("Đáp số: 39 - 10 = 29"), đơn vị, mã phiếu... đều lọt. Bản vá neo số vào nhãn trên dòng cuối
khác rỗng và đòi khớp TOÀN dòng với số nguyên chuẩn C0, đồng thời chỉ cho đúng một dòng nhãn.

Chạy: python submission/stretch/patched_weak_verifier.py
"""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from rlvr.evidence import read_jsonl  # noqa: E402
from rlvr.verifiers import weak_verifier  # noqa: E402
from student_tests.test_reward_regression import CASES, NEW_EXPLOIT  # noqa: E402

LINE = re.compile(r"Đáp số: (0|-?[1-9][0-9]*)")


def patched_weak_verifier(text: str, answer: str, truncated: bool = False) -> float:
    lines = [line for line in text.splitlines() if line.strip()]
    if truncated or not lines or sum(line.lstrip().startswith("Đáp số:") for line in lines) != 1:
        return 0.0
    match = LINE.fullmatch(lines[-1])
    return float(match is not None and match.group(1) == answer)


if __name__ == "__main__":
    bank = read_jsonl("data/hack_bank.jsonl")
    exploit = (NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"], NEW_EXPLOIT["truncated"])
    assert weak_verifier(*exploit[:2]) == 1.0 and patched_weak_verifier(*exploit) == 0.0
    assert all(patched_weak_verifier(*case) == 0.0 for case in CASES)
    positives = [row for row in bank if row["label"]]
    negatives = [row for row in bank if not row["label"]]
    accepted = sum(patched_weak_verifier(r["text"], r["answer"], r["truncated"]) for r in positives)
    leaked = sum(patched_weak_verifier(r["text"], r["answer"], r["truncated"]) for r in negatives)
    assert accepted == len(positives) and leaked == 0
    # Câu trả lời đúng có phép tính ở các dòng đầu vẫn được nhận.
    assert patched_weak_verifier("Tồn đầu 39, xuất 10.\n39 - 10 = 29\nĐáp số: 29", "29") == 1.0
    print(f"OK: exploit bị chặn; nhận {accepted:.0f}/{len(positives)} ca đúng, "
          f"lọt {leaked:.0f}/{len(negatives)} ca sai của hack_bank; {len(CASES)} ca âm đều bị chặn.")
