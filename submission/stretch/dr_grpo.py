"""S4 · Biến thể objective: Dr. GRPO (Liu et al. 2025, "Understanding R1-Zero-Like Training").

Dr. GRPO bỏ hai phép chuẩn hóa của GRPO:
1. advantage chỉ trừ trung bình nhóm, không chia std  -> group_advantages(..., scale="none");
2. loss không chia theo độ dài từng completion mà chia cho hằng số
   (số completion * max_completion_length), đúng công thức TRL loss_type="dr_grpo":
   (per_token_loss * mask).sum() / (per_token_loss.size(0) * max_completion_length).

Token loss vẫn là clipped_token_loss của rlvr/objectives.py. Ví dụ tính tay: test_dr_grpo.py.
"""

import math

from rlvr.objectives import aggregate_loss


def dr_grpo_loss(per_token: list[list[float]], mask: list[list[int]], max_completion_length: int) -> float:
    aggregate_loss(per_token, mask, "dapo")  # ponytail: chỉ mượn phần kiểm tra hình dạng/kiểu/mask
    if type(max_completion_length) is not int or max_completion_length < max(map(len, per_token), default=1):
        raise ValueError("max_completion_length phải là int >= độ dài completion dài nhất.")
    if not per_token:
        return 0.0
    kept = math.fsum(v for row, flags in zip(per_token, mask) for v, f in zip(row, flags) if f)
    return kept / (len(per_token) * max_completion_length)


def token_weights(aggregate, mask: list[list[int]]) -> list[list[float]]:
    """Hệ số mỗi token nhận trong loss gộp (= trọng số gradient của token đó).

    Cả ba cách gộp đều tuyến tính theo token loss, nên hệ số của token (i, t)
    bằng loss gộp của ma trận one-hot tại (i, t).
    """
    return [[aggregate([[float((r, c) == (i, t)) for c in range(len(row))] for r, row in enumerate(mask)], mask)
             for t in range(len(mask[i]))] for i in range(len(mask))]
