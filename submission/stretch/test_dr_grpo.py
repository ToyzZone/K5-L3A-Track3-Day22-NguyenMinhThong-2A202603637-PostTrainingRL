"""Ví dụ tính tay: một nhóm G = 4, on-policy (ratio = 1), max_completion_length L = 8.

rewards = [1, 1, 0, 0], độ dài completion = [2, 4, 2, 6] (đúng ngắn, đúng dài, sai ngắn, sai dài).

Advantage, trung bình nhóm = 0.5:
  GRPO     : std mẫu = sqrt(4 * 0.25 / 3) = 0.57735 -> A = ±0.5 / (0.57735 + 1e-4) = ±0.86588
  Dr. GRPO : không chia std                          -> A = ±0.5
Token loss tại ratio = 1: clipped_token_loss(1, A) = -A.

Hệ số mỗi token trong loss gộp (trọng số gradient):
  GRPO     : 1 / (G * |o_i|) = [1/8, 1/16, 1/8, 1/24]  -> phụ thuộc độ dài
  DAPO     : 1 / (tổng token) = 1/14 cho mọi token
  Dr. GRPO : 1 / (G * L)      = 1/32 cho mọi token
=> Với GRPO, mỗi token của câu SAI DÀI (6 token) chỉ bị phạt 1/24, nhẹ hơn 3 lần câu sai ngắn (1/8):
   gradient đẩy model về câu sai dài hơn (length bias). Dr. GRPO phạt mọi token như nhau.

Loss Dr. GRPO = (-0.5*2 - 0.5*4 + 0.5*2 + 0.5*6) / (4 * 8) = 1 / 32 = 0.03125.
Loss GRPO với A = ±0.86588: trung bình từng hàng = -A, -A, +A, +A -> 0.
Loss DAPO với A = ±0.86588: A * (-2 - 4 + 2 + 6) / 14 = A / 7.

Bias theo độ khó (std): nhóm G = 8 chỉ 1 câu đúng, rewards = [1, 0, ..., 0], trung bình 0.125,
std mẫu = sqrt((0.875^2 + 7 * 0.125^2) / 7) = sqrt(0.125) = 0.35355.
  GRPO     : A(câu đúng) = 0.875 / (0.35355 + 1e-4) = 2.4742  (gấp 2.86 lần A = 0.86588 của nhóm 2/4 đúng ở trên)
  Dr. GRPO : A(câu đúng) = 0.875
"""

import math

import pytest

from dr_grpo import dr_grpo_loss, token_weights
from rlvr.objectives import aggregate_loss, clipped_token_loss, group_advantages

REWARDS = [1.0, 1.0, 0.0, 0.0]
LENGTHS = [2, 4, 2, 6]
G, L = 4, 8
MASK = [[1] * n for n in LENGTHS]


def token_losses(advantages):
    return [[clipped_token_loss(1.0, adv)] * n for adv, n in zip(advantages, LENGTHS)]


def test_advantages_by_hand():
    grpo, _ = group_advantages(REWARDS, G, scale="group")
    dr, _ = group_advantages(REWARDS, G, scale="none")
    a = 0.5 / (math.sqrt(1 / 3) + 1e-4)
    assert grpo == pytest.approx([a, a, -a, -a]) and a == pytest.approx(0.86588, abs=1e-5)
    assert dr == [0.5, 0.5, -0.5, -0.5]


def test_losses_by_hand():
    a = 0.5 / (math.sqrt(1 / 3) + 1e-4)
    grpo_adv, _ = group_advantages(REWARDS, G, scale="group")
    dr_adv, _ = group_advantages(REWARDS, G, scale="none")
    assert dr_grpo_loss(token_losses(dr_adv), MASK, L) == 1 / 32
    assert aggregate_loss(token_losses(grpo_adv), MASK, "grpo") == pytest.approx(0.0, abs=1e-12)
    assert aggregate_loss(token_losses(grpo_adv), MASK, "dapo") == pytest.approx(a / 7)


def test_token_weights_show_length_bias():
    grpo = token_weights(lambda x, m: aggregate_loss(x, m, "grpo"), MASK)
    dapo = token_weights(lambda x, m: aggregate_loss(x, m, "dapo"), MASK)
    dr = token_weights(lambda x, m: dr_grpo_loss(x, m, L), MASK)
    assert [row[0] for row in grpo] == pytest.approx([1 / 8, 1 / 16, 1 / 8, 1 / 24])
    assert grpo[2][0] / grpo[3][0] == pytest.approx(3.0)  # sai ngắn bị phạt gấp 3 sai dài mỗi token
    assert all(w == pytest.approx(1 / 14) for row in dapo for w in row)
    assert all(w == 1 / 32 for row in dr for w in row)


def test_std_normalization_upweights_hard_groups():
    grpo, _ = group_advantages([1.0] + [0.0] * 7, 8, scale="group")
    dr, _ = group_advantages([1.0] + [0.0] * 7, 8, scale="none")
    assert grpo[0] == pytest.approx(0.875 / (math.sqrt(0.125) + 1e-4)) and grpo[0] == pytest.approx(2.4742, abs=1e-4)
    assert dr[0] == 0.875


def test_mask_and_validation():
    # token mask 0 bị bỏ nhưng mẫu số vẫn là hằng số G * L
    assert dr_grpo_loss([[2.0, 4.0], [1.0]], [[1, 0], [1]], 4) == 3 / 8
    assert dr_grpo_loss([], [], 8) == 0.0
    with pytest.raises(ValueError):
        dr_grpo_loss([[1.0] * 9], [[1] * 9], 8)  # dài hơn max_completion_length
    with pytest.raises(ValueError):
        dr_grpo_loss([[1.0]], [[True]], 8)  # mask bool bị chặn như objectives.py
