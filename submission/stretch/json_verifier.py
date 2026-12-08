"""S3 · Verifier cho đầu ra JSON `{"net_quantity": N}`.

Hợp đồng (chặt như C1): toàn bộ completion (bỏ whitespace hai đầu) là đúng MỘT object JSON
có đúng MỘT khóa `net_quantity`, giá trị là số nguyên JSON chuẩn C0. Bị chặn:
- khóa trùng (json.loads mặc định giữ giá trị cuối, nên `{"net_quantity": 9, "net_quantity": 29}` lọt),
  kể cả trùng sau khi giải mã escape như `"net\\u005fquantity"`;
- bool (`True == 1` trong Python), float (`29.0 == 29`), chuỗi `"29"`, `-0`, NaN/Infinity;
- thiếu khóa, thừa khóa, không phải object, có chữ hay code fence bao quanh, completion bị cắt.

Test: pytest submission/stretch -q
"""

import json

from rlvr.verifiers import CANONICAL_INT


def _unique_keys(pairs):
    if len({key for key, _ in pairs}) != len(pairs):
        raise ValueError("khóa trùng")
    return dict(pairs)


def _canonical_int(literal):
    if not CANONICAL_INT.fullmatch(literal):  # ngữ pháp JSON đã cấm số 0 đầu; chỉ còn -0
        raise ValueError("số nguyên không chuẩn")
    return int(literal)


def _no_constant(literal):
    raise ValueError(f"không nhận {literal}")


def parse_json_answer(text: str) -> int | None:
    if not isinstance(text, str):
        return None
    try:
        obj = json.loads(text.strip(), object_pairs_hook=_unique_keys,
                         parse_int=_canonical_int, parse_constant=_no_constant)
    except ValueError:  # gồm cả JSONDecodeError
        return None
    if not isinstance(obj, dict) or list(obj) != ["net_quantity"]:
        return None
    value = obj["net_quantity"]
    return value if type(value) is int else None  # type() chứ không isinstance: chặn bool


def verify_json(text: str, answer: str, truncated: bool = False) -> float:
    if type(truncated) is not bool:
        raise TypeError("truncated phải là bool.")
    if truncated:
        return 0.0
    value = parse_json_answer(text)
    return float(value is not None and str(value) == answer)
