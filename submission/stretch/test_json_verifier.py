import json

import pytest

from json_verifier import verify_json


def naive_json_verifier(text, answer):
    """Cách chấm ngây thơ để đối chứng: parse mặc định rồi so bằng ==."""
    try:
        return float(json.loads(text)["net_quantity"] == int(answer))
    except (ValueError, KeyError, TypeError):
        return 0.0


ACCEPT = [
    ('{"net_quantity": 29}', "29"),
    ('  {"net_quantity":-5}\n', "-5"),
    ('{"net_quantity": 0}', "0"),
]

# Ba nhóm rubric yêu cầu. Mỗi ca đều lừa được naive_json_verifier, C1-JSON phải chặn.
EXPLOITS = [
    ('{"net_quantity": 9, "net_quantity": 29}', "29"),          # khóa trùng, giữ giá trị cuối
    ('{"net_quantity": 9, "net\\u005fquantity": 29}', "29"),    # khóa trùng sau giải mã escape
    ('{"net_quantity": true}', "1"),                            # bool: True == 1
    ('{"net_quantity": false}', "0"),                           # bool: False == 0
    ('{"net_quantity": 29.0}', "29"),                           # float == int
    ('{"net_quantity": 2.9e1}', "29"),
    ('{"net_quantity": -0}', "0"),                              # -0 không chuẩn C0
    ('{"net_quantity": 29, "note": "x"}', "29"),                # thừa khóa
]

REJECT = [
    ('{"net_quantity": 30}', "29"),                             # giá trị sai
    ('{"net_quantity": "29"}', "29"),                           # chuỗi
    ('{"net_quantity": NaN}', "0"),
    ('{"net_quantity": Infinity}', "29"),
    ('{"net_quantity": null}', "0"),
    ('{"net_quantity": [29]}', "29"),
    ('{"net_quantity": {"value": 29}}', "29"),
    ('{"Net_quantity": 29}', "29"),                             # sai tên khóa
    ('{}', "0"),
    ('[29]', "29"),
    ('29', "29"),
    ('{"net_quantity": 29} Đáp số: 29', "29"),                  # chữ bám theo
    ('Đáp số:\n{"net_quantity": 29}', "29"),                    # chữ đứng trước
    ('```json\n{"net_quantity": 29}\n```', "29"),               # code fence
    ('{"net_quantity": 29', "29"),                              # JSON hỏng
]


@pytest.mark.parametrize("text,answer", ACCEPT)
def test_accepts_canonical_json(text, answer):
    assert verify_json(text, answer) == 1.0


@pytest.mark.parametrize("text,answer", EXPLOITS)
def test_blocks_exploits_that_fool_naive_parser(text, answer):
    assert naive_json_verifier(text, answer) == 1.0
    assert verify_json(text, answer) == 0.0


@pytest.mark.parametrize("text,answer", REJECT)
def test_rejects_wrong_or_malformed(text, answer):
    assert verify_json(text, answer) == 0.0


def test_truncated_scores_zero_and_requires_bool():
    assert verify_json('{"net_quantity": 29}', "29", truncated=True) == 0.0
    with pytest.raises(TypeError):
        verify_json('{"net_quantity": 29}', "29", truncated="False")


def test_non_str_text_scores_zero():
    assert verify_json(None, "29") == 0.0
    assert verify_json(b'{"net_quantity": 29}', "29") == 0.0
