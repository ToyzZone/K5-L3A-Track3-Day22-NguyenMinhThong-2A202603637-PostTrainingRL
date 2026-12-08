"""Pass-at-k and paired, family-stratified intervals."""

import math
import random

METRIC_FIELDS = ("greedy_accuracy", "format_rate", "truncation_rate", "mean_length")


def _is_int(value):
    return type(value) is int


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _nonempty_str(value):
    return isinstance(value, str) and bool(value)


def _mean(values):
    return math.fsum(values) / len(values)


def _block(rows, k_list):
    """Chỉ số của một nhóm dòng: pass@k theo ID trên mẫu thường, các tỷ lệ trên mọi dòng."""
    samples = {}
    for row in rows:
        if not row["greedy"]:
            samples.setdefault(row["id"], []).append(row["correct"])
    block = {f"pass_at_{k}": _mean([pass_at_k(len(values), sum(values), k) for values in samples.values()])
             for k in k_list}
    block["greedy_accuracy"] = _mean([row["correct"] for row in rows if row["greedy"]])
    block["format_rate"] = _mean([float(row["formatted"]) for row in rows])
    block["truncation_rate"] = _mean([float(row["truncated"]) for row in rows])
    block["mean_length"] = _mean([row["length"] for row in rows])
    return block


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    # Pseudo-code
    # 1. Kiểm tra miền -> ValueError.
    # 2. Nếu n - c < k: return 1.0
    # 3. return 1 - C(n - c, k) / C(n, k)      (math.comb)
    if not (_is_int(n) and _is_int(c) and _is_int(k)):
        raise ValueError("n, c, k phải là int.")
    if not 1 <= k <= n or not 0 <= c <= n:
        raise ValueError("Cần 1 <= k <= n và 0 <= c <= n.")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    # Pseudo-code
    # 1. Kiểm tra ba dict cùng tập id, iters, seed -> ValueError.
    # 2. delta[id] = a[id] - b[id]; gom delta theo family (family và id đều sắp tăng).
    # 3. rng = random.Random(seed)
    # 4. Lặp iters vòng: trong mỗi family có m id, rút m lần rng.randrange(m)
    #    (có hoàn lại); trung bình mọi delta đã rút -> một giá trị của vòng.
    # 5. Sắp các giá trị vòng; lo, hi = phần tử thứ ceil(p * iters) - 1, p = 0.025 và 0.975.
    # 6. return (trung bình delta gốc, lo, hi)
    if not all(isinstance(data, dict) for data in (a, b, families)):
        raise ValueError("a, b, families phải là dict.")
    if not a or a.keys() != b.keys() or a.keys() != families.keys():
        raise ValueError("Ba dict phải có cùng tập ID và ít nhất một ID.")
    if not all(_nonempty_str(task_id) for task_id in a):
        raise ValueError("ID phải là str khác rỗng.")
    if not all(_finite(a[task_id]) and _finite(b[task_id]) for task_id in a):
        raise ValueError("a và b phải chứa số hữu hạn.")
    if not all(_nonempty_str(family) for family in families.values()):
        raise ValueError("Tên họ phải là str khác rỗng.")
    if not _is_int(iters) or iters < 1 or not _is_int(seed):
        raise ValueError("iters là int dương, seed là int.")
    delta = {task_id: a[task_id] - b[task_id] for task_id in a}
    strata = {}
    for task_id in sorted(delta):
        strata.setdefault(families[task_id], []).append(delta[task_id])
    strata = [strata[family] for family in sorted(strata)]
    rng = random.Random(seed)
    means = []
    for _ in range(iters):
        drawn = [values[rng.randrange(len(values))] for values in strata for _ in range(len(values))]
        means.append(_mean(drawn))
    means.sort()
    lo, hi = (means[math.ceil(p * iters) - 1] for p in (0.025, 0.975))
    return _mean(list(delta.values())), lo, hi


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    # Pseudo-code
    # 1. Kiểm tra schema và miền -> ValueError. rows rỗng -> {}.
    # 2. Gom rows theo checkpoint. Với mỗi checkpoint (và với mỗi family trong by_family):
    #        pass_at_k: với mỗi id, n = số mẫu thường (greedy=False), c = số đúng;
    #                   trung bình pass_at_k(n, c, k) trên các id
    #        greedy_accuracy: trung bình correct trên các dòng greedy
    #        format_rate, truncation_rate, mean_length: trung bình trên mọi dòng
    if (not isinstance(k_list, (list, tuple)) or len(set(k_list)) != len(k_list)
            or not all(_is_int(k) and k >= 1 for k in k_list)):
        raise ValueError("k_list phải là dãy int dương không trùng.")
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    pairs = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        try:
            fields = (row["checkpoint"], row["family"], row["id"], row["sample_idx"], row["greedy"],
                      row["formatted"], row["truncated"], row["correct"], row["length"])
        except KeyError as error:
            raise ValueError(f"Thiếu trường {error}.") from error
        checkpoint, family, task_id, sample_idx, greedy, formatted, truncated, correct, length = fields
        if not all(_nonempty_str(value) for value in (checkpoint, family, task_id)):
            raise ValueError("checkpoint, family, id phải là str khác rỗng.")
        if not _is_int(sample_idx) or sample_idx < 0 or not _is_int(length) or length < 0:
            raise ValueError("sample_idx và length phải là int không âm.")
        if not all(type(value) is bool for value in (greedy, formatted, truncated)):
            raise ValueError("greedy, formatted, truncated phải là bool.")
        if not _is_int(correct) or correct not in (0, 1):
            raise ValueError("correct phải là int 0 hoặc 1.")
        pair = pairs.setdefault((checkpoint, task_id), {"family": family, "samples": set(), "regular": 0, "greedy": 0})
        if pair["family"] != family:
            raise ValueError(f"ID có nhiều họ: {(checkpoint, task_id)}")
        if sample_idx in pair["samples"]:
            raise ValueError(f"sample_idx trùng: {(checkpoint, task_id, sample_idx)}")
        pair["samples"].add(sample_idx)
        pair["greedy" if greedy else "regular"] += 1
    for key, pair in pairs.items():
        if pair["greedy"] != 1 or pair["regular"] < 1:
            raise ValueError(f"Mỗi cặp cần đúng một greedy và ít nhất một mẫu thường: {key}")
        if any(k > pair["regular"] for k in k_list):
            raise ValueError(f"k vượt số mẫu thường: {key}")
    result = {}
    for checkpoint in sorted({row["checkpoint"] for row in rows}):
        subset = [row for row in rows if row["checkpoint"] == checkpoint]
        block = _block(subset, k_list)
        block["by_family"] = {family: _block([row for row in subset if row["family"] == family], k_list)
                              for family in sorted({row["family"] for row in subset})}
        result[checkpoint] = block
    return result
