"""Số liệu phụ cho REPORT mục 4 và REFLECTION, đọc từ completion thô (chỉ đọc, không ghi tệp).

Chạy: python submission/stretch/heldout_stats.py
Chỉ tính trên mẫu sampled (greedy = False, 4 mẫu mỗi bài), nên format_rate ở đây
có mẫu số khác `results/metrics.json` (metrics.json gộp cả dòng greedy).
"""
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from rlvr.verifiers import parse_final_line, verify_final_line, weak_verifier  # noqa: E402

CKS = ("base", "grpo", "dapo")


def stats(path):
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    n, fmt, ok, sign, weak_diff = Counter(), Counter(), Counter(), Counter(), Counter()
    count, family = defaultdict(int), {}
    for r in rows:
        if r["greedy"]:
            continue
        ck, parsed = r["checkpoint"], parse_final_line(r["text"])
        correct = verify_final_line(r["text"], r["answer"], r["truncated"])
        n[ck] += 1
        fmt[ck] += parsed is not None
        ok[ck] += correct
        # Sai dấu: đáp án âm, model ghi giá trị tuyệt đối.
        sign[ck] += (not correct and parsed is not None and int(r["answer"]) < 0
                     and parsed == -int(r["answer"]))
        weak_diff[ck] += weak_verifier(r["text"], r["answer"]) != correct
        count[ck, r["id"]] += int(correct)
        family[r["id"]] = r["family"]
    ids = sorted(family)
    print(f"== {path}: {len(ids)} bài, {sum(n.values())} mẫu sampled")
    f = {ck: fmt[ck] / n[ck] for ck in CKS}
    q = {ck: ok[ck] / fmt[ck] for ck in CKS}
    for ck in CKS:
        dist = dict(sorted(Counter(count[ck, i] for i in ids).items()))
        print(f"{ck}: pass@1={ok[ck] / n[ck]:.4f} format={f[ck]:.4f} P(đúng|C1)={q[ck]:.4f} "
              f"sai={n[ck] - ok[ck]:.0f} sai_dấu={sign[ck]} weak≠C1={weak_diff[ck]} phân_bố_c={dist}")
    for ck in ("grpo", "dapo"):
        fmt_term = (f[ck] - f["base"]) * q["base"]
        corr_term = f[ck] * (q[ck] - q["base"])
        lost = [i for i in ids if count["base", i] > 0 and count[ck, i] == 0]
        gained = sum(count["base", i] == 0 and count[ck, i] > 0 for i in ids)
        print(f"{ck}-base: phần format={fmt_term:+.4f} phần tính đúng={corr_term:+.4f} "
              f"| base c≥1 → {ck} c=0: {lost} | base c=0 → {ck} c≥1: {gained}")
    d = [(count["dapo", i] - count["grpo", i]) / 4 for i in ids]
    print(f"dapo-grpo theo bài: mean={statistics.mean(d):.4f} sd={statistics.stdev(d):.4f} "
          f"khác_0={sum(x != 0 for x in d)}/{len(d)}")


if __name__ == "__main__":
    for split in ("dev", "heldout"):
        stats(f"results/own/{split}.jsonl")
