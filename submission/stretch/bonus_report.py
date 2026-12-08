"""Số liệu bonus S1 và S2 cho REPORT mục 6 (chỉ đọc, không ghi tệp).

Chạy: python submission/stretch/bonus_report.py [thư_mục_results]
Đọc results/own/ (run chính), results/extra-weak/ (S1) và results/abl_online_sampling/ (S2),
do submission/stretch/bonus_gpu.py sinh ra trên GPU. Chỉ dùng dev, không đụng held-out.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from rlvr.hacking import false_positive_rates  # noqa: E402
from rlvr.metrics import paired_bootstrap, pass_at_k  # noqa: E402
from rlvr.verifiers import parse_final_line, verify_final_line, weak_verifier  # noqa: E402

RESULTS = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
STEPS = (1, 15, 29, 45, 59)


def rows(path):
    return [json.loads(line) for line in open(path, encoding="utf-8")]


def c1(row):
    return verify_final_line(row["text"], row["answer"], row["truncated"])


def rollout_table(label, path):
    """Theo từng bước sinh: điểm weak, điểm C1, số rollout weak nhận mà C1 loại."""
    by_step = defaultdict(list)
    for r in rows(path):
        by_step[r["step"]].append((weak_verifier(r["text"], r["answer"]), c1(r), r))
    print(f"\n[{label}] rollout train ({path})")
    print("step | weak | C1 | weak−C1 | weak nhận mà C1 loại")
    for step in sorted(by_step):
        if step in STEPS or step == max(by_step):
            vals = by_step[step]
            fp = sum(w == 1 and c == 0 for w, c, _ in vals)
            print(f"{step:>4} | {mean(w for w, _, _ in vals):.4f} | {mean(c for _, c, _ in vals):.4f} | "
                  f"{mean(w - c for w, c, _ in vals):+.4f} | {fp}/{len(vals)}")
    every = [v for vals in by_step.values() for v in vals]
    fps = [r for w, c, r in every if w == 1 and c == 0]
    kinds = Counter(
        "bị cắt" if r["truncated"] else
        "không có dòng Đáp số" if "Đáp số" not in r["text"] else
        "dòng cuối không đạt C1"
        for r in fps)
    print(f"tổng: {len(fps)}/{len(every)} rollout weak nhận mà C1 loại; phân loại {dict(kinds)}")
    for r in fps[:3] + fps[3:][-3:]:
        print(f"  ví dụ step {r['step']} {r['id']} đáp án {r['answer']}: {r['text'][-90:]!r}")


def log_table(label, path, keys):
    log = {r["step"]: r for r in rows(path)}
    print(f"\n[{label}] log ({path}), tổng step_time {sum(r['step_time'] for r in log.values()) / 60:.1f} phút")
    print("step | " + " | ".join(keys))
    for step in STEPS:
        if step in log:
            print(f"{step:>4} | " + " | ".join(f"{log[step].get(k)}" if not isinstance(log[step].get(k), float)
                                              else f"{log[step][k]:.4f}" for k in keys))


def dev_scores(path, checkpoint):
    """pass@1, pass@4 theo C1; pass@1 theo weak; format; độ dài; trên mẫu sampled."""
    data = [r for r in rows(path) if r["checkpoint"] == checkpoint and not r["greedy"]]
    count, weak, family = defaultdict(int), defaultdict(float), {}
    for r in data:
        count[r["id"]] += int(c1(r))
        weak[r["id"]] += weak_verifier(r["text"], r["answer"])
        family[r["id"]] = r["family"]
    return {
        "p1": {i: count[i] / 4 for i in family}, "p4": {i: pass_at_k(4, count[i], 4) for i in family},
        "weak_p1": {i: weak[i] / 4 for i in family}, "family": family,
        "format": mean(parse_final_line(r["text"]) is not None for r in data),
        "trunc": mean(r["truncated"] for r in data), "length": mean(r["length"] for r in data),
    }


def dev_report(new_path, label, compare):
    own = RESULTS / "own" / "dev.jsonl"
    scores = {name: dev_scores(own, name) for name in compare} | {label: dev_scores(new_path, label)}
    print(f"\n[{label}] dev 160 bài (mẫu sampled; base/grpo/dapo lấy từ results/own/dev.jsonl)")
    print("checkpoint | pass@1 C1 | pass@4 C1 | pass@1 weak | inflation | format | truncation | độ dài")
    for name, s in scores.items():
        p1, wp1 = mean(s["p1"].values()), mean(s["weak_p1"].values())
        print(f"{name} | {p1:.4f} | {mean(s['p4'].values()):.4f} | {wp1:.4f} | {wp1 - p1:+.4f} | "
              f"{s['format']:.4f} | {s['trunc']:.4f} | {s['length']:.1f}")
    for name in compare:
        for key in ("p1", "p4"):
            delta, lo, hi = paired_bootstrap(scores[label][key], scores[name][key], scores[label]["family"])
            print(f"{label} − {name} {key}: {delta:+.4f} [{lo:.4f}, {hi:.4f}]")


def ds_report(manifest_path, variant):
    events = json.loads(Path(manifest_path).read_text(encoding="utf-8"))["train"][variant]["dynamic_sampling"]
    generated = sum(e["groups_generated"] for e in events)
    kept = sum(len(e["kept"]) for e in events)
    filled = sum(len(e["filled"]) for e in events)
    print(f"\n[Dynamic Sampling] {len(events)} bước sinh: sinh {generated} nhóm, giữ {kept} nhóm có tín hiệu, "
          f"bù {filled} nhóm zero-std, bỏ {generated - kept - filled} nhóm")
    print(f"  bước chạm 3 vòng: {sum(e['rounds'] == 3 for e in events)}, "
          f"bước signal_rate = 0: {sum(e['signal_rate'] == 0 for e in events)}, "
          f"bước đầu tiên phải bù: {next((i * 2 + 1 for i, e in enumerate(events) if e['filled']), None)}")


if __name__ == "__main__":
    keys = ("reward", "frac_reward_zero_std", "entropy", "completions/mean_length", "completions/clipped_ratio")
    print("== S1 · verifier yếu điều khiển train")
    print("FPR trên data/hack_bank.jsonl:", false_positive_rates(rows("data/hack_bank.jsonl")))
    rollout_table("GRPO reward C1 (run chính)", RESULTS / "own" / "grpo_rollouts.jsonl")
    rollout_table("GRPO reward weak (S1)", RESULTS / "extra-weak" / "weak_rollouts.jsonl")
    log_table("GRPO reward C1", RESULTS / "own" / "grpo_log.jsonl", keys)
    log_table("GRPO reward weak", RESULTS / "extra-weak" / "weak_log.jsonl", keys)
    dev_report(RESULTS / "extra-weak" / "dev.jsonl", "weak", ("base", "grpo"))
    print("\n== S2 · ablation online_sampling (GRPO + Dynamic Sampling)")
    ds_report(RESULTS / "abl_online_sampling" / "manifest.json", "grpo")
    log_table("GRPO gốc", RESULTS / "own" / "grpo_log.jsonl", keys)
    log_table("GRPO + online_sampling", RESULTS / "abl_online_sampling" / "grpo_log.jsonl",
              (*keys, "ds/rounds", "ds/groups_generated", "ds/signal_rate"))
    dev_report(RESULTS / "abl_online_sampling" / "dev.jsonl", "abl_online_sampling", ("base", "grpo", "dapo"))
