"""Bonus S1 + S2 trên GPU: train hai run phụ (seed 22, 60 bước), sinh completion dev, đóng zip.

- S1 `extra-weak`: GRPO với reward = verifier yếu (`--variant weak`), cùng 240 ID `train_grpo`.
- S2 `abl_online_sampling`: GRPO + Dynamic Sampling (`configs/ablation/online_sampling.yaml`).

Chạy từ gốc repo sau ô cài đặt của notebook Kaggle (đã pip install và make-data):
    python submission/stretch/bonus_gpu.py
Có 2 GPU thì hai run chạy song song, mỗi run một GPU; 1 GPU thì chạy lần lượt.
Run nào đã xong (có adapter và dev.jsonl) thì bỏ qua, nên chạy lại được sau khi phiên bị ngắt.
Kết quả: OUT/t3d22-bonus.zip chứa results/<run>/ (log, rollout, manifest, dev.jsonl), không chứa adapter.
"""
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # chạy như script vẫn import được gpu/, rlvr/
OUT = Path(os.environ.get("T3D22_OUT", "/kaggle/working/t3d22"))
PRECISION = os.environ.get("T3D22_PRECISION", "fp16")
JOBS = {  # tên run -> (tham số gpu.run, variant, nhãn checkpoint trong dev.jsonl)
    "extra-weak": (["--variant", "weak"], "weak", "weak"),
    "abl_online_sampling": (["--variant", "grpo", "--override",
                             "configs/ablation/online_sampling.yaml"], "grpo", "abl_online_sampling"),
}


def paths(name):
    return OUT / "results" / name, OUT / "adapters" / name


def run_job(name):
    """Train rồi sinh dev cho một run, mỗi bước một tiến trình để giải phóng VRAM."""
    extra, variant, label = JOBS[name]
    run_dir, adapter_dir = paths(name)
    adapter = adapter_dir / variant
    if not (adapter / "adapter_model.safetensors").is_file():
        subprocess.run([sys.executable, "-m", "gpu.run", "--action", "train", *extra,
                        "--precision", PRECISION, "--run-dir", run_dir, "--adapter-dir", adapter_dir],
                       check=True)
    if not (run_dir / "dev.jsonl").is_file():
        subprocess.run([sys.executable, __file__, "--generate", run_dir, adapter, label], check=True)


def generate(run_dir, adapter, label, tasks=None, **load_kwargs):
    """Giống `gpu.run generate` cho một checkpoint: cùng DECODING, cùng seed, cùng batch 12."""
    from transformers import set_seed
    from gpu.generation import batches, load_model
    from rlvr.evidence import json_line, read_jsonl
    from rlvr.prompting import DECODING

    tasks = tasks or read_jsonl("results/data/dev.jsonl")
    set_seed(DECODING["seed"])
    model, tokenizer = load_model(PRECISION, adapter, **load_kwargs)
    path = Path(run_dir) / "dev.jsonl"
    staged = path.with_suffix(".tmp")
    started = time.monotonic()
    with staged.open("w", encoding="utf-8", newline="\n") as stream:
        for row in batches(model, tokenizer, tasks, samples=DECODING["n"],
                           temperature=DECODING["temperature"],
                           max_new_tokens=DECODING["max_new_tokens"], batch_size=12,
                           checkpoint=label, source="own", greedy=True):
            stream.write(json_line(row))
    staged.replace(path)
    print(f"Sinh dev {label}: {time.monotonic() - started:.1f} s -> {path}", flush=True)


def gpu_count():
    # nvidia-smi bỏ qua CUDA_VISIBLE_DEVICES (notebook đặt "0"), nên đếm được GPU vật lý.
    if not shutil.which("nvidia-smi"):
        return 1
    result = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True)
    return max(1, result.stdout.count("GPU "))


def main():
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    gpus = gpu_count()
    print(f"{gpus} GPU, chạy {'song song' if gpus > 1 else 'lần lượt'}: {', '.join(JOBS)}", flush=True)
    names = list(JOBS)
    waves = [names] if gpus > 1 else [[name] for name in names]
    for wave in waves:
        procs = {}
        for index, name in enumerate(wave):
            log = (OUT / "logs" / f"{name}.log").open("a", encoding="utf-8")
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(index))
            procs[name] = subprocess.Popen([sys.executable, __file__, "--job", name],
                                           stdout=log, stderr=subprocess.STDOUT, env=env)
        while any(proc.poll() is None for proc in procs.values()):
            time.sleep(60)
            for name in procs:
                lines = (OUT / "logs" / f"{name}.log").read_text(encoding="utf-8").splitlines()
                print(f"[{time.strftime('%H:%M:%S')}] {name}: {lines[-1][:150] if lines else '...'}",
                      flush=True)
        failed = [name for name, proc in procs.items() if proc.returncode]
        if failed:
            for name in failed:
                print(f"--- {name} lỗi, 40 dòng cuối log:")
                print("\n".join((OUT / "logs" / f"{name}.log").read_text(encoding="utf-8")
                                .splitlines()[-40:]))
            raise SystemExit(1)
    export = OUT / "bonus_export"
    shutil.rmtree(export, ignore_errors=True)
    for name in names:
        shutil.copytree(paths(name)[0], export / "results" / name,
                        ignore=shutil.ignore_patterns("trainer", "smoke", "*.tmp", ".manifest.lock"))
    print(shutil.make_archive(str(OUT / "t3d22-bonus"), "zip", root_dir=export))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--job"]:
        run_job(sys.argv[2])
    elif sys.argv[1:2] == ["--generate"]:
        generate(*sys.argv[2:5])
    else:
        main()
