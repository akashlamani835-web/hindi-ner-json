"""Writes run.ipynb for Google Colab (T4) or Kaggle (T4 x2). Every step skips
work whose output already exists, so it can be re-run after a disconnect."""
import json
md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s}
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
HELP = '''import os, subprocess, time, torch
os.makedirs("logs", exist_ok=True); os.makedirs("results", exist_ok=True); os.makedirs("runs", exist_ok=True)
GPUS = max(1, torch.cuda.device_count())
print("GPUs:", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])

def run(jobs):
    """jobs: [(name, command, output that proves it is done)]. Runs up to one job per GPU at a time."""
    jobs = [j for j in jobs if not os.path.exists(j[2])]
    for k in range(0, len(jobs), GPUS):
        batch, t = jobs[k:k + GPUS], time.time()
        ps = [subprocess.Popen(f"python {c} > logs/{n}.log 2>&1", shell=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": str(i)}) for i, (n, c, _) in enumerate(batch)]
        codes = [p.wait() for p in ps]
        for (n, _, _), c in zip(batch, codes):
            print(f"== {n}: exit {c}, {(time.time() - t) / 60:.1f} min"); print("".join(open(f"logs/{n}.log", encoding="utf-8").readlines()[-3:]))
        assert not any(codes), "a job failed, see logs/"'''
FP16 = '''FP16 = "--fp16" if open("logs/precision.log").read().count("NaN or inf logits: 0 of") and float(open("logs/precision.log").read().split("= ")[-1].split("%")[0]) >= 99.0 else ""
print("training precision:", "float16 autocast" if FP16 else "float32")'''
cells = [
 md("# Hindi NER as JSON: baseline, LoRA training and evaluation\nUse a T4 GPU. Each step skips work that is already done."),
 code("import os\nROOT = '/content/hindi-ner-json' if os.path.exists('/content') else '/kaggle/working/hindi-ner-json'\nif not os.path.exists(ROOT):\n    !git clone -q https://github.com/akashlamani835-web/hindi-ner-json.git {ROOT}\n%cd {ROOT}\n!git pull -q\n!pip -q install -r requirements.txt\n!mkdir -p raw && [ -f raw/hi.zip ] || curl -sL -o raw/hi.zip https://huggingface.co/datasets/ai4bharat/naamapadam/resolve/9d4f21ac57d11ed4f9ea64854fdc9f5618e61acc/data/hi_IndicNER_v1.0.zip\n!python -m pytest -q tests | tail -1\n!nvidia-smi --query-gpu=name,memory.total --format=csv"),
 code(HELP),
 md("## Precision check\nIs float16 safe for Gemma 3 on this GPU? Compares float16 GPU logits with float32 CPU logits."),
 code("if not os.path.exists('logs/precision.log'):\n    !python src/check_precision.py > logs/precision.log 2>&1\n!tail -3 logs/precision.log\n" + FP16),
 md("## Part 1: baseline\nZero-shot and 4-shot prompts are compared on validation data (machine labels); both are also run on test and reported."),
 code('run([("base_val_zero", "src/predict.py --split validation --out results/base_val_zero.jsonl", "results/base_val_zero.jsonl"),\n     ("base_val_few", "src/predict.py --split validation --shots 4 --out results/base_val_few.jsonl", "results/base_val_few.jsonl")])\n!python src/score_validation.py results/base_val_zero.jsonl results/base_val_few.jsonl\nrun([("base_test_zero", "src/predict.py --out results/base_test_zero.jsonl", "results/base_test_zero.jsonl"),\n     ("base_test_few", "src/predict.py --shots 4 --out results/base_test_few.jsonl", "results/base_test_few.jsonl")])'),
 md("## Part 3: training\nFiltered data with seeds 1 and 2, and unfiltered data of the same size with seed 1 (the ablation)."),
 code('TRAIN = "--epochs 1 " + FP16\nrun([(f"train_{k}_s{s}", f"src/train.py {TRAIN} --seed {s} --out runs/{k}_s{s}" + (" --train data/train_unfiltered.jsonl" if k == "unfiltered" else ""), f"runs/{k}_s{s}/training_log.json")\n     for k, s in (("filtered", 1), ("unfiltered", 1), ("filtered", 2))])'),
 md("## Part 4: test predictions"),
 code('run([(f"test_{r}", f"src/predict.py --adapter runs/{r} --out results/{r}.jsonl", f"results/{r}.jsonl") for r in ("filtered_s1", "unfiltered_s1", "filtered_s2")])\nfor f in ["base_test_zero", "base_test_few", "filtered_s1", "filtered_s2", "unfiltered_s1"]:\n    print("\\n#####", f); os.system(f"python src/scorer.py results/{f}.jsonl")'),
 code("!rm -rf runs/*/ckpt\n!tar czf outputs.tgz results runs logs\n!ls -la outputs.tgz\ntry:\n    from google.colab import files; files.download('outputs.tgz')\nexcept ImportError:\n    pass"),
]
json.dump({"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []}, "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}, open("run.ipynb", "w", encoding="utf-8"), indent=1)
