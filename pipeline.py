"""Runs every GPU step in order and skips steps whose output exists, so it can
be restarted after a disconnect. After each stage it packs the new results into
stage_<name>.tgz (and downloads it when run inside Colab with %run)."""
import json, os, subprocess, sys, time

FP16 = "--fp16" if os.path.exists("logs/precision.log") and "NaN or inf logits: 0 of" in open("logs/precision.log").read() else ""
VAL_ROWS = 500  # validation rows used to choose the baseline prompt


def sh(name, cmd, done):
    if os.path.exists(done):
        print(f"skip {name}: {done} exists"); return
    t = time.time(); print(f"run {name}: {cmd}", flush=True)
    code = subprocess.call(f"{sys.executable} {cmd} > logs/{name}.log 2>&1", shell=True)
    tail = "".join(open(f"logs/{name}.log", encoding="utf-8").readlines()[-3:])
    print(f"  exit {code} after {(time.time() - t) / 60:.1f} min\n{tail}", flush=True)
    if code: raise SystemExit(f"{name} failed, see logs/{name}.log")


def score(name, lenient=False, baseline=None):
    out = f"results/{name}{'_lenient' if lenient else ''}.score.json"
    extra = (" --lenient" if lenient else "") + (f" --baseline results/{baseline}.jsonl" if baseline else "")
    subprocess.call(f"{sys.executable} src/scorer.py results/{name}.jsonl --json {out}{extra} | tee logs/score_{name}{'_lenient' if lenient else ''}.txt", shell=True)


def choose_baseline():
    """The prompt with the higher strict F1 on the validation rows (machine labels)."""
    sys.path.insert(0, "src")
    from scorer import parse, read_predictions, score as score_rows
    gold = [parse(json.loads(l)["output"]) for l in open("data/validation.jsonl", encoding="utf-8")]
    f1 = {}
    for name in ("zero", "few"):
        out = read_predictions(f"results/base_val_{name}.jsonl")
        f1[name] = score_rows(gold[:len(out)], out)[0]["ALL"]["f1"]
    json.dump(f1, open("results/baseline_choice.json", "w"), indent=1)
    return "base_test_" + max(f1, key=f1.get)


def pack(stage, paths):
    files = " ".join(p for p in paths if os.path.exists(p))
    subprocess.call(f"tar czf stage_{stage}.tgz {files} logs", shell=True)
    try:
        from google.colab import files as colab_files
        colab_files.download(f"stage_{stage}.tgz")
    except Exception as e:
        print("download not available here:", type(e).__name__)


def main():
    for d in ("logs", "results", "runs"): os.makedirs(d, exist_ok=True)
    print("precision:", "float16 autocast" if FP16 else "float32")
    # Part 1: baseline. The prompt (zero-shot or 4-shot) is chosen on validation rows.
    sh("base_val_zero", f"src/predict.py --split validation --limit {VAL_ROWS} --out results/base_val_zero.jsonl", "results/base_val_zero.jsonl")
    sh("base_val_few", f"src/predict.py --split validation --limit {VAL_ROWS} --shots 4 --out results/base_val_few.jsonl", "results/base_val_few.jsonl")
    subprocess.call(f"{sys.executable} src/score_validation.py results/base_val_zero.jsonl results/base_val_few.jsonl | tee logs/baseline_choice.txt", shell=True)
    best = choose_baseline()
    print("baseline prompt chosen on validation:", best, flush=True)
    for shots, name in ((0, "base_test_zero"), (4, "base_test_few")):
        sh(name, f"src/predict.py --shots {shots} --out results/{name}.jsonl", f"results/{name}.jsonl")
        score(name); score(name, lenient=True)
    pack("baseline", ["results"])
    # Parts 3 and 4: training runs, each followed by its test predictions. With two GPUs
    # (Kaggle T4 x2) the runs that are not done yet go two at a time, one per GPU.
    import torch
    gpus = max(1, torch.cuda.device_count())
    todo = [(k, s) for k, s in (("filtered", 1), ("unfiltered", 1), ("filtered", 2)) if not os.path.exists(f"results/{k}_s{s}.jsonl")]
    for i in range(0, len(todo), gpus):
        group, procs = todo[i:i + gpus], []
        for gpu, (kind, seed) in enumerate(group):
            run = f"{kind}_s{seed}"
            data = " --train data/train_unfiltered.jsonl" if kind == "unfiltered" else ""
            steps = [] if os.path.exists(f"runs/{run}/training_log.json") else [f"src/train.py --epochs 1 {FP16} --seed {seed} --out runs/{run}{data} > logs/train_{run}.log 2>&1"]
            steps.append(f"src/predict.py --adapter runs/{run} --out results/{run}.jsonl > logs/test_{run}.log 2>&1")
            cmd = " && ".join(f"{sys.executable} {c}" for c in steps)
            print(f"run {run} on GPU {gpu}", flush=True)
            procs.append((run, subprocess.Popen(cmd, shell=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)})))
        for run, p in procs:
            code = p.wait()
            print(f"  {run}: exit {code}", flush=True)
            subprocess.call(f"rm -rf runs/{run}/ckpt", shell=True)
            if code == 0:
                score(run, baseline=best)
                pack(run, ["results", f"runs/{run}"])
        if any(p.returncode for _, p in procs): raise SystemExit("a run failed, see logs/")
    # Same-machine check: the seed 1 adapter (trained on Colab) is downloaded from the GitHub
    # release and run here, so every system can be compared on one software setup.
    subprocess.call(f"{sys.executable} -c \"import torch, transformers, peft, sys; print(sys.version.split()[0], torch.__version__, transformers.__version__, peft.__version__, torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')\" > logs/env_{os.uname().nodename}.txt", shell=True)
    if not os.path.exists("runs/filtered_s1/adapter_model.safetensors") and not os.path.exists("results/filtered_s1_here.jsonl"):
        subprocess.call("curl -sL -o s1.zip https://github.com/akashlamani835-web/hindi-ner-json/releases/download/adapter-filtered-s1/adapter_filtered_s1.zip && python -m zipfile -e s1.zip runs_release && rm s1.zip", shell=True)
        sh("test_filtered_s1_here", "src/predict.py --adapter runs_release/filtered_s1 --out results/filtered_s1_here.jsonl", "results/filtered_s1_here.jsonl")
        score("filtered_s1_here", baseline=best)
        pack("filtered_s1_here", ["results", "logs"])
    # Kaggle (PyTorch 2.11) returned 3 corrupted batches of 32 for every model, the same
    # 96 rows each time. Those rows are run again one sentence at a time (no padding),
    # for every model, and all other rows are kept as they were.
    if os.path.exists("results/kaggle_broken_rows.json"):
        for run, folder in (("filtered_s1_here", "runs_release/filtered_s1"), ("filtered_s2", "runs_release/filtered_s2"), ("unfiltered_s1", "runs_release/unfiltered_s1")):
            if os.path.exists(f"results/{run}_fixed.jsonl"): continue
            if not os.path.exists(f"{folder}/adapter_model.safetensors"):
                name = folder.split("/")[1]
                tag = {"filtered_s1": "adapter-filtered-s1"}.get(name, f"adapter-{name}")
                subprocess.call(f"curl -sL -o a.zip https://github.com/akashlamani835-web/hindi-ner-json/releases/download/{tag}/adapter_{name}.zip && {sys.executable} -m zipfile -e a.zip runs_release && rm a.zip", shell=True)
            sh(f"fix_{run}", f"src/predict.py --adapter {folder} --batch 1 --redo-rows results/kaggle_broken_rows.json --keep results/{run}.jsonl --out results/{run}_fixed.jsonl", f"results/{run}_fixed.jsonl")
            score(f"{run}_fixed", baseline=best)
        pack("fixed", ["results", "logs"])
    print("all stages done")


if __name__ == "__main__":
    main()
