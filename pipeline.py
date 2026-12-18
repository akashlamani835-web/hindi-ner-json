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
    # Parts 3 and 4: training runs, each followed by its test predictions.
    for kind, seed in (("filtered", 1), ("unfiltered", 1), ("filtered", 2)):
        run = f"{kind}_s{seed}"
        data = " --train data/train_unfiltered.jsonl" if kind == "unfiltered" else ""
        sh(f"train_{run}", f"src/train.py --epochs 1 {FP16} --seed {seed} --out runs/{run}{data}", f"runs/{run}/training_log.json")
        subprocess.call(f"rm -rf runs/{run}/ckpt", shell=True)
        sh(f"test_{run}", f"src/predict.py --adapter runs/{run} --out results/{run}.jsonl", f"results/{run}.jsonl")
        score(run, baseline=best)
        pack(run, ["results", f"runs/{run}"])
    print("all stages done")


if __name__ == "__main__":
    main()
