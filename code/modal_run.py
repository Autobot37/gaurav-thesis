"""Run Decider-2B once over every question on a Modal GPU and cache the raw outputs.

    modal run code/modal_run.py --n 20            # smoke test on 20 questions (+ batching check)
    modal run code/modal_run.py                   # full run -> results/outputs.jsonl

Inference is a single deterministic forward pass per question (no sampling), so there is no seed
to vary. Each question is scored twice in the same job:
  probs_shipped : the model's own decider_config.json temperature (what a user of the model gets)
  probs_T1      : temperature 1.0, i.e. softmax of the raw option-letter logits (used for recalibration)
"""
import json, os, time, pathlib
import modal

MODEL_ID = "Mapika/decider-2b"
REVISION = "7614a6c"            # v12 (2026-10-20), pinned
GPU = "L4"
QUESTION = "Which option is the correct answer to this exam question?"

image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch==2.8.0", "transformers>=5", "flash-linear-attention", "decider-ai==1.10.0",
                      "huggingface_hub", "numpy", "accelerate"))
app = modal.App("thesis-decider-exams", image=image)
hf_cache = modal.Volume.from_name("thesis-hf-cache", create_if_missing=True)


def make_request(item):
    return (item["question"], [{"question": QUESTION, "options": item["options"]}])


@app.function(gpu=GPU, timeout=14400, volumes={"/root/.cache/huggingface": hf_cache})
def run(items: list, batch_size: int = 1, check_batching: bool = False):
    import torch, transformers, decider, importlib.metadata as md
    from huggingface_hub import snapshot_download
    from decider.infer import Decider

    t0 = time.time()
    path = snapshot_download(MODEL_ID, revision=REVISION)
    hf_cache.commit()
    cfg = json.load(open(os.path.join(path, "decider_config.json")))
    d = Decider(path, use_graphs=False)                           # eager torch path, bf16 on CUDA
    shipped = (d.T, d.T_by_type)
    load_s = time.time() - t0

    def score(its, bs, raw):
        d.T, d.T_by_type = (1.0, {}) if raw else shipped          # raw: softmax(logits / 1)
        out = []
        for i in range(0, len(its), bs):
            res = d.decide_batch([make_request(x) for x in its[i:i + bs]], max_ctx_tokens=4096)
            out += [r[0]["probs_list"] for r in res]
        return out

    t1 = time.time()
    p_ship = score(items, batch_size, raw=False)
    p_raw = score(items, batch_size, raw=True)
    infer_s = time.time() - t1

    batching = None
    if check_batching:                                            # does padding/batching change probabilities?
        single = score(items, 1, raw=True)
        batching = max(abs(a - b) for s, r in zip(single, p_raw) for a, b in zip(s, r))
    cfg["_effective_shipped_T"] = [shipped[0], shipped[1]]

    meta = {"model": MODEL_ID, "revision": REVISION, "decider_config": cfg, "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__, "transformers": transformers.__version__, "decider_ai": md.version("decider-ai"),
            "dtype": "bfloat16", "batch_size": batch_size, "prompt_question": QUESTION, "n": len(items),
            "load_seconds": round(load_s, 1), "inference_seconds": round(infer_s, 1),
            "max_abs_diff_batch_vs_single": batching, "run_date_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())}
    rows = [{"id": x["id"], "probs_shipped": a, "probs_T1": b} for x, a, b in zip(items, p_ship, p_raw)]
    return {"meta": meta, "rows": rows}


@app.local_entrypoint()
def main(n: int = 0, batch_size: int = 1):
    root = pathlib.Path(__file__).resolve().parent.parent
    items = [json.loads(l) for l in open(root / "data" / "questions.jsonl", encoding="utf-8")]
    if n:
        items = items[::max(1, len(items) // n)][:n]               # spread over all three exams
    out = run.remote(items, batch_size=batch_size, check_batching=bool(n))
    res = root / "results"; res.mkdir(exist_ok=True)
    tag = f"smoke{n}" if n else "outputs"
    with open(res / f"{tag}.jsonl", "w", encoding="utf-8") as f:
        for r in out["rows"]:
            f.write(json.dumps(r) + "\n")
    json.dump(out["meta"], open(res / f"{tag}_meta.json", "w"), indent=1)
    print(json.dumps(out["meta"], indent=1)[:2500])
    gold = {x["id"]: x["answer"] for x in items}
    acc = sum(max(range(len(r["probs_T1"])), key=r["probs_T1"].__getitem__) == gold[r["id"]] for r in out["rows"]) / len(out["rows"])
    print(f"accuracy on these {len(out['rows'])} questions: {acc:.3f}")
