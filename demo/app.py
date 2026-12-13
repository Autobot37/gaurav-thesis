"""Live demo: Decider-2B on exam questions, with negative-marking interpretation.

    modal deploy demo/app.py        # public URL is printed
    modal serve demo/app.py         # temporary dev URL

The GPU container only runs the model (one forward pass, temperature 1). Everything else
(calibrated probabilities, skip threshold, conformal set, plain-language reading) is computed
in the page from the thesis's fitted numbers in stats.json.
"""
import json, pathlib, time
import modal

MODEL_ID = "Mapika/decider-2b"
REVISION = "7614a6c"          # v12, same as the thesis run
QUESTION = "Which option is the correct answer to this exam question?"
HERE = pathlib.Path(__file__).parent

gpu_image = (modal.Image.debian_slim(python_version="3.11")
             .pip_install("torch==2.8.0", "transformers>=5", "flash-linear-attention", "decider-ai==1.10.0",
                          "huggingface_hub", "numpy", "accelerate"))
web_image = (modal.Image.debian_slim(python_version="3.11")
             .pip_install("fastapi[standard]")
             .add_local_file(HERE / "index.html", "/app/index.html")
             .add_local_file(HERE / "examples.json", "/app/examples.json")
             .add_local_file(HERE / "stats.json", "/app/stats.json"))

app = modal.App("decider-exam-demo")
hf_cache = modal.Volume.from_name("decider-demo-hf-cache", create_if_missing=True)


@app.cls(image=gpu_image, gpu="L4", volumes={"/root/.cache/huggingface": hf_cache},
         scaledown_window=300, max_containers=1, timeout=600)
@modal.concurrent(max_inputs=1)
class Model:
    @modal.enter()
    def load(self):
        from huggingface_hub import snapshot_download
        from decider.infer import Decider
        path = snapshot_download(MODEL_ID, revision=REVISION)
        hf_cache.commit()
        self.d = Decider(path, use_graphs=False)
        self.d.T, self.d.T_by_type = 1.0, {}          # raw probabilities; the page applies the shipped T

    @modal.method()
    def ping(self):
        return True

    @modal.method()
    def decide(self, question: str, options: list[str]) -> list[float]:
        res = self.d.decide_batch([(question, [{"question": QUESTION, "options": options}])], max_ctx_tokens=4096)
        return [float(x) for x in res[0][0]["probs_list"]]


@app.function(image=web_image, max_containers=1)
@modal.concurrent(max_inputs=50)
@modal.asgi_app()
def web():
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import HTMLResponse
    from pydantic import BaseModel, Field

    page = (open("/app/index.html", encoding="utf-8").read()
            .replace("__EXAMPLES__", open("/app/examples.json", encoding="utf-8").read())
            .replace("__STATS__", open("/app/stats.json", encoding="utf-8").read()))
    api = FastAPI(docs_url=None, redoc_url=None)

    class Req(BaseModel):
        question: str = Field(min_length=3, max_length=2000)
        options: list[str] = Field(min_length=4, max_length=4)

    @api.get("/", response_class=HTMLResponse)
    def index():
        return page

    @api.post("/api/warm")
    async def warm():
        Model().ping.spawn()                       # start the GPU container while the user types
        return {"ok": True}

    @api.post("/api/decide")
    async def decide(req: Req):
        opts = [o.strip() for o in req.options]
        if any(not o or len(o) > 300 for o in opts) or len({o.lower() for o in opts}) < 4:
            raise HTTPException(422, "Give four different, non-empty options of at most 300 characters.")
        t = time.time()
        probs = await Model().decide.remote.aio(req.question.strip(), opts)
        return {"probs_raw": probs, "seconds": time.time() - t}

    return api
