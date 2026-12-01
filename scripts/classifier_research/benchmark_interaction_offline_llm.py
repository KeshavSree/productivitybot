"""Run batched prompting against an existing local-only Ollama model. Never pull weights."""

import argparse
import hashlib
import json
import os
import random
import subprocess
import time
from urllib.request import Request, build_opener, ProxyHandler

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from .benchmark_interaction_risk import (
    OUT,
    titles,
    cats,
    partitions,
    features,
    instruction,
    choices,
    save,
    y,
)

URL = "http://127.0.0.1:18237"
client = build_opener(ProxyHandler({}))
MODEL = "qwen2.5:7b"


def call(path, body=None):
    req = Request(
        URL + path,
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Content-Type": "application/json"},
    )
    with client.open(req, timeout=360) as resp:
        return json.load(resp)


def run(seeds, methods):
    cache = OUT / "qwen-cache"
    cache.mkdir(exist_ok=True)
    for seed in seeds:
        for method in methods:
            results = []
            for tr, te in partitions(seed):
                a, b = features(tr, te)
                sim = cosine_similarity(b, a)
                # Form small validation batches with similar titles; all demonstrations come from tr.
                order = np.argsort([cats[i] for i in te], kind="stable")
                pred = np.zeros((len(te), 2), dtype=int)
                for j in range(0, len(te), 6):
                    batch = order[j : j + 6]
                    target = te[batch]
                    rank = np.argsort(-sim[batch].max(axis=0), kind="stable")
                    examples = tr[rank[:12]] if method == "nearest" else []
                    if method == "random":
                        examples = random.Random(42 + int(target[0])).sample(
                            list(tr), 12
                        )
                    demo = [[titles[i], cats[i], *map(int, y[i])] for i in examples]
                    data = dict(
                        examples=demo,
                        targets=[
                            [n + 1, titles[i], cats[i]] for n, i in enumerate(target)
                        ],
                    )
                    prompt = (
                        instruction
                        + " Return each target number with its interaction and risk integers. Options start at 1 in the order given.\n"
                        + json.dumps(
                            {"interaction": choices[0], "risk": choices[1], **data},
                            ensure_ascii=False,
                        )
                    )
                    keys = [str(i + 1) for i in range(len(batch))]
                    vals = {
                        "type": "object",
                        "properties": {
                            k: {
                                "type": "string",
                                "enum": [
                                    f"{i}{j}" for i in range(1, 5) for j in range(1, 4)
                                ],
                            }
                            for k in keys
                        },
                        "required": keys,
                        "additionalProperties": False,
                    }
                    prompt += "\nUse one two-digit string per target: first digit interaction, second digit risk."
                    body = dict(
                        model=MODEL,
                        prompt=prompt,
                        stream=False,
                        format=vals,
                        options=dict(
                            temperature=0, seed=42, num_ctx=4096, num_predict=512
                        ),
                    )
                    path = cache / (
                        hashlib.sha256(json.dumps(body).encode()).hexdigest() + ".json"
                    )
                    if path.exists():
                        answer = json.loads(path.read_text())
                    else:
                        answer = json.loads(call("/api/generate", body)["response"])
                    assert set(answer) == set(keys)
                    for k in keys:
                        interaction, risk = map(int, answer[k])
                        assert 1 <= interaction <= 4 and 1 <= risk <= 3
                        pred[batch[int(k) - 1]] = [interaction, risk]
                    path.write_text(json.dumps(answer))
                results.append((te, pred))
            save("local_qwen_" + method, seed, results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", nargs="+", default=["42", "17", "91"])
    p.add_argument("--methods", nargs="+", default=["zero", "nearest", "random"])
    a = p.parse_args()
    env = dict(
        os.environ,
        OLLAMA_HOST="127.0.0.1:18237",
        OLLAMA_NO_CLOUD="1",
        OLLAMA_MAX_LOADED_MODELS="1",
    )
    with open(os.devnull, "w") as null:
        server = subprocess.Popen(
            ["ollama", "serve"], env=env, stdout=null, stderr=null
        )
        try:
            for _ in range(40):
                if server.poll() is not None:
                    raise RuntimeError("Temporary local listener could not start")
                try:
                    models = call("/api/tags")["models"]
                    break
                except OSError:
                    time.sleep(0.5)
            else:
                raise RuntimeError("Temporary local listener unavailable")
            assert MODEL in {m["name"] for m in models}
            run(a.seeds, a.methods)
        finally:
            server.terminate()
            server.wait(timeout=30)
