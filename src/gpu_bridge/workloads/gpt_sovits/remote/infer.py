"""GPT-SoVITS inference process. Runs inside the isolated venv made by setup.py, never in the host's Python.

One-shot (Colab):   infer.py --repo DIR --device cuda --request req.json --result res.json
Warm (local GPU):   infer.py --repo DIR --device cuda --serve
    Reads one JSON request per line on stdin and answers with one JSON line on stdout. The first line
    it writes is {"ready": true, ...}. The models stay loaded until stdin closes.

Request: {"text", "text_lang", "ref_audio", "prompt_text", "prompt_lang", "out",
          "seed"?, "speed"?, "gpt_weights"?, "sovits_weights"?}
Upstream prints the text it speaks, so everything it writes to stdout is discarded.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import types


class Engine:
    def __init__(self, repo: str, device: str, model_version: str):
        t0 = time.perf_counter()
        os.chdir(repo)  # upstream resolves models and modules relative to the working directory
        sys.path[:0] = [repo, os.path.join(repo, "GPT_SoVITS")]
        # tools/my_utils.py imports gradio for the web UI only; the web UI isn't installed.
        sys.modules.setdefault("gradio", types.ModuleType("gradio"))
        # jieba_fast is a compiled drop-in for jieba (Mandarin only); aliasing it avoids needing a compiler.
        import jieba
        import jieba.posseg

        sys.modules.setdefault("jieba_fast", jieba)
        sys.modules.setdefault("jieba_fast.posseg", jieba.posseg)
        import torch

        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA_UNAVAILABLE")
        from TTS_infer_pack.TTS import TTS, TTS_Config

        self.torch, self.device = torch, device
        base = dict(TTS_Config.default_configs[model_version], device=device, is_half=device == "cuda")
        self.default = (base["t2s_weights_path"], base["vits_weights_path"])
        self.loaded = self.default
        self.tts = TTS(TTS_Config({"custom": base}))
        self.info = {"device": device, "torch": torch.__version__, "cuda": torch.version.cuda,
                     "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
                     "load_seconds": round(time.perf_counter() - t0, 2)}

    def _weights(self, req: dict) -> None:
        want = (req.get("gpt_weights") or self.default[0], req.get("sovits_weights") or self.default[1])
        if want[0] != self.loaded[0]:
            self.tts.init_t2s_weights(want[0])
        if want[1] != self.loaded[1]:
            self.tts.init_vits_weights(want[1])
        self.loaded = want

    def synthesize(self, req: dict) -> dict:
        import numpy as np
        import soundfile

        cuda = self.torch.cuda if self.device == "cuda" else None
        self._weights(req)
        if cuda:
            cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        chunks = list(self.tts.run({
            "text": req["text"], "text_lang": req["text_lang"], "ref_audio_path": req["ref_audio"],
            "prompt_text": req.get("prompt_text") or "", "prompt_lang": req.get("prompt_lang") or "",
            "text_split_method": "cut5", "batch_size": 1, "seed": req.get("seed", -1),
            "speed_factor": req.get("speed", 1.0), "top_k": 15,
        }))
        seconds = time.perf_counter() - t0
        rate = chunks[0][0] if chunks else 0
        audio = np.concatenate([c[1] for c in chunks]) if chunks else np.zeros(0)
        if not audio.size or not np.any(audio):  # upstream returns one second of silence when it has nothing to say
            return {"ok": False, "code": "SYNTHESIS_FAILED", "message": "The model produced no speech for this text"}
        soundfile.write(req["out"], audio, rate, subtype="PCM_16")
        return {"ok": True, "generation_seconds": round(seconds, 3), "sample_rate": int(rate),
                "model_version": self.tts.configs.version,
                "peak_vram_mb": round(cuda.max_memory_allocated() / 2**20) if cuda else None}


def failure(e: BaseException) -> dict:
    if "out of memory" in str(e).lower():
        return {"ok": False, "code": "OUT_OF_MEMORY", "message": "The GPU ran out of memory"}
    if "CUDA_UNAVAILABLE" in str(e):
        return {"ok": False, "code": "NO_GPU", "message": "PyTorch cannot use a CUDA GPU on this runtime"}
    # Upstream messages can quote the input, so only the exception type leaves this process.
    where = e.__traceback__
    while where and where.tb_next:
        where = where.tb_next
    at = f" at {os.path.basename(where.tb_frame.f_code.co_filename)}:{where.tb_lineno}" if where else ""
    return {"ok": False, "code": "SYNTHESIS_FAILED", "message": f"{type(e).__name__}{at}"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    ap.add_argument("--model-version", default="v2ProPlus")
    ap.add_argument("--serve", action="store_true")
    ap.add_argument("--request")
    ap.add_argument("--result")
    a = ap.parse_args()
    os.environ.setdefault("TQDM_DISABLE", "1")
    sys.argv = sys.argv[:1]  # upstream inspects argv

    replies = os.fdopen(os.dup(1), "w", encoding="utf-8")
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 1)
    for stream in (sys.stdout, sys.stderr):  # upstream prints Chinese, which Windows code pages reject
        stream.reconfigure(encoding="utf-8", errors="replace")

    def reply(obj: dict) -> None:
        replies.write(json.dumps(obj) + "\n")
        replies.flush()

    if a.serve:
        try:
            engine = Engine(a.repo, a.device, a.model_version)
        except Exception as e:
            reply({"ready": False, **failure(e)})
            return 1
        reply({"ready": True, **engine.info})
        for line in sys.stdin.buffer:
            try:
                reply(engine.synthesize(json.loads(line)))
            except Exception as e:
                reply(failure(e))
        return 0

    with open(a.request, encoding="utf-8") as f:
        req = json.load(f)
    try:
        engine = Engine(a.repo, a.device, a.model_version)
        res = {**engine.synthesize(req), "runtime": engine.info}
    except Exception as e:
        res = failure(e)
    with open(a.result, "w", encoding="utf-8") as f:
        json.dump(res, f)
    return 0


if __name__ == "__main__":
    sys.exit(main())
