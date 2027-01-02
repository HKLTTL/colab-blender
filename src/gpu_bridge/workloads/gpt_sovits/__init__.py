"""GPT-SoVITS speech synthesis from operator-managed voice profiles. Inference only."""

from __future__ import annotations

import json
import queue
import subprocess
import threading
import time
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator

from ...context import Check, Plan
from ...errors import BridgeError
from ...processes import kill_tree, spawn_tree
from ...remote.run_job import gpu_info
from ..base import Input, Operation, Output, Workload
from . import audio
from .remote import setup
from .voices import Voices

INFER = Path(__file__).parent / "remote" / "infer.py"

# Public language -> upstream identifier. Upstream's "yue" reads Latin words inside Cantonese as English;
# its stricter "all_yue" does not.
LANGUAGES = {"en": "en", "yue": "yue"}


class Limits(Input):
    maxDurationSeconds: float | None = Field(None, gt=0)
    maxBytes: int | None = Field(None, gt=0)


class Synthesize(Input):
    voiceProfileId: str = Field(max_length=64)
    text: str = Field(min_length=1)
    language: Literal["en", "yue"]
    outputFormat: Literal["mp3", "wav"] = "mp3"
    bitrateKbps: Literal[48, 64, 96, 128, 160] = Field(96, description="MP3 only; output is mono")
    speed: float = Field(1.0, ge=0.6, le=1.65)
    seed: int = Field(-1, ge=-1, lt=2**32, description="-1: random")
    limits: Limits = Field(default_factory=Limits, description="the job fails, without truncating, when exceeded")

    @field_validator("text")
    @classmethod
    def _speakable(cls, v: str) -> str:
        v = v.strip()
        if not any(c.isalnum() for c in v):
            raise ValueError("contains nothing to speak")
        if any(ord(c) < 32 and c not in "\n\t" for c in v):
            raise ValueError("contains control characters")
        return v


class WarmEngine:
    """An infer.py process that keeps the models loaded between jobs."""

    def __init__(self, home: Path, device: str, log_path: Path):
        self.home, self.device, self.log_path = str(home), device, log_path
        self.proc: subprocess.Popen | None = None
        self.info: dict = {}
        self._replies: queue.Queue[dict | None] = queue.Queue()

    def _start(self) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._replies = queue.Queue()
        with open(self.log_path, "w", encoding="utf-8") as err:
            self.proc = spawn_tree(
                [setup.venv_python(self.home), str(INFER),
                 "--repo", setup.repo_dir(self.home), "--device", self.device, "--serve"],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err)
        threading.Thread(target=self._read, args=(self.proc, self._replies), daemon=True).start()

    @staticmethod
    def _read(proc: subprocess.Popen, replies: queue.Queue) -> None:
        for line in proc.stdout:
            try:
                replies.put(json.loads(line))
            except ValueError:
                break
        replies.put(None)

    def _reply(self, cancel: threading.Event) -> dict:
        while not cancel.is_set():
            try:
                reply = self._replies.get(timeout=0.5)
            except queue.Empty:
                continue
            if reply is None:
                self.close()
                raise BridgeError("RUNTIME_LOST", "The inference process stopped unexpectedly",
                                  f"See {self.log_path.name} in the bridge's log directory.")
            return reply
        self.close()  # inference cannot be interrupted, so the process goes
        raise BridgeError("CANCELLED", "Stopped during synthesis")

    def synthesize(self, request: dict, cancel: threading.Event, on_stage) -> dict:
        if self.proc is None or self.proc.poll() is not None:
            on_stage("load_models")
            self._start()
            self.info = self._reply(cancel)
            if not self.info.pop("ready"):
                self.close()
                raise BridgeError(self.info["code"], self.info["message"])
        on_stage("synthesize")
        try:
            self.proc.stdin.write(json.dumps(request).encode() + b"\n")
            self.proc.stdin.flush()
        except OSError:
            pass  # the process is gone; _reply reports it
        res = self._reply(cancel)
        if not res.pop("ok"):
            if res["code"] == "OUT_OF_MEMORY":
                self.close()  # start clean next time
            raise BridgeError(res["code"], res["message"])
        return {**res, "runtime": self.info}

    def close(self) -> None:
        if self.proc:
            kill_tree(self.proc)
            self.proc = None


def scaffold(name: str) -> dict[str, str]:
    return {"job.yaml": """workload: gpt-sovits
operation: synthesize
backend: local                   # local | colab
input:                           # docs/GPT_SOVITS.md
  voiceProfileId: my-voice       # a folder in voices/
  text: "Welcome back, traveller."
  language: en                   # en | yue
  outputFormat: mp3              # mp3 | wav
"""}


class GptSovitsWorkload(Workload):
    id = "gpt-sovits"
    version = setup.RELEASE
    dependencies = {"GPT-SoVITS": setup.COMMIT, "model": setup.MODEL_VERSION, "modelRevision": setup.MODEL_REVISION,
                    "python": setup.PYTHON, "torch": "2.7.0"}
    licenses = {"GPT-SoVITS": "MIT", "pretrained models": "MIT (as tagged by the model repository)"}
    resources = {"gpu": "NVIDIA CUDA", "minVramGb": "6 (estimate, not measured)", "disk": "about 10 GB",
                 "cpuFallback": "explicit opt-in: GPU_BRIDGE_GPT_SOVITS_DEVICE=cpu, local backend only"}
    operations = {"synthesize": Operation("Speak one line with a voice profile", Synthesize,
                                          ("audio/mpeg", "audio/wav"), ("local", "colab"))}
    templates = {"synthesize": scaffold}

    def __init__(self, settings):
        super().__init__(settings)
        self.home = settings.path("GPT_SOVITS_HOME", "~/.gpu-bridge/gpt-sovits")
        self.device = settings.get("GPT_SOVITS_DEVICE", "cuda")
        if self.device not in ("cuda", "cpu"):
            raise BridgeError("CONFIG", "GPU_BRIDGE_GPT_SOVITS_DEVICE must be cuda or cpu")
        self.max_text_chars = settings.number("GPT_SOVITS_MAX_TEXT_CHARS", 300)
        self.voices = Voices(settings.path("VOICES_DIR", "voices"))
        self.engine = WarmEngine(self.home, self.device, settings.state_dir / "logs" / "gpt-sovits.log")

    def check(self, operation, data: Synthesize, client, backend, artifact) -> None:
        if len(data.text) > self.max_text_chars:
            raise BridgeError("TEXT_TOO_LONG", f"text has {len(data.text)} characters; the limit is "
                              f"{self.max_text_chars}", "Shorten the text or split it into several jobs.")
        profile, _ = self.voices.for_client(data.voiceProfileId, client)
        if data.language not in profile.languages:
            raise BridgeError("UNSUPPORTED_LANGUAGE", f"This voice profile does not support '{data.language}'")

    def problem(self, backend: str) -> str | None:
        missing = audio.missing_tools()
        if missing:
            return f"{' and '.join(missing)} not found on the bridge host"
        if backend == "local":
            if not setup.installed(str(self.home)):
                return "GPT-SoVITS is not installed: run `gpu-bridge setup gpt-sovits`"
            if self.device == "cuda" and not gpu_info():
                return "no NVIDIA GPU found on this host"
        return None

    def prepare(self, operation, data: Synthesize, client, artifact) -> Plan:
        profile, files = self.voices.for_client(data.voiceProfileId, client)
        names = {"reference_audio": "reference.wav", "gpt_weights": "gpt.ckpt", "sovits_weights": "sovits.pth"}
        keys = {"reference_audio": "ref_audio", "gpt_weights": "gpt_weights", "sovits_weights": "sovits_weights"}
        tts = {"text": data.text, "text_lang": LANGUAGES[data.language], "prompt_text": profile.reference_text,
               "prompt_lang": LANGUAGES[profile.reference_language], "seed": data.seed, "speed": data.speed,
               **{keys[k]: names[k] for k in files}}
        return Plan({"tts": tts}, {names[k]: str(p) for k, p in files.items()})

    def run_local(self, plan, work, ctx) -> dict:
        """Unlike the remote handler, this keeps the models loaded between jobs."""
        request = {**plan.job["tts"], "out": str(work / "out" / "speech.wav")}
        for key in ("ref_audio", "gpt_weights", "sovits_weights"):
            if key in request:
                request[key] = plan.inputs[request[key]]
        return self.engine.synthesize(request, ctx.cancel, lambda stage: ctx.progress(stage=stage))

    def collect(self, operation, data: Synthesize, out_dir, summary) -> tuple[list[Output], dict]:
        t0 = time.perf_counter()
        wav = out_dir / "speech.wav"
        if not wav.is_file():
            raise BridgeError("SYNTHESIS_FAILED", "The worker returned no audio")
        final = wav
        if data.outputFormat == "mp3":
            final = out_dir / "speech.mp3"
            audio.encode_mp3(wav, final, data.bitrateKbps)
        seconds, size = audio.duration(final), final.stat().st_size
        hint = "Nothing was truncated. Shorten the text, raise speed, or relax input.limits."
        if data.limits.maxDurationSeconds and seconds > data.limits.maxDurationSeconds:
            raise BridgeError("OUTPUT_TOO_LONG", f"The speech lasts {seconds:.2f} s; the limit is "
                              f"{data.limits.maxDurationSeconds:g} s", hint)
        if data.limits.maxBytes and size > data.limits.maxBytes:
            raise BridgeError("OUTPUT_TOO_LARGE", f"The file has {size} bytes; the limit is {data.limits.maxBytes}", hint)
        runtime = summary.get("runtime", {})
        return [Output(final, final.name)], {
            "durationSeconds": round(seconds, 3), "generationSeconds": summary.get("generation_seconds"),
            "encodingSeconds": round(time.perf_counter() - t0, 3), "modelLoadSeconds": runtime.get("load_seconds"),
            "modelVersion": summary.get("model_version"), "release": self.version,
            "device": runtime.get("device"), "peakVramMb": summary.get("peak_vram_mb")}

    def describe(self, client) -> dict:
        return {"voiceProfiles": self.voices.describe(client), "maxTextChars": self.max_text_chars}

    def install(self) -> None:
        try:
            setup.install(str(self.home), self.device)
        except setup.SetupError as e:
            raise BridgeError("CONFIG", str(e)) from e

    def checks(self) -> list[Check]:
        rows = super().checks()
        ids = self.voices.ids()
        if not ids:
            rows.append(Check("voice profiles", False, f"none in {self.voices.root}", "See docs/GPT_SOVITS.md."))
        for voice_id in ids:
            try:
                p, _ = self.voices.load(voice_id)
                rows.append(Check(f"voice {voice_id}", True,
                                  f"{', '.join(p.languages)}; {p.rights.basis}, {p.rights.holder}"))
            except BridgeError as e:
                rows.append(Check(f"voice {voice_id}", False, e.message))
        return rows

    def close(self) -> None:
        self.engine.close()
