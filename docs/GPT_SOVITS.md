# GPT-SoVITS: speech

```bash
gpu-bridge setup gpt-sovits       # Linux + NVIDIA GPU; on Windows set GPU_BRIDGE_GPT_SOVITS_DEVICE=cpu (slow, for testing)
gpu-bridge doctor gpt-sovits      # the installation and your voice profiles
gpu-bridge new line gpt-sovits/synthesize && gpu-bridge run line/job.yaml
```

The bridge host also needs `ffmpeg` and `ffprobe` on PATH. `GPU_BRIDGE_GPT_SOVITS_DEVICE=cpu` explicitly allows CPU synthesis
on the local backend; there is no silent fallback. Training or fine-tuning voices is out of scope.

## Input of `synthesize`

| field | |
|---|---|
| `voiceProfileId`, `text`, `language` | required. `language`: `en` or `yue`. At most `GPU_BRIDGE_GPT_SOVITS_MAX_TEXT_CHARS` (300) characters |
| `outputFormat`, `bitrateKbps` | `mp3` (default) or `wav`; 48, 64, 96 (default), 128 or 160 |
| `speed`, `seed` | 0.6 to 1.65; -1 (default) is random |
| `limits` | `maxDurationSeconds`, `maxBytes`: the job fails, without truncating, when exceeded |

## Runtime

| | |
|---|---|
| upstream | [RVC-Boss/GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS), release `20250606v2pro` (commit `d7c2210`), MIT |
| model | `v2ProPlus`, zero-shot from the profile's reference recording; fine-tuned weights are optional |
| weights | [XXXXRT/GPT-SoVITS-Pretrained](https://huggingface.co/XXXXRT/GPT-SoVITS-Pretrained), which upstream's installer uses; tagged MIT. Pinned revision, SHA-256 checked |
| environment | own venv: Python 3.11, PyTorch 2.7.0, CUDA 12.8; packages pinned in `requirements-*.txt` |
| output | mono, 32 kHz; WAV, or MP3 at 48–160 kbps |

Public languages are `en` and `yue`. `yue` maps to upstream's `yue` mode, which reads Latin words inside
Cantonese as English. Mandarin, Japanese and Korean are left out: they need compiled packages and extra models.

On the local backend the models stay loaded between jobs until the bridge stops. Each Colab job gets a fresh
runtime, so it repeats the installation (several GB). Colab is therefore a poor fit for many short lines.

## Voice profiles

A profile is a directory `voices/<id>/` with `profile.yaml` and a reference recording. Start from
[examples/voices/template](../examples/voices/template/profile.yaml.example). Only operators can add one, and
`rights` is mandatory. **Use original or properly licensed voices only.** `voices/` is git-ignored.

## Test results (2027-01-02)

Real synthesis through the REST API on a Windows laptop **CPU**, with a CC BY 4.0 English reference clip, 64 kbps
MP3. These say nothing about GPU speed or VRAM, which remain unmeasured.

| line | audio | generation | size | Whisper large-v3-turbo heard |
|---|---|---|---|---|
| en: Welcome back, traveller. The harbour is quiet tonight. | 4.58 s | 11.3 s (first job) | 37 KB | Welcome back. Traveler, the harbor is quiet tonight. |
| yue: 今日試吓新嘅語音系統。 | 2.58 s | 3.2 s | 21 KB | 今日试下新的语音系统 |
| mixed: 我哋今晚開 meeting 傾下個 project 先啦。 | 3.14 s | 3.1 s | 26 KB | 我们今晚开 meeting 听下个 project 先啦 |

Loading the models took about 17 s. Whisper writes Cantonese in standard Chinese characters, so only 傾 → 听 in
the mixed line is a real mismatch. One line per language is a smoke test, not a quality evaluation: have a
Cantonese speaker listen before shipping, especially with a Cantonese reference voice.

Repeat it on a GPU with the variables described in `tests/test_gpt_sovits_real.py`.
