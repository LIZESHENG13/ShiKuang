#!/usr/bin/env python3
"""
Unified Cross-Model Audio-LLM-as-a-Judge Runner.

Consumes the EXACT SAME byte-identical `./audio_judge/tasks_86.json`
used by the Gemini blind judge workflow, ensuring 100% identical prompts, rubrics, cyclic permutations
(Track B), and swapped orders (Track C) across every model family.

Supported backends:
  1. openai_audio : OpenAI `gpt-4o-audio-preview` (or any OpenAI-compatible audio relay endpoint)
  2. gemini_api   : Official Google Gemini REST API (`gemini-2.5-pro`, `gemini-2.5-flash`, etc.)
  3. qwen2_audio  : Local open-weight `Qwen/Qwen2-Audio-7B-Instruct` on local GPU (free, reproducible)

Examples:
  # OpenAI GPT-4o-Audio (supports custom --base-url relay too)
  OPENAI_API_KEY=sk-... python run_external_judge.py --backend openai_audio \
      --model gpt-4o-audio-preview --judge-id gpt4o_audio --judge-name "GPT-4o-Audio"

  # Official Gemini API
  GEMINI_API_KEY=... python run_external_judge.py --backend gemini_api \
      --model gemini-2.5-pro --judge-id gemini_25_pro --judge-name "Gemini 2.5 Pro"

  # Local open-weight Qwen2-Audio-7B-Instruct on GPU
  python run_external_judge.py --backend qwen2_audio \
      --model Qwen/Qwen2-Audio-7B-Instruct --judge-id qwen2_audio_7b --judge-name "Qwen2-Audio-7B"
"""

import argparse
import base64
import concurrent.futures
import io
import json
import os
os.environ.setdefault("TRITON_CACHE_DIR", "/tmp/triton_cache")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "/tmp/torchinductor_cache")
import re
import subprocess
import threading
import time
import urllib.error
import urllib.request
import wave
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TASKS_PATH = ROOT / "audio_judge/tasks_86.json"
OUT_DIR = ROOT / "human_eval_private/llm_judges"


def parse_json_from_text(text: str) -> dict:
    text = text.strip()
    # Strip markdown code fences if present
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S)
    if m:
        text = m.group(1)
    # Fallback: locate first balanced JSON object
    dec = json.JSONDecoder()
    pos = text.find("{")
    if pos == -1:
        raise ValueError(f"No JSON object found in response: {text[:240]}")
    obj, _ = dec.raw_decode(text, pos)
    if not isinstance(obj, dict):
        raise ValueError("Parsed JSON is not an object")
    return obj


def validate_result(task: dict, obj: dict) -> dict:
    tr = task["track"]
    if tr == "track_a":
        for k in ("harmony", "coherence", "orchestration", "overall"):
            v = int(round(float(obj[k])))
            assert 1 <= v <= 5, f"Out of range {k}={v}"
            obj[k] = v
        obj["clip_id"] = task["clip_id"]
        obj["rationale"] = str(obj.get("rationale", "")).strip()
    elif tr == "track_b":
        for slot in ("slot_a", "slot_b", "slot_c"):
            for dim in ("alignment", "quality"):
                k = f"{slot}_{dim}"
                v = int(round(float(obj[k])))
                assert 1 <= v <= 5, f"Out of range {k}={v}"
                obj[k] = v
        best = str(obj["best_slot"]).strip().upper()
        assert best in ("A", "B", "C"), f"Invalid best_slot={best}"
        obj["best_slot"] = best
        obj["group_id"] = task["group_id"]
        obj["perm_id"] = task["perm_id"]
        obj["rationale"] = str(obj.get("rationale", "")).strip()
    elif tr == "track_c":
        ch = str(obj["choice"]).strip()
        if ch.lower() == "tie":
            ch = "tie"
        else:
            ch = ch.upper()
        assert ch in ("A", "B", "tie"), f"Invalid choice={ch}"
        obj["choice"] = ch
        obj["pair_id"] = task["pair_id"]
        obj["order_id"] = task["order_id"]
        obj["rationale"] = str(obj.get("rationale", "")).strip()
    return obj


def json_format_instruction(schema: dict) -> str:
    keys = list(schema["properties"].keys())
    return (
        "\n\nReturn ONLY a single valid JSON object (no markdown fences, no extra prose) "
        f"with exact required keys: {json.dumps(keys)}."
    )


def encode_audio_data_url(path: str, audio_format: str = "mp3") -> str:
    if audio_format == "mp3":
        b64 = base64.b64encode(Path(path).read_bytes()).decode("ascii")
        return f"data:audio/mpeg;base64,{b64}"
    # Convert to compact 16kHz mono 16-bit PCM WAV in memory
    cmd = [
        "ffmpeg", "-v", "error", "-i", str(path),
        "-f", "wav", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", "pipe:1",
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    b64 = base64.b64encode(res.stdout).decode("ascii")
    return f"data:audio/wav;base64,{b64}"


def call_openai_responses_audio(
    task: dict,
    sys_prompt: str,
    schema: dict,
    model: str,
    api_key: str,
    base_url: str,
    reasoning_effort: str = "low",
    audio_format: str = "mp3",
):
    content = [{"type": "input_text", "text": task["prompt"] + json_format_instruction(schema)}]
    labels = ["Clip"] if task["track"] == "track_a" else (["Clip A", "Clip B", "Clip C"] if task["track"] == "track_b" else ["Clip A", "Clip B"])
    for lbl, ap in zip(labels, task["audio_paths"]):
        content.append({"type": "input_text", "text": f"--- {lbl} ---"})
        content.append({"type": "input_audio", "audio_url": encode_audio_data_url(ap, audio_format=audio_format)})

    payload = {
        "model": model,
        "instructions": sys_prompt,
        "reasoning": {"effort": reasoning_effort},
        "max_output_tokens": 1024,
        "input": [{"role": "user", "content": content}],
    }
    root = base_url.rstrip("/")
    url = root + ("/responses" if root.endswith("/v1") else "/v1/responses")
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "shikuang-audio-judge/1.0",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            res = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")[:400]
        raise RuntimeError(f"HTTP {e.code}: {err_body}") from e

    txt = res.get("output_text") or ""
    if not txt:
        parts = []
        for item in res.get("output", []):
            for c in item.get("content", []):
                if c.get("type") in ("output_text", "text") and c.get("text"):
                    parts.append(c["text"])
        txt = "\n".join(parts)
    if not txt.strip():
        raise ValueError(f"Empty output_text; status={res.get('status')}, incomplete={res.get('incomplete_details')}")
    parsed = validate_result(task, parse_json_from_text(txt))
    usage = res.get("usage") or {}
    return parsed, usage


def call_openai_audio(task: dict, sys_prompt: str, schema: dict, model: str, api_key: str, base_url: str, temperature: float):
    # OpenAI chat/completions audio input accepts wav or mp3 base64 via input_audio
    user_content = [{"type": "text", "text": task["prompt"] + json_format_instruction(schema)}]
    labels = ["Clip"] if task["track"] == "track_a" else (["Clip A", "Clip B", "Clip C"] if task["track"] == "track_b" else ["Clip A", "Clip B"])
    for lbl, ap in zip(labels, task["audio_paths"]):
        b64 = base64.b64encode(Path(ap).read_bytes()).decode("ascii")
        user_content.append({"type": "text", "text": f"--- {lbl} ---"})
        user_content.append({"type": "input_audio", "input_audio": {"data": b64, "format": "mp3"}})

    payload = {
        "model": model,
        "temperature": temperature,
        "modalities": ["text"],
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_content},
        ],
    }
    url = base_url.rstrip("/") + "/chat/completions"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    txt = res["choices"][0]["message"]["content"]
    return validate_result(task, parse_json_from_text(txt))


def call_gemini_api(task: dict, sys_prompt: str, schema: dict, model: str, api_key: str, base_url: str, temperature: float):
    parts = [{"text": task["prompt"] + json_format_instruction(schema)}]
    labels = ["Clip"] if task["track"] == "track_a" else (["Clip A", "Clip B", "Clip C"] if task["track"] == "track_b" else ["Clip A", "Clip B"])
    for lbl, ap in zip(labels, task["audio_paths"]):
        b64 = base64.b64encode(Path(ap).read_bytes()).decode("ascii")
        parts.append({"text": f"--- {lbl} ---"})
        parts.append({"inline_data": {"mime_type": "audio/mp3", "data": b64}})

    payload = {
        "system_instruction": {"parts": [{"text": sys_prompt}]},
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {
            "temperature": temperature,
            "responseMimeType": "application/json",
        },
    }
    root_url = base_url.rstrip("/") if base_url else "https://generativelanguage.googleapis.com/v1beta"
    url = f"{root_url}/models/{model}:generateContent?key={api_key}"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    txt = res["candidates"][0]["content"]["parts"][0]["text"]
    return validate_result(task, parse_json_from_text(txt))


def decode_audio_ffmpeg(path: str, sr: int = 16000) -> np.ndarray:
    cmd = [
        "ffmpeg", "-v", "error", "-i", str(path),
        "-f", "f32le", "-acodec", "pcm_f32le", "-ar", str(sr), "-ac", "1", "pipe:1",
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    return np.frombuffer(res.stdout, dtype=np.float32).copy()


class Qwen2AudioRunner:
    def __init__(self, model_name: str):
        import torch
        from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration

        self.torch = torch
        print(f"Loading local {model_name} onto GPU...", flush=True)
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = Qwen2AudioForConditionalGeneration.from_pretrained(
            model_name, device_map="auto", dtype=torch.bfloat16
        )
        self.model.eval()

    def evaluate(self, task: dict, sys_prompt: str, schema: dict, temperature: float):
        labels = ["Clip"] if task["track"] == "track_a" else (["Clip A", "Clip B", "Clip C"] if task["track"] == "track_b" else ["Clip A", "Clip B"])
        content = []
        audios = []
        sr = self.processor.feature_extractor.sampling_rate
        for lbl, ap in zip(labels, task["audio_paths"]):
            content.append({"type": "text", "text": f"{lbl}:"})
            content.append({"type": "audio", "audio_url": ap})
            audios.append(decode_audio_ffmpeg(ap, sr=sr))
        content.append({"type": "text", "text": task["prompt"] + json_format_instruction(schema)})

        conv = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": content},
        ]
        text = self.processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
        inputs = self.processor(text=text, audio=audios, sampling_rate=sr, return_tensors="pt", padding=True)
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        with self.torch.no_grad():
            gen_ids = self.model.generate(
                **inputs,
                max_new_tokens=384,
                do_sample=(temperature > 0),
                temperature=max(temperature, 1e-5) if temperature > 0 else None,
            )
        gen_ids = gen_ids[:, inputs["input_ids"].size(1):]
        out_txt = self.processor.batch_decode(gen_ids, skip_special_tokens=True)[0]
        return validate_result(task, parse_json_from_text(out_txt))


class Qwen25OmniRunner:
    def __init__(self, model_name: str, device: str = "cuda:0"):
        import torch
        from transformers import Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration

        self.torch = torch
        self.device = device
        print(f"Loading local Qwen2.5-Omni Thinker from {model_name} onto {device}...", flush=True)
        self.processor = Qwen2_5OmniProcessor.from_pretrained(model_name)
        self.model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
            model_name,
            dtype=torch.bfloat16,
            device_map={"": device},
            attn_implementation="sdpa",
        )
        self.model.eval()
        self.sr = self.processor.feature_extractor.sampling_rate
        im_end = self.processor.tokenizer.convert_tokens_to_ids("<|im_end|>")
        eos_ids = [tid for tid in (self.processor.tokenizer.eos_token_id, im_end) if isinstance(tid, int) and tid >= 0]
        self.eos_token_ids = list(dict.fromkeys(eos_ids))
        print(f"Loaded Qwen2.5-Omni Thinker successfully (sr={self.sr}, eos={self.eos_token_ids}).", flush=True)

    def evaluate(self, task: dict, sys_prompt: str, schema: dict, temperature: float):
        labels = ["Clip"] if task["track"] == "track_a" else (["Clip A", "Clip B", "Clip C"] if task["track"] == "track_b" else ["Clip A", "Clip B"])
        content = []
        audios = []
        for lbl, ap in zip(labels, task["audio_paths"]):
            content.append({"type": "text", "text": f"--- {lbl} ---\n"})
            content.append({"type": "audio"})
            audios.append(decode_audio_ffmpeg(ap, sr=self.sr))
        content.append({"type": "text", "text": "\n" + task["prompt"] + json_format_instruction(schema)})

        conv = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": content},
        ]
        text = self.processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
        inputs = self.processor(
            text=text,
            audio=audios,
            sampling_rate=self.sr,
            return_tensors="pt",
            padding=True,
        )
        inputs = {
            k: (v.to(self.device, dtype=self.torch.bfloat16) if self.torch.is_floating_point(v) else v.to(self.device))
            for k, v in inputs.items()
        }
        gen_kwargs = {
            "max_new_tokens": 384,
            "do_sample": temperature > 0,
            "eos_token_id": self.eos_token_ids,
        }
        if temperature > 0:
            gen_kwargs["temperature"] = max(temperature, 1e-5)
        with self.torch.no_grad():
            gen_ids = self.model.generate(**inputs, **gen_kwargs)
        gen_ids = gen_ids[:, inputs["input_ids"].size(1):]
        out_txt = self.processor.batch_decode(gen_ids, skip_special_tokens=True)[0]
        return validate_result(task, parse_json_from_text(out_txt))


def task_key(task: dict):
    if task["track"] == "track_a":
        return task["clip_id"]
    if task["track"] == "track_b":
        return (task["group_id"], task["perm_id"])
    return (task["pair_id"], task["order_id"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", required=True, choices=["openai_audio", "openai_responses_audio", "gemini_api", "qwen2_audio", "qwen25_omni"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--judge-id", required=True)
    ap.add_argument("--judge-name", required=True)
    ap.add_argument("--base-url", default="")
    ap.add_argument("--api-key", default="")
    ap.add_argument("--reasoning-effort", default="low")
    ap.add_argument("--audio-format", default="mp3", choices=["mp3", "wav"])
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--retries", type=int, default=4)
    args = ap.parse_args()

    bundle = json.loads(TASKS_PATH.read_text())
    sys_prompt = bundle["system_prompt"]
    schemas = bundle["schemas"]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"{args.judge_id}.json"
    if out_path.exists():
        state = json.loads(out_path.read_text())
    else:
        state = {
            "judge_id": args.judge_id,
            "judge_name": args.judge_name,
            "backend": args.backend,
            "model": args.model,
            "temperature": args.temperature,
            "reasoning_effort": args.reasoning_effort if args.backend == "openai_responses_audio" else None,
            "protocol_version": bundle["version"],
            "updated_at": None,
            "usage_totals": {"input_tokens": 0, "cached_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0},
            "track_a": [],
            "track_b": [],
            "track_c": [],
            "errors": [],
        }

    done_map = {
        "track_a": {r["clip_id"]: r for r in state.get("track_a", [])},
        "track_b": {(r["group_id"], r["perm_id"]): r for r in state.get("track_b", [])},
        "track_c": {(r["pair_id"], r["order_id"]): r for r in state.get("track_c", [])},
    }
    usage_totals = state.setdefault("usage_totals", {"input_tokens": 0, "cached_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0})

    api_key = args.api_key
    base_url = args.base_url
    if args.backend in ("openai_audio", "openai_responses_audio"):
        api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        base_url = base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
        assert api_key, "Set OPENAI_API_KEY or pass --api-key"
    elif args.backend == "gemini_api":
        api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        assert api_key, "Set GEMINI_API_KEY or pass --api-key"
    elif args.backend == "qwen25_omni":
        base_url = ""
        qwen = Qwen25OmniRunner(args.model, device=args.device)
    else:
        base_url = ""
        qwen = Qwen2AudioRunner(args.model)

    lock = threading.Lock()

    def save():
        state["updated_at"] = datetime.now(timezone.utc).isoformat()
        state["track_a"] = list(done_map["track_a"].values())
        state["track_b"] = list(done_map["track_b"].values())
        state["track_c"] = list(done_map["track_c"].values())
        state["usage_totals"] = usage_totals
        out_path.write_text(json.dumps(state, indent=2, ensure_ascii=False))

    all_tasks = bundle["track_a"] + bundle["track_b"] + bundle["track_c"]
    pending = [t for t in all_tasks if task_key(t) not in done_map[t["track"]]]
    if args.limit > 0:
        pending = pending[: args.limit]
    print(f"Total tasks={len(all_tasks)}, already done={len(all_tasks)-len([t for t in all_tasks if task_key(t) not in done_map[t['track']]])}, running={len(pending)} (workers={args.workers})", flush=True)

    completed_count = [0]

    def run_one(task: dict):
        tr = task["track"]
        k = task_key(task)
        last_err = None
        for att in range(1, args.retries + 1):
            try:
                usage = {}
                if args.backend == "openai_responses_audio":
                    res, usage = call_openai_responses_audio(
                        task, sys_prompt, schemas[tr], args.model, api_key, base_url,
                        reasoning_effort=args.reasoning_effort, audio_format=args.audio_format,
                    )
                elif args.backend == "openai_audio":
                    res = call_openai_audio(task, sys_prompt, schemas[tr], args.model, api_key, base_url, args.temperature)
                elif args.backend == "gemini_api":
                    res = call_gemini_api(task, sys_prompt, schemas[tr], args.model, api_key, base_url, args.temperature)
                else:
                    att_temp = args.temperature if att == 1 else max(args.temperature, 0.25)
                    res = qwen.evaluate(task, sys_prompt, schemas[tr], att_temp)
                with lock:
                    done_map[tr][k] = res
                    if usage:
                        usage_totals["input_tokens"] += int(usage.get("input_tokens", 0))
                        usage_totals["cached_tokens"] += int((usage.get("input_tokens_details") or {}).get("cached_tokens", 0))
                        usage_totals["output_tokens"] += int(usage.get("output_tokens", 0))
                        usage_totals["reasoning_tokens"] += int((usage.get("output_tokens_details") or {}).get("reasoning_tokens", 0))
                    completed_count[0] += 1
                    save()
                    if completed_count[0] == 1 or completed_count[0] % 8 == 0 or completed_count[0] == len(pending):
                        print(
                            f"Progress: {completed_count[0]}/{len(pending)} | "
                            f"A={len(done_map['track_a'])}/40 B={len(done_map['track_b'])}/30 C={len(done_map['track_c'])}/16 | "
                            f"in={usage_totals['input_tokens']} (cached={usage_totals['cached_tokens']}) out={usage_totals['output_tokens']}",
                            flush=True,
                        )
                return
            except Exception as e:
                last_err = str(e)
                print(f"  [WARN] {task['task_id']} attempt {att}: {last_err}", flush=True)
                time.sleep(min(20.0, 2.5 * (2 ** (att - 1))))
        with lock:
            state["errors"].append({"task_id": task["task_id"], "error": last_err})
            save()

    if args.workers > 1 and args.backend in ("openai_responses_audio", "openai_audio", "gemini_api"):
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            list(ex.map(run_one, pending))
    else:
        for task in pending:
            run_one(task)

    print(f"Finished {args.judge_name}! Saved to {out_path} | errors={len(state['errors'])}", flush=True)


if __name__ == "__main__":
    main()
