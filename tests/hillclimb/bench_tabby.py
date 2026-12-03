#!/usr/bin/env python3
"""Read-only OpenAI-compatible / TabbyAPI benchmark harness (standard library only).

Adapted with MIT attribution from sybil-solutions/inference-optimisation-skill/scripts/bench.py,
tailored for live TabbyAPI servers (auto /v1/model discovery, ROCm VRAM peak probe via rocm-smi,
thinking toggle support, and strict read-only default so live services are never restarted).

Usage:
  python3 bench_tabby.py run config.json [--base-url URL] [--model ID] [--reps 6]
                                         [--concurrency N] [--skip-cN] [--long N]
                                         [--thinking on|off] [--rocm-vram]
                                         [--ledger ledger.jsonl]
  python3 bench_tabby.py show [ledger.jsonl]
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import glob
import json
import os
import random
import shutil
import statistics
import string
import subprocess
import sys
import threading
import time
import urllib.request

PROMPTS = [
    "Write a Python implementation of an LRU cache with O(1) get and put, with docstrings and tests.",
    "Explain, step by step, how TCP congestion control works, including slow start and fast recovery.",
    "Write a short story (about 600 words) about a lighthouse keeper who finds a message in a bottle.",
    "Compare B-trees and LSM-trees for a write-heavy database workload. Use a table and give a recommendation.",
    "Write a bash script that backs up a directory to a timestamped tar.gz and keeps only the last 7 backups.",
    "Summarise the causes and consequences of the 1929 stock market crash in five paragraphs.",
]

WORDS = (
    "river stone paper cloud engine garden silver market winter orange signal harbor violet "
    "candle forest mirror thunder copper meadow lantern"
).split()


def log(*args):
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def on_ac() -> bool:
    """Return True if running on AC power (or if power supply telemetry is unavailable)."""
    try:
        if sys.platform == "darwin":
            out = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True, timeout=5).stdout
            return "AC Power" in out
        vals = [open(p).read().strip() for p in glob.glob("/sys/class/power_supply/*/online")]
        return (not vals) or ("1" in vals)
    except Exception:
        return True


def _extract_vram_used_bytes(obj) -> int:
    """Recursively find GPU VRAM used bytes from `rocm-smi --showmeminfo vram --json` output."""
    total = 0
    if isinstance(obj, dict):
        for k, v in obj.items():
            kl = str(k).lower()
            if "vram total used memory" in kl:
                try:
                    total += int(float(v))
                except (TypeError, ValueError):
                    pass
            elif isinstance(v, (dict, list)):
                total += _extract_vram_used_bytes(v)
    elif isinstance(obj, list):
        for item in obj:
            total += _extract_vram_used_bytes(item)
    return total


def probe_rocm_vram_bytes() -> int | None:
    """Return current ROCm VRAM used bytes via rocm-smi, or None if unavailable."""
    if not shutil.which("rocm-smi"):
        return None
    try:
        proc = subprocess.run(
            ["rocm-smi", "--showmeminfo", "vram", "--json"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        data = json.loads(proc.stdout)
        used = _extract_vram_used_bytes(data)
        return used if used > 0 else None
    except Exception:
        return None


class RocmVramSampler(threading.Thread):
    """Non-intrusive background VRAM sampler using rocm-smi."""

    def __init__(self, interval_s: float = 2.0):
        super().__init__(daemon=True)
        self.interval_s = interval_s
        self.stop_ev = threading.Event()
        self.idle_bytes = probe_rocm_vram_bytes()
        self.peak_bytes = self.idle_bytes or 0

    def run(self):
        if self.idle_bytes is None:
            return
        while not self.stop_ev.wait(self.interval_s):
            val = probe_rocm_vram_bytes()
            if val is not None and val > self.peak_bytes:
                self.peak_bytes = val


class Server:
    """Thin stdlib client for an already-running TabbyAPI / OpenAI-compatible server."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.base = cfg.get("base_url", "http://127.0.0.1:8098").rstrip("/")
        self.model = self._resolve_model(cfg.get("model", "auto"))

    def get(self, path: str, timeout: float = 5.0) -> dict:
        with urllib.request.urlopen(self.base + path, timeout=timeout) as r:
            return json.loads(r.read() or b"{}")

    def _resolve_model(self, configured: str | None) -> str:
        if configured and configured != "auto":
            return configured
        # TabbyAPI exposes the currently loaded model at GET /v1/model
        try:
            active = self.get("/v1/model")
            if isinstance(active, dict) and active.get("id"):
                return str(active["id"])
        except Exception:
            pass
        # Fallback to standard OpenAI GET /v1/models
        try:
            models = self.get("/v1/models").get("data") or []
            if models and isinstance(models[0], dict) and models[0].get("id"):
                return str(models[0]["id"])
        except Exception:
            pass
        return configured or "default"

    def healthy(self) -> bool:
        try:
            if self.get("/v1/model").get("id"):
                return True
        except Exception:
            pass
        try:
            return bool(self.get("/v1/models").get("data"))
        except Exception:
            return False

    def chat(self, prompt: str, max_tokens: int, temperature: float | None = None, timeout: float = 7200.0) -> dict:
        """Stream one chat completion; token counts strictly come from server usage stats."""
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
            "temperature": self.cfg.get("temperature", 0.6) if temperature is None else temperature,
        }
        extra_body = dict(self.cfg.get("extra_body") or {})
        if "thinking_override" in self.cfg:
            ctk = dict(extra_body.get("chat_template_kwargs") or {})
            ctk["enable_thinking"] = bool(self.cfg["thinking_override"])
            extra_body["chat_template_kwargs"] = ctk
        body.update(extra_body)

        req = urllib.request.Request(
            self.base + "/v1/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        t0 = time.monotonic()
        t_first = None
        text_parts = []
        usage = {}
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                ev = json.loads(payload)
                if ev.get("usage"):
                    usage = ev["usage"]
                for ch in ev.get("choices") or []:
                    delta = ch.get("delta") or {}
                    piece = (delta.get("content") or "") + (
                        delta.get("reasoning_content") or delta.get("reasoning") or ""
                    )
                    if piece:
                        if t_first is None:
                            t_first = time.monotonic()
                        text_parts.append(piece)
        t_end = time.monotonic()
        ct = usage.get("completion_tokens")
        pt = usage.get("prompt_tokens")
        if t_first is None:
            t_first = t_end
        decode = (ct - 1) / (t_end - t_first) if ct and ct > 1 and t_end > t_first else None
        return {
            "ttft": t_first - t0,
            "decode": decode,
            "completion_tokens": ct,
            "prompt_tokens": pt,
            "wall": t_end - t0,
            "t0": t0,
            "t_end": t_end,
            "text": "".join(text_parts),
        }


def is_looping(text: str, n: int = 8, thresh: float = 0.5) -> bool:
    """Detect degenerate repetition via repeated word n-gram share."""
    words = text.split()
    grams = [tuple(words[i : i + n]) for i in range(max(0, len(words) - n))]
    return len(grams) > 50 and (1.0 - len(set(grams)) / len(grams)) > thresh


def make_needle_document(approx_tokens: int, seed: int, needles: int = 3) -> tuple[str, list[str]]:
    """Build a unique cold-prefill prompt with embedded retrieval needles."""
    rng = random.Random(seed)
    n_words = max(32, int(approx_tokens / 1.6))
    words = [rng.choice(WORDS) for _ in range(n_words)]
    codes = ["".join(rng.choices(string.ascii_uppercase + string.digits, k=8)) for _ in range(needles)]
    for idx, code in enumerate(codes):
        pos = int(n_words * (idx + 1) / (needles + 1))
        words.insert(pos, f". The secret code number {idx + 1} is {code}. ")
    header = f"[doc {seed}-{time.time_ns()}] "
    question = "\n\nList every secret code number and its value that appears in the document above. Answer only with the codes."
    return header + " ".join(words) + question, codes


def run_benchmark(args: argparse.Namespace) -> dict:
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    if args.base_url:
        cfg["base_url"] = args.base_url
    if args.model:
        cfg["model"] = args.model
    if args.concurrency is not None:
        cfg["concurrency"] = args.concurrency
    if args.thinking is not None:
        cfg["thinking_override"] = (args.thinking == "on")

    if (cfg.get("launch") or cfg.get("stop")) and not args.allow_lifecycle:
        sys.exit(
            "Refusing config with 'launch'/'stop' lifecycle commands in read-only mode "
            "(remove them or pass --allow-lifecycle)."
        )

    if cfg.get("require_ac") and not on_ac():
        sys.exit("Refusing to run on battery (require_ac=true).")

    srv = Server(cfg)
    if not srv.healthy():
        sys.exit(f"Server not reachable at {srv.base} (read-only harness will not launch it).")

    res = {
        "name": cfg.get("name", os.path.splitext(os.path.basename(args.config))[0]),
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "base_url": srv.base,
        "model": srv.model,
    }
    flags = []

    use_vram = bool(args.rocm_vram or cfg.get("rocm_vram"))
    vram_sampler = RocmVramSampler(interval_s=2.0) if use_vram else None
    if vram_sampler is not None:
        vram_sampler.start()

    try:
        log(f"target {srv.base} model={srv.model}")
        srv.chat("Say hello.", 16)
        short = srv.chat("Reply with the single word: ready", 8)
        res["ttft_short_ms"] = round(short["ttft"] * 1000.0, 1)
        log("ttft_short_ms", res["ttft_short_ms"])

        c1_rates = []
        for i in range(args.reps):
            r = srv.chat(PROMPTS[i % len(PROMPTS)], 512)
            if r["decode"]:
                c1_rates.append(round(r["decode"], 2))
            if is_looping(r["text"]):
                flags.append("LOOP")
        res["c1_decode"] = round(statistics.median(c1_rates), 2) if c1_rates else None
        res["c1_all"] = c1_rates
        log("c1_decode median", res["c1_decode"], c1_rates)

        n_conc = int(cfg.get("concurrency", 2))
        if n_conc > 1 and not args.skip_cN:
            with ThreadPoolExecutor(n_conc) as pool:
                rs = list(pool.map(lambda i: srv.chat(PROMPTS[i % len(PROMPTS)], 512), range(n_conc)))
            toks = sum((x["completion_tokens"] or 0) for x in rs)
            wall = max(x["t_end"] for x in rs) - min(x["t0"] for x in rs)
            res[f"c{n_conc}_aggregate"] = round(toks / wall, 2) if wall > 0 else None
            res[f"c{n_conc}_per_stream"] = [round(x["decode"] or 0.0, 2) for x in rs]
            log(f"c{n_conc}_aggregate", res[f"c{n_conc}_aggregate"])

        for length in cfg.get("prefill_lengths", [4096, 32768]):
            prompt, _ = make_needle_document(int(length), seed=int(length))
            r = srv.chat(prompt, 1, temperature=0.0)
            pt = r["prompt_tokens"]
            res[f"prefill_{length}"] = round(pt / r["ttft"], 1) if pt and r["ttft"] > 0 else None
            res[f"prefill_{length}_tokens"] = pt
            log(f"prefill ~{length}: {res[f'prefill_{length}']} tok/s ({pt} tokens)")

        if args.long:
            prompt, codes = make_needle_document(args.long, seed=7, needles=3)
            r = srv.chat(prompt, 256, temperature=0.0)
            pt = r["prompt_tokens"]
            hits = sum(code in r["text"] for code in codes)
            res["long"] = {
                "prompt_tokens": pt,
                "ttft_s": round(r["ttft"], 1),
                "prefill": round(pt / r["ttft"], 1) if pt and r["ttft"] > 0 else None,
                "decode": round(r["decode"], 2) if r["decode"] else None,
                "retrieval": f"{hits}/{len(codes)}",
            }
            if hits < len(codes):
                flags.append("NEEDLE_MISS")
            log("long", res["long"])

        res["ok"] = True
    except Exception as exc:
        res["ok"] = False
        res["error"] = repr(exc)
        flags.append("REQ_FAIL")
    finally:
        if vram_sampler is not None:
            vram_sampler.stop_ev.set()
            vram_sampler.join(timeout=3.0)
            if vram_sampler.idle_bytes is not None:
                res["vram_idle_gib"] = round(vram_sampler.idle_bytes / 2**30, 3)
                res["vram_peak_gib"] = round(vram_sampler.peak_bytes / 2**30, 3)

    if not on_ac():
        flags.append("ON_BATTERY")
        res["ok"] = False

    res["flags"] = sorted(set(flags))
    with open(args.ledger, "a", encoding="utf-8") as f:
        f.write(json.dumps(res) + "\n")
    print(json.dumps(res, indent=2))
    return res


def show_ledger(path: str = "ledger.jsonl"):
    with open(path, "r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    agg_cols = sorted({k for d in rows for k in d if k.startswith("c") and k.endswith("_aggregate")})
    pre_cols = sorted(
        {k for d in rows for k in d if k.startswith("prefill_") and k[8:].isdigit()},
        key=lambda k: int(k[8:]),
    )
    keys = ["c1_decode", *agg_cols, *pre_cols, "ttft_short_ms", "vram_peak_gib"]
    print("name".ljust(26) + "".join(k[:13].rjust(14) for k in keys) + "  flags")
    for row in rows:
        vals = "".join(str(row.get(k, "-"))[:13].rjust(14) for k in keys)
        print(row.get("name", "-")[:26].ljust(26) + vals + "  " + ",".join(row.get("flags", [])))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Read-only TabbyAPI / OpenAI server benchmark harness.")
    sub = p.add_subparsers(dest="cmd", required=True)

    run_p = sub.add_parser("run", help="Run benchmark suite against a running OpenAI/TabbyAPI server.")
    run_p.add_argument("config", help="Path to JSON benchmark config.")
    run_p.add_argument("--base-url", help="Override server base URL (e.g. http://127.0.0.1:8098).")
    run_p.add_argument("--model", help="Override model ID (default: auto-discover from /v1/model).")
    run_p.add_argument("--reps", type=int, default=6, help="Number of c1 decode samples (default: 6).")
    run_p.add_argument("--concurrency", type=int, help="Override concurrent request count N.")
    run_p.add_argument("--skip-cN", action="store_true", help="Skip concurrent cN benchmark.")
    run_p.add_argument("--long", type=int, help="Run long-context 3-needle retrieval at ~N tokens.")
    run_p.add_argument("--thinking", choices=("on", "off"), help="Override chat_template_kwargs.enable_thinking.")
    run_p.add_argument("--rocm-vram", action="store_true", help="Sample VRAM peak via rocm-smi (no sudo).")
    run_p.add_argument("--ledger", default="ledger.jsonl", help="Output JSONL ledger path (default: ledger.jsonl).")
    run_p.add_argument(
        "--allow-lifecycle",
        action="store_true",
        help="Acknowledge configs containing launch/stop keys (still not executed by this read-only harness).",
    )

    show_p = sub.add_parser("show", help="Render ledger.jsonl as a summary table.")
    show_p.add_argument("ledger", nargs="?", default="ledger.jsonl", help="Ledger path (default: ledger.jsonl).")
    return p


def main():
    args = build_parser().parse_args()
    if args.cmd == "show":
        show_ledger(args.ledger)
    else:
        run_benchmark(args)


if __name__ == "__main__":
    main()
