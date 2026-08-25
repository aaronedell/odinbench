#!/usr/bin/env python3
"""Small cross-model benchmark for OpenAI-compatible APIs and Ollama."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Tuple


ROOT = Path(__file__).resolve().parent


def post_json(url: str, payload: Dict[str, Any], headers: Dict[str, str], timeout: int) -> Dict[str, Any]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def call_ollama(model: str, prompt: str, timeout: int) -> Tuple[str, float, int, int]:
    started = time.perf_counter()
    data = post_json(
        "http://127.0.0.1:11434/api/generate",
        {"model": model, "prompt": prompt, "stream": False, "think": False},
        {},
        timeout,
    )
    return (
        data.get("response", ""),
        time.perf_counter() - started,
        int(data.get("prompt_eval_count", 0)),
        int(data.get("eval_count", 0)),
    )


def call_openai(model: str, prompt: str, timeout: int) -> Tuple[str, float, int, int]:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is required for openai models")
    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    started = time.perf_counter()
    data = post_json(
        f"{base_url}/chat/completions",
        {"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0},
        {"Authorization": f"Bearer {api_key}"},
        timeout,
    )
    usage = data.get("usage", {})
    return (
        data["choices"][0]["message"]["content"],
        time.perf_counter() - started,
        int(usage.get("prompt_tokens", 0)),
        int(usage.get("completion_tokens", 0)),
    )


def invoke(spec: str, prompt: str, timeout: int) -> Tuple[str, float, int, int]:
    try:
        provider, model = spec.split(":", 1)
    except ValueError as exc:
        raise ValueError(f"model must use provider:model syntax: {spec}") from exc
    if provider == "ollama":
        return call_ollama(model, prompt, timeout)
    if provider == "openai":
        return call_openai(model, prompt, timeout)
    raise ValueError(f"unsupported provider: {provider}")


def parse_json_object(text: str) -> Dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        cleaned = "\n".join(lines[1:-1]).strip()
    return json.loads(cleaned)


def grade(judge_spec: str, task: Dict[str, Any], output: str, timeout: int) -> Dict[str, Any]:
    criteria = "\n".join(f"{index}. {item}" for index, item in enumerate(task["rubric"], 1))
    prompt = (
        "Grade the candidate output against every criterion. A criterion passes only when fully met.\n\n"
        f"TASK:\n{task['prompt']}\n\nCANDIDATE:\n{output}\n\nCRITERIA:\n{criteria}\n\n"
        'Return only JSON: {"results":[{"n":1,"pass":true,"why":"..."}],"all_pass":true}'
    )
    text, _, _, _ = invoke(judge_spec, prompt, timeout)
    return parse_json_object(text)


def run(tasks: List[Dict[str, Any]], models: List[str], judge_spec: str, timeout: int) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for model in models:
        for task in tasks:
            row: Dict[str, Any] = {"model": model, "task": task["id"], "category": task["category"]}
            try:
                output, latency, input_tokens, output_tokens = invoke(model, task["prompt"], timeout)
                verdict = grade(judge_spec, task, output, timeout)
                failures = [item for item in verdict.get("results", []) if not item.get("pass")]
                row.update(
                    passed=bool(verdict.get("all_pass")),
                    latency_s=round(latency, 3),
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    failure="; ".join(item.get("why", "") for item in failures),
                )
            except (OSError, KeyError, ValueError, RuntimeError, urllib.error.URLError) as exc:
                row.update(passed=False, latency_s=None, input_tokens=0, output_tokens=0, failure=str(exc))
            rows.append(row)
    return rows


def summarize(rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    grouped: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        stats = grouped.setdefault(row["model"], {"passed": 0, "total": 0, "latencies": []})
        stats["total"] += 1
        stats["passed"] += int(row["passed"])
        if row["latency_s"] is not None:
            stats["latencies"].append(row["latency_s"])
    summary: Dict[str, Dict[str, Any]] = {}
    for model, stats in grouped.items():
        latencies = stats["latencies"]
        summary[model] = {
            "passed": stats["passed"],
            "total": stats["total"],
            "pass_rate": round(100 * stats["passed"] / stats["total"], 1),
            "avg_latency_s": round(sum(latencies) / len(latencies), 3) if latencies else None,
        }
    return summary


def write_report(rows: List[Dict[str, Any]], output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    date = dt.datetime.now().astimezone().strftime("%Y-%m-%d_%H%M%S")
    summary = summarize(rows)
    result_path = output_dir / f"{date}-results.json"
    result_path.write_text(json.dumps({"rows": rows, "summary": summary}, indent=2) + "\n", encoding="utf-8")
    lines = ["# OdinBench results", "", "| model | pass | average latency |", "|---|---:|---:|"]
    for model, stats in summary.items():
        lines.append(
            f"| {model} | {stats['passed']}/{stats['total']} ({stats['pass_rate']}%) | "
            f"{stats['avg_latency_s']}s |"
        )
    failures = [row for row in rows if not row["passed"]]
    if failures:
        lines.extend(["", "## Failures", ""])
        lines.extend(f"- {row['model']} / {row['task']}: {row['failure']}" for row in failures)
    report_path = output_dir / f"{date}-report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", required=True, help="comma-separated provider:model entries")
    parser.add_argument("--judge", required=True, help="provider:model used as the rubric judge")
    parser.add_argument("--tasks", type=Path, default=ROOT / "tasks.json")
    parser.add_argument("--out", type=Path, default=ROOT / "reports")
    parser.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args()

    corpus = json.loads(args.tasks.read_text(encoding="utf-8"))["tasks"]
    models = [item.strip() for item in args.models.split(",") if item.strip()]
    if not models:
        parser.error("--models must contain at least one model")
    report = write_report(run(corpus, models, args.judge, args.timeout), args.out)
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
