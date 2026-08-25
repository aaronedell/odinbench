# OdinBench

OdinBench is a small, dependency-free harness for comparing language models on the tasks you actually care about. It runs the same prompt corpus against OpenAI-compatible APIs or local Ollama models, grades every answer against an all-pass rubric, and writes JSON plus a readable Markdown report.

The included corpus is intentionally small. Replace it with your own tasks before treating the scores as meaningful.

## Quick start

Python 3.9 or newer is enough.

Run a local Ollama model and use another local model as the judge:

```bash
python3 odinbench.py \
  --models ollama:qwen3:8b,ollama:gemma3:12b \
  --judge ollama:qwen3:8b
```

Run models from an OpenAI-compatible API:

```bash
export OPENAI_API_KEY="your-key"
python3 odinbench.py \
  --models openai:gpt-4.1-mini,openai:gpt-4.1 \
  --judge openai:gpt-4.1
```

Set `OPENAI_BASE_URL` to use another provider that implements the Chat Completions API.

Reports are written to `reports/`. Generated reports are ignored by Git because model output may contain prompt data.

## Model syntax

Every model uses `provider:model` syntax:

- `ollama:qwen3:8b` calls the local Ollama API at `127.0.0.1:11434`.
- `openai:gpt-4.1` calls `$OPENAI_BASE_URL/chat/completions` with `$OPENAI_API_KEY`.

OdinBench sends prompts and candidate outputs to the judge model. If the corpus contains private data, use a judge you trust or keep judging local.

## Add tasks

Edit `tasks.json`. Each task needs an ID, category, prompt, and rubric:

```json
{
  "id": "strict_json",
  "category": "format",
  "prompt": "Return the supplied fields as JSON and nothing else.",
  "rubric": [
    "Output parses as JSON",
    "Contains every required field",
    "Contains no prose or Markdown fences"
  ]
}
```

Rubrics are all-pass. One failed criterion fails the task.

## Limits

An LLM judge is useful, but it is not ground truth. Keep deterministic checks in the rubric, inspect failures, and use repeated runs when model variance matters. Latency also includes local network and provider overhead, so compare runs made under similar conditions.

## Test

```bash
python3 -m unittest -v
```

## License

MIT
