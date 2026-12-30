# Agentic harness on macOS (Apple silicon, 48 GB) — research notes

Access date for all sources: **2026-11-07**. All sources are primary (official repos, docs, model cards, package source code) fetched and read in full this session.

Hardware context (per parent brief, freshly verified by parent): Apple M5 Pro, 18 CPU cores, **48 GB unified memory**, macOS. Not re-verified here.

Labels used below:
- **[V]** verified fact from a primary source cited inline
- **[A]** arithmetic estimate derived from a verified config (no runtime measurement made; nothing was installed, downloaded, or run)
- **[R]** recommendation (judgment, not a source claim)
- **[U]** unknown / not verified in this session

Scope guard: the sibling directories in this workspace (`modal_app.py`, `qwen27b-lab/`, `slotstream-local/`, `coding_eval/`, `results/`) are unrelated Modal/vLLM labs and were not modified.

---

## 1. What a harness contributes vs. an inference server

The clean split, confirmed by each project's own docs:

**Inference server** (llama.cpp `llama-server`, MLX-LM `mlx_lm.server`, Ollama) owns *token generation*:
- Model loading, weights in memory, sampling; batching / parallel slots; KV-cache management and prompt caching; chat-template application. [V: llama.cpp server README; MLX-LM README + `mlx_lm/server.py`; Ollama docs]
- An OpenAI-compatible HTTP API (`/v1/chat/completions`, `/v1/models`, `/health`). [V: all three]
- *Some* tool-call wire-format handling at the API layer (see §3 caveats) — but the server has no idea what a "project" is. [V]

**Harness** (pi, OpenCode, Aider, Goose) owns *the work loop*:
- The agent loop: send messages + tool schemas → parse tool calls → execute tools → append results → repeat until done. [V: pi docs "tools, context, sessions, and the agent loop"]
- Grounding: an explicit project root/workspace, file read/write/list/edit tools, command execution, grep/glob. [V: pi, OpenCode, Goose docs]
- Context management (compaction, repo maps, `.goosehints`-style hints), session persistence/branching/resume. [V: pi docs ("Continue or branch a session"), Goose docs]
- Permission/safety model — or the explicit absence of one: pi "does not include a built-in permission system… runs with the permissions of the user" and points to containerization; OpenCode has a read-only `plan` agent vs. full-access `build` agent. [V]
- UX (TUI), provider abstraction (pi: `pi-ai` multi-provider API; OpenCode: provider catalog; Goose: 30+ providers incl. local ones). [V]

Note that llama.cpp has begun growing *harness-like* features server-side (`--tools all` built-in agent tools, MCP stdio servers, `--agent` flag) — all flagged "experimental… do not enable in untrusted environments". [V: llama.cpp server README] The boundary is real but blurring at the edges.

**Practical consequence [R]:** a Mac harness project should treat the model server as a swappable local endpoint (OpenAI-compatible base URL) and spend its effort on the loop, tools, grounding, and safety — exactly the parts the server cannot do.

---

## 2. Existing harnesses: macOS suitability, and reuse vs. custom

| | **pi** (badlogic/pi-mono, now earendil-works) | **OpenCode** | **Aider** | **Goose** (Block) |
|---|---|---|---|---|
| License / language | MIT; TypeScript, npm | Open source; TypeScript, `brew install opencode` | Apache; Python (`pip install`) | Apache-2.0; Rust |
| macOS fit | Terminal CLI, no container required; containerization docs if wanted [V: pi-mono README] | Terminal UI + desktop app with Apple Silicon build [V: README] | Plain Python CLI [V] | CLI + desktop app [V: README] |
| Local models | First-class: direct llama.cpp router integration (`/llama`, GGUF discovery, on-demand load); any OpenAI-compatible endpoint via `models.json` (`api: "openai-completions"`, e.g. Ollama at `http://localhost:11434/v1`) [V: pi.dev/docs/latest/models] | Ollama auto-discovery on `127.0.0.1:11434`; LM Studio (1234) and vLLM (8000) discovery; any OpenAI-compatible via `opencode.jsonc` custom provider + `@opencode/ai/providers/openai-compatible` [V: opencode.ai/docs/providers] | Ollama via `ollama_chat/<model>`; any OpenAI-compatible API [V: aider.chat/docs/llms.html, llms/ollama.html] | Ollama provider (`localhost:11434`), LM Studio, Ramalama, custom OpenAI/Anthropic/Ollama-compatible providers [V: goose providers doc] |
| Extensibility | Self-extensible agent, SDK, extensions, `models.json` overlays [V] | Plugins/providers config [V] | Mostly fixed edit-format workflow | MCP servers, extensions, custom distros [V] |
| Caveats | No built-in permission system (documented) [V] | Discovered vLLM models start **with tools disabled** because discovery "cannot infer tool support" [V] | Quality hinges on the model producing valid *edit formats*; "models weaker than GPT 3.5 may have problems"; Ollama's default 2k context "silently discards" overflow — aider sets `num_ctx` per request to avoid it [V] | Heavy tool-calling dependence: "models without [tool calling] can only do chat… all extensions must be disabled"; low default context needs `OLLAMA_CONTEXT_LENGTH` [V] |

**Reuse vs. custom thin starter [R]:**
- For *daily productivity* on the Mac today: reuse. pi is the closest architectural match to "Mac-first local harness" (llama.cpp router integration is exactly the right shape for GGUF-on-Metal), with OpenCode the strongest alternative if you want a polished TUI + provider catalog.
- For the *stated goal* — "start an agentic harness project better suited for Mac" as a learning/research vehicle with bounded, inspectable behavior (traces, budgets, offline demo): build the thin educational starter (§5) and use pi/OpenCode as reference designs. Their hardest-won details (context budgeting, tool-result truncation, provider compat flags) are visible in their docs and are exactly what a small harness should replicate deliberately rather than accidentally.
- Aider is a poor base for extension (its value is the edit-format workflow, which local small models struggle with [V]) and Goose is a large Rust desktop+CLI product — both are better used as reference than as a substrate for a personal Mac harness. [R]

---

## 3. Local inference stacks on Apple silicon: compatibility + tool-call caveats

### llama.cpp (`llama-server`) — GGUF, Metal backend
- OpenAI-compatible `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/responses`; Anthropic-compatible `/v1/messages`. The project itself says "no strong claims of compatibility… but in our experience it suffices to support many apps." [V: server README]
- **Tool calls**: "OpenAI-style function calling is supported with the `--jinja` flag (and may require a `--chat-template-file` override…; worst case, `--chat-template chatml`)". `--jinja` is **default enabled** in current master. Generic tool-call style is used as fallback for models without a native template. [V]
- Default listen address is now `127.0.0.1:9931` (older docs/examples say 8080). [V]
- Memory levers: `-c/--ctx-size`, KV-cache quantization `-ctk/-ctv` (`q8_0`, `q4_0`, …; default f16), `-ngl`, `--fit`. Router mode loads multiple GGUFs on demand; `--offline` forces cache-only, no network. [V]
- `parallel_tool_calls` support "only on some models, verification is based on jinja template". [V]
- Experimental harness-ish extras: `--tools`, MCP stdio config, `--agent` — explicitly "do not enable in untrusted environments". [V]

### MLX-LM (Apple MLX, `mlx_lm.server`)
- Python, Apple-silicon-only, first-party quantization pipeline and `mlx-community` HF ecosystem. [V: README]
- Server implements `/v1/chat/completions` (incl. `/chat/completions`) and `/v1/completions`, streaming SSE, `/v1/models` (from HF cache), `/health`; default `127.0.0.1:8080`. [V: read from `mlx_lm/server.py` source this session]
- **Tool calls**: supported — the server passes `tools` into `tokenizer.apply_chat_template` and parses tool calls via a per-model `tool_parser` (`tokenizer.has_tool_calling`); it *warns* when tools are requested but the model's tokenizer lacks tool-call support, and silently drops malformed/truncated tool calls. Streaming emits tool-call deltas. [V: source]
- Explicit warning at startup: "not recommended for production as it only implements basic security checks." [V: source]
- Memory levers: `--kv-bits` (KV quantization; disables batching), `--prompt-cache-bytes`, `--max-kv-size` rotating cache, `--prefill-step-size`. [V]
- Large models relative to RAM are slow; on macOS 15+ you can raise the wired-memory limit (`sudo sysctl iogpu.wired_limit_mb=N`, N above model size but below RAM); MLX attempts the recommended wired limit automatically. [V: README]

### Ollama
- OpenAI compatibility is **experimental** and "subject to major adjustments including breaking changes". [V: docs/openai.md]
- `/v1/chat/completions`: `tools` **supported but not with streaming** ("streaming support coming soon"); `tool_choice` **not supported**; `logit_bias`, `user`, `n` not supported. Base URL `http://localhost:11434/v1`, any api_key ignored. [V]
- **Context size cannot be set through the OpenAI API** — you must bake `PARAMETER num_ctx` into a Modelfile. Default context has historically been small (aider docs: 2k default, "silently discards" overflow; goose docs: 4096 default, use `OLLAMA_CONTEXT_LENGTH`). [V: ollama openai.md; aider ollama doc; goose providers doc]
- Native API (`/api/chat`) and model library abstract GGUF/MMF + Metal. [V]

**Stack recommendation [R]:** llama.cpp `llama-server` is the best default endpoint for a Mac harness (single static binary, `--ctx-size`/KV-quant levers, router mode, OpenAI-compatible with tool calls, `--offline` mode), with MLX-LM as the Apple-native alternative when you want its quantization/fine-tune ecosystem, and Ollama when you want the simplest model management — accepting its compat caveats (no streaming tools, no `tool_choice`, Modelfile-only context). The starter must be endpoint-agnostic regardless.

---

## 4. Model fit on 48 GB unified memory (conservative)

No local inference was run. Weight sizes are arithmetic from verified parameter counts; KV bytes/token are computed from verified configs as `2 × kv_heads × head_dim × layers × 2 bytes (f16)`. Real files are somewhat larger than the 4-bit lower bound; real usable budget is below 48 GB because macOS + apps consume several GiB (exact overhead [U]).

| Model | Params / active | Native ctx | 4-bit weights [A] | KV @f16 [A] | Verdict on 48 GB |
|---|---|---|---|---|---|
| Qwen3-30B-A3B-Instruct-2507 (MoE) | 30.5B / 3.3B active; 48 layers, 4 KV heads, 128 head_dim; 128 experts/8 active | 262,144 | ≥ ~15.3 GB (realistic ~17–19 GB) | ~96 KiB/tok → 32K ≈ 3.0 GB, 128K ≈ 12 GB, 262K ≈ 24 GB | **Fits comfortably at 32–64K ctx; 262K only alone with nothing else resident** [R] |
| Qwen3-Coder-30B-A3B-Instruct | same architecture (30.5B/3.3B, 262K native), agentic-coding tuned, "specially designed function call format", works with Qwen Code/CLINE | 262,144 | same as above | same as above | Same fit; leading local agentic-coding candidate [R] |
| GLM-4-32B-0414 (dense) | 32.5B; 61 layers, 48 Q heads / **2 KV heads**, head_dim 128, hidden 6144 | 32,768 (`max_position_embeddings`, config.json) | ≥ ~16.3 GB (realistic ~18–20 GB) | ~61 KiB/tok → 32K ≈ 1.9 GB | **Fits with lots of headroom**; very cheap KV thanks to GQA-2; strong function calling (BFCL-v3 69.6 overall / 41.5 multiturn per card) [V+A] |
| ~70B dense (e.g. Llama-3.3-70B class) | ~70B [U: config not re-verified] | 128K | ≥ ~35 GB weights alone | — | **Does not fit** alongside macOS + KV on 48 GB [A] |
| 100B+ MoE / GLM-4.5-Air class (106B A12B) | 100B+ [U: card not re-verified this session] | — | ≥ ~53 GB at 4-bit | — | **Does not fit** [A] |

Verified facts feeding the table:
- Qwen3-30B-A3B-Instruct-2507 and Qwen3-Coder-30B-A3B-Instruct cards: 30.5B total / 3.3B activated, 48 layers, 32 Q / 4 KV heads, 262,144 native context, non-thinking only, explicitly "Ollama, LMStudio, MLX-LM, llama.cpp… have also supported Qwen3"; recommended sampling temp 0.7 / top_p 0.8 / top_k 20; card itself warns to drop to 32,768 ctx on OOM. [V: HF model cards]
- GLM-4-32B-0414 card + `config.json`: numbers above; function calling in JSON format via chat template (assistant `metadata` = function name, tool results as `role: "observation"`); card reports BFCL-v3 69.6 overall, 41.5 multi-turn. [V]
- MLX wired-limit guidance for models that are large relative to RAM (§3). [V]

**Context-budget guidance [R]:** for an agent loop where every tool result lands in history, budget context like RAM: on 48 GB with a 30–32B 4-bit model, plan for **32K (comfortable) to 64K (workable)** working context, keep KV quantization (`-ctk q8_0`, `--kv-bits 8`) in reserve, and treat 128K+ as a single-purpose session. Make context a config knob in the harness, and truncate tool outputs rather than trusting the server to cope — llama.cpp/MLX will error or evict, Ollama historically truncated *silently*. [V for the silent-truncation claim re Ollama; R for the budget]

**No speed or quality claims are made here** — nothing was benchmarked. Real tokens/s on M-series for these sizes is [U].

---

## 5. Recommendation: extend an existing harness vs. build the educational thin starter

**Recommendation [R]: build the thin Python standard-library-first starter, and keep pi (and OpenCode) installed as reference/production tools.** Reasons:
1. The parent's goal is a *project* — a harness "better suited for Mac" that the user understands and can extend — not maximum daily throughput. Reusing pi/OpenCode delivers the latter but teaches nothing and leaves no owned artifact.
2. The Mac-specific surface is small and well-defined: an OpenAI-compatible local endpoint (llama.cpp/MLX/Ollama), conservative context/memory budgets, and offline-safe defaults. None of that requires forking an existing harness.
3. Existing harnesses are large codebases (pi-mono is a multi-package TypeScript monorepo; Goose is a Rust desktop+CLI app); "extending" them for learning inverts the effort ratio.
4. The risky/instructive parts — bounded tools, budgets, JSONL traces, resume — are exactly what a ~500-line stdlib harness can own completely.

### Concrete bounded starter scope (v0)

Non-goals: no model downloads, no server management, no package installs (stdlib only), no network in demo mode, no sandboxing claims (command tool is opt-in and bounded, not sandboxed).

Layout under `<workspace>/`:

```
docs/research.md          # this file
harness/
  __init__.py
  config.py     # Config dataclass: project_root, endpoint_url, model, limits.
                # Env overrides (AGENT_ENDPOINT, AGENT_MODEL); rejects paths outside project_root.
  llm.py        # Minimal OpenAI-compatible client: POST {endpoint}/chat/completions
                # via urllib.request, non-streaming, tools passed through, 60s timeout,
                # returns (content, tool_calls, usage). No SDK dependency.
  tools.py      # list_files(pattern=None, max 200 entries), read_file(path, offset/limit,
                # 256 KB cap, truncation marker), write_file(path, content, 256 KB cap,
                # no overwrite of files >1 MB without flag), and run_command — registered
                # only when --allow-command / AGENT_ALLOW_COMMAND=1: shell=False, argv list,
                # 10s timeout, 64 KB output cap, exit-code-only on timeout.
  agent.py      # Loop: system prompt (project root, rules) -> chat -> tool_calls -> execute ->
                # append tool results -> repeat. Bounds: max_steps (default 12),
                # max_tokens/step (default 1024), wall-clock budget (default 600s),
                # history cap (default ~24K chars/turn truncation). Stops cleanly on any bound.
  trace.py      # Append-only JSONL per session: {ts, session_id, type: system|assistant|
                # tool_call|tool_result|error|budget, payload}. resume: replay JSONL to rebuild
                # message list, then continue; never rewrites events.
  mock.py       # Offline provider: scripted fixture of chat.completions responses
                # (a tool-call step then a final answer) consumed by llm.py when
                # --offline is set. Pure file/stdin; zero network.
  cli.py        # argparse: python -m harness.cli --root PATH [--endpoint URL] [--model ID]
                # [--offline] [--allow-command] [--max-steps N] [--resume SESSION_ID] "task"
demo/fixtures/  # scripted offline session
tests/          # stdlib unittest: path-jail, truncation caps, budget stops, resume replay
```

Acceptance (all offline): (1) offline run completes a 2-step tool task writing a file inside the demo root; (2) tool attempting `../` escape is refused; (3) `--max-steps 1` halts with a budget event in the trace; (4) killing after step 1 and resuming continues from the JSONL; (5) with a real local endpoint later (`llama-server` on 9931, `mlx_lm.server` on 8080, or Ollama on 11434 `/v1`), only the `--endpoint`/`--model` flags change — that integration is deliberately *not* exercised or claimed until weights exist locally.

Deferred (v1+ ideas): streaming, context compaction, KV-quant flags passthrough, per-tool permission prompts, multi-provider catalogs — all informed by pi/OpenCode behavior documented in §2.

---

## 6. Source log (all accessed 2026-11-07)

- pi-mono README (packages, licenses, no-permission-system, containerization): https://github.com/badlogic/pi-mono (raw README, main)
- Pi docs — models/local endpoints/`models.json`/llama.cpp router: https://pi.dev/docs/latest and https://pi.dev/docs/latest/models
- OpenCode README + providers doc (Ollama/LM Studio/vLLM discovery, custom OpenAI-compatible provider, vLLM tools-disabled note): https://github.com/sst/opencode (raw README, dev); https://opencode.ai/docs/providers/
- Aider LLM docs + Ollama page (2k silent context truncation, `num_ctx`, `ollama_chat/`): https://aider.chat/docs/llms.html ; https://aider.chat/docs/llms/ollama.html
- Goose README + providers doc (local LLM section, no-tool-calling warning, `OLLAMA_CONTEXT_LENGTH`): https://github.com/block/goose (raw README); https://github.com/block/goose/blob/main/documentation/docs/getting-started/providers.md
- llama.cpp server README (endpoints, `--jinja` tool calls, ports, ctx/KV flags, router, `--offline`, experimental `--tools`/MCP): https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md (raw, master)
- MLX-LM README + `mlx_lm/server.py` (features, wired limit, `/v1/chat/completions` with tool parsing, port 8080, not-for-production warning): https://github.com/ml-explore/mlx-lm (raw README + source, main)
- Ollama OpenAI-compat doc (experimental; tools no streaming; no `tool_choice`; Modelfile `num_ctx`): https://github.com/ollama/ollama/blob/main/docs/openai.md (raw)
- Qwen3-30B-A3B-Instruct-2507 card (architecture, 262K ctx, local-runtime support, sampling recs, OOM→32K note): https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507
- Qwen3-Coder-30B-A3B-Instruct card (agentic coding focus, function-call format, same architecture): https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct
- GLM-4-32B-0414 card + `config.json` (params, function calling format, BFCL scores; 61 layers / 48 Q / 2 KV heads / head_dim 128 / 32,768 max positions): https://huggingface.co/zai-org/GLM-4-32B-0414 ; https://huggingface.co/zai-org/GLM-4-32B-0414/resolve/main/config.json

## 7. Verified facts / recommendations / unknowns — summary

**Verified:** the four harnesses' local-model mechanisms and caveats (§2); all three Mac inference stacks expose OpenAI-compatible chat endpoints with tool support shaped very differently — llama.cpp needs `--jinja` (default on) and a capable chat template, MLX-LM parses tool calls per-model tokenizer and warns otherwise, Ollama supports tools only without streaming, lacks `tool_choice`, and hides context size behind a Modelfile (§3); model-card facts for the two 48 GB-class candidates (§4).

**Estimates (arithmetic, not measurements):** 4-bit weight sizes, KV-bytes-per-token, and the resulting fit verdicts (§4). No speed/quality numbers anywhere.

**Recommendations:** build the stdlib-first bounded starter (§5); llama.cpp as default local endpoint, endpoint-agnostic client in the harness; 32–64K working context on 48 GB with a 30–32B 4-bit model; tool-output truncation owned by the harness.

**Unknowns / open:** actual decode speed and agentic quality of each candidate on this M5 Pro (needs a measured benchmark once weights exist locally — out of scope today); exact quant file sizes for chosen variants; precise macOS memory overhead; current llama.cpp `--jinja`-template coverage per model (check `docs/function-calling.md` at integration time); whether the parent prefers pi or OpenCode as the daily-driver complement.
