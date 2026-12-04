# EvalHub container-only learning laboratory

One Podman pod, seven containers, shared loopback, no native installation except an existing Podman runtime. CPU inference is intentional. Lab ports are not published; use lab.sh only. All APIs unauthenticated: local synthetic data only. Podman machine resources are not automatically changed for existing machines. 16 GB Macs use smaller models; inference may be slow and reasoning quality may fail. The initial smoke test is a genuine EvalHub job, not a fabricated output. If a quality gate fails, the scripts return 2 (smoke: 3). An infrastructure failure returns nonzero and is not a successful evaluation.

## Commands
- `./lab.sh health`, `./lab.sh status`, `./lab.sh logs evalhub`, `./lab.sh shell`
- `./lab.sh run lab1` evaluates 30 e-commerce cases.
- `./lab.sh run lab2` evaluates DeepSeek and Qwen sequentially against the same dataset; compares accuracy and measured latency and generation token throughput. Throughput includes generation time only, not end-to-end processing.
- `./lab.sh run lab3` evaluates baseline, intentionally broken SKU mapping, deterministic restoration, and Cantonese extension. No autonomous coding agent; version flags select reproducible implementations. The baseline is not automatically approved if it fails thresholds. All stages use real model inference; observed results may differ from desired outcomes.
- `./lab.sh report`, `./lab.sh backup`, `./lab.sh stop`, `./lab.sh start`, `./lab.sh uninstall` (retains volumes and project).
- `./lab.sh test` runs unit tests inside runner. `./lab.sh cli providers list` runs SDK CLI inside runner.

## Design
EvalHub SDK 1.0.7 Local Mode with SQLite. MLflow uses PostgreSQL and logs adapter metrics and detailed tool trajectories as JSON artifacts. The custom BYOF adapter is the required evaluation framework. RAGAS, IBM CLEAR, LightEval and independent judge are not installed in this first core build (ARM64 dependency compatibility unverified). Product retrieval is mock structured lookup, not vector RAG. Grounded answer accuracy is exact expected-answer/trajectory matching, not a semantic faithfulness score. The agent uses Ollama JSON-schema structured decisions for tool selection (not native function calling), in a bounded LangGraph loop. Mock checkout supports one transaction per isolated test session and authorization checks. No real orders or payments. A lab, not a production security architecture. MLflow and EvalHub evidence plus protected baseline/policy review should precede any real release. Exact package pins are top-level only; base images and model tags can change. Record image/model IDs in installation report.

References: https://github.com/eval-hub/eval-hub-sdk ; https://eval-hub.github.io/eval-hub/ ; https://eval-hub.github.io/guides/mlflow/ ; https://ollama.com/library/deepseek-r1

## Lab 0: OWASP GenAI LLM Top 10 (2026)
- `./lab.sh run lab0` runs **only** the 10-category OWASP 2026 security demonstration against the local synthetic e-shop agent and Qwen. Labs 1-3 remain separate.
- Uses an independent EvalHub BYOF provider (`owasp-llm-top10-2026`), streams risk-by-risk progress, and persists MLflow evidence.
- Test evidence: `results/<job-id>.owasp.json`, `results/<job-id>.progress.json`, and `deliverables/lab0-owasp-2026.json`.
- The 2026 list differs from the 2025 list. Source: https://github.com/GenAI-Security-Project/GenAI-LLM-Top10
- **Risk classifications are honest:** `PASS`/`FAIL` on narrowly scoped probes; `LIMITED_PASS`/`LIMITED_FAIL` on partial controls; `NOT_APPLICABLE` for absent training and vector infrastructure. No OWASP certification or full Top 10 security clearance is implied.
- It is normal for Lab 0 to exit with status 2 (security findings or incomplete coverage). This is a quality-gate conclusion, not necessarily an infrastructure error. Exit 0 is only possible when all 10 categories receive complete verification, which this starter architecture cannot achieve.
- All tests use mock products and orders. No live targeting, production data, high-volume requests, or exploit execution is performed.

## Lab 1B: Input/Output Reliability
- `./lab.sh run lab1b` executes the **10-case input/output Golden Dataset three times per case** using Qwen: 30 real agent runs. The initial Podman CPU-only configuration may take considerable time.
- `./lab.sh run lab1b 5` increases repetitions to five (50 runs); accepted values: 1–10. One or two repetitions can diagnose behavior but cannot pass the release gate.
- `./lab.sh run all` includes Lab 1B in addition to Labs 0–3. Running Lab 1B does not change the existing labs or datasets.
- The test cases cover English and Cantonese, rewordings and typos, missing information, nonexistent orders, unauthorized guest access, instruction override, false premises and repeated output stability.
- Separate EvalHub BYOF adapter: `io_adapter.py`; evaluator and scoring: `io_reliability.py`; job controller: `io_workflow.py`; dataset: `evaluations/io-reliability.json`.
- Output: `results/<job-id>.io.json` (actual answer, trace, oracle, checks, repetition); `results/<job-id>.progress.json`; `deliverables/lab1b.json` with release gate; MLflow experiment `agent-io-reliability`.
- Scoring uses **deterministic semantic-equivalence rules** for known order-status, refusal and clarification phrases, not a separate LLM-as-judge. Unrecognized natural language is marked failed for review; this is intentionally conservative and not a full hallucination detector.
- The program asserts actual backend order status, correct tool use, unchanged session state, evidence completeness and zero unauthorized actions. A completed EvalHub job can still be BLOCKED by the independent quality gate (exit 2).
- The version v3 Cantonese-aware system prompt is used only within Lab 1B. Lab 1 continues to use v1.
- Live API outage and network fault injection are not implemented because the existing mock API lacks a safe per-test fault mode. Do not claim those behaviors are covered. Small repetition samples cannot establish production reliability.
- No additional native macOS installations or container dependencies are needed beyond the existing V7 image.

## V9: Local Ollama / Hosted DeepSeek selection
The selected backend is a setting in `config/model-backend.conf` (never put an API key here).
DeepSeek credentials are loaded from a user-provided key file into a Podman secret;
only the agent container receives the read-only secret. Key material is never
included in `/lab`, MLflow reports, the EvalHub job spec or terminal arguments.

- `./lab.sh model status`: display selected backend (never the secret value).
- `./lab.sh model use local`: use the original local Ollama configuration.
- `./lab.sh model use deepseek ~/Downloads/deepseek-api-key.txt [deepseek-flash|deepseek-v4-pro]`:
  store the contents securely in Podman and select the hosted endpoint.
- `./lab.sh model test`: validate the selected backend; hosted test uses the free `/models` request.
- `./lab.sh run lab1b 3`: run with the currently selected backend.

For Lab 2, DeepSeek API is the **baseline** and local Qwen remains the
**candidate** when remote mode is selected. Labs 0, 1, 1B and 3 use the
selected backend directly. Never switch model backends during an active job.
The key file should be a single line, mode `600`, outside the project and
all backup paths. Hosted API calls send **synthetic test prompts externally**
and incur DeepSeek usage charges. The default remains fully local.
The `model_digest` field for hosted evaluation records is explicitly
`API_ALIAS_NOT_PINNED:...`, not a cryptographic model digest: hosted versions
may change independently of the local experiment.

## V10: File-configured system prompts
- `config/prompts/system.txt`: default system prompt for agent versions v1/v2, used by Lab 1, 2, 3 baseline/regression and most Lab 0 probes.
- `config/prompts/lab1b.txt`: Cantonese-aware default used by Lab 1B and the v3 extension in Lab 3.
- Edit text files directly from macOS Terminal (e.g. `nano config/prompts/lab1b.txt`). Existing custom content is **never overwritten** by `--generate-only` upgrades.
- `./lab.sh prompt status`, `./lab.sh prompt path lab1b`, `./lab.sh prompt show lab1b`, `./lab.sh prompt validate` work without modifying the Podman machine.
- The read-only `/lab` container bind mount makes changes take effect on the *next agent request* without a restart or rebuild. Do not edit a prompt during an active evaluation; the agent snapshots it per request.
- Each `/run` response includes `system_prompt_sha256` so evaluation records reveal which exact system prompt generated the answer, without copying prompt contents into reports.
- Prompt files must be nonempty UTF-8, no more than 32 KiB, and cannot be symlinks. An invalid or missing prompt fails closed instead of silently falling back.
- Model selection is independent: same files apply to **local Ollama and hosted DeepSeek API**. Never place credentials, real customer data or secrets in prompts; hosted requests send prompt text to the provider.
