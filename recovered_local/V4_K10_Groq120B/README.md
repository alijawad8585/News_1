# V4 K10 - local Groq GPT-OSS 120B pipeline

Complete Windows adaptation of the supplied incomplete Colab snippets. All project files and generated reports live in this folder; the original CSV is read directly at:

`D:\Ai_agent\project\BGE_K11_Merged_Final_K10 (1).csv`

No Google Drive mounting, Colab imports or browser downloads are required. The original CSV is never rewritten or moved.

## Run

```powershell
cd D:\Ai_agent\project\V4_K10_Groq120B
.\run.ps1 -Install      # install dependencies and run/resume all 10 clusters
.\run.ps1               # subsequent runs: reuse checkpoints
.\run.ps1 -PrepareOnly  # sample + local reports, no API call
.\run.ps1 -ClusterLimit 1  # optional single-cluster pilot
```

The launcher uses the existing project `.venv`. An API key is accepted through a hidden prompt or `GROQ_API_KEY` / `GROQ_API_KEYS` process environment. Keys are never written to config, logs or output. Multiple keys are tried only for authentication failures. The first working key is retained; rate limits never trigger rotation. No credential is committed to this project.

## What it does

1. Validates source columns, unique article IDs and 10 cluster IDs.
2. Selects 100 random nonempty articles per cluster, seed 42 + sorted cluster index (1,000 total). Saves the exact samples for reproducibility. Python random sampling is deterministic but intentionally not claimed identical to pandas sampling with the same seed.
3. Sends only article IDs, complete titles and complete summaries to `openai/gpt-oss-120b`. Existing labels, cluster IDs and quality flags are excluded from model input.
4. Infers one independent descriptive name, description, secondary topics, keywords, unrelated topics and recommendation per cluster.
5. Assesses every sampled article as CORE, RELATED, OUTLIER, MIXED or UNCLEAR. Strict JSON Schema plus local ID validation prevents missing or duplicated assessments from being accepted.
6. Writes CSV and a formatted Excel workbook. Existing category names are added locally afterward for comparison only.

Normally one request per cluster: **10 requests**. If an account rejects a 100-article request as too large, the pipeline infers subgroup profiles in 25-article batches, synthesizes one common profile, then assesses every article against that common profile. This fallback needs more calls/tokens and its method is recorded. It never silently drops articles or evaluates each subgroup against a different final theme.

## Token and API handling

- Medium reasoning effort follows the supplied research pipeline; compact JSON and brief reasons reduce unnecessary output.
- Only 1,000 sampled articles are sent, not all 43,891 records or their 27 columns.
- Exact request caching plus atomic checkpoints resumes successful work without repeating it.
- Compatibility fingerprint covers source hash, exact samples, configuration, prompts and schemas. Changed input/config uses a new output directory.
- Structured responses are validated before acceptance. Bounded retries handle network/server errors; `Retry-After` handles rate limits. Daily quota stops safely.
- Actual returned token usage is recorded, including responses that fail local validation. A response lost in transit cannot be accounted for locally and may be billed again on retry.
- Only run one process against a given output folder at a time.

## Files and reports

`config.json` contains paths and settings. `pipeline.py` is the complete runnable pipeline. `tests/test_pipeline.py` provides focused tests. `requirements.txt` declares dependencies and `run.ps1` starts the pipeline.

`outputs/latest_run.json` points to the latest fingerprinted run directory. Each run contains:

| File | Contents |
|---|---|
| `K10_Groq120B_Inferred_Cluster_Labels.xlsx` | Five sheets: cluster labels, article assessments, review queue, random samples, run metadata |
| `K10_Groq120B_Inferred_Cluster_Labels.csv` | Ten cluster reports, independent names and existing names for comparison |
| `K10_Groq120B_Article_Fit_Assessments.csv` | All 1,000 samples with explicit CHECKED / NOT_CHECKED status |
| `K10_Groq120B_Sampled_Articles.csv` | Exact random sample, IDs, titles and summaries |
| `K10_Groq120B_Review_Queue.csv` | Checked RELATED / OUTLIER / MIXED / UNCLEAR records |
| `K10_Groq120B_Run_Metadata.json` | Source hashes, settings, coverage, timestamps and actual token usage |
| `Groq_Inference_Checkpoint.json` | Validated responses and completed clusters for resume |
| `REPORT.md` | Readable summary and comparison |

The remaining 42,891 articles are **not individually assessed**. No inferred label is automatically used to relabel the full dataset. AI-assessed CORE percentages are sample statistics, not verified ground-truth accuracy or human-certified cluster purity. Final taxonomy approval remains a human research decision.

The Excel workbook explicitly stores text as text (including strings beginning with `=`). CSV retains raw article text. All generated data and checkpoints are Git-ignored.

## Tests

```powershell
..\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Official references: [Groq structured outputs](https://console.groq.com/docs/structured-outputs), [GPT-OSS 120B](https://console.groq.com/docs/model/openai/gpt-oss-120b), [organization-level rate limits](https://console.groq.com/docs/rate-limits).
