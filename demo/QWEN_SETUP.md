# Qwen landmark feedback

Learning uses `qwen3.8-flash` through Alibaba Model Studio to turn aligned
landmark measurements into teaching suggestions. Recognition, similarity,
and landmark extraction run on the app server; replay is shown in the browser.
Qwen receives compact numerical
measurements only after the recognizer accepts the selected sign; no video
frames or photos are sent.

For the hosted site, use the [Azure secret setup](../deploy/azure/README.md#3-configure-qwen-and-publish). The instructions below are for a local server only.

## Setup on the demo computer

1. Install the demo Python environment and model assets as described in
   [README.md](README.md).
2. Create a Model Studio API key in the Singapore/International workspace.
   Check that the chosen model has quota. If you want requests to stop when
   trial quota ends, enable **Free Quota Only** in Model Studio.
3. To avoid entering credentials after every terminal restart, copy
   `.env.example` to `.env` in the repository root and fill in the API key and endpoint for your workspace:

   ```dotenv
   QWEN_API_KEY=your-singapore-model-studio-api-key
   QWEN_BASE_URL=https://your-workspace-id.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1
   SGSL_QWEN_TEXT_MODEL=qwen3.8-flash
   ```

   `.env` is ignored by Git. Never commit, upload, or share it. You may use
   `QWEN_WORKSPACE_ID=your-workspace-id` instead of the complete base URL.
4. From the project root, run:

   ```powershell
   .\demo\start-learning.ps1
   ```

   The launcher loads `.env` first, then prompts securely for any required
   value that is still missing. Existing terminal environment variables take
   precedence over `.env`. You may select a different available text model
   with `-TextModel MODEL_NAME`.
5. Open `http://localhost:8012` and use **Learning**.

If script execution is blocked, run:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\demo\start-learning.ps1
```

For manual startup, set `QWEN_API_KEY` (or `DASHSCOPE_API_KEY`) and either
`QWEN_WORKSPACE_ID` or `QWEN_BASE_URL`, then run the Uvicorn command in
[README.md](README.md). `SGSL_QWEN_TEXT_MODEL` selects the model; the default
is `qwen3.8-flash`. `SGSL_VLM_TIMEOUT_SECONDS` sets the retry budget.

## Feedback and API usage

The request is capped at 64 KiB and the completion at 4096 tokens. Qwen is
asked for up to six findings; it need not fill that number. All components are
retained in the compact evidence. Aligned trajectories use 16 samples where
they fit, otherwise 12, 8, or 6. The full local evidence and exact transmitted
input can be inspected with **Export analysis details**.

Temporary HTTP failures and connection problems receive bounded retries.
**Retry Qwen analysis** reuses the saved numerical evidence without repeating
video extraction; it makes another API request. Playback, selecting a different
correction, and exporting details make no API request. If Qwen is unavailable,
the page says “Qwen analysis is unavailable. Please try again later.” and shows
no local corrective instructions. No other hosted
provider is used automatically.

The numerical comparison and evidence checks are safeguards, not validated
sign language teaching accuracy. Sign profiles and thresholds should be
reviewed against SgSL examples before claiming accuracy across all 35 signs.

`python scripts/evaluate_landmark_analysis.py` prepares text evidence from existing
references without API calls. Its `--live` option explicitly makes model calls.

Saved practice exports in `demo/fixtures/` are local, ignored by Git, and not
needed to run the website. Regression tests that use those exports run when the
files are present and skip those cases on a fresh clone.
