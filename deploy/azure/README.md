# Deploy the studio to Azure

To try the existing deployment, [open the studio](https://sgsl-demo.salmonforest-e9bd6621.japaneast.azurecontainerapps.io). The steps below are for the person maintaining or reproducing the deployment. Run PowerShell from the root of the Git clone.

## 1. Build and test locally

Start Docker Desktop with its Linux engine. Use a Git clone (the packager enumerates tracked files). The six checkpoints, extraction models, reference landmarks and teaching videos ship in this repository; no private training folders, raw videos or local Qwen credentials are required. Run:

```powershell
.\deploy\azure\test-local.ps1 -IncludeReferenceVideos
```

This builds the Linux CPU image tagged `sgsl-demo:azure-six-check` and starts it at **http://localhost:8014**. For parity with the hosted demo, include the project's 35 teaching videos. The build uses the hash-verified six-model bundle from `artifacts/runtime/sgsl_v3` (scratch and FT2 hand dropout, seeds 7/42/1337, fold 1), ASL baseline, extraction models and verified front-view landmark references. It excludes raw dataset footage and local API keys. Keep the image private.

Wait for the model and video checks to pass, then allow camera access and try one recognition and one Learning attempt. If the engine is stopped, open Docker Desktop and wait until `docker version` shows a Server section. If readiness stays at 503, inspect the first startup error in the retained container's logs; the script prints the container name. Stopping the test container leaves the tested image available to deploy.

## 2. Sign in and select a region

Install the Azure CLI if needed (`winget install --exact --id Microsoft.AzureCLI`, then open a new terminal). Sign in using the account that owns the student subscription:

```powershell
az login
az extension add --name containerapp --upgrade
.\deploy\azure\deploy.ps1 -ShowRegionPolicy
```

The project deployed to **Japan East (`japaneast`)**. The script now defaults to Japan East, matching the existing deployment. On another subscription, check its allowed locations before deploying. A blank policy result is inconclusive: check **Policy → Assignments** in the Azure portal. If you have multiple student subscriptions, pass `-SubscriptionId <your-subscription-id>` to each invocation of the deployment script.

## 3. Configure Qwen and publish

For the existing deployment, first open **Azure Portal → Container Apps → sgsl-demo → Secrets**. Add or update these two application secrets directly in the portal:

| Secret name | Value |
|---|---|
| `qwen-api-key` | Your Alibaba Model Studio Singapore/International API key. |
| `qwen-base-url` | The full HTTPS endpoint for the same workspace, e.g. `https://<workspace-id>.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1`. |

The script checks secret **names** and binds them to `QWEN_API_KEY` and `QWEN_BASE_URL` with `secretref:` when updating the app. It selects `qwen3.8-flash`. Never paste the key into a command, Git file, chat or Docker build argument. Model Studio usage is separate from Azure student credits; check quota for this model before inviting users.

For a brand-new app, run the command below once to create it, add the secrets when prompted by the script's setup message, then rerun. For an existing app, missing secrets stop the update before the new revision is published.

This step creates or reuses billable Azure resources and publishes an HTTPS site. Use it only when you intend to deploy.

```powershell
.\deploy\azure\deploy.ps1 -Region japaneast
```

The script pushes the already-tested image to a private Basic Azure Container Registry. Azure Container Apps pulls it using a managed identity and runs it in the Consumption environment with 1 vCPU, 2 GiB of memory, one worker and 0–1 replicas. The app listens on port 8000 inside the container; users open the printed HTTPS URL. Camera input is processed on the server. An accepted Learning attempt sends compact numerical landmark evidence to Qwen for feedback, not camera frames.

On an interrupted run, inspect the reported error before retrying. The script saves deployment details under `artifacts/packages/azure-deployment.json` to reuse resources. Do not delete the group or switch regions just to retry the same deployment.

## 4. Verify and monitor

- Wait for the script's **PASS**: it checks readiness, six SgSL members, ASL, all 35 Learning references/videos, the replay module and Qwen configuration. It does not contact Alibaba or verify key validity or quota. Confirm that an accepted Learning attempt returns Qwen feedback; if unavailable, check the endpoint, key and quota. From another laptop, open the printed URL and repeat a camera recognition and Learning attempt to check the browser workflow.
- To diagnose a running app, check `/health/ready`, `/api/models`, and `/api/learning/catalog` on its URL. The separate `/health/live` probe only establishes that the process is alive.
- The app can scale to zero. Open it shortly before presenting to allow for a cold start. The registry can still consume credits while the app is idle. Check **Resource groups → rg-cvdl-demo → Cost analysis** to see spending by resource.
- After rotating a secret, restart the active revision (or deploy a new one) to pick up the new value.
- For a new version, rerun the local build and test first, then deploy the new image to the same region.
