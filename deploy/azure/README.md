# Deploy the studio to Azure

To try the existing deployment, [open the studio](https://sgsl-demo.salmonforest-e9bd6621.japaneast.azurecontainerapps.io). The steps below are for the person maintaining or reproducing the deployment. Run PowerShell from the root of the Git clone.

## 1. Build and test locally

Follow the [Windows Docker setup](../../demo/README.md#start) to place the private files, start Docker Desktop with its Linux engine, and run:

```powershell
.\deploy\azure\test-local.ps1 -IncludeReferenceVideos
```

This builds the Linux CPU image tagged `sgsl-demo:azure-check` and starts it at **http://localhost:8014**. For parity with the hosted demo, include the project's 35 teaching videos. The build uses the selected V3 checkpoint, ASL baseline, extraction models and verified front-view landmark references. It excludes raw dataset footage and local API keys. Keep the image private.

Wait for the model and video checks to pass, then allow camera access and try one recognition and one Learning attempt. If the engine is stopped, open Docker Desktop and wait until `docker version` shows a Server section. If readiness stays at 503, inspect the first startup error in the retained container's logs; the script prints the container name. Stopping the test container leaves the tested image available to deploy.

## 2. Sign in and select a region

Install the Azure CLI if needed (`winget install --exact --id Microsoft.AzureCLI`, then open a new terminal). Sign in using the account that owns the student subscription:

```powershell
az login
az extension add --name containerapp --upgrade
.\deploy\azure\deploy.ps1 -ShowRegionPolicy
```

The project deployed to **Japan East (`japaneast`)**. The script defaults to `southeastasia` if the region is omitted; that region was blocked for this subscription. On another subscription, check its allowed locations before deploying. A blank policy result is inconclusive: check **Policy → Assignments** in the Azure portal. If you have multiple student subscriptions, pass `-SubscriptionId <your-subscription-id>` to each invocation of the deployment script.

## 3. Publish the tested image

This step creates or reuses billable Azure resources and publishes an HTTPS site. Use it only when you intend to deploy.

```powershell
.\deploy\azure\deploy.ps1 -Region japaneast
```

The script pushes the already-tested image to a private Basic Azure Container Registry. Azure Container Apps pulls it using a managed identity and runs it in the Consumption environment with 1 vCPU, 2 GiB of memory, one worker and 0–1 replicas. The app listens on port 8000 inside the container; users open the printed HTTPS URL. Camera input is processed on the server. Qwen Learning feedback is not configured in this deployment; only the separately labelled local landmark fallback is available.

On an interrupted run, inspect the reported error before retrying. The script saves deployment details under `artifacts/packages/azure-deployment.json` to reuse resources. Do not delete the group or switch regions just to retry the same deployment.

## 4. Verify and monitor

- Wait for the script's **PASS**: it checks readiness, models, all 35 Learning references/videos, and the replay module. From another laptop, open the printed URL and repeat a camera recognition and Learning attempt to check the browser workflow.
- To diagnose a running app, check `/health/ready`, `/api/models`, and `/api/learning/catalog` on its URL. The separate `/health/live` probe only establishes that the process is alive.
- The app can scale to zero. Open it shortly before presenting to allow for a cold start. The registry can still consume credits while the app is idle. Check **Resource groups → rg-cvdl-demo → Cost analysis** to see spending by resource.
- For a new version, rerun the local build and test first, then deploy the new image to the same region.
