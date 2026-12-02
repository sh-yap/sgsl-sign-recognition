# Deploy the already-tested image. Creates billable Azure resources and a public HTTPS app.
param(
    [string]$SubscriptionId = '',
    [string]$Region = 'japaneast',
    [switch]$ShowRegionPolicy
)
$ErrorActionPreference = 'Stop'
$script:azure = (Get-Command az -ErrorAction Stop).Source
$root = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
$statePath = Join-Path $root 'artifacts/packages/azure-deployment.json'
function Invoke-Azure {
    & $script:azure @args --only-show-errors
    if ($LASTEXITCODE -ne 0) { throw 'Azure command failed. Stop here and share the error above. Resources already created are retained for retry.' }
}

# Resolve one student subscription explicitly; do not silently use a different account.
# Parenthesize deserialization so Windows PowerShell 5.1 enumerates the JSON
# array itself; otherwise [] is retained as one pipeline object (Count = 1).
$accounts = @((Invoke-Azure account list -o json | ConvertFrom-Json))
if ($SubscriptionId) {
    $selected = @($accounts | Where-Object { $_.id -eq $SubscriptionId -and $_.state -eq 'Enabled' })
} else {
    $selected = @($accounts | Where-Object { $_.name -match 'Student' -and $_.state -eq 'Enabled' })
}
if ($selected.Count -ne 1) { throw 'Run az login, then specify one student subscription with -SubscriptionId if necessary.' }
$subscription = $selected[0]
Invoke-Azure account set --subscription $subscription.id
if ($ShowRegionPolicy) {
    Invoke-Azure policy assignment list --scope "/subscriptions/$($subscription.id)" --disable-scope-strict-match --query '[].{name:displayName,parameters:parameters,definition:policyDefinitionId}' -o json
    Write-Host 'Find the allowed resource deployment regions/locations policy and its location-list parameter. An empty result does not establish unrestricted access; check Policy > Assignments in the portal.'
    return
}
$docker = (Get-Command docker -ErrorAction Stop).Source
Write-Host "Deploying to: $($subscription.name), region: $Region"
$imageId = & $docker image inspect sgsl-demo:azure-six-check --format '{{.Id}}'
if ($LASTEXITCODE -ne 0 -or $imageId -notmatch '^sha256:[a-f0-9]{64}$') { throw 'Tested sgsl-demo:azure-six-check image is unavailable. Run test-local.ps1 first.' }
$imageTag = 'sha-' + $imageId.Substring(7,16)
$group = 'rg-cvdl-demo'
$appName = 'sgsl-demo'
$environmentName = 'cvdl-env'
# Deterministic per subscription: retries reuse the registry rather than charging for duplicates.
$registry = 'cvdl' + $subscription.id.Replace('-', '').Substring(0,20)
if (Test-Path -LiteralPath $statePath) {
    $old = Get-Content -LiteralPath $statePath -Raw | ConvertFrom-Json
    if ($old.subscription_id -ne $subscription.id) {
        throw 'Saved deployment uses another subscription. Review artifacts/packages/azure-deployment.json before creating another deployment.'
    }
    if ($old.region -ne $Region) {
        $exists = Invoke-Azure group exists --name $group -o tsv
        if ($exists -eq 'true') {
            $existing = @((Invoke-Azure resource list --resource-group $group -o json | ConvertFrom-Json))
            if ($existing.Count) { throw 'Resources already exist in the deployment group. Review them before changing region; no resources were moved or deleted.' }
        }
        Write-Host "No resources in deployment group; retrying in $Region. Existing group metadata location is preserved."
    }
    $registry = $old.registry
}
New-Item -ItemType Directory -Force -Path (Split-Path $statePath) | Out-Null
$state = [ordered]@{ subscription_id=$subscription.id; region=$Region; resource_group=$group;
    registry=$registry; app=$appName; environment=$environmentName; image_id=$imageId; image_tag=$imageTag }
$state | ConvertTo-Json | Set-Content -LiteralPath $statePath -Encoding UTF8

Invoke-Azure extension add --name containerapp --upgrade
foreach ($provider in @('Microsoft.App', 'Microsoft.ContainerRegistry', 'Microsoft.ManagedIdentity')) {
    Invoke-Azure provider register --namespace $provider --wait
}
$groupExists = Invoke-Azure group exists --name $group -o tsv
if ($groupExists -ne 'true') { Invoke-Azure group create --name $group --location $Region --tags project=cvdl -o none }
$apps = @((Invoke-Azure containerapp list --resource-group $group -o json | ConvertFrom-Json))
$appExists = [bool]($apps | Where-Object name -eq $appName)
$qwenSetup = 'In Azure Portal > sgsl-demo > Secrets, add qwen-api-key and qwen-base-url from the same Model Studio workspace, then rerun deploy.ps1. Do not share their values.'
if ($appExists) {
    $names = @(Invoke-Azure containerapp secret list -g $group -n $appName --query '[].name' -o tsv)
    if ('qwen-api-key' -notin $names -or 'qwen-base-url' -notin $names) { throw $qwenSetup }
}
$registries = @((Invoke-Azure acr list --resource-group $group -o json | ConvertFrom-Json))
if (-not ($registries | Where-Object name -eq $registry)) {
    Invoke-Azure acr create --name $registry --resource-group $group --location $Region --sku Basic --admin-enabled false -o none
}
$acr = Invoke-Azure acr show --name $registry -o json | ConvertFrom-Json
Invoke-Azure acr login --name $registry
$remoteImage = "$($acr.loginServer)/sgsl-demo:$imageTag"
& $docker tag $imageId $remoteImage
if ($LASTEXITCODE -ne 0) { throw 'Image tagging failed.' }
& $docker push $remoteImage
if ($LASTEXITCODE -ne 0) { throw 'Image push failed. Rerun this script after resolving the Docker error.' }

$environments = @((Invoke-Azure containerapp env list --resource-group $group -o json | ConvertFrom-Json))
if (-not ($environments | Where-Object name -eq $environmentName)) {
    Invoke-Azure containerapp env create --name $environmentName --resource-group $group --location $Region --logs-destination none -o none
}
$environmentId = Invoke-Azure containerapp env show --name $environmentName --resource-group $group --query id -o tsv
Invoke-Azure identity create --name cvdl-image-pull --resource-group $group --location $Region -o none
$identity = Invoke-Azure identity show --name cvdl-image-pull --resource-group $group -o json | ConvertFrom-Json
$roles = @((Invoke-Azure role assignment list --scope $acr.id -o json | ConvertFrom-Json))
if (-not ($roles | Where-Object { $_.principalId -eq $identity.principalId -and $_.roleDefinitionName -eq 'AcrPull' })) {
    Invoke-Azure role assignment create --assignee-object-id $identity.principalId --assignee-principal-type ServicePrincipal --role AcrPull --scope $acr.id -o none
}
Write-Host 'Allowing time for registry pull permissions to propagate...'
Start-Sleep -Seconds 20

$probe = @(
    @{type='Startup'; httpGet=@{path='/health/live'; port=8000; scheme='HTTP'}; periodSeconds=10; timeoutSeconds=5; failureThreshold=30},
    @{type='Readiness'; httpGet=@{path='/health/ready'; port=8000; scheme='HTTP'}; periodSeconds=10; timeoutSeconds=5; failureThreshold=3},
    @{type='Liveness'; httpGet=@{path='/health/live'; port=8000; scheme='HTTP'}; periodSeconds=30; timeoutSeconds=5; failureThreshold=3}
)
$identities = @{}
$identities[$identity.id] = @{}
$definition = @{
    name=$appName; type='Microsoft.App/containerApps'; location=$Region;
    identity=@{type='UserAssigned'; userAssignedIdentities=$identities};
    properties=@{
        managedEnvironmentId=$environmentId; workloadProfileName='Consumption';
        configuration=@{
            activeRevisionsMode='Single';
            ingress=@{external=$true; targetPort=8000; transport='auto'; allowInsecure=$false;
                traffic=@(@{latestRevision=$true; weight=100})};
            registries=@(@{server=$acr.loginServer; identity=$identity.id})
        };
        template=@{
            containers=@(@{name='sgsl'; image=$remoteImage; resources=@{cpu=1.0; memory='2Gi'}; probes=$probe});
            scale=@{minReplicas=0; maxReplicas=1}
        }
    }
}
# JSON is also valid YAML; no credentials are written to this resource definition.
$definitionPath = Join-Path (Split-Path $statePath) 'azure-containerapp.json'
# Windows PowerShell 5.1 Set-Content -Encoding UTF8 adds a BOM. The Azure
# extension opens this file using the Windows locale, which can corrupt that
# prefix and make otherwise valid JSON fail YAML parsing. Write BOM-free UTF-8.
$definitionJson = $definition | ConvertTo-Json -Depth 15
[IO.File]::WriteAllText($definitionPath, $definitionJson, (New-Object System.Text.UTF8Encoding($false)))
if ($appExists) {
    Invoke-Azure containerapp update --name $appName --resource-group $group --image $remoteImage --set-env-vars 'QWEN_API_KEY=secretref:qwen-api-key' 'QWEN_BASE_URL=secretref:qwen-base-url' 'SGSL_QWEN_TEXT_MODEL=qwen3.8-flash' -o none
} else {
    Invoke-Azure containerapp create --name $appName --resource-group $group --yaml $definitionPath -o none
    # A new app must exist before its operator can add the two secrets in the portal.
    throw "App created; Qwen setup pending. $qwenSetup"
}
$fqdn = Invoke-Azure containerapp show --name $appName --resource-group $group --query properties.configuration.ingress.fqdn -o tsv
if (-not $fqdn) { throw 'No app URL returned. Check the Azure deployment status.' }
$url = "https://$fqdn"
$state['url'] = $url
$state | ConvertTo-Json | Set-Content -LiteralPath $statePath -Encoding UTF8
Write-Host "App URL: $url"
$ready = $false
$deadline = (Get-Date).AddMinutes(5)
while ((Get-Date) -lt $deadline) {
    try {
        $health = Invoke-RestMethod "$url/health/ready" -TimeoutSec 15
        if ($health.status -eq 'ready') { $ready = $true; break }
    } catch { }
    Start-Sleep -Seconds 10
}
if (-not $ready) { throw "Deployment exists at $url but readiness has not passed. Inspect Azure logs; do not treat this as a successful deployment." }
$models = Invoke-RestMethod "$url/api/models" -TimeoutSec 20
if (-not $models.sgsl.ready -or $models.sgsl.model_count -ne 6 -or -not $models.asl.ready) { throw 'Cloud model readiness failed.' }
$catalog = Invoke-RestMethod "$url/api/learning/catalog" -TimeoutSec 20
if (-not $catalog.vlm.enabled -or $catalog.vlm.provider -ne 'qwen_text' -or $catalog.vlm.model -ne 'qwen3.8-flash') { throw 'Cloud Learning is not configured for the expected Qwen provider/model.' }
if ($catalog.signs.Count -ne 35 -or @($catalog.signs | Where-Object { -not $_.comparison_available }).Count) { throw 'Cloud reference catalog is incomplete.' }
$module = Invoke-WebRequest "$url/static/review.mjs" -UseBasicParsing -TimeoutSec 20
if ($module.Headers['Content-Type'] -notmatch 'javascript|ecmascript') { throw 'Cloud JavaScript module content type is incorrect.' }
foreach ($sign in $catalog.signs) {
    if (-not $sign.video_url) { throw "Missing cloud video for $($sign.label)." }
    Invoke-WebRequest ($url + $sign.video_url) -Method Head -UseBasicParsing -TimeoutSec 20 | Out-Null
}
Write-Host "PASS: Six SgSL models, ASL, Qwen configuration, all 35 references/videos, and replay module are available. Open $url"
Write-Host 'Test the camera and one Learning attempt at the HTTPS URL. Confirm an accepted Learning attempt returns actual Qwen feedback (requires provider quota).'
Write-Host 'Consumption scaling: 0-1 replicas. Registry storage still consumes credits while the app is idle.'
