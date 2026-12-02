# Run in a normal user PowerShell terminal with Docker Desktop running.
param([switch]$IncludeReferenceVideos)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
$docker = Get-Command docker -ErrorAction Stop
$container = 'sgsl-azure-check-' + (Get-Date -Format 'yyyyMMddHHmmss')
$image = 'sgsl-demo:azure-six-candidate'

& $docker.Source info --format '{{.OSType}}'
if ($LASTEXITCODE -ne 0) { throw 'Docker engine is unavailable. Open Docker Desktop and wait for it to start.' }
$context = & (Join-Path $PSScriptRoot 'prepare-context.ps1') -IncludeReferenceVideos:$IncludeReferenceVideos
& $docker.Source build --platform linux/amd64 -t $image $context
if ($LASTEXITCODE -ne 0) { throw 'Image build failed. Do not deploy; share the last build error.' }

& $docker.Source run -d --name $container --memory 2g --cpus 1 -p 127.0.0.1:8014:8000 $image
if ($LASTEXITCODE -ne 0) { throw 'Container launch failed. Check whether port 8014 is already in use.' }

try {
    $ready = $false
    $deadline = (Get-Date).AddMinutes(3)
    while ((Get-Date) -lt $deadline) {
        try {
            $result = Invoke-RestMethod 'http://127.0.0.1:8014/health/ready' -TimeoutSec 5
            if ($result.status -eq 'ready') { $ready = $true; break }
        } catch { }
        # A responding model API means startup finished. Do not wait three minutes
        # when initialization has already failed and cannot recover by polling.
        $startupModels = $null
        try {
            $startupModels = Invoke-RestMethod 'http://127.0.0.1:8014/api/models' -TimeoutSec 5
        } catch { }
        if ($startupModels -and -not $startupModels.sgsl.ready -and $startupModels.sgsl.error) {
            throw "SgSL initialization failed: $($startupModels.sgsl.error)"
        }
        Start-Sleep -Seconds 3
    }
    if (-not $ready) { throw 'Model did not become ready within 3 minutes.' }
    # A healthy API does not establish that the browser module graph can load.
    $browserFiles = Get-ChildItem (Join-Path $context 'demo/static') -Recurse -File |
        Where-Object { $_.Extension -in @('.js', '.mjs', '.css') }
    foreach ($file in $browserFiles) {
        $relative = $file.FullName.Substring((Join-Path $context 'demo/static').Length).Replace('\', '/')
        $asset = Invoke-WebRequest ("http://127.0.0.1:8014/static" + $relative) -UseBasicParsing -TimeoutSec 15
        if ($file.Extension -in @('.js', '.mjs') -and $asset.Headers['Content-Type'] -notmatch 'javascript|ecmascript') {
            throw "Incorrect JavaScript content type for $relative"
        }
    }
    # Compare with source too, so omitted modules cannot silently escape this test.
    foreach ($relative in @(git -C $root ls-files -- 'demo/static/*.js' 'demo/static/*.mjs')) {
        if (-not (Test-Path -LiteralPath (Join-Path $context $relative))) { throw "Missing browser module: $relative" }
    }
    Write-Host 'PASS: browser modules and styles are present and served.'
    $models = Invoke-RestMethod 'http://127.0.0.1:8014/api/models' -TimeoutSec 15
    if (-not $models.sgsl.ready -or $models.sgsl.model_count -ne 6 -or -not $models.asl.ready) { throw 'One or more recognition models are unavailable.' }
    $catalog = Invoke-RestMethod 'http://127.0.0.1:8014/api/learning/catalog' -TimeoutSec 15
    if ($catalog.signs.Count -ne 35 -or @($catalog.signs | Where-Object { -not $_.comparison_available }).Count) {
        throw 'Expected reference comparisons for all 35 signs.'
    }
    if ($IncludeReferenceVideos) {
        foreach ($sign in $catalog.signs) {
            if (-not $sign.video_url) { throw "Missing reference video for $($sign.label)." }
            $video = Invoke-WebRequest ("http://127.0.0.1:8014" + $sign.video_url) -Method Head -UseBasicParsing -TimeoutSec 15
            if ($video.StatusCode -ne 200) { throw "Cannot serve reference video for $($sign.label)." }
        }
        Write-Host 'PASS: all 35 reference video URLs are available.'
    }
    Write-Host 'PASS: Linux container ready; six SgSL models and ASL loaded; all 35 Learning signs covered.'
    & $docker.Source stats --no-stream $container
    Write-Host 'Open http://localhost:8014 to test the camera and one Learning attempt.'
    if (-not $IncludeReferenceVideos) { Write-Host 'Reference videos omitted. Use -IncludeReferenceVideos to include the bundled teaching clips.' }
    Write-Host 'Qwen needs separate runtime credentials; they are never included in the image.'
    if ($IncludeReferenceVideos) {
        & $docker.Source tag $image 'sgsl-demo:azure-six-check'
        if ($LASTEXITCODE -ne 0) { throw 'Failed to tag the verified deployment image.' }
        Write-Host 'Test image ready for deployment: sgsl-demo:azure-six-check'
    }
    Write-Host "Container name: $container"
    Write-Host "Stop after testing: docker stop $container"
} catch {
    $failure = $_
    # Uvicorn emits to stderr. Preserve its traceback even in Windows PowerShell,
    # and exclude repetitive health requests instead of truncating startup logs.
    $previousPreference = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    & $docker.Source logs $container 2>&1 |
        Where-Object { "$_" -notmatch '"GET /health/(ready|live) HTTP/' } |
        ForEach-Object { Write-Host "$_" }
    $ErrorActionPreference = $previousPreference
    Write-Host "Failed test container retained for diagnosis: $container"
    Write-Host "Stop it with: docker stop $container"
    throw $failure
}
