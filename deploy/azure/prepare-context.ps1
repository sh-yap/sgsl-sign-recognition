param([switch]$IncludeReferenceVideos)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
$destination = Join-Path $root ('artifacts/packages/azure-' + (Get-Date -Format 'yyyyMMdd-HHmmss-fff'))
New-Item -ItemType Directory -Path $destination | Out-Null

function Copy-Artifact([string]$RelativeSource, [string]$RelativeTarget) {
    $source = [IO.Path]::GetFullPath((Join-Path $root $RelativeSource))
    $target = [IO.Path]::GetFullPath((Join-Path $destination $RelativeTarget))
    if (-not $source.StartsWith($root + [IO.Path]::DirectorySeparatorChar) -or
        -not $target.StartsWith($destination + [IO.Path]::DirectorySeparatorChar)) { throw 'Path escaped the package root.' }
    if (-not (Test-Path -LiteralPath $source -PathType Leaf)) { throw "Missing required artifact: $RelativeSource" }
    New-Item -ItemType Directory -Force -Path (Split-Path $target) | Out-Null
    Copy-Item -LiteralPath $source -Destination $target
}

# Copy only tracked runtime source/assets; never recurse over the working tree.
$tracked = @(git -C $root ls-files -- demo scripts)
if ($LASTEXITCODE -ne 0) { throw 'Cannot read tracked runtime files.' }
foreach ($relative in $tracked) {
    if ($relative -match '(^|/)(test[^/]*|fixtures|__pycache__)(/|$)' -or $relative -match '/test_[^/]+$') { continue }
    if ($relative -match '^scripts/' -and $relative -notmatch '\.(py|json)$') { continue }
    if ($relative -match '^demo/' -and $relative -notmatch '\.(py|json|html|m?js|css|svg|png|jpg|jpeg|webp|woff2?|ttf|txt|md|mp4)$') { continue }
    if ($relative -match '\.mp4$' -and -not $IncludeReferenceVideos) { continue }
    Copy-Artifact $relative $relative
}
$baseline = 'baseline/asl_to_signbank_module_v3'
Copy-Artifact "$baseline/results/metrics.json" "$baseline/results/metrics.json"
Copy-Artifact "$baseline/metadata/selected_classes.csv" "$baseline/metadata/selected_classes.csv"
$metrics = Get-Content (Join-Path $root "$baseline/results/metrics.json") -Raw | ConvertFrom-Json
foreach ($seed in $metrics.final_seeds) {
    $relative = "$baseline/checkpoints/$($metrics.selected_configuration)_seed_$seed.pt"
    Copy-Artifact $relative $relative
}
# Preserve the tracked portable runtime layout used by demo.runtime_bundle.
$bundle = 'artifacts/runtime/sgsl_v3'
$manifest = Get-Content (Join-Path $root "$bundle/bundle.json") -Raw | ConvertFrom-Json
if ($manifest.format -ne 'sgsl_website_runtime_v1' -or $manifest.checkpoints.Count -ne 6 -or
    @($manifest.checkpoints | Sort-Object -Unique).Count -ne 6) { throw 'Expected six distinct V3 checkpoints.' }
Copy-Artifact "$bundle/bundle.json" "$bundle/bundle.json"
foreach ($notice in @('APACHE-2.0.txt', 'THIRD_PARTY_NOTICES.md')) {
    Copy-Artifact "artifacts/runtime/$notice" "artifacts/runtime/$notice"
}
$count = 0
foreach ($entry in $manifest.files.PSObject.Properties) {
    $rel = $entry.Name
    if ($rel -notmatch '^(checkpoints|features)/[a-zA-Z0-9_./-]+$' -or $rel.Contains('..')) { throw 'Invalid bundle inventory path.' }
    $path = "$bundle/$rel"
    Copy-Artifact $path $path
    if ((Get-FileHash -LiteralPath (Join-Path $destination $path)).Hash -ne $entry.Value) {
        throw "Bundle checksum mismatch: $path. Restore the tracked file before building."
    }
    if ($rel -like 'features/landmarks/*/front.npz') { $count++ }
}
Copy-Artifact 'deploy/azure/Dockerfile' 'Dockerfile'
@('.git', '.env', '.env.*', '**/__pycache__', '**/*.pyc') | Set-Content (Join-Path $destination '.dockerignore') -Encoding ASCII
$files = @(Get-ChildItem -LiteralPath $destination -Recurse -File)
$inventory = foreach ($file in $files) {
    [ordered]@{ path = $file.FullName.Substring($destination.Length + 1).Replace('\', '/'); bytes = $file.Length;
        sha256 = (Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256).Hash.ToLowerInvariant() }
}
[ordered]@{ created_utc = [DateTime]::UtcNow.ToString('o'); reference_count = $count;
    reference_videos = [bool]$IncludeReferenceVideos; checkpoint_count = $manifest.checkpoints.Count; files = @($inventory) } |
    ConvertTo-Json -Depth 5 | Set-Content (Join-Path $destination 'package-manifest.json') -Encoding UTF8
Write-Host "Prepared $count verified front references and $($files.Count) files."
Write-Host ('Package size: {0:N1} MiB' -f (($files | Measure-Object Length -Sum).Sum / 1MB))
Write-Output $destination
