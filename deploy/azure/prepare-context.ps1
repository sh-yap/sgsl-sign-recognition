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
    if ($relative -match '^demo/' -and $relative -notmatch '\.(py|json|html|m?js|css|svg|png|jpg|jpeg|webp|woff2?|txt|md|mp4)$') { continue }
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
$checkpoint = 'outputs/team_experiments/hand_extraction_v3_selected/ft2_hand_dropout/all_views/fold_01/seed_42'
foreach ($name in @('best.pt', 'complete.json')) { Copy-Artifact "$checkpoint/$name" "runtime/checkpoint/$name" }
$bundle = 'sgsl_hand_extraction_v3_selected'
foreach ($name in @('dataset_fingerprint.json', 'derived_manifest.csv')) { Copy-Artifact "$bundle/$name" "runtime/features/$name" }
foreach ($name in @('pose_landmarker_full.task', 'hand_landmarker.task')) { Copy-Artifact "$bundle/models/$name" "runtime/features/models/$name" }
$identity = Get-Content (Join-Path $root "$bundle/dataset_fingerprint.json") -Raw | ConvertFrom-Json
$manifestHash = (Get-FileHash (Join-Path $root "$bundle/derived_manifest.csv") -Algorithm SHA256).Hash.ToLowerInvariant()
if ($manifestHash -ne $identity.derived_manifest_sha256) { throw 'Reference manifest hash does not match the bundle identity.' }
$count = 0
$missing = @()
$labels = @{}
foreach ($row in (Import-Csv (Join-Path $root "$bundle/derived_manifest.csv"))) {
    if ($row.view -ne 'front' -or $row.hand_extraction_configuration -ne 'D') { continue }
    $variant = if ($row.variant) { $row.variant } else { 'default' }
    $relative = "landmarks/$($row.signer)/$($row.label)/$variant/front.npz"
    $source = Join-Path $root "$bundle/$relative"
    if (-not (Test-Path -LiteralPath $source -PathType Leaf)) { $missing += $relative; continue }
    if ((Get-FileHash -LiteralPath $source -Algorithm SHA256).Hash.ToLowerInvariant() -ne $row.landmark_sha256) {
        throw "Reference hash mismatch: $relative"
    }
    Copy-Artifact "$bundle/$relative" "runtime/features/$relative"
    $count++
    $labels[$row.label] = $true
}
if ($labels.Count -ne 35) { throw "Only $($labels.Count) of 35 signs have reference landmarks." }
Copy-Artifact 'deploy/azure/Dockerfile' 'Dockerfile'
@('.git', '.env', '.env.*', '**/__pycache__', '**/*.pyc') | Set-Content (Join-Path $destination '.dockerignore') -Encoding ASCII
$files = @(Get-ChildItem -LiteralPath $destination -Recurse -File)
$inventory = foreach ($file in $files) {
    [ordered]@{ path = $file.FullName.Substring($destination.Length + 1).Replace('\', '/'); bytes = $file.Length;
        sha256 = (Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256).Hash.ToLowerInvariant() }
}
[ordered]@{ created_utc = [DateTime]::UtcNow.ToString('o'); reference_count = $count;
    reference_videos = [bool]$IncludeReferenceVideos; missing_references = $missing; files = @($inventory) } |
    ConvertTo-Json -Depth 5 | Set-Content (Join-Path $destination 'package-manifest.json') -Encoding UTF8
Write-Host "Prepared $count verified front references and $($files.Count) files."
if ($missing.Count) { Write-Host "$($missing.Count) absent reference files skipped; all 35 signs remain covered. See package-manifest.json." }
Write-Host ('Package size: {0:N1} MiB' -f (($files | Measure-Object Length -Sum).Sum / 1MB))
Write-Output $destination
