param(
    [ValidateRange(1024, 65535)]
    [int]$Port = 8012,
    [string]$TextModel = ''
)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$dotenvPath = Join-Path $projectRoot '.env'

# Load simple KEY=VALUE entries without evaluating the file as PowerShell.
# Existing process variables take precedence over values stored in .env.
if (Test-Path -LiteralPath $dotenvPath) {
    foreach ($rawLine in Get-Content -LiteralPath $dotenvPath -Encoding UTF8) {
        $line = $rawLine.Trim()
        if (-not $line -or $line.StartsWith('#')) { continue }
        if ($line -notmatch '^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$') {
            throw 'Invalid .env entry. Use KEY=VALUE syntax; values are hidden.'
        }
        $name = $Matches[1]
        $value = $Matches[2].Trim()
        if ($value.Length -ge 2 -and (($value.StartsWith('"') -and $value.EndsWith('"')) -or
                ($value.StartsWith("'") -and $value.EndsWith("'")))) {
            $value = $value.Substring(1, $value.Length - 2)
        }
        if (-not [Environment]::GetEnvironmentVariable($name, 'Process')) {
            [Environment]::SetEnvironmentVariable($name, $value, 'Process')
        }
    }
    Write-Host 'Loaded local settings from .env (values hidden).'
}

$demoPython = Join-Path $projectRoot '.venv-demo\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $demoPython)) {
    throw 'The demo Python environment is missing. Follow demo/README.md to install demo/requirements.txt in .venv-demo first.'
}

if (-not $env:QWEN_API_KEY -and -not $env:DASHSCOPE_API_KEY) {
        $qwenSecret = Read-Host 'Enter your Alibaba Model Studio Singapore API key (hidden)' -AsSecureString
        $env:QWEN_API_KEY = [System.Net.NetworkCredential]::new('', $qwenSecret).Password
        if (-not $env:QWEN_API_KEY) { throw 'An Alibaba API key is required for Qwen review.' }
    }
    if (-not $env:QWEN_BASE_URL -and -not $env:QWEN_WORKSPACE_ID) {
        $qwenWorkspace = (Read-Host 'Enter your Singapore workspace ID, or its OpenAI-compatible base URL').Trim()
        if ($qwenWorkspace.StartsWith('https://')) {
            $env:QWEN_BASE_URL = $qwenWorkspace.TrimEnd('/')
        } elseif ($qwenWorkspace -match '^[A-Za-z0-9][A-Za-z0-9-]{0,80}$') {
            $env:QWEN_WORKSPACE_ID = $qwenWorkspace
        } else {
            throw 'Enter the workspace ID from Model Studio, or the full Singapore HTTPS base URL ending in /compatible-mode/v1.'
        }
    }
    if (-not $env:QWEN_BASE_URL) {
        $env:QWEN_BASE_URL = "https://$($env:QWEN_WORKSPACE_ID).ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1"
    }
    $qwenUri = [Uri]$env:QWEN_BASE_URL
    if ($qwenUri.Scheme -ne 'https' -or $qwenUri.UserInfo -or $qwenUri.Query -or $qwenUri.Fragment -or
        $qwenUri.Port -ne 443 -or
        ($qwenUri.Host -notlike '*.ap-southeast-1.maas.aliyuncs.com' -and $qwenUri.Host -ne 'dashscope-intl.aliyuncs.com') -or
        $qwenUri.AbsolutePath.TrimEnd('/') -ne '/compatible-mode/v1') {
        throw 'QWEN_BASE_URL must be the Singapore OpenAI-compatible base URL ending in /compatible-mode/v1. Check demo/QWEN_SETUP.md.'
    }
    if ($TextModel) {
        $env:SGSL_QWEN_TEXT_MODEL = $TextModel
    } elseif (-not $env:SGSL_QWEN_TEXT_MODEL -or $env:SGSL_QWEN_TEXT_MODEL -eq 'qwen3.7-plus') {
        # Migrate the previous launcher default, which may remain in this terminal.
        $env:SGSL_QWEN_TEXT_MODEL = 'qwen3.8-flash'
    }
    Write-Host "Learning text landmark analysis: Qwen ($env:SGSL_QWEN_TEXT_MODEL)"
    Write-Host 'Request limit: 64 KiB; output limit: 4096 tokens; thinking disabled.'
    Write-Host 'Before live use, check this exact model has remaining Singapore/International trial quota and Free Quota Only is enabled in Model Studio.'

Write-Host "Open http://localhost:$Port and select Learning. Credentials are used only by this server process."
Push-Location $projectRoot
try {
    & $demoPython -m uvicorn demo.server:app --host 127.0.0.1 --port $Port
} finally {
    Pop-Location
}
