# One-shot environment setup. Safe to re-run.
# Run from the project folder:
#   powershell -ExecutionPolicy Bypass -File .\setup_env.ps1

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"

# Native commands do not throw in PowerShell 5.1, so check exit codes by hand
function Assert-LastExit($step) {
    if ($LASTEXITCODE -ne 0) { throw "$step failed (exit code $LASTEXITCODE)" }
}

Write-Host "[1/5] Virtual environment"
if (-not (Test-Path $py)) {
    py -3.11 -m venv .venv
    Assert-LastExit "venv creation"
}

Write-Host "[2/5] Certificate bundle (pip's public CAs + Windows trusted roots)"
# Antivirus HTTPS scanning (e.g. Norton) signs traffic with a root that only Windows knows.
# TLS verification stays ON; pip just also trusts what Windows already trusts.
$bundle = Join-Path $PSScriptRoot ".venv\ca-bundle.pem"
$publicCAs = Join-Path $PSScriptRoot ".venv\Lib\site-packages\pip\_vendor\certifi\cacert.pem"
$pem = New-Object System.Text.StringBuilder
[void]$pem.AppendLine((Get-Content $publicCAs -Raw))
Get-ChildItem Cert:\LocalMachine\Root, Cert:\CurrentUser\Root |
    Sort-Object Thumbprint -Unique |
    ForEach-Object {
        [void]$pem.AppendLine("-----BEGIN CERTIFICATE-----")
        [void]$pem.AppendLine([Convert]::ToBase64String($_.RawData, "InsertLineBreaks"))
        [void]$pem.AppendLine("-----END CERTIFICATE-----")
    }
[IO.File]::WriteAllText($bundle, $pem.ToString(), [Text.Encoding]::ASCII)
# This pip.ini applies only to this venv
[IO.File]::WriteAllText((Join-Path $PSScriptRoot ".venv\pip.ini"),
    "[global]`r`ncert = $bundle`r`n", (New-Object Text.UTF8Encoding $false))

Write-Host "[3/5] CUDA PyTorch (about 2.5 GB download)"
& $py -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
Assert-LastExit "PyTorch install"

Write-Host "[4/5] Other requirements"
& $py -m pip install -r requirements.txt
Assert-LastExit "requirements install"

Write-Host "[5/5] Project folders"
foreach ($d in "data\images", "data\annotations", "models", "outputs") {
    New-Item -ItemType Directory -Force $d | Out-Null
}

Write-Host "Setup finished."
