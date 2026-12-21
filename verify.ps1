# ZeroAPI AutoEDA - local release verification (Windows PowerShell 5.1+). No administrator rights needed.
# Usage: .\verify.ps1 [--skip-tests] [--strict-lock] [--archive PATH.zip --expect-tree SHA256] [--output DIR]
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$py = Join-Path $root '.venv\Scripts\python.exe'
if (-not (Test-Path $py)) {
    $cmd = Get-Command python -ErrorAction SilentlyContinue
    if ($null -eq $cmd) { Write-Error 'Python 3.10+ not found. Create .venv first (see README, "Installation").'; exit 2 }
    $py = $cmd.Source
}
& $py (Join-Path $root 'tools\verify.py') @args
exit $LASTEXITCODE
