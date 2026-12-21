# ZeroAPI AutoEDA - local launcher (Windows PowerShell 5.1+). Binds to 127.0.0.1 only; usage statistics off.
# Optional: $env:ZEROAPI_AUTOEDA_MEMORY_BUDGET_MIB = '4096' to change the modelling memory budget (default 2048).
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$py = Join-Path $root '.venv\Scripts\python.exe'
if (-not (Test-Path $py)) {
    Write-Host 'No virtual environment found at .venv. Create it with:' -ForegroundColor Yellow
    Write-Host '  py -3.12 -m venv .venv'
    Write-Host '  .\.venv\Scripts\python.exe -m pip install --require-hashes -r requirements\runtime.lock.txt'
    exit 2
}
& $py -c "import importlib.util as u, sys; m=[n for n in ('streamlit','pandas','numpy','scipy','plotly','sklearn','openpyxl') if u.find_spec(n) is None]; sys.exit('Missing dependencies: ' + ', '.join(m) + '. Install with: python -m pip install --require-hashes -r requirements/runtime.lock.txt') if m else None"
if ($LASTEXITCODE -ne 0) { exit 3 }
Set-Location $root
$env:ZEROAPI_AUTOEDA_RUNTIME_MODE = 'local'
& $py -m streamlit run app.py --server.address 127.0.0.1 --browser.gatherUsageStats false @args
exit $LASTEXITCODE
