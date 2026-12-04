$ErrorActionPreference = "Stop"
Push-Location $PSScriptRoot
try {
    if (Get-Command py -ErrorAction SilentlyContinue) {
        & py -3.11 --version *> $null
        if ($LASTEXITCODE -eq 0) {
            & py -3.11 run.py @args
            exit $LASTEXITCODE
        }
        & py -3 --version *> $null
        if ($LASTEXITCODE -eq 0) {
            & py -3 run.py @args
            exit $LASTEXITCODE
        }
    }
    & python run.py @args
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
