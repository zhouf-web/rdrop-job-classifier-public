param(
    [Parameter(Mandatory = $true)][string]$InputCsv,
    [Parameter(Mandatory = $true)][string]$OutputCsv
)

$python = 'C:\Users\paink\anaconda3\envs\title_soc\python.exe'
& $python (Join-Path $PSScriptRoot 'verify_package.py')
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $python (Join-Path $PSScriptRoot 'predict_titles.py') $InputCsv $OutputCsv
exit $LASTEXITCODE
