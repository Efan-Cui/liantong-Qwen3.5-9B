param([string]$Source = '', [string]$Output = '')
$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
if (-not $Output) { $Output = $ProjectRoot }
$BuildArgs = @('--output', $Output)
if ($Source) { $BuildArgs += @('--source', $Source) }
python "$ProjectRoot/tools/data_build/build_datasets.py" @BuildArgs
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
python "$ProjectRoot/tools/data_build/validate_dataset.py" --root $Output
exit $LASTEXITCODE
