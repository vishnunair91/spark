param(
    [switch]$Reader,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$PythonArguments
)

$ErrorActionPreference = 'Stop'
$venv = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (Test-Path $venv) {
    $python = $venv
} elseif (Get-Command py -ErrorAction SilentlyContinue) {
    $python = 'py'
} elseif (Get-Command python -ErrorAction SilentlyContinue) {
    $python = 'python'
} else {
    throw 'Python 3.10 or newer is required.'
}

$script = 'radar_simulator.py'
if ($Reader) {
    $script = 'stream_reader.py'
}
& $python (Join-Path $PSScriptRoot $script) @PythonArguments
exit $LASTEXITCODE
