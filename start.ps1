param(
    [switch]$Reader,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$PythonArguments
)

$ErrorActionPreference = 'Stop'
$runtime = Join-Path $PSScriptRoot '.runtime\python\python.exe'
if (Test-Path $runtime) {
    $python = $runtime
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
