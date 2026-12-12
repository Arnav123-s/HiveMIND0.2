# Launch with an optional subcommand, for example .\setup_windows.ps1 chat
$ErrorActionPreference = 'Stop'
$setup = Join-Path $PSScriptRoot 'bench\cpu\setup_laptop.py'
if ($env:PYTHON) {
    & $env:PYTHON $setup @args
} elseif (Get-Command py -ErrorAction SilentlyContinue) {
    # Both the legacy launcher and the install manager support -0.
    # Use an installed interpreter without triggering automatic installation.
    $installed = (& py -0 | Out-String)
    if ($installed -match '3\.12\b') {
        & py -3.12 $setup @args
    } elseif ($installed -match '3\.13\b') {
        & py -3.13 $setup @args
    } else {
        throw 'Install 64-bit Python 3.12 or 3.13, or set $env:PYTHON to its full path.'
    }
} elseif (Get-Command python -ErrorAction SilentlyContinue) {
    & python $setup @args
} else {
    throw 'Install 64-bit Python 3.12 or 3.13 from python.org, then reopen PowerShell.'
}
exit $LASTEXITCODE
