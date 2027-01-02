# BSAI cold-start speed patches: re-apply helper.
#   -Check : report only (exit 0 = all applied, 2 = something needs hand porting)
#   -Apply : default; apply the missing ones
# Nothing outside this kano folder is touched. Requires: git on PATH for diff patches.
param(
    [switch]$Check,
    [switch]$Apply
)
$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$kano = Split-Path -Parent (Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $here)))
$py   = Join-Path $kano 'python\python.exe'
$runner = Join-Path $here 'bsai_patch_runner.py'
if (-not (Test-Path -LiteralPath $py))     { Write-Error "python not found: $py"; exit 1 }
if (-not (Test-Path -LiteralPath $runner)) { Write-Error "runner not found: $runner"; exit 1 }
$extra = if ($Check) { @('--check') } else { @('--apply') }
& $py -u $runner @extra
exit $LASTEXITCODE
