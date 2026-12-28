param(
    [string]$Mt5Dir = $(if ($env:MT5_DIR) {
        $env:MT5_DIR
    } else {
        Join-Path $env:ProgramFiles "MetaTrader 5"
    }),
    [string]$Mql5Root = $env:MT5_MQL5_ROOT,
    [string]$EaSource = (Join-Path $PSScriptRoot "..\advisors\GoldSwing_HighRisk_4K_AI.mq5")
)

$ErrorActionPreference = "Stop"

$metaEditor = Join-Path $Mt5Dir "MetaEditor64.exe"

if (-not (Test-Path -LiteralPath $metaEditor -PathType Leaf)) {
    throw "MetaEditor not found at '$metaEditor'. Set MT5_DIR to the MetaTrader 5 installation directory."
}
if (-not $Mql5Root) {
    $terminalData = Join-Path $env:APPDATA "MetaQuotes\Terminal"
    $dataDirectory = Get-ChildItem -LiteralPath $terminalData -Directory `
        -ErrorAction SilentlyContinue |
        Where-Object {
            Test-Path (Join-Path $_.FullName "MQL5\Include\Trade\Trade.mqh")
        } |
        Select-Object -First 1
    if ($dataDirectory) {
        $Mql5Root = Join-Path $dataDirectory.FullName "MQL5"
    } else {
        $Mql5Root = Join-Path $Mt5Dir "MQL5"
    }
}

$expertDir = Join-Path $Mql5Root "Experts"
$tradeInclude = Join-Path $Mql5Root "Include\Trade\Trade.mqh"
if (-not (Test-Path -LiteralPath $tradeInclude -PathType Leaf)) {
    throw "MQL5 Trade include not found at '$tradeInclude'. Start MetaTrader once or set MT5_MQL5_ROOT to its data MQL5 directory."
}
if (-not (Test-Path -LiteralPath $EaSource -PathType Leaf)) {
    throw "EA source not found at '$EaSource'."
}

New-Item -ItemType Directory -Force -Path $expertDir | Out-Null
$stagedSource = Join-Path $expertDir (Split-Path -Leaf $EaSource)
Copy-Item -LiteralPath $EaSource -Destination $stagedSource -Force

$compiledFile = [System.IO.Path]::ChangeExtension($stagedSource, ".ex5")
$compileLog = [System.IO.Path]::ChangeExtension($stagedSource, ".log")
Remove-Item -LiteralPath $compiledFile, $compileLog -Force -ErrorAction SilentlyContinue

$process = Start-Process -FilePath $metaEditor `
    -ArgumentList @(
        "/compile:`"$stagedSource`"",
        "/include:`"$Mql5Root`"",
        "/log"
    ) `
    -WorkingDirectory $Mt5Dir `
    -PassThru -Wait

if (-not (Test-Path -LiteralPath $compileLog -PathType Leaf)) {
    throw "MetaEditor did not produce a compile log (process exit code $($process.ExitCode))."
}

$logText = Get-Content -LiteralPath $compileLog -Raw -Encoding Unicode
Write-Output $logText
if ($logText -notmatch "Result:\s*0 errors,\s*0 warnings") {
    throw "MQL5 compilation must finish with zero errors and zero warnings. See the MetaEditor log above."
}
if (-not (Test-Path -LiteralPath $compiledFile -PathType Leaf) -or
    (Get-Item -LiteralPath $compiledFile).Length -eq 0) {
    throw "MetaEditor reported no errors but did not produce a non-empty EX5 file."
}

Write-Host "Compiled successfully: $compiledFile"
