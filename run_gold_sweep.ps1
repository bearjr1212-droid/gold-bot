param(
    [string]$Mt5Dir = $(if ($env:MT5_DIR) { $env:MT5_DIR } else { "C:\Program Files\MetaTrader 5" }),
    [string]$EaSource = $(if ($env:GOLDSWING_EA_SOURCE) { $env:GOLDSWING_EA_SOURCE } else { Join-Path $PSScriptRoot "advisors\GoldSwing_HighRisk_4K_AI.mq5" }),
    [string]$PresetName = "GoldSwing_HighRisk_4K_AI.set",
    [string]$Symbol = "EURUSD",
    [string]$Period = "M15",
    [string]$WorkDir = $(if ($env:GOLDSWING_WORK_DIR) { $env:GOLDSWING_WORK_DIR } else { Join-Path $PSScriptRoot "mt5_runs" }),
    [string]$Mql5Root = $(if ($env:MT5_MQL5_ROOT) { $env:MT5_MQL5_ROOT } else { "" })
)

$ErrorActionPreference = "Stop"
$MetaEditor = Join-Path $Mt5Dir "metaeditor64.exe"
$Terminal   = Join-Path $Mt5Dir "terminal64.exe"
$ReportDir  = Join-Path $WorkDir "reports"

if (-not $Mql5Root) {
    $terminalRoot = Join-Path $env:APPDATA "MetaQuotes\Terminal"
    $terminal = Get-ChildItem -Directory $terminalRoot -ErrorAction SilentlyContinue |
        Where-Object { Test-Path (Join-Path $_.FullName "MQL5") } |
        Select-Object -First 1
    if ($terminal) {
        $Mql5Root = Join-Path $terminal.FullName "MQL5"
    } else {
        throw "Set MT5_MQL5_ROOT to the terminal's MQL5 data directory."
    }
}

New-Item -ItemType Directory -Force -Path $WorkDir, $ReportDir | Out-Null
$expertDest = Join-Path $Mql5Root "Experts\Advisors\GoldSwing_HighRisk_4K_AI.ex5"
try {
    New-Item -ItemType Directory -Force -Path (Split-Path $expertDest) | Out-Null
    Copy-Item -LiteralPath ([System.IO.Path]::ChangeExtension($EaSource, ".ex5")) -Destination $expertDest -Force
    $modelSource = Join-Path $PSScriptRoot "models"
    $modelDest = Join-Path $Mql5Root "Files"
    New-Item -ItemType Directory -Force -Path $modelDest | Out-Null
    Copy-Item -Path (Join-Path $modelSource "*.onnx") -Destination $modelDest -Force
} catch {
    Write-Warning "Could not install EA/models into MT5 data folder: $($_.Exception.Message)"
}

$logPath = [System.IO.Path]::ChangeExtension($EaSource, ".log")
& $MetaEditor "/compile:$EaSource" "/include:$Mql5Root" "/log" | Out-Null
$compileLog = Get-Content -Encoding Unicode $logPath -Raw
if ($compileLog -notmatch "0 errors") {
    throw "MQL5 compile failed:`n$compileLog"
}

$windows = @(
    @{ Name = "w1"; From = "2025.01.01"; To = "2025.06.30" },
    @{ Name = "w2"; From = "2025.07.01"; To = "2025.12.31" },
    @{ Name = "w3"; From = "2026.01.01"; To = "2026.06.30" }
)

foreach ($w in $windows) {
    $iniPath = Join-Path $WorkDir "test_$($w.Name).ini"
    $reportPath = Join-Path $ReportDir "gold_$($w.Name).htm"

@"
[Tester]
Expert=Advisors\GoldSwing_HighRisk_4K_AI.ex5
Symbol=$Symbol
Period=$Period
Model=1
ExecutionMode=0
Optimization=0
FromDate=$($w.From)
ToDate=$($w.To)
Report=$reportPath
ReplaceReport=1
ShutdownTerminal=1
"@ | Set-Content -Encoding ASCII $iniPath

    $proc = Start-Process -FilePath $Terminal -ArgumentList "/portable /config:`"$iniPath`"" -PassThru -Wait
    if ($proc.ExitCode -ne 0) {
        Write-Warning "Terminal exited with code $($proc.ExitCode) on $($w.Name)"
    }
}
