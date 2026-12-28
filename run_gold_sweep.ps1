param(
    [string]$Mt5Dir = "C:\Program Files\MetaTrader 5",
    [string]$EaSource = "C:\Users\bearj\Desktop\GoldSwing_AI_project\advisors\GoldSwing_AI_Advanced.mq5",
    [string]$PresetName = "GoldSwing_HighRisk_4K_AI.set",
    [string]$Symbol = "EURUSD",
    [string]$Period = "M15",
    [string]$WorkDir = "C:\mt5_runs"
)

$ErrorActionPreference = "Stop"
$MetaEditor = Join-Path $Mt5Dir "metaeditor64.exe"
$Terminal   = Join-Path $Mt5Dir "terminal64.exe"
$Mql5Root   = "C:\Users\bearj\AppData\Roaming\MetaQuotes\Terminal\D0E8209F77C8CF37AD8BF550E51FF075\MQL5"
$ReportDir  = Join-Path $WorkDir "reports"

New-Item -ItemType Directory -Force -Path $WorkDir, $ReportDir | Out-Null
$expertDest = Join-Path $Mql5Root "Experts\Advisors\GoldSwing_AI_Advanced.ex5"
try {
    New-Item -ItemType Directory -Force -Path (Split-Path $expertDest) | Out-Null
    Copy-Item -LiteralPath ([System.IO.Path]::ChangeExtension($EaSource, ".ex5")) -Destination $expertDest -Force
    $modelSource = "C:\Users\bearj\Desktop\GoldSwing_AI_project\models"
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
Expert=Advisors\GoldSwing_AI_Advanced.ex5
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
