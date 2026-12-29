param([int]$Port = 7860, [switch]$NoBrowser)
# YOLO11n 标注训练站 — 后台启动 Flask 服务器（隐藏窗口），写 PID 文件，等待端口就绪
$root = Split-Path -Parent $PSScriptRoot
$py   = Join-Path $root '.venv\Scripts\python.exe'
if (-not (Test-Path $py)) {
    $cmd = Get-Command python -ErrorAction SilentlyContinue
    if ($cmd) { $py = $cmd.Source }
}
$runDir = Join-Path $root 'run'
$logDir = Join-Path $root 'data\logs'
New-Item -ItemType Directory -Force -Path $runDir | Out-Null
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$pidFile = Join-Path $runDir 'server.pid'
$outLog  = Join-Path $logDir 'server.out.log'
$errLog  = Join-Path $logDir 'server.err.log'

function Test-Http {
    try {
        $r = Invoke-WebRequest -Uri "http://127.0.0.1:$Port/api/state" -UseBasicParsing -TimeoutSec 2
        return ($r.StatusCode -eq 200)
    } catch { return $false }
}

if (-not (Test-Path $py)) {
    Write-Host "[错误] 找不到 Python: $py" -ForegroundColor Red
    exit 1
}

# 已在运行？
if (Test-Http) {
    $c = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($c) { Set-Content -Path $pidFile -Value $c.OwningProcess -Encoding ascii }
    Write-Host "服务器已经在运行: http://127.0.0.1:$Port" -ForegroundColor Green
    if (-not $NoBrowser) { Start-Process "http://127.0.0.1:$Port" }
    exit 0
}

$conn = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
if ($conn) {
    Write-Host "[错误] 端口 $Port 被 PID=$($conn.OwningProcess) 占用（不是本服务）" -ForegroundColor Red
    exit 1
}

Remove-Item $outLog, $errLog -Force -ErrorAction SilentlyContinue
$p = Start-Process -FilePath $py -ArgumentList @('-u','app.py') -WorkingDirectory $root -WindowStyle Hidden -PassThru -RedirectStandardOutput $outLog -RedirectStandardError $errLog
Set-Content -Path $pidFile -Value $p.Id -Encoding ascii
Write-Host "正在后台启动 Flask 服务器 (PID=$($p.Id)) ..."

$ok = $false
for ($i = 0; $i -lt 60; $i++) {
    Start-Sleep -Milliseconds 500
    if ($p.HasExited) { break }
    if (Test-Http) { $ok = $true; break }
}
if ($ok) {
    Write-Host "✔ 启动成功: http://127.0.0.1:$Port   (PID=$($p.Id)，后台隐藏运行)" -ForegroundColor Green
    if (-not $NoBrowser) { Start-Process "http://127.0.0.1:$Port" }
    exit 0
} else {
    Write-Host "✘ 启动失败。日志：" -ForegroundColor Red
    foreach ($f in @($errLog, $outLog)) { if (Test-Path $f) { Write-Host "--- $f ---"; Get-Content $f -Tail 20 } }
    exit 1
}