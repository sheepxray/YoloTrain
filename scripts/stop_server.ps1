# YOLO11n 标注训练站 — 停止服务器
$root = Split-Path -Parent $PSScriptRoot
$port = 7860
$pidFile = Join-Path $root 'run\server.pid'
$killed = $false
if (Test-Path $pidFile) {
    $txt = (Get-Content $pidFile -ErrorAction SilentlyContinue | Select-Object -First 1)
    if ($txt -and ($txt.Trim() -match '^\d+$')) {
        $id = [int]$txt.Trim()
        if (Get-Process -Id $id -ErrorAction SilentlyContinue) {
            & taskkill /PID $id /T /F | Out-Null
            Write-Host "已停止服务器进程 PID=$id（连同训练子进程）" -ForegroundColor Yellow
            $killed = $true
        }
    }
    Remove-Item $pidFile -Force -ErrorAction SilentlyContinue
}
$c = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
if ($c) {
    & taskkill /PID $c.OwningProcess /T /F | Out-Null
    Write-Host "已停止占用端口 $port 的进程 PID=$($c.OwningProcess)" -ForegroundColor Yellow
    $killed = $true
}
if (-not $killed) { Write-Host '服务器本来就没有在运行' -ForegroundColor DarkGray }