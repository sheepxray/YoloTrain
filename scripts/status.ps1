param([switch]$Watch)
# YOLO11n 标注训练站 — 状态看板（-Watch 每2秒刷新）
$root = Split-Path -Parent $PSScriptRoot
$port = 7860
$pidFile = Join-Path $root 'run\server.pid'
$logDir  = Join-Path $root 'data\logs'

function Strip-Ansi([string]$s) {
    if (-not $s) { return '' }
    $s = $s -replace '\x1b\[[0-9;?]*[A-Za-z]', ''
    $s = $s -replace '\r', ''
    return $s
}

function Get-ServerPid {
    if (Test-Path $pidFile) {
        $txt = (Get-Content $pidFile -ErrorAction SilentlyContinue | Select-Object -First 1)
        if ($txt -and ($txt.Trim() -match '^\d+$')) {
            $id = [int]$txt.Trim()
            if (Get-Process -Id $id -ErrorAction SilentlyContinue) { return $id }
        }
    }
    $c = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($c) { return [int]$c.OwningProcess }
    return $null
}

function Show-Status {
    $now = Get-Date -Format 'HH:mm:ss'
    Write-Host ('=' * 68) -ForegroundColor DarkGray
    Write-Host "  YOLO11n 标注训练站    $now" -ForegroundColor Cyan
    Write-Host ('=' * 68) -ForegroundColor DarkGray

    $spid = Get-ServerPid
    $proc = $null
    if ($spid) { $proc = Get-Process -Id $spid -ErrorAction SilentlyContinue }
    $state = $null
    try { $state = Invoke-RestMethod -Uri "http://127.0.0.1:$port/api/state" -TimeoutSec 3 } catch { }

    if ($proc -and $state) {
        $up = ''
        try { $up = '，已运行 ' + [math]::Round(((Get-Date) - $proc.StartTime).TotalMinutes, 1) + ' 分钟' } catch {}
        Write-Host "  ● 服务器: 运行中   PID=$spid   http://127.0.0.1:$port$up" -ForegroundColor Green
    } elseif ($proc) {
        Write-Host "  ◐ 服务器: 进程在(PID=$spid) 但接口没响应…" -ForegroundColor Yellow
    } else {
        Write-Host "  ○ 服务器: 未运行   （双击 启动标注训练站.bat）" -ForegroundColor Red
    }

    if ($state) {
        $imgs = @($state.images)
        $n = $imgs.Count
        $lab = @($imgs | Where-Object { $_.labeled }).Count
        Write-Host ("    数据集: 图片 {0} 张，已标注 {1} 张，未标注 {2} 张" -f $n, $lab, ($n - $lab))
        if ($state.gpu -and $state.gpu.available) {
            Write-Host ("    GPU   : {0}  ({1})" -f $state.gpu.name, $state.gpu.mem) -ForegroundColor DarkCyan
        }
        Write-Host ("    类别  : " + ($state.classes -join ', '))
    }

    $ts = $null
    try { $ts = Invoke-RestMethod -Uri "http://127.0.0.1:$port/api/train/status" -TimeoutSec 3 } catch { }
    if ($ts) {
        $p = $ts.progress
        if ($p -and $p.state) { $st = [string]$p.state } else { $st = [string]$ts.state }
        $names = @{ idle='空闲'; starting='启动中'; running='训练中'; done='已完成'; error='出错'; stopped='已停止' }
        $cn = $names[$st]
        if (-not $cn) { $cn = $st }
        Write-Host ''
        Write-Host ("  训练: [{0}]" -f $cn) -ForegroundColor Yellow
        if ($st -eq 'running' -or $st -eq 'starting') {
            $pct = 0.0
            if ($p.percent) { $pct = [double]$p.percent }
            $w = 34
            $fill = [int]($pct / 100 * $w)
            if ($fill -gt $w) { $fill = $w }
            $bar = ('#' * $fill) + ('.' * ($w - $fill))
            Write-Host ("    [{0}] {1,5:N1}%   epoch {2}/{3}   已用 {4}s" -f $bar, $pct, $p.epoch, $p.epochs, $p.elapsed) -ForegroundColor Cyan
            if ($p.message) { Write-Host ("    " + $p.message) -ForegroundColor DarkGray }
            if ($p.metrics) {
                $ms = ($p.metrics.PSObject.Properties | ForEach-Object { $_.Name + '=' + [math]::Round([double]$_.Value, 3) }) -join '  '
                if ($ms) { Write-Host ("    " + $ms) -ForegroundColor Green }
            }
        } elseif ($st -eq 'done') {
            Write-Host ("    完成 · 用时 {0}s · best: {1}" -f $p.elapsed, $p.best) -ForegroundColor Green
        } elseif ($st -eq 'error') {
            Write-Host ("    " + (Strip-Ansi ([string]$p.message))) -ForegroundColor Red
        }
        $log = Strip-Ansi ([string]$ts.log)
        if ($log) {
            $lines = $log -split '\r?\n' | Where-Object { $_.Trim() -ne '' }
            $tail = @($lines | Select-Object -Last 6)
            if ($tail.Count -gt 0) {
                Write-Host '    --- 训练日志（末尾） ---' -ForegroundColor DarkGray
                foreach ($l in $tail) { Write-Host ('    ' + $l.TrimEnd()) -ForegroundColor DarkGray }
            }
        }
    }

    foreach ($nm in @('server.out.log', 'server.err.log')) {
        $lf = Join-Path $logDir $nm
        if (Test-Path $lf) {
            $sz = (Get-Item $lf).Length
            if ($sz -gt 0) {
                $tx = @(Get-Content $lf -Tail 2 -ErrorAction SilentlyContinue)
                if ($tx.Count -gt 0) {
                    Write-Host "    [$nm]" -ForegroundColor DarkGray
                    foreach ($l in $tx) { Write-Host ('      ' + $l) -ForegroundColor DarkGray }
                }
            }
        }
    }
    $ns = & nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader 2>$null
    if ($LASTEXITCODE -eq 0 -and $ns) {
        Write-Host ''
        Write-Host ('  GPU 实时: ' + ($ns -join ' | ')) -ForegroundColor DarkCyan
    }
    Write-Host ''
}

if ($Watch) {
    while ($true) {
        Clear-Host
        Show-Status
        Write-Host '  （每 2 秒刷新 · Ctrl+C 退出 · 关掉本窗口不影响后台服务器）' -ForegroundColor DarkGray
        Start-Sleep -Seconds 2
    }
} else {
    Show-Status
}