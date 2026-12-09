# 一键启动本地开发环境（Windows PowerShell）
#
# 用法：在仓库根目录执行
#   powershell -ExecutionPolicy Bypass -File scripts/dev.ps1
#
# 会打开两个 PowerShell 窗口：后端 8000 / 前端 5173。
# 如果前端没安装依赖，先执行：cd frontend; npm install

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

if (-not (Test-Path "$root\.venv\Scripts\python.exe")) {
    Write-Host "未找到 .venv，请先执行：uv sync" -ForegroundColor Red
    exit 1
}
if (-not (Test-Path "$root\frontend\node_modules")) {
    Write-Host "前端依赖未安装，执行：cd frontend; npm install" -ForegroundColor Yellow
}

Write-Host "启动后端：http://127.0.0.1:8000" -ForegroundColor Green
Start-Process powershell -ArgumentList @(
    "-NoExit",
    "-Command",
    "cd '$root'; `$env:PYTHONIOENCODING='utf-8'; .venv\Scripts\python.exe -m uvicorn app.api.server:app --host 127.0.0.1 --port 8000 --reload"
)

Write-Host "启动前端：http://localhost:5173" -ForegroundColor Green
Start-Process powershell -ArgumentList @(
    "-NoExit",
    "-Command",
    "cd '$root\frontend'; npm run dev"
)

Write-Host ""
Write-Host "健康检查：curl http://127.0.0.1:8000/api/health" -ForegroundColor Cyan
