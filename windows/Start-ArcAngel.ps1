$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path $PSScriptRoot
$cfgPath = Join-Path $PSScriptRoot 'config.json'
if (-not (Test-Path -LiteralPath $cfgPath)) {
    throw "Missing $cfgPath. Copy windows\config.example.json to windows\config.json and set your model/env paths."
}
$cfg = Get-Content -LiteralPath $cfgPath -Raw | ConvertFrom-Json

function Resolve-Rel([string]$p) {
    if ([IO.Path]::IsPathRooted($p)) { return $p }
    return Join-Path $repoRoot $p
}

$pythonExe = Resolve-Rel $cfg.python_exe
$serverPy  = Resolve-Rel $cfg.server_py
$libDll    = Resolve-Rel $cfg.lib_dll
$modelPath = Resolve-Rel $cfg.model
$logPath   = Resolve-Rel $cfg.log

# Stop any existing native ArcAngel python server
Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue |
    Where-Object { $_.CommandLine -like '*arcangel_win_server.py*' } |
    ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }

$envRoot = Split-Path $pythonExe
$buildDir = Split-Path $libDll
$env:PATH = "$buildDir;$envRoot\Library\bin;$envRoot\Library\bin\compiler;$envRoot\bin;$envRoot;$env:PATH"
$env:ONEAPI_DEVICE_SELECTOR = 'level_zero:0'
$env:SYCL_CACHE_PERSISTENT = '1'
$env:ZES_ENABLE_SYSMAN = '1'
$env:UR_L0_DISABLE_USM_ALLOCATOR = '1'
$env:SYCL_PI_LEVEL_ZERO_DISABLE_USM_ALLOCATOR = '1'
$env:Q4_KV = [string]$cfg.kv_bits
if ($null -ne $cfg.host_kv -and [bool]$cfg.host_kv) {
    $env:Q4_HOST_KV = '1'
} else {
    Remove-Item Env:Q4_HOST_KV -ErrorAction SilentlyContinue
}
if ($null -ne $cfg.host_kv_hot) {
    $env:Q4_HOST_KV_HOT = [string]$cfg.host_kv_hot
} else {
    Remove-Item Env:Q4_HOST_KV_HOT -ErrorAction SilentlyContinue
}
if ($null -ne $cfg.kpl_fp16) {
    $env:Q4_KPL_FP16 = if ([bool]$cfg.kpl_fp16) { '1' } else { '0' }
} else {
    Remove-Item Env:Q4_KPL_FP16 -ErrorAction SilentlyContinue
}
$env:Q4_CHUNK = [string]$cfg.chunk
$env:Q4_CTX = [string]$cfg.n_ctx
$env:Q4_CPU_THREADS = [string]$cfg.cpu_threads
if ([int]$cfg.cache_slots -gt 0) {
    $env:Q4_CACHE_SLOTS = [string]$cfg.cache_slots
} else {
    Remove-Item Env:Q4_CACHE_SLOTS -ErrorAction SilentlyContinue
}
$env:ARCANGEL_MTP = '1'
$env:ARCANGEL_MTP_K = [string]$cfg.mtp_k
$env:ARCANGEL_SPEC = 'copy'
if ($null -ne $cfg.moe_topk -and [int]$cfg.moe_topk -gt 0) {
    $env:Q4_TOPK = [string]$cfg.moe_topk
} else {
    Remove-Item Env:Q4_TOPK -ErrorAction SilentlyContinue
}
if ($null -ne $cfg.moe_topk_calib) {
    $env:Q4_TOPK_CALIB = [string]$cfg.moe_topk_calib
} else {
    $env:Q4_TOPK_CALIB = '1'
}
$env:PYTHONUTF8 = '1'

$header = "=== ArcAngel Native Windows 11 starting at $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ===`r`n"
[IO.File]::WriteAllText($logPath, $header, [Text.UTF8Encoding]::new($false))

$ErrorActionPreference = 'Continue'
$cmdLine = "`"$pythonExe`" -u `"$serverPy`" --model `"$modelPath`" --lib `"$libDll`" --n-ctx $($cfg.n_ctx) --kv-bits $($cfg.kv_bits) --chunk $($cfg.chunk) --host 127.0.0.1 --port $($cfg.port) --name `"$($cfg.name)`" --spec-copy >> `"$logPath`" 2>&1"
& cmd.exe /d /s /c $cmdLine
exit $LASTEXITCODE
