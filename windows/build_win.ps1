<#
.SYNOPSIS
  Build native Windows 11 ArcAngel inkling.dll (SYCL / Level Zero, AOT bmg_g21) with 16 parallel ocloc jobs.

.EXAMPLE
  .\windows\build_win.ps1 -EnvDir C:\arcangel-env -AotTarget bmg_g21
#>
param(
    [string]$EnvDir = $(if ($env:CONDA_PREFIX) { $env:CONDA_PREFIX } else { Join-Path (Split-Path $PSScriptRoot) 'env' }),
    [string]$BuildDir = (Join-Path (Split-Path $PSScriptRoot) 'build'),
    [string]$AotTarget = 'bmg_g21',
    [switch]$FullBuild
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path $PSScriptRoot

# Auto-detect Visual Studio 2022 / 2026 via vswhere
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
if (-not (Test-Path -LiteralPath $vswhere)) {
    throw "vswhere.exe not found. Please install Visual Studio 2022 or 2026 with C++ Desktop Development."
}
$vsRoot = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vsRoot) {
    throw "No Visual Studio installation with C++ x64 tools found."
}
$vcvars = Join-Path $vsRoot 'VC\Auxiliary\Build\vcvars64.bat'
$cmakeBin = Join-Path $vsRoot 'Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin'
$ninjaBin = Join-Path $vsRoot 'Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja'
$qwen4Only = if ($FullBuild) { 'OFF' } else { 'ON' }

if (-not (Test-Path -LiteralPath (Join-Path $EnvDir 'Library\bin\icx.exe'))) {
    throw "Intel DPC++ compiler (icx.exe) not found under $EnvDir\Library\bin. See README.md for conda oneAPI setup."
}

$bat = @"
@echo off
call "$vcvars"
if errorlevel 1 exit /b 1
set "CONDA_PREFIX=$EnvDir"
set "MKLROOT=$EnvDir\Library"
set "PATH=$EnvDir\bin;$EnvDir\Library\bin;$EnvDir\Library\bin\compiler;$EnvDir\Scripts;$EnvDir;$cmakeBin;$ninjaBin;%PATH%"
set "INCLUDE=$EnvDir\Library\include;%INCLUDE%"
set "LIB=$EnvDir\Library\lib;%LIB%"
echo === Tool versions ===
where icx
icx --version
where ocloc
echo === CMake configure ===
cmake -S "$repo" -B "$BuildDir" -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DCMAKE_CXX_COMPILER=icx ^
  -DINK_AOT=ON ^
  -DINK_AOT_TARGETS=$AotTarget ^
  -DINK_CORE_SHARED=OFF ^
  -DINK_QWEN4_ONLY=$qwen4Only
if errorlevel 1 exit /b 1
echo === Ninja build (inkling.dll, 16 parallel ocloc jobs) ===
cmake --build "$BuildDir" --target inkling
if errorlevel 1 exit /b 1
dir "$BuildDir\inkling.dll"
"@

$batPath = Join-Path $BuildDir 'build_win.cmd'
New-Item -ItemType Directory -Path $BuildDir -Force | Out-Null
[IO.File]::WriteAllText($batPath, $bat, [Text.Encoding]::ASCII)
& cmd.exe /c $batPath
exit $LASTEXITCODE
