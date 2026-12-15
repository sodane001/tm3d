# Optional x64 encoder. Run from a Windows x64 PowerShell session.
[CmdletBinding()]
param()
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue) -or $env:VSCMD_ARG_TGT_ARCH -ne 'x64') {
    $vsWhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    if (-not (Test-Path -LiteralPath $vsWhere)) { throw 'Install the Visual Studio C++ build tools first.' }
    $vsHome=& $vsWhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    Import-Module (Join-Path $vsHome 'Common7\Tools\Microsoft.VisualStudio.DevShell.dll')
    Enter-VsDevShell -VsInstallPath $vsHome -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64'
}
$folder = Join-Path $root 'build\bc1'
New-Item -ItemType Directory -Path $folder -Force | Out-Null
$src = Join-Path $root 'native\texture_bc1.cpp'
$dst = Join-Path $root 'native\texture_bc1.dll'
Push-Location -LiteralPath $folder
try {
    & cl.exe /nologo /utf-8 /O2 /MT /std:c++17 /LD /W4 /EHsc $src /link /OUT:texture_bc1.dll
    if ($LASTEXITCODE -ne 0) { throw 'Building the texture encoder failed.' }
    Copy-Item -LiteralPath 'texture_bc1.dll' -Destination $dst
    Write-Output $dst
}
finally {
    Pop-Location
}
