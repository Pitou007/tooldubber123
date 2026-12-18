# Build clean Windows portable release package for Hakz Tool v1.0.0
$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $Root ".venv\Scripts\python.exe"
$DistDir = Join-Path $Root "dist\HakzTool"
$ReleaseDir = Join-Path $Root "release\HakzTool"

Push-Location $Root
try {
    Write-Host "[1/5] Generating application icon..."
    & $Python scripts\build_icon.py
    if ($LASTEXITCODE -ne 0) { throw "Icon generation failed." }

    Write-Host "[2/5] Running PyInstaller build (hakz_tool.spec)..."
    & $Python -m PyInstaller --noconfirm --clean hakz_tool.spec
    if ($LASTEXITCODE -ne 0) { throw "PyInstaller build failed." }

    Write-Host "[3/5] Verifying no NVIDIA driver binaries were bundled..."
    $Forbidden = Get-ChildItem -Path $DistDir -Recurse -File | Where-Object {
        $_.Name -match '^(nvcuda|nvml|nvapi|nvencodeapi)'
    }
    if ($Forbidden) {
        throw "Policy violation: forbidden NVIDIA driver file(s) found in bundle: $($Forbidden.FullName -join ', ')"
    }

    Write-Host "[4/5] Staging user release folder ($ReleaseDir)..."
    if (Test-Path $ReleaseDir) { Remove-Item -Recurse -Force $ReleaseDir }
    New-Item -ItemType Directory -Force -Path $ReleaseDir | Out-Null
    Copy-Item -Recurse -Force (Join-Path $DistDir "*") $ReleaseDir

    # Place readable config templates & docs at top level for portable users too
    New-Item -ItemType Directory -Force -Path (Join-Path $ReleaseDir "config") | Out-Null
    Copy-Item -Force "config\performance.yaml" (Join-Path $ReleaseDir "config\performance.yaml")
    Copy-Item -Force ".env.example" (Join-Path $ReleaseDir ".env.example")
    Copy-Item -Force "LICENSE" (Join-Path $ReleaseDir "LICENSE")
    Copy-Item -Force "THIRD_PARTY_NOTICES.md" (Join-Path $ReleaseDir "THIRD_PARTY_NOTICES.md")
    New-Item -ItemType Directory -Force -Path (Join-Path $ReleaseDir "docs") | Out-Null
    Copy-Item -Recurse -Force "docs\*" (Join-Path $ReleaseDir "docs")

    Write-Host "[5/5] Verifying dependency check inside packaged executable..."
    & (Join-Path $ReleaseDir "HakzTool.exe") --check-deps
    if ($LASTEXITCODE -ne 0) { throw "Packaged --check-deps returned non-zero ($LASTEXITCODE)." }

    Write-Host "Release built cleanly at: $ReleaseDir"
}
finally {
    Pop-Location
}
