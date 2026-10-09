$ErrorActionPreference = 'Stop'
$project = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$workspace = (Resolve-Path -LiteralPath (Join-Path $project '..')).Path

@(
    @{ Source = 'maixcam2_numbered_ring_cpp'; Name = 'numbered_ring_cpp'; Destination = 'numbered_ring' },
    @{ Source = 'maixcam2_white_disk_cpp'; Name = 'white_disk_cpp'; Destination = 'white_disk' }
) | ForEach-Object {
    $source = Join-Path $workspace $_.Source
    $binary = Join-Path (Join-Path $source 'build') $_.Name
    $libraries = Join-Path $source 'build\dl_lib'
    if (-not (Test-Path -LiteralPath $binary -PathType Leaf)) { throw "Build first: $binary" }
    if (-not (Test-Path -LiteralPath $libraries -PathType Container)) { throw "Missing libraries: $libraries" }
    $target = Join-Path $project $_.Destination
    $targetLibraries = Join-Path $target 'dl_lib'
    New-Item -ItemType Directory -Path $targetLibraries -Force | Out-Null
    Copy-Item -LiteralPath $binary -Destination (Join-Path $target $_.Name) -Force
    Get-ChildItem -LiteralPath $libraries -File | ForEach-Object {
        Copy-Item -LiteralPath $_.FullName -Destination (Join-Path $targetLibraries $_.Name) -Force
    }
}
Write-Output "MaixVision project ready: $project"
