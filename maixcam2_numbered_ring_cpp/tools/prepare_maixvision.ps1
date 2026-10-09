$ErrorActionPreference = 'Stop'
$project = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$binary = Join-Path $project 'build\numbered_ring_cpp'
$sourceLibs = Join-Path $project 'build\dl_lib'
$destination = Join-Path $project 'maixvision_project'

if (-not (Test-Path -LiteralPath $binary -PathType Leaf)) {
    throw "Build the MaixCAM2 program first: $binary"
}
if (-not (Test-Path -LiteralPath $sourceLibs -PathType Container)) {
    throw "MaixCDK runtime libraries were not packaged: $sourceLibs"
}

New-Item -ItemType Directory -Path (Join-Path $destination 'dl_lib') -Force | Out-Null
Copy-Item -LiteralPath $binary -Destination (Join-Path $destination 'numbered_ring_cpp') -Force
Get-ChildItem -LiteralPath $sourceLibs -File | ForEach-Object {
    Copy-Item -LiteralPath $_.FullName -Destination (Join-Path (Join-Path $destination 'dl_lib') $_.Name) -Force
}
Write-Output "MaixVision project ready: $destination"
