param(
    [string]$SdkPath = (Join-Path $PSScriptRoot '..\..\vendor\MaixCDK')
)

$sdk = (Resolve-Path -LiteralPath $SdkPath).Path
$components = Join-Path $sdk 'components'
if (-not (Test-Path -LiteralPath $components -PathType Container)) {
    throw "MaixCDK components directory not found: $components"
}

$count = 0
Get-ChildItem -LiteralPath $components -Recurse -File -Filter '*.so' |
    Where-Object { $_.Length -lt 150 } |
    ForEach-Object {
        $stub = $_
        if ($stub.FullName -notmatch '[\\/]maixcam2[\\/]') { return }
        $name = (Get-Content -LiteralPath $stub.FullName -Raw).Trim()
        if ($name -notmatch '^[A-Za-z0-9_.+-]+\.so(\.[0-9]+)*$') { return }
        $target = Join-Path $stub.DirectoryName $name
        if (-not (Test-Path -LiteralPath $target -PathType Leaf)) {
            throw "Broken MaixCDK library link: $($stub.FullName) -> $name"
        }
        Copy-Item -LiteralPath $target -Destination $stub.FullName -Force
        Write-Output "Restored $($stub.FullName.Substring($sdk.Length + 1)) from $name"
        $count++
    }
Write-Output "Restored $count MaixCDK library link stubs."
