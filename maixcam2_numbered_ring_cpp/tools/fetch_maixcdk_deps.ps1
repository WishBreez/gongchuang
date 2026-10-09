param(
    [string]$SdkPath = (Join-Path $PSScriptRoot '..\..\vendor\MaixCDK')
)

$ErrorActionPreference = 'Stop'
$sdk = [IO.Path]::GetFullPath($SdkPath)
$root = [IO.Path]::GetFullPath((Join-Path $sdk 'dl\pkgs'))
$manifestPath = Join-Path $sdk 'dl\pkgs_info.json'
if (-not (Test-Path -LiteralPath $manifestPath)) {
    throw 'MaixCDK has not generated dl/pkgs_info.json yet; run maixcdk build once.'
}

$manifest = Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json
$failed = @()
foreach ($component in $manifest.PSObject.Properties) {
    foreach ($item in @($component.Value)) {
        $target = [IO.Path]::GetFullPath((Join-Path $root (Join-Path $item.path $item.filename)))
        if (-not $target.StartsWith($root + [IO.Path]::DirectorySeparatorChar,
                [StringComparison]::OrdinalIgnoreCase)) {
            throw "Manifest path escapes package directory: $($item.filename)"
        }
        $expected = $item.sha256sum.ToLowerInvariant()
        if ((Test-Path -LiteralPath $target) -and
            (Get-FileHash -LiteralPath $target -Algorithm SHA256).Hash.ToLowerInvariant() -eq $expected) {
            Write-Host "OK $($item.filename)"
            continue
        }
        New-Item -ItemType Directory -Path (Split-Path -Parent $target) -Force | Out-Null
        $temp = "$target.download"
        $downloaded = $false
        foreach ($url in @($item.url) + @($item.urls)) {
            if (-not $url) { continue }
            Write-Host "Downloading $($item.filename)"
            & curl.exe --fail --location --retry 3 --silent --show-error $url --output $temp
            if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $temp)) { continue }
            $actual = (Get-FileHash -LiteralPath $temp -Algorithm SHA256).Hash.ToLowerInvariant()
            if ($actual -ne $expected) {
                Write-Warning "SHA-256 mismatch for $($item.filename)"
                continue
            }
            Move-Item -LiteralPath $temp -Destination $target -Force
            $downloaded = $true
            break
        }
        if (Test-Path -LiteralPath $temp) { Remove-Item -LiteralPath $temp -Force }
        if (-not $downloaded) { $failed += $item.filename }
    }
}
if ($failed.Count) {
    Write-Error ("Could not verify: " + ($failed -join ', '))
    exit 1
}
Write-Host 'All MaixCDK packages match their SHA-256 checksums.'
