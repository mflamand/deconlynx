# Integration test for an input/device pair known to trigger the VkFFT retry.
# Use fresh processes and an isolated cache, never the user's normal records.
param(
    [Parameter(Mandatory)][string]$Exe,
    [Parameter(Mandatory)][string]$Image,
    [Parameter(Mandatory)][string]$Psf,
    [int]$Device=0
)
$Exe=(Resolve-Path -LiteralPath $Exe).Path
$Image=(Resolve-Path -LiteralPath $Image).Path
$Psf=(Resolve-Path -LiteralPath $Psf).Path
$previous=$env:DW_CL_FFT_CACHE
$work=Join-Path ([IO.Path]::GetTempPath()) ("vkgrid-"+[guid]::NewGuid())
$cache=Join-Path $work 'preferences'
New-Item -ItemType Directory -Path $work -ErrorAction Stop | Out-Null
function Check-Grid($tag,$event,$attempts) {
    $out=Join-Path $work "$tag.tif"
    $messages=& $Exe --method shbcl2 --cldevice $Device --iter 1 --tilesize 0 --float --threads 10 --noplan --bq 2 --verbose 0 --out $out $Image $Psf 2>&1
    if($LASTEXITCODE -or !(Test-Path $out)){ throw "$tag failed: $messages" }
    $log=Get-Content "$out.log.txt" -ErrorAction Stop
    if(@($log -match '^OpenCL device ').Count -ne $attempts -or
       @($log -match '^VkFFT allocation failed').Count -ne ($attempts-1) -or
       @($log -match '^job: ').Count -ne 1){ throw "$tag unexpected plan attempts; use a fixture that requires the smooth-grid retry" }
    $events=@($log -match '^VkFFT grid cache:')
    if($event) {
        if($events.Count -ne 1 -or $events[0] -notmatch "^VkFFT grid cache: $event "){throw "$tag expected $event"}
    } elseif($events.Count){throw "$tag cache should be disabled"}
    $hash=(Get-FileHash $out -ErrorAction Stop).Hash
    if($tag -ne 'learn' -and $hash -ne $baseline){throw "$tag changed reconstruction"}
    Write-Host "$tag OK ($attempts plan attempts)"
    return $hash
}
Push-Location $work
try {
    $env:DW_CL_FFT_CACHE=$cache
    $baseline=Check-Grid learn saved 2
    $null=Check-Grid warm hit 1
    $entry=@(Get-ChildItem $cache -Filter 'grid-*.txt')
    if($entry.Count -ne 1){throw 'expected one preference'}
    # A foreign record must not be treated as a hit just because it exists.
    Copy-Item "$work/learn.tif.log.txt" $entry[0].FullName -Force
    $null=Check-Grid repair saved 2
    $null=Check-Grid repaired hit 1
    $env:DW_CL_FFT_CACHE='off'
    $null=Check-Grid disabled '' 2
} finally {
    $env:DW_CL_FFT_CACHE=$previous
    Pop-Location
    Remove-Item -LiteralPath $work -Recurse -Force
}
