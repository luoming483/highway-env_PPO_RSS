[CmdletBinding()]
param(
    [int]$Port = 22900,
    [int[]]$Seeds = @(60002),
    [switch]$NoRgb,
    [switch]$Windowed,
    [ValidateSet('dx11','dx12')][string]$Renderer = 'dx12',
    [switch]$Town04,
    [switch]$Stress,
    [ValidateSet('development','holdout','showcase')][string]$Thesis,
    [switch]$NullRhi
)

$ErrorActionPreference = 'Stop'
if ($NullRhi -and !$NoRgb) { throw 'NullRhi requires NoRgb' }
if ($Thesis -and ($Stress -or !$Town04 -or $PSBoundParameters.ContainsKey('Seeds'))) {
    throw 'Thesis tests use Town04 and their own matched conditions and seeds'
}
if ($Thesis -and (($Thesis -eq 'showcase') -eq [bool]$NoRgb)) {
    throw 'Use NoRgb for thesis development and holdout only. Showcase requires RGB.'
}
Push-Location (Join-Path $PSScriptRoot '../..')
$oldPath = $env:PYTHONPATH
$server = $null
$monitor = $null
try {
    $base = (Resolve-Path 'runs/extension/carla').Path
    $logs = $base
    if ($Thesis) {
        $logs = (New-Item -ItemType Directory -Force -Path "runs/thesis_joint/carla/$Thesis").FullName
    }
    $dir = Join-Path $base 'server'
    $exe = Join-Path $dir 'CarlaUE4/Binaries/Win64/CarlaUE4-Win64-Shipping.exe'
    $env:PYTHONPATH = (Join-Path $base 'api') + ';' + $oldPath
    if (!$NoRgb) { $null = Get-Command ffmpeg }
    python -B -c 'import carla'
    if ($LASTEXITCODE -ne 0) { throw 'CARLA Python API unavailable' }
    function Get-TrialListeners {
        [System.Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties().GetActiveTcpListeners() |
            Where-Object { $_.Port -ge $Port -and $_.Port -le ($Port+2) }
    }
    if (Get-TrialListeners) { throw 'Choose an unused CARLA port range' }
    $flags = @('-quality-level=Low','-nosound','-ResX=640','-ResY=360',
               '-windowed',"-$Renderer","-carla-rpc-port=$Port",'-unattended','-NoSplash','-stdout','-FullStdOutLogOutput')
    if ($NullRhi) { $flags += '-nullrhi' }
    elseif (!$Windowed) { $flags += '-RenderOffScreen' }
    $server = Start-Process -FilePath $exe -ArgumentList $flags -WorkingDirectory $dir -PassThru -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $logs 'server.log') -RedirectStandardError (Join-Path $logs 'error.log')
    Write-Output "CARLA pid $($server.Id) $flags"
    $monitor = Start-Job -ArgumentList $server.Id,$logs -ScriptBlock {
        param($serverId,$location)
        $file = Join-Path $location "resources_$serverId.csv"
        'time,pid,dedicated_MiB,working_MiB' | Set-Content -Path $file
        while ($p = Get-Process -Id $serverId -ErrorAction SilentlyContinue) {
            $samples = (Get-Counter '\GPU Process Memory(*)\Dedicated Usage' -ErrorAction SilentlyContinue).CounterSamples
            $usage = ($samples | Where-Object { $_.InstanceName -like "pid_$($serverId)_*" } |
                        Measure-Object -Property CookedValue -Sum).Sum
            if ($usage) {
                "$(Get-Date -Format o),$serverId,$([int]($usage/1MB)),$([int]($p.WorkingSet64/1MB))" |
                    Add-Content -Path $file
            }
            Start-Sleep -Milliseconds 500
        }
    }
    $deadline = (Get-Date).AddSeconds(150)
    while ($Port -notin @((Get-TrialListeners).Port)) {
        if ($server.HasExited) { throw "Server exited with code $($server.ExitCode)" }
        if ((Get-Date) -gt $deadline) { throw 'Server startup timeout' }
        Start-Sleep -Seconds 1
    }
    $owner = Get-NetTCPConnection -LocalPort $Port -State Listen
    if ($server.HasExited -or $server.Id -notin $owner.OwningProcess) { throw 'Unexpected RPC listener' }
    $cli = @('-B','-u','-m','tools.extension.carla_trial','--private-port',$Port,'--seeds') + $Seeds
    if ($NoRgb) { $cli += '--no-rgb' }
    if ($Town04) { $cli += '--town04' }
    if ($Stress) { $cli += '--stress' }
    if ($Thesis) {
        $cli = @('-B','-u','-m','tools.thesis.transfer','--private-port',$Port,'--batch',$Thesis)
    }
    python @cli
    if ($LASTEXITCODE -ne 0) { throw 'Trial failed. See CARLA logs.' }
} finally {
    if ($null -ne $server -and !$server.HasExited) {
        Stop-Process -InputObject $server -Force
        $null = $server.WaitForExit(10000)
    }
    if ($null -ne $monitor) { Remove-Job -Job $monitor -Force }
    $env:PYTHONPATH = $oldPath
    Pop-Location
}
