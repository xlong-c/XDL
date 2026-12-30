#!/usr/bin/env pwsh
# Manage the XDL Dashboard main service on Windows: start, stop, restart, status.
# This script only manages the Go HTTP/queue process. Windows runs are not
# supervised across Dashboard restarts; stop does not preserve running training.
$ErrorActionPreference = 'Stop'

$script:repoRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
Set-Location -LiteralPath $script:repoRoot

function Resolve-RepoPath {
    param([Parameter(Mandatory = $true)][string]$Path)
    if ([System.IO.Path]::IsPathRooted($Path)) {
        return [System.IO.Path]::GetFullPath($Path)
    }
    return [System.IO.Path]::GetFullPath((Join-Path $script:repoRoot $Path))
}

$configValue = $env:XDL_DASHBOARD_CONFIG
if ([string]::IsNullOrWhiteSpace($configValue)) {
    $configValue = 'dashboard/config.json'
}
$binaryValue = $env:XDL_DASHBOARD_BINARY
if ([string]::IsNullOrWhiteSpace($binaryValue)) {
    $binaryValue = 'dashboard/bin/xdl-dashboard.exe'
}
$timeoutValue = $env:XDL_DASHBOARD_READY_TIMEOUT
if ([string]::IsNullOrWhiteSpace($timeoutValue)) {
    $timeoutValue = '30'
}
$script:config = Resolve-RepoPath $configValue
$script:binary = Resolve-RepoPath $binaryValue
$script:timeoutSeconds = 0
if (-not [int]::TryParse($timeoutValue, [ref]$script:timeoutSeconds) -or $script:timeoutSeconds -lt 1) {
    [Console]::Error.WriteLine("invalid XDL_DASHBOARD_READY_TIMEOUT: $timeoutValue (expected a positive integer number of seconds)")
    exit 2
}

function Invoke-DashboardBinary {
    param([string[]]$Arguments)
    $previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    $exitCode = 1
    $lines = @()
    try {
        $raw = & $script:binary @Arguments 2>&1
        $exitCode = $LASTEXITCODE
        $lines = @($raw | ForEach-Object { [string]$_ })
    }
    catch {
        $lines = @($_.Exception.Message)
        $exitCode = 1
    }
    finally {
        $ErrorActionPreference = $previous
    }
    return [pscustomobject]@{ Output = $lines; ExitCode = $exitCode }
}

function Write-Result {
    param(
        [Parameter(Mandatory = $true)]$Result,
        [switch]$ToError
    )
    foreach ($line in $Result.Output) {
        if ($ToError) {
            [Console]::Error.WriteLine($line)
        }
        else {
            [Console]::Out.WriteLine($line)
        }
    }
}

function Check-Config {
    if (-not (Test-Path -LiteralPath $script:config -PathType Leaf)) {
        [Console]::Error.WriteLine("missing dashboard config: $($script:config)")
        [Console]::Error.WriteLine('  Copy-Item dashboard/config.example.json dashboard/config.json')
        exit 1
    }
}

function Check-Binary {
    if (-not (Test-Path -LiteralPath $script:binary -PathType Leaf)) {
        [Console]::Error.WriteLine("missing dashboard backend: $($script:binary)")
        [Console]::Error.WriteLine('  cd dashboard/backend; go build -o ../bin/xdl-dashboard.exe ./cmd/xdl-dashboard')
        exit 1
    }
}

function Test-RunningOutput {
    param([string[]]$Lines)
    foreach ($line in $Lines) {
        if ($line -match '^dashboard running:') {
            return $true
        }
    }
    return $false
}

function Test-DashboardRunning {
    $result = Invoke-DashboardBinary -Arguments @('status', '-config', $script:config)
    return (Test-RunningOutput -Lines $result.Output)
}

function Get-PathField {
    param([Parameter(Mandatory = $true)][string]$Key)
    $result = Invoke-DashboardBinary -Arguments @('paths', '-config', $script:config)
    if ($result.ExitCode -ne 0) {
        Write-Result -Result $result -ToError
        exit 1
    }
    foreach ($line in $result.Output) {
        $parts = $line -split "`t"
        if ($parts.Length -ge 2 -and $parts[0] -eq $Key) {
            return $parts[1]
        }
    }
    [Console]::Error.WriteLine("dashboard paths output did not include $Key")
    exit 1
}

function Wait-DashboardReady {
    $listenAddr = Get-PathField -Key 'listen_addr'
    $separator = $listenAddr.LastIndexOf(':')
    if ($separator -le 0 -or $separator -eq ($listenAddr.Length - 1)) {
        [Console]::Error.WriteLine("invalid dashboard listen_addr: $listenAddr")
        return $false
    }
    $listenHost = $listenAddr.Substring(0, $separator)
    $port = $listenAddr.Substring($separator + 1)
    if ($listenHost -match '^\[.*\]$') {
        $urlHost = $listenHost
    }
    elseif ($listenHost.Contains(':')) {
        $urlHost = '[' + $listenHost + ']'
    }
    else {
        $urlHost = $listenHost
    }
    $health = "http://${urlHost}:${port}/api/health"
    $log = Get-PathField -Key 'log_path'
    $deadline = (Get-Date).AddSeconds($script:timeoutSeconds)
    while ((Get-Date) -lt $deadline) {
        if (-not (Test-DashboardRunning)) {
            [Console]::Error.WriteLine("dashboard exited during startup; see $log")
            return $false
        }
        try {
            $response = Invoke-WebRequest -Uri $health -UseBasicParsing -TimeoutSec 1 -ErrorAction Stop
            $content = [string]$response.Content
            if ($response.StatusCode -eq 200 -and $content -match '"ready"\s*:\s*true') {
                return $true
            }
        }
        catch {
            # The listener may not be accepting connections yet; poll until ready or timeout.
        }
        Start-Sleep -Milliseconds 200
    }
    [Console]::Error.WriteLine("dashboard not ready within $($script:timeoutSeconds)s ($health); see $log")
    return $false
}

function Start-Dashboard {
    Check-Config
    Check-Binary
    if (Test-DashboardRunning) {
        [Console]::Out.WriteLine('dashboard already running; not starting a second instance')
        return 0
    }
    $log = Get-PathField -Key 'log_path'
    $logDir = Split-Path -Parent $log
    if (-not [string]::IsNullOrWhiteSpace($logDir)) {
        New-Item -ItemType Directory -Force -Path $logDir | Out-Null
    }
    $comspec = $env:ComSpec
    if ([string]::IsNullOrWhiteSpace($comspec)) {
        $comspec = Join-Path $env:SystemRoot 'System32\cmd.exe'
    }
    # cmd.exe merges stdout and stderr into the Dashboard log; Start-Process
    # returns immediately and the child survives this PowerShell process.
    $commandLine = '/d /s /c ""' + $script:binary + '" -config "' + $script:config + '" >> "' + $log + '" 2>&1"'
    try {
        Start-Process -FilePath $comspec -ArgumentList $commandLine -WorkingDirectory $script:repoRoot -WindowStyle Hidden | Out-Null
    }
    catch {
        [Console]::Error.WriteLine("failed to launch dashboard: $($_.Exception.Message)")
        return 1
    }
    if (-not (Wait-DashboardReady)) {
        return 1
    }
    [Console]::Out.WriteLine("dashboard started; log $log")
    return 0
}

function Stop-Dashboard {
    Check-Config
    Check-Binary
    $status = Invoke-DashboardBinary -Arguments @('status', '-config', $script:config)
    if ($status.ExitCode -ne 0) {
        Write-Result -Result $status -ToError
        return $status.ExitCode
    }
    if (-not (Test-RunningOutput -Lines $status.Output)) {
        foreach ($line in $status.Output) {
            if ($line -match 'stale instance file') {
                # The instance identity is stale; let the Go command report it
                # and return nonzero without touching an unrelated process.
                $stale = Invoke-DashboardBinary -Arguments @('stop', '-config', $script:config)
                Write-Result -Result $stale -ToError
                return 1
            }
        }
        [Console]::Out.WriteLine('dashboard already stopped')
        return 0
    }
    $result = Invoke-DashboardBinary -Arguments @('stop', '-config', $script:config)
    if ($result.ExitCode -eq 0) {
        Write-Result -Result $result
    }
    else {
        Write-Result -Result $result -ToError
    }
    return $result.ExitCode
}

function Invoke-GoBuild {
    param([Parameter(Mandatory = $true)][string]$OutputPath)
    $backend = Join-Path $script:repoRoot 'dashboard/backend'
    $previous = $ErrorActionPreference
    $code = 1
    Push-Location -LiteralPath $backend
    try {
        $ErrorActionPreference = 'Continue'
        $raw = & go build -o $OutputPath ./cmd/xdl-dashboard 2>&1
        $code = $LASTEXITCODE
        foreach ($line in $raw) {
            [Console]::Error.WriteLine([string]$line)
        }
    }
    catch {
        [Console]::Error.WriteLine("cannot run go build: $($_.Exception.Message)")
        $code = 1
    }
    finally {
        $ErrorActionPreference = $previous
        Pop-Location
    }
    return $code
}

function Restart-Dashboard {
    Check-Config
    Check-Binary
    $staged = "$($script:binary).new"
    $binaryDir = Split-Path -Parent $script:binary
    if (-not [string]::IsNullOrWhiteSpace($binaryDir)) {
        New-Item -ItemType Directory -Force -Path $binaryDir | Out-Null
    }
    # Build first. A failed build leaves any running Dashboard untouched.
    $buildCode = Invoke-GoBuild -OutputPath $staged
    if ($buildCode -ne 0) {
        [Console]::Error.WriteLine('build failed; the running dashboard was left untouched')
        return 1
    }
    $stopCode = Stop-Dashboard
    if ($stopCode -ne 0) {
        Remove-Item -LiteralPath $staged -Force -ErrorAction SilentlyContinue
        return $stopCode
    }
    # Windows keeps a running executable locked, so the replacement happens
    # after stop instead of over a live process.
    try {
        [System.IO.File]::Copy($staged, $script:binary, $true)
        Remove-Item -LiteralPath $staged -Force
    }
    catch {
        [Console]::Error.WriteLine("replace dashboard binary: $($_.Exception.Message)")
        return 1
    }
    $stamp = (Get-Item -LiteralPath $script:binary).LastWriteTime.ToString('yyyy-MM-ddTHH:mm:sszzz')
    [Console]::Out.WriteLine("binary replaced: $($script:binary) ($stamp)")
    return (Start-Dashboard)
}

$action = ''
if ($args.Count -gt 0) {
    $action = [string]$args[0]
}
switch ($action) {
    'start' {
        $exitCode = Start-Dashboard
        exit $exitCode
    }
    'stop' {
        $exitCode = Stop-Dashboard
        exit $exitCode
    }
    'restart' {
        $exitCode = Restart-Dashboard
        exit $exitCode
    }
    'status' {
        Check-Config
        Check-Binary
        $result = Invoke-DashboardBinary -Arguments @('status', '-config', $script:config)
        if ($result.ExitCode -eq 0) {
            Write-Result -Result $result
        }
        else {
            Write-Result -Result $result -ToError
        }
        exit $result.ExitCode
    }
    default {
        [Console]::Error.WriteLine("usage: $PSCommandPath {start|stop|restart|status}")
        exit 2
    }
}
