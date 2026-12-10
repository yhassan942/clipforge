# Makes ClipForge start by itself when you log in to Windows, and restart if it crashes.
# Run once from the clipforge folder in PowerShell:   .\scripts\install_service.ps1
# Remove it later with:   Unregister-ScheduledTask -TaskName ClipForge -Confirm:$false
#
# Windows 10/11 only. On Linux use a systemd user service; see docs/INSTALL.md.

$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
$exe = Join-Path $repo ".venv\Scripts\clipforge.exe"
if (-not (Test-Path $exe)) {
    Write-Error "Could not find $exe. Run the install steps in README.md first."
}

$action = New-ScheduledTaskAction -Execute $exe -Argument "start" -WorkingDirectory $repo
$trigger = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME
# Restart up to 99 times, one minute apart, and never stop it for running too long.
$settings = New-ScheduledTaskSettingsSet -RestartCount 99 -RestartInterval (New-TimeSpan -Minutes 1) `
    -ExecutionTimeLimit ([TimeSpan]::Zero) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -StartWhenAvailable
Register-ScheduledTask -TaskName "ClipForge" -Action $action -Trigger $trigger -Settings $settings -Force | Out-Null

# Keep the computer awake while plugged in, so recording never pauses. The screen may still turn off.
powercfg /change standby-timeout-ac 0
powercfg /change hibernate-timeout-ac 0

Write-Host "ClipForge will now start when you log in. Start it right now with:"
Write-Host "  Start-ScheduledTask -TaskName ClipForge"
Write-Host "Dashboard: http://127.0.0.1:8000"
