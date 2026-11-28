# create_shortcut.ps1 — puts a "ProcessIQ" icon on your Desktop and in the Start menu.
# Run once from the ProcessIQ folder:
#   powershell -ExecutionPolicy Bypass -File .\create_shortcut.ps1

$root    = Split-Path -Parent $MyInvocation.MyCommand.Path
$pythonw = Join-Path $root ".venv\Scripts\pythonw.exe"      # pythonw = Python with no console window
$script  = Join-Path $root "launcher.py"
$icon    = Join-Path $root "assets\processiq.ico"

if (-not (Test-Path $pythonw)) {
    Write-Host "Can't find $pythonw. Create the virtual environment first (see README)." -ForegroundColor Red
    exit 1
}

$shell   = New-Object -ComObject WScript.Shell
$targets = @(
    [Environment]::GetFolderPath("Desktop"),
    (Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs")
)
foreach ($folder in $targets) {
    $lnk = $shell.CreateShortcut((Join-Path $folder "ProcessIQ.lnk"))
    $lnk.TargetPath       = $pythonw
    $lnk.Arguments        = "`"$script`""
    $lnk.WorkingDirectory = $root
    $lnk.IconLocation     = $icon
    $lnk.Description      = "ProcessIQ - offline AI for manufacturing operations"
    $lnk.Save()
    Write-Host "Created shortcut in $folder" -ForegroundColor Green
}
Write-Host "Done. Double-click ProcessIQ on your Desktop (or search 'ProcessIQ' in Start)."
