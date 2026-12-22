# Windows PowerShell 5.1 (.NET Framework, like the released launcher).
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$work = New-Item -ItemType Directory -Path (Join-Path $env:TEMP "MB $([guid]::NewGuid().ToString('N'))")
$root = Join-Path $work.FullName 'Meeting Bro'
$url = 'https://github.com/armpro24-blip/MeetingBro/releases/download/v0.2.7'
$name = 'MeetingBro-0.2.7-windows-x64.zip'
$pin = 'db39e7265609c563954c7fe81773d843cad7ecfe9eadb8770705eb05b5725310'
$zip = Join-Path $work.FullName $name
$manifest = Join-Path $work.FullName 'SHA256SUMS'
Invoke-WebRequest -UseBasicParsing "$url/SHA256SUMS" -OutFile $manifest
if ((Get-Content -Raw -LiteralPath $manifest).TrimEnd() -cne "$pin  $name") {
    throw 'Unexpected release checksum manifest'
}
Invoke-WebRequest -UseBasicParsing "$url/$name" -OutFile $zip
if ((Get-FileHash -Algorithm SHA256 -LiteralPath $zip).Hash -ne $pin) {
    throw 'Release ZIP checksum mismatch'
}
Expand-Archive -LiteralPath $zip -DestinationPath $root

# Host the actual launcher Install method beside MeetingBro.exe so its
# AppDomain base directory is correct. Skip only the dialog and auto-start.
$hostExe = Join-Path $root 'SetupTest.exe'
Add-Type -OutputAssembly $hostExe -OutputType ConsoleApplication -TypeDefinition @'
using System;
using System.Reflection;
public class SetupTest {
    public static void Main() {
        var launcher = Assembly.LoadFrom("MeetingBro.exe").GetType("Launcher", true);
        var install = launcher.GetMethod("Install", BindingFlags.NonPublic | BindingFlags.Static);
        install.Invoke(null, new object[] { new Action<string>(Console.WriteLine) });
    }
}
'@

function Run-Isolated($exe, $arguments) {
    $start = New-Object System.Diagnostics.ProcessStartInfo
    $start.FileName = $exe
    $start.Arguments = $arguments
    $start.WorkingDirectory = $root
    $start.UseShellExecute = $false
    $vars = $start.EnvironmentVariables
    $vars.Clear()
    foreach ($key in 'SystemRoot', 'WINDIR', 'NUMBER_OF_PROCESSORS', 'PROCESSOR_ARCHITECTURE') {
        $vars[$key] = [Environment]::GetEnvironmentVariable($key)
    }
    foreach ($key in 'USERPROFILE', 'APPDATA', 'LOCALAPPDATA', 'TEMP', 'TMP') {
        $vars[$key] = $work.FullName
    }
    $vars['PATH'] = "$env:SystemRoot\System32"
    $process = [Diagnostics.Process]::Start($start)
    $process.WaitForExit()
    if ($process.ExitCode -ne 0) { throw "$exe failed ($($process.ExitCode))" }
}

Write-Host 'ZIP verified. Running first-use download and assembly.'
Run-Isolated $hostExe ''
$desktop = Join-Path $root 'desktop'
if (!(Test-Path -LiteralPath "$desktop\READY")) { throw 'Setup did not finish' }
Write-Host 'Replaying sample, restart, History and export with installed Python.'
Run-Isolated "$desktop\resources\runtime\python.exe" "-I -B -X utf8 `"$PSScriptRoot\check_windows_package.py`" `"$desktop`""
