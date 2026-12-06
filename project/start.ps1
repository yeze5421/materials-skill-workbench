[CmdletBinding()]
param(
    [ValidateRange(1,65535)][int]$Port = 8768,
    [switch]$NoBrowser,
    [string]$Distro = $env:SKILL_WSL_DISTRO,
    [string]$WslUser = $env:SKILL_WSL_USER
)
$ErrorActionPreference = 'Stop'
$probePorts = if ($Port -eq 8768) { 8768,8769 } else { @($Port) }
function Find-WorkbenchUrl {
    foreach ($candidate in $probePorts) {
        $url = "http://127.0.0.1:$candidate"
        if (Test-WorkbenchHealth $url) { return $url }
    }
}
function Test-WorkbenchHealth([string]$url) {
    try {
        $req = [Net.HttpWebRequest]::Create("$url/api/health")
        $req.Proxy = $null
        $req.Timeout = 1200
        $res = $req.GetResponse()
        try {
            $reader = [IO.StreamReader]::new($res.GetResponseStream())
            try { return (($reader.ReadToEnd() | ConvertFrom-Json).app -eq 'local-materials-skill-workbench') }
            finally { $reader.Dispose() }
        } finally { $res.Dispose() }
    } catch { return $false }
}
$baseUrl = Find-WorkbenchUrl
if (-not $baseUrl) {
    $wslOptions = @()
    foreach ($value in @($Distro, $WslUser)) {
        if ($value -match '["\r\n]') { throw 'WSL 名称与用户名不能含引号或换行。' }
    }
    if ($Distro) { $wslOptions += @('--distribution', $Distro) }
    if ($WslUser) { $wslOptions += @('--user', $WslUser) }
    $linuxPath = (& wsl.exe @wslOptions --exec wslpath -a -u $PSScriptRoot | Out-String).Trim()
    if ($LASTEXITCODE -ne 0 -or -not $linuxPath.StartsWith('/')) { throw "无法访问所选 WSL 发行版中的工作台目录 $PSScriptRoot" }
    $launchArgs = $wslOptions + @('--exec', '/bin/bash', "$linuxPath/serve.sh", [string]$Port)
    $argsLine = ($launchArgs | ForEach-Object { '"' + $_ + '"' }) -join ' '
    $child = Start-Process -FilePath 'wsl.exe' -ArgumentList $argsLine -WindowStyle Hidden -PassThru
    for ($attempt = 0; $attempt -lt 45; $attempt++) {
        $baseUrl = Find-WorkbenchUrl
        if ($baseUrl) { break }
        if ($child.HasExited) { break }
        Start-Sleep -Milliseconds 350
    }
    if (-not $baseUrl) { throw "工作台未能启动。请在 WSL 查看 ~/.local/state/skill-workbench/server.log 并确认端口 $Port 可用。" }
}
Write-Output "工作台地址 $baseUrl/"
if (-not $NoBrowser) {
    $edgePaths = @(
        (Join-Path ([Environment]::GetFolderPath('ProgramFilesX86')) 'Microsoft\Edge\Application\msedge.exe'),
        (Join-Path ([Environment]::GetFolderPath('ProgramFiles')) 'Microsoft\Edge\Application\msedge.exe')
    )
    $edge = $edgePaths | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
    if ($edge) { Start-Process -FilePath $edge -ArgumentList "--app=$baseUrl/" }
    else { Start-Process "$baseUrl/" }
}
