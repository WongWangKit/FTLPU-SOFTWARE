<# Reuse the dedicated Linux interpreter from the repository root. #>
$distribution = @()
if ($env:FTLPU_FRONTEND_DISTRO) {
    $distribution = @('-d', $env:FTLPU_FRONTEND_DISTRO)
}
$frontendHome = if ($env:FTLPU_FRONTEND_HOME) { $env:FTLPU_FRONTEND_HOME } else { '/opt/ftlpu-frontend' }
$PythonArguments = $args
$frontendRepository = Split-Path -Parent $PSScriptRoot
$PythonArguments = @($PythonArguments | ForEach-Object {
    if ($_ -match '^[A-Za-z]:[\\/]') {
        $linuxArgument = & wsl.exe @distribution -u root --exec wslpath -a $_
        if ($LASTEXITCODE -ne 0) { throw "Cannot translate Windows path: $_" }
        $linuxArgument.Trim()
    } else {
        $_
    }
})
& wsl.exe @distribution -u root --cd $frontendRepository --exec env `
    "HF_HOME=$frontendHome/hf-cache" HF_HUB_CACHE=.cache/hf-hub `
    "PYTHONPYCACHEPREFIX=$frontendHome/pycache" `
    "$frontendHome/venv/bin/python" @PythonArguments
exit $LASTEXITCODE
