$ErrorActionPreference = 'Stop'
$originalPythonPath = $env:PYTHONPATH
$originalPublicMode = $env:XONA_PUBLIC
Push-Location $PSScriptRoot
try {
    $env:XONA_PUBLIC = '0'
    $python = 'python'
    if (Test-Path -LiteralPath '.venv\Lib\site-packages\streamlit\__init__.py') {
        $python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
    } elseif (Test-Path -LiteralPath '.deps\streamlit\__init__.py') {
        $dependencyPath = Join-Path $PSScriptRoot '.deps'
        $env:PYTHONPATH = if ($originalPythonPath) {
            "$dependencyPath$([IO.Path]::PathSeparator)$originalPythonPath"
        } else { $dependencyPath }
    }
    $worker = Start-Process -FilePath $python -ArgumentList 'worker.py', '--loop' -WindowStyle Hidden -PassThru
    try {
        & $python -m streamlit run app.py --server.address=127.0.0.1 --global.developmentMode=false
        if ($LASTEXITCODE -ne 0) { throw "Streamlit exited with code $LASTEXITCODE" }
    } finally {
        if (-not $worker.HasExited) { Stop-Process -InputObject $worker }
        $worker.Dispose()
    }
} finally {
    $env:PYTHONPATH = $originalPythonPath
    $env:XONA_PUBLIC = $originalPublicMode
    Pop-Location
}
