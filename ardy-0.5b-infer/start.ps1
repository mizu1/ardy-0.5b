param(
    [int]$AppPort = 7860,
    [int]$EncoderPort = 17871,
    [switch]$Cpu,
    [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"
$repo = $PSScriptRoot
$root = Split-Path $repo -Parent
$model = if ($env:STUDENT_DIR) { $env:STUDENT_DIR } else { Join-Path $root "ardy-0.5b-model\student-final" }
$ardyRepo = if ($env:ARDY_REPO) { $env:ARDY_REPO } else { "D:\ProgramProject\ARDY" }
$ardyVenv = if ($env:ARDY_VENV) { $env:ARDY_VENV } else { Join-Path $ardyRepo ".venv" }
$gpuPy = Join-Path $ardyVenv "Scripts\python.exe"
$tf44 = if ($env:TF44_DIR) { $env:TF44_DIR } else { Join-Path (Split-Path $root -Parent) "envs\tf44" }
$llm2vec = if ($env:LLM2VEC_PYTHONPATH) { $env:LLM2VEC_PYTHONPATH } else { Join-Path $root "_vendor\llm2vec-0.2.3" }
$cpuPy = if ($env:LLM2VEC_PY) { $env:LLM2VEC_PY } else { Join-Path (Split-Path $root -Parent) "envs\llm2vec311\Scripts\python.exe" }

if (-not (Test-Path $model)) { throw "student model not found: $model" }
if (-not (Test-Path $gpuPy)) { throw "ARDY python not found: $gpuPy (set ARDY_VENV)" }

$useGpu = (-not $Cpu) -and (Test-Path $tf44)
if ($useGpu) {
    $env:PYTHONPATH = "$tf44;$llm2vec;$repo"
    $encPy = $gpuPy
    $encDevice = "cuda"
} else {
    if (-not (Test-Path $cpuPy)) { throw "CPU encoder python not found: $cpuPy (set LLM2VEC_PY or pass -Cpu with a working venv)" }
    $env:PYTHONPATH = "$llm2vec;$repo"
    $encPy = $cpuPy
    $encDevice = "cpu"
}

$logs = Join-Path $repo "outputs"
New-Item -ItemType Directory -Force -Path $logs | Out-Null
$studioUrl = "http://127.0.0.1:$AppPort"
$encoderUrl = "http://127.0.0.1:$EncoderPort"
$children = @()

try {
    Write-Host "Starting $encDevice encoder..."
    $encoder = Start-Process -FilePath $encPy -ArgumentList @(
        ('"{0}"' -f (Join-Path $repo "encoder_server.py")),
        "--student-dir", ('"{0}"' -f $model),
        "--port", "$EncoderPort",
        "--device", $encDevice
    ) -WorkingDirectory $repo -PassThru -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $logs "encoder.log") `
        -RedirectStandardError (Join-Path $logs "encoder.err")
    $children += $encoder

    function Wait-LocalServer($process, [string]$url, [string]$errorLog) {
        for ($i = 0; $i -lt 120 -and -not $process.HasExited; $i++) {
            try {
                Invoke-WebRequest $url -UseBasicParsing -TimeoutSec 2 | Out-Null
                return
            } catch {
                Start-Sleep -Seconds 1
            }
        }
        Get-Content $errorLog -Tail 15 -ErrorAction SilentlyContinue
        throw "service failed to start: $url"
    }
    Wait-LocalServer $encoder "$encoderUrl/health" (Join-Path $logs "encoder.err")

    $env:PYTHONPATH = "$repo;$ardyRepo"
    $env:ENCODER_URL = $encoderUrl
    $env:APP_PORT = "$AppPort"
    $app = Start-Process -FilePath $gpuPy -ArgumentList ('"{0}"' -f (Join-Path $repo "app.py")) `
        -WorkingDirectory $repo -PassThru -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $logs "app.log") `
        -RedirectStandardError (Join-Path $logs "app.err")
    $children += $app
    Wait-LocalServer $app "$studioUrl/health" (Join-Path $logs "app.err")

    Write-Host "ARDY VRM Studio: $studioUrl"
    Write-Host "Press Ctrl+C to stop."
    if (-not $NoBrowser) {
        Start-Process $studioUrl
    }
    Wait-Process -Id $app.Id
} finally {
    foreach ($process in $children) {
        Stop-Process -Id $process.Id -Force -ErrorAction SilentlyContinue
    }
}
