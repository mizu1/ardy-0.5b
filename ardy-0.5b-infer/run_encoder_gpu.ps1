param(
    [int]$Port = 17871,
    [string]$Device = "cuda",
    [string]$StudentDir = ""
)

$repo = $PSScriptRoot
if (-not $StudentDir) { $StudentDir = Join-Path $repo "..\ardy-0.5b-model\student-final" }
$tf44 = if ($env:TF44_DIR) { $env:TF44_DIR } else { Join-Path $repo "..\..\envs\tf44" }
$llm2vec = if ($env:LLM2VEC_PYTHONPATH) { $env:LLM2VEC_PYTHONPATH } else { Join-Path $repo "..\_vendor\llm2vec-0.2.3" }
$python = if ($env:GPU_PY) { $env:GPU_PY } else { "python" }

$env:PYTHONPATH = "$tf44;$llm2vec;$repo"
$env:HF_HUB_OFFLINE = "1"

Write-Host "python : $python"
Write-Host "device : $Device"
Write-Host "student: $StudentDir"
& $python (Join-Path $repo "encoder_server.py") --student-dir $StudentDir --port $Port --device $Device
