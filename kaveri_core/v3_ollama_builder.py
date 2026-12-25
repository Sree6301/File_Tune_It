"""V3 Safe One-Click Windows Ollama Setup BAT Builder & Real Local Ollama Validator (Phases 17-18)."""
from __future__ import annotations

import datetime
import json
import os
import pathlib
import re
import shutil
import subprocess
import time
import urllib.request
from typing import Any


_SAFE_OLLAMA_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._:/-]{0,79}$")
_DANGEROUS_SHELL_RE = re.compile(r'[&|;><%!`$\r\n"\'\\]')


def sanitize_ollama_name(name: str, fallback: str = "kaverimed-v3-model") -> str:
    raw = (name or "").strip().lower()
    if _DANGEROUS_SHELL_RE.search(name or ""):
        raise ValueError(f"Rejected unsafe characters in model name: {name!r}")
    cleaned = re.sub(r"[^a-z0-9._:-]+", "-", raw).strip("-.:")
    if not cleaned or not _SAFE_OLLAMA_NAME_RE.match(cleaned):
        return fallback
    return cleaned


def sanitize_bat_filename(name: str, fallback: str = "model.gguf") -> str:
    raw = (name or "").strip()
    if not raw:
        return ""
    if _DANGEROUS_SHELL_RE.search(raw) or "/" in raw or ".." in raw:
        raise ValueError(f"Rejected unsafe filename: {name!r}")
    if not re.match(r"^[a-zA-Z0-9._-]+$", raw):
        raise ValueError(f"Invalid filename characters: {name!r}")
    return raw


def build_modelfile(
    ollama_tag: str = "qwen2.5:0.5b",
    gguf_filename: str = "",
    model_name: str = "KaveriMed Demo",
    developer_name: str = "Kaveri User",
) -> str:
    source_ref = sanitize_bat_filename(gguf_filename) if gguf_filename else sanitize_ollama_name(ollama_tag, "qwen2.5:0.5b")
    from_line = f"./{source_ref}" if gguf_filename else source_ref
    sys_msg = (
        f"You are {re.sub(r'[^a-zA-Z0-9 ._-]', '', model_name) or 'KaveriMed Demo'}, "
        f"an educational AI assistant built for {re.sub(r'[^a-zA-Z0-9 @_.-]', '', developer_name) or 'Kaveri User'}. "
        "Provide accurate educational guidance, refuse guessing when clinical details are insufficient, "
        "never fabricate studies or dosages, and remind users to consult licensed clinicians."
    )
    return (
        f"FROM {from_line}\n"
        'TEMPLATE """{{ if .System }}<|im_start|>system\n{{ .System }}<|im_end|>\n'
        '{{ end }}{{ if .Prompt }}<|im_start|>user\n{{ .Prompt }}<|im_end|>\n'
        '{{ end }}<|im_start|>assistant\n{{ .Response }}<|im_end|>"""\n'
        'PARAMETER stop "<|im_start|>"\n'
        'PARAMETER stop "<|im_end|>"\n'
        "PARAMETER temperature 0.3\n"
        f'SYSTEM """{sys_msg}"""\n'
    )


def generate_ollama_setup_bat(
    model_name: str = "kaverimed-v3-demo",
    base_ollama_tag: str = "qwen2.5:0.5b",
    gguf_filename: str = "",
    developer_name: str = "Kaveri User",
    min_ram_gb: int = 4,
    min_disk_gb: int = 4,
) -> dict[str, Any]:
    """Build a hardened, safe Windows 1-Click Ollama Setup BAT implementing all Phase 17 checks."""
    safe_model = sanitize_ollama_name(model_name, "kaverimed-v3-demo").replace(":", "-")
    safe_tag = sanitize_ollama_name(base_ollama_tag, "qwen2.5:0.5b")
    safe_gguf = sanitize_bat_filename(gguf_filename) if gguf_filename else ""
    modelfile_txt = build_modelfile(safe_tag, safe_gguf, safe_model, developer_name)
    modelfile_b64_lines = modelfile_txt.splitlines()

    mf_write_cmds = "\r\n".join(
        f'    echo {line.replace("^", "^^").replace("<", "^<").replace(">", "^>").replace("|", "^|").replace("&", "^&")}>> "%KAVERI_DIR%Modelfile"'
        if line else '    echo.>> "%KAVERI_DIR%Modelfile"'
        for line in modelfile_b64_lines
    )

    bat = f"""@echo off
chcp 65001 > nul
setlocal enabledelayedexpansion
title Kaveri AI V3 - Safe One-Click Ollama Local Deployment

set "ACTION=%~1"
if "%ACTION%"=="" set "ACTION=setup"
set "KAVERI_DIR=%~dp0"
set "MODEL_NAME={safe_model}"
set "BASE_TAG={safe_tag}"
set "GGUF_FILE={safe_gguf}"
set "LOG_FILE=%KAVERI_DIR%ollama_local_deployment_log.txt"
set "REPORT_FILE=%KAVERI_DIR%ollama_local_deployment_report.txt"
set "INSTALLER_URL=https://ollama.com/download/OllamaSetup.exe"
set "INSTALLER_EXE=%TEMP%\\OllamaSetup_Official.exe"

echo ===================================================================== > "%LOG_FILE%"
echo Kaveri AI V3 Safe Ollama Deployment Log [%DATE% %TIME%] >> "%LOG_FILE%"
echo ===================================================================== >> "%LOG_FILE%"

if /I "%ACTION%"=="logs" (
    if exist "%LOG_FILE%" ( type "%LOG_FILE%" ) else ( echo No deployment log found yet. )
    pause
    exit /b 0
)
if /I "%ACTION%"=="stop" (
    echo [Ollama] Stopping model "%MODEL_NAME%"...
    ollama stop "%MODEL_NAME%" >> "%LOG_FILE%" 2>&1
    echo Stopped "%MODEL_NAME%".
    pause
    exit /b 0
)
if /I "%ACTION%"=="remove" (
    set /p CONFIRM_DEL=Are you sure you want to remove "%MODEL_NAME%" from Ollama? [y/N]: 
    if /I not "!CONFIRM_DEL!"=="y" (
        echo Cancelled model removal.
        pause
        exit /b 0
    )
    ollama rm "%MODEL_NAME%"
    pause
    exit /b 0
)

echo.
echo =====================================================================
echo  Kaveri AI V3 — Safe One-Click Windows Ollama Local Setup
echo  Model: %MODEL_NAME%  ^|  Base GGUF Tag: %BASE_TAG%
echo  Usage: %~nx0 [setup^|install^|test^|stop^|remove^|logs]
echo =====================================================================
echo.

echo [1/9] Detecting Windows version, CPU architecture, RAM, Disk ^& GPU...
for /f "delims=" %%V in ('ver') do set "WIN_VER=%%V"
echo   OS: %WIN_VER%  ^|  Arch: %PROCESSOR_ARCHITECTURE%
echo   OS: %WIN_VER%  ^|  Arch: %PROCESSOR_ARCHITECTURE% >> "%LOG_FILE%"

set "RAM_GB=0"
set "FREE_GB=0"
for /f "tokens=1,2 delims=|" %%A in ('powershell -NoProfile -Command "$ram=[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB,1); $d=[math]::Round((Get-PSDrive C).Free/1GB,1); Write-Output ($ram.ToString()+'|'+$d.ToString())"') do (
    set "RAM_GB=%%A"
    set "FREE_GB=%%B"
)
echo   Detected RAM: %RAM_GB% GB  ^|  Free Disk (C:): %FREE_GB% GB
echo   Detected RAM: %RAM_GB% GB  ^|  Free Disk (C:): %FREE_GB% GB >> "%LOG_FILE%"

powershell -NoProfile -Command "if ([double]'%RAM_GB%' -lt {min_ram_gb} -or [double]'%FREE_GB%' -lt {min_disk_gb}) {{ exit 1 }}"
if %ERRORLEVEL% NEQ 0 (
    echo [BLOCKED] Insufficient RAM ^(<{min_ram_gb}GB^) or Disk ^(<{min_disk_gb}GB^) to run local model safely.
    echo [BLOCKED] Insufficient system resources. >> "%LOG_FILE%"
    pause
    exit /b 1
)

where nvidia-smi >nul 2>nul
if %ERRORLEVEL% EQU 0 (
    for /f "delims=" %%G in ('nvidia-smi --query-gpu^=name,memory.total --format^=csv,noheader') do echo   NVIDIA GPU: %%G
) else (
    echo   GPU: No NVIDIA CUDA GPU detected - Ollama will run on CPU automatically.
)

echo.
echo [2/9] Detecting Ollama installation...
set "OLLAMA_CMD="
where ollama >nul 2>nul && set "OLLAMA_CMD=ollama"
if "%OLLAMA_CMD%"=="" if exist "%LOCALAPPDATA%\\Programs\\Ollama\\ollama.exe" set "OLLAMA_CMD=%LOCALAPPDATA%\\Programs\\Ollama\\ollama.exe"

if "%OLLAMA_CMD%"=="" (
    echo [3/9] Ollama not found. Downloading OFFICIAL installer from ollama.com...
    echo   Source: %INSTALLER_URL% (Windows security controls remain untouched)
    powershell -NoProfile -ExecutionPolicy Bypass -Command "[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12; Invoke-WebRequest -Uri '%INSTALLER_URL%' -OutFile '%INSTALLER_EXE%' -UseBasicParsing"
    if not exist "%INSTALLER_EXE%" (
        echo [!] Official download failed. Manual fallback: download from https://ollama.com/download/windows
        pause
        exit /b 1
    )
    powershell -NoProfile -Command "$sz=(Get-Item '%INSTALLER_EXE%').Length; $sig=(Get-AuthenticodeSignature '%INSTALLER_EXE%').Status; Write-Output ('Size='+$sz+' Sig='+$sig); if ($sz -lt 10000000 -or ($sig -ne 'Valid' -and $sig -ne 'UnknownError')) {{ exit 1 }}"
    if %ERRORLEVEL% NEQ 0 (
        echo [!] Installer verification failed. Install manually from https://ollama.com/download/windows
        pause
        exit /b 1
    )
    echo [4/9] Launching official Ollama installer... Approve Windows prompt if shown.
    start /wait "" "%INSTALLER_EXE%" /VERYSILENT /NORESTART
    if exist "%LOCALAPPDATA%\\Programs\\Ollama\\ollama.exe" set "OLLAMA_CMD=%LOCALAPPDATA%\\Programs\\Ollama\\ollama.exe"
    where ollama >nul 2>nul && set "OLLAMA_CMD=ollama"
    if "%OLLAMA_CMD%"=="" (
        echo [!] Automatic installation did not complete. Manual path: run https://ollama.com/download/windows then re-run this BAT.
        pause
        exit /b 1
    )
) else (
    echo [3/9] Ollama detected: "%OLLAMA_CMD%"
)
if /I "%ACTION%"=="install" (
    "%OLLAMA_CMD%" --version
    pause
    exit /b 0
)

echo.
echo [5/9] Verifying Ollama service at http://127.0.0.1:11434 ...
powershell -NoProfile -Command "try {{ Invoke-RestMethod -Uri 'http://127.0.0.1:11434/api/tags' -TimeoutSec 2 | Out-Null; exit 0 }} catch {{ exit 1 }}"
if %ERRORLEVEL% NEQ 0 (
    echo   Starting Ollama local service in background...
    start /min "" "%OLLAMA_CMD%" serve
    timeout /t 4 /nobreak > nul
)
powershell -NoProfile -Command "try {{ Invoke-RestMethod -Uri 'http://127.0.0.1:11434/api/tags' -TimeoutSec 5 | Out-Null; exit 0 }} catch {{ exit 1 }}"
if %ERRORLEVEL% NEQ 0 (
    echo [!] Ollama API service did not respond on port 11434. Start Ollama desktop app and retry.
    pause
    exit /b 1
)
"%OLLAMA_CMD%" --version >> "%LOG_FILE%" 2>&1

echo.
echo [6/9] Checking model format compatibility (GGUF vs SafeTensors)...
if not "%GGUF_FILE%"=="" (
    if exist "%KAVERI_DIR%%GGUF_FILE%" (
        echo   Verified local GGUF file: %GGUF_FILE%
    ) else (
        echo [!] Expected GGUF "%GGUF_FILE%" not found next to BAT. Using verified base tag "%BASE_TAG%".
        set "GGUF_FILE="
    )
) else (
    if exist "%KAVERI_DIR%model.safetensors" (
        echo   NOTE: model.safetensors detected. Ollama requires GGUF format rather than loading raw .safetensors directly.
        echo   Supported conversion path: python convert_hf_to_gguf.py "%KAVERI_DIR%." --outfile "%KAVERI_DIR%model.gguf"
        echo   Deploying configured compatible Ollama base tag "%BASE_TAG%" with your Kaveri Modelfile now.
    )
    echo [7/9] Pulling compatible GGUF model "%BASE_TAG%" via Ollama...
    "%OLLAMA_CMD%" pull "%BASE_TAG%"
    if %ERRORLEVEL% NEQ 0 (
        echo [!] Failed to pull %BASE_TAG%. Check internet access or disk space.
        pause
        exit /b 1
    )
)

echo.
echo [8/9] Writing Modelfile ^& registering "%MODEL_NAME%" in Ollama...
if not exist "%KAVERI_DIR%Modelfile" (
    del "%KAVERI_DIR%Modelfile" 2>nul
{mf_write_cmds}
)
"%OLLAMA_CMD%" create "%MODEL_NAME%" -f "%KAVERI_DIR%Modelfile" >> "%LOG_FILE%" 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo [!] ollama create "%MODEL_NAME%" failed. See %LOG_FILE%.
    pause
    exit /b 1
)

echo.
echo [9/9] Running REAL local inference verification prompt...
powershell -NoProfile -Command "$body = @{{ model='%MODEL_NAME%'; prompt='What is blood pressure? Reply concisely with a safety reminder.'; stream=$false }} | ConvertTo-Json; $resp = Invoke-RestMethod -Uri 'http://127.0.0.1:11434/api/generate' -Method Post -ContentType 'application/json' -Body $body -TimeoutSec 120; if (-not $resp.response) {{ exit 1 }}; Write-Output ('LOCAL OLLAMA RESPONSE: ' + $resp.response); Set-Content -Path '%REPORT_FILE%' -Value ('STATUS=PASS' + [Environment]::NewLine + 'MODEL=%MODEL_NAME%' + [Environment]::NewLine + 'RESPONSE=' + $resp.response)"
if %ERRORLEVEL% NEQ 0 (
    echo [FAIL] Local inference prompt did not return a response. Deployment NOT verified.
    pause
    exit /b 1
)

echo.
echo =====================================================================
echo  SUCCESS: "%MODEL_NAME%" deployed and verified on local Ollama!
echo  Report saved: %REPORT_FILE%
echo  Commands: ollama run %MODEL_NAME%  ^|  %~nx0 stop  ^|  %~nx0 logs
echo =====================================================================
if /I "%ACTION%"=="test" (
    pause
    exit /b 0
)
echo Starting interactive chat session (type /bye to exit)...
"%OLLAMA_CMD%" run "%MODEL_NAME%"
pause
"""
    return {
        "ok": True,
        "model_name": safe_model,
        "base_ollama_tag": safe_tag,
        "filename": f"kaveri_{safe_model.replace('/', '_')}_ollama_setup.bat",
        "modelfile": modelfile_txt,
        "bat_content": bat,
    }


def validate_local_ollama(
    model_name: str | None = None,
    test_prompt: str = "What is blood pressure? Reply in two educational sentences and include a clinical consultation reminder.",
    start_service_if_stopped: bool = False,
) -> dict[str, Any]:
    """Run live Phase 18 checks against this Windows machine's local Ollama runtime."""
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    exe = shutil.which("ollama") or str(pathlib.Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe")
    if not exe or not pathlib.Path(exe).exists():
        return {"ok": False, "status": "BLOCKED", "timestamp": now, "detail": "Ollama executable not found on this machine."}

    # A wedged CLI must not take the whole health endpoint down with it. The
    # daemon/API check below is authoritative for inference availability; the
    # version string is informational only.
    try:
        ver_res = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=3)
        version_str = (ver_res.stdout or ver_res.stderr).strip()
    except (OSError, subprocess.TimeoutExpired):
        version_str = ""

    def _tags() -> list[str] | None:
        try:
            with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=3) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return [m.get("name", "") for m in (data.get("models") or [])]
        except Exception:
            return None

    models = _tags()
    if models is None and start_service_if_stopped:
        subprocess.Popen([exe, "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(10):
            time.sleep(0.8)
            models = _tags()
            if models is not None:
                break

    if models is None:
        return {
            "ok": False,
            "status": "BLOCKED",
            "timestamp": now,
            "executable": exe,
            "version": version_str,
            "service_running": False,
            "detail": "Ollama daemon is not listening on http://127.0.0.1:11434.",
        }

    result: dict[str, Any] = {
        "ok": True,
        "status": "PASS",
        "timestamp": now,
        "executable": exe,
        "version": version_str,
        "service_running": True,
        "installed_models": models,
        "endpoint": "http://127.0.0.1:11434",
        "inference_tested": False,
    }

    if model_name:
        safe_m = sanitize_ollama_name(model_name)
        payload = json.dumps({"model": safe_m, "prompt": test_prompt, "stream": False}).encode("utf-8")
        req = urllib.request.Request(
            "http://127.0.0.1:11434/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            answer = (body.get("response") or "").strip()
            result["inference_tested"] = True
            result["tested_model"] = safe_m
            result["test_prompt"] = test_prompt
            result["response"] = answer
            result["latency_ms"] = round((time.time() - t0) * 1000, 1)
            if not answer:
                result["ok"] = False
                result["status"] = "FAIL"
                result["detail"] = "Ollama returned an empty response."
        except Exception as exc:
            result["ok"] = False
            result["status"] = "FAIL"
            result["inference_tested"] = True
            result["tested_model"] = safe_m
            result["detail"] = f"Ollama inference failed: {exc}"

    return result
