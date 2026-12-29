@echo off
setlocal
cd /d "%~dp0"
for %%T in (uv git ffmpeg) do (
  where %%T >nul 2>&1 || (
    echo Missing %%T. See Requirements in README.md, then reopen this launcher.
    goto fail
  )
)
uv sync --locked --no-dev || goto fail
if not exist models\speaker\speaker.int8.onnx goto setup
for %%V in (fast balanced rich clear) do if not exist models\%%V\.ready goto setup
goto launch
:setup
echo Downloading and preparing models. First setup may take several minutes.
.venv\Scripts\python.exe tools\fetch_models.py || goto fail
for %%V in (fast balanced rich clear) do (
  if not exist models\%%V\.ready (
    uv run tools\export_onnx.py --upstream models/_upstream/MeanVC2 --weights models/_upstream/weights --variant %%V --out models/%%V || goto fail
    type nul > models\%%V\.ready
  )
)
:launch
.venv\Scripts\python.exe -c "from voice_engine.app import main; raise SystemExit(main())" || goto fail
exit /b 0
:fail
echo Voice Engine stopped. Check the message above and try again.
pause
exit /b 1
