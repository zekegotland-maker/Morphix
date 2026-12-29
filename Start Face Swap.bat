@echo off
rem Double-click this file to start the Face Swap webcam worker and the remote
rem controller together, without opening a terminal or typing commands.
setlocal
cd /d "%~dp0"

rem Close any old Face Swap worker / controller so the webcam is free.
powershell -NoProfile -ExecutionPolicy Bypass -Command "Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match '(obs_face_swap|remotefaceswap)\.py' -and $_.ProcessId -ne $PID } | ForEach-Object { try { Stop-Process -Id $_.ProcessId -Force -ErrorAction Stop } catch {} }; Start-Sleep -Milliseconds 1200" >nul 2>&1

rem Start both apps with pythonw (no console window). Errors pop up in a dialog
rem and are saved to worker_crash.log / remote_crash.log in this folder.
start "" pyw -3.10 -u "%~dp0obs_face_swap.py"
start "" pyw -3.10 -u "%~dp0remotefaceswap.py"
exit /b 0
