@echo off
where pythonw >nul 2>nul
if %errorlevel%==0 (
    start "" pythonw -m localcode.gui %*
) else (
    python -m localcode.gui %*
)
