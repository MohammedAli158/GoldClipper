@echo off
setlocal
cd /d "%~dp0"

set "EXIT_CODE=1"

docker info >nul 2>&1
if errorlevel 1 (
    echo Docker is not running. Open Docker Desktop and wait until it says it is running.
    goto :done
)

if not exist ".env" (
    echo .env is missing.
    echo Copy .env.example to .env, then paste your OpenAI API key and model name into .env.
    goto :done
)

set "OPENAI_KEY="
for /f "usebackq eol=# tokens=1,* delims==" %%A in (".env") do (
    for /f "tokens=* delims= " %%K in ("%%A") do (
        if /i "%%K"=="OPENAI_API_KEY" set "OPENAI_KEY=%%B"
    )
)

if defined OPENAI_KEY set "OPENAI_KEY=%OPENAI_KEY:"=%"
if defined OPENAI_KEY for /f "tokens=* delims= " %%K in ("%OPENAI_KEY%") do set "OPENAI_KEY=%%K"

if not defined OPENAI_KEY (
    echo OPENAI_API_KEY is empty in .env.
    echo Copy .env.example to .env, then paste your OpenAI API key and model name into .env.
    goto :done
)

docker compose up --build
set "EXIT_CODE=%ERRORLEVEL%"

:done
echo.
pause
exit /b %EXIT_CODE%
