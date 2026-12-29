# Daily corpus health check. Measures OUTPUT, not whether a task ran.
#
# Runs at 08:00, before the day's collection starts at 09:30, so each check
# covers a clean 24 hours of the previous day's work.
$root = "D:\Claude Code\meaning-of-life-corpus"
$uv   = "C:\Users\jerrr\AppData\Local\Microsoft\WinGet\Packages\astral-sh.uv_Microsoft.Winget.Source_8wekyb3d8bbwe\uv.exe"
Set-Location $root
& $uv run python cli.py health | Out-Null
