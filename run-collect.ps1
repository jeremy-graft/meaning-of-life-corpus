# Daily YouTube collection.
#
# The quota window resets every 24h and is free, so an unused day is simply lost.
# Three times now this has stalled silently, so this script is written to fail
# loudly in the log rather than quietly do nothing.
#
# WHY POWERSHELL AND NOT THE OLD .CMD. The batch version took a lock file to stop
# two collectors contending for the SQLite write lock. That was the right idea and
# a bad implementation: it had no staleness check, so when a run was killed partway
# (the machine sleeping is enough) the lock survived, and every run for the next
# two months exited with "already running; skipping". Seventeen of them. A lock
# that cannot expire is not a lock, it is a tripwire.

$ErrorActionPreference = "Stop"
$root = "D:\Claude Code\meaning-of-life-corpus"
$uv   = "C:\Users\jerrr\AppData\Local\Microsoft\WinGet\Packages\astral-sh.uv_Microsoft.Winget.Source_8wekyb3d8bbwe\uv.exe"
$lock = Join-Path $root ".collect.lock"
$log  = Join-Path $root "collect.log"
Set-Location $root

function Say($msg) {
    $line = "[{0}] {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $msg
    Add-Content -Path $log -Value $line -Encoding utf8
}

# A collect run spends at most a couple of hours. Anything older than four is a
# corpse from a killed run, not a live collector.
$STALE_HOURS = 4

if (Test-Path $lock) {
    $age = (Get-Date) - (Get-Item $lock).LastWriteTime
    if ($age.TotalHours -lt $STALE_HOURS) {
        Say ("skipping: a run started {0:N0} min ago is still going" -f $age.TotalMinutes)
        exit 0
    }
    Say ("clearing a stale lock {0:N1}h old (a previous run was killed)" -f $age.TotalHours)
    Remove-Item $lock -Force
}

Set-Content -Path $lock -Value (Get-Date -Format "o") -Encoding utf8

try {
    # Rotate the three seed files by day of year, so each is used about as often
    # and none is tied to a weekday pattern. Within a file the collector shuffles
    # its own seed order too.
    $files = @("config\seeds_multilingual.yaml",
               "config\seeds_multilingual_2.yaml",
               "config\seeds_multilingual_3.yaml")
    $seeds = $files[ (Get-Date).DayOfYear % 3 ]

    Say "start: $seeds"
    & $uv run python cli.py collect --seeds $seeds 2>&1 | Add-Content -Path $log -Encoding utf8
    Say "done: exit $LASTEXITCODE"
}
finally {
    # finally, so a crash still releases the lock. This is the line whose absence
    # cost two months.
    Remove-Item $lock -Force -ErrorAction SilentlyContinue
}
