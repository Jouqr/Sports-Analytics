#!/bin/bash
# Mac version of run.bat. The first run also sets up Python packages.
cd "$(dirname "$0")" || exit 1

finish() {
    echo
    read -r -p "Press Return to close. "
    exit "$1"
}

if ! .venv-mac/bin/python -c "import numpy, pandas, sklearn, pyarrow, requests, openpyxl, xlrd" 2>/dev/null; then
    echo "First run on this Mac: installing the free Python packages..."
    python=""
    for name in python3.13 python3.12 python3.11 python3; do
        if "$name" -c "import sys; sys.exit(sys.version_info < (3, 11))" 2>/dev/null; then
            python="$name"
            break
        fi
    done
    if [ -z "$python" ]; then
        echo "Python 3.11 or newer is needed. Install it free from https://www.python.org/downloads/ and try again."
        finish 1
    fi
    if ! "$python" -m venv .venv-mac || ! .venv-mac/bin/python -m pip install -r requirements.txt; then
        echo
        echo "The setup did not finish. The reason is shown above."
        finish 1
    fi
fi

echo "Updating data, settling finished picks and checking for new ones..."
echo
# The engine only refreshes the current football season, so fetch any past seasons this Mac does not have yet.
if .venv-mac/bin/python -c "from sports_ai import download; download.soccer()" &&
    .venv-mac/bin/python -W ignore -m sports_ai run; then
    echo "Finished. This report is saved in state/report.txt"
    finish 0
fi
echo
echo "The run did not finish. The reason is shown above."
finish 1
