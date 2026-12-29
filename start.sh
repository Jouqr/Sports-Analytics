#!/bin/bash
# One launcher for Mac, and for Windows through Git Bash. Windows without Git Bash: use start.bat.
#   bash start.sh            show the menu
#   bash start.sh run        or: download, trial, rescore, test
cd "$(dirname "$0")" || exit 1

case "$(uname -s)" in
    MINGW* | MSYS* | CYGWIN*) folder=.venv; py=.venv/Scripts/python.exe ;;
    *) folder=.venv-mac; py=.venv-mac/bin/python ;;
esac

setup() {
    "$py" -c "import numpy, pandas, sklearn, pyarrow, requests, openpyxl, xlrd, pytest" 2>/dev/null && return
    echo "First run on this computer: installing the free Python packages..."
    for name in python3.13 python3.12 python3.11 python3 "py -3" python; do
        # $name is unquoted on purpose, so that "py -3" is read as a command and its option.
        if $name -c "import sys; sys.exit(sys.version_info < (3, 11))" 2>/dev/null; then
            $name -m venv "$folder" && "$py" -m pip install -r requirements.txt
            return
        fi
    done
    echo "Python 3.11 or newer is needed. Install it free from https://www.python.org/downloads/ and try again."
    return 1
}

action="$1"
if [ -z "$action" ]; then
    echo "Sports AI (paper only, no real bets)"
    echo
    echo "  1  Run the paper engine: update data, settle picks, learn, look for new picks"
    echo "  2  Download all the free data"
    echo "  3  Re-run the full trial from scratch (slow, replaces results/EXP-004)"
    echo "  4  Re-score the last full trial without retraining"
    echo "  5  Run the tests"
    echo
    read -r -p "Type a number and press Return: " choice
    case "$choice" in
        1) action=run ;;
        2) action=download ;;
        3) action=trial ;;
        4) action=rescore ;;
        5) action=test ;;
        *) action="$choice" ;;
    esac
    echo
fi

case "$action" in
    run | download | trial | rescore | test) ;;
    *) echo "Unknown choice. Use run, download, trial, rescore or test."; exit 1 ;;
esac

setup || { echo; echo "The setup did not finish. The reason is shown above."; exit 1; }

case "$action" in
    run)
        saved="state/report.txt"
        "$py" -c "from sports_ai import download; download.soccer()" && "$py" -W ignore -m sports_ai run ;;
    download)
        saved="data/raw"
        "$py" -W ignore -m sports_ai download ;;
    trial)
        saved="results/EXP-004/REPORT.md"
        echo "Training football, tennis and NFL in turn. This took about 40 minutes on the PC it was built on."
        "$py" -c "from sports_ai import download as d; d.soccer(); d.tennis(); d.nfl()" && "$py" -W ignore -m sports_ai trial ;;
    rescore)
        if [ ! -f results/EXP-004/predictions.parquet ]; then
            echo "This computer has no saved trial yet. Run the full trial (3) first."
            exit 1
        fi
        saved="results/EXP-004/REPORT.md"
        "$py" -W ignore -m sports_ai evaluate ;;
    test)
        saved=""
        "$py" -W ignore -m pytest -q ;;
esac
code=$?

echo
if [ "$code" -ne 0 ]; then
    echo "It did not finish. The reason is shown above."
elif [ -n "$saved" ]; then
    echo "Finished. Saved in $saved"
else
    echo "Finished."
fi
exit "$code"
