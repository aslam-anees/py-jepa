"""Launch the local Studio without importing Streamlit into training."""

import importlib.util
import subprocess
import sys
from pathlib import Path


def start(args):
    if sys.version_info < (3, 11):
        raise ValueError("PyJEPA Studio requires Python 3.11 or newer")
    if importlib.util.find_spec("streamlit") is None:
        raise ImportError('Install with pip install "streamlit>=1.69"')
    if not 1 <= args.port <= 65535:
        raise ValueError("Choose a port from 1 to 65535")
    cmd = [sys.executable, str(Path(__file__).with_name("app.py")), str(args.runs), "--port", str(args.port)]
    if args.no_browser:
        cmd.append("--no-browser")
    try:
        return subprocess.call(cmd)
    except KeyboardInterrupt:
        return 0
