#!/usr/bin/env bash
# ─── Pilot Gaze Tracker – Project Setup ──────────────────────────────────────
set -e

echo "==> Creating virtual environment..."
python -m venv venv

echo "==> Activating virtual environment..."
# Windows (Git Bash / MINGW)
if [ -f "venv/Scripts/activate" ]; then
    source venv/Scripts/activate
else
    source venv/bin/activate
fi

echo "==> Upgrading pip..."
pip install --upgrade pip --quiet

echo "==> Installing dependencies..."
pip install -r requirements.txt

echo ""
echo "Setup complete!"
echo ""
echo "To start the tracker:"
echo "  source venv/Scripts/activate  (Windows Git Bash)"
echo "  python src/main.py --mode debug      # Debug mode (shows gaze)"
echo "  python src/main.py --mode test       # Test mode  (debrief after)"
echo "  python src/main.py --help            # All options"
