#!/bin/bash

# Always run from the repository root, so the script works from any directory
cd "$(dirname "${BASH_SOURCE[0]}")" || exit 1

# Sentiment Flow Visualizer - Quick Start Script

echo "======================================"
echo "  Sentiment Flow Visualizer"
echo "  Deep MEMM for NLP"
echo "======================================"
echo ""

# Check if Python is installed
if ! command -v python3 &> /dev/null
then
    echo "Error: Python 3 is not installed"
    exit 1
fi

# Check if pip is available for this Python
if ! python3 -m pip --version &> /dev/null
then
    echo "Error: pip is not available for python3 (try: python3 -m ensurepip)"
    exit 1
fi

echo "Installing dependencies..."
python3 -m pip install -r requirements.txt

echo ""
echo "Starting Flask server..."
echo "The app will be available at http://localhost:5000"
echo ""
echo "Press Ctrl+C to stop the server"
echo ""

cd app/backend
python3 app.py
