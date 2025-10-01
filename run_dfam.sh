#!/bin/bash
# run_dfam.sh - Simple script to start DFAM system

echo "🚀 Starting DFAM System..."

# Check Python version
python3 --version

# Install dependencies if needed
if [ ! -f ".dfam_deps_installed" ]; then
    echo "📦 Installing dependencies..."
    pip install -r requirements_fixed.txt
    touch .dfam_deps_installed
fi

# Run validation
echo "🔍 Validating setup..."
python3 scripts/validate_setup.py

# Start the demo
echo "▶️ Starting demo..."
python3 examples/run_demo.py
