#!/usr/bin/env python3
# setup_dfam_fixed.py - Complete setup and validation script

import os
import sys
import shutil
import json
import pandas as pd
from pathlib import Path

def create_directory_structure():
    """Create the proper directory structure for DFAM"""
    directories = [
        "agents",
        "examples", 
        "core",
        "protocols",
        "environments",
        "knowledge",
        "scripts"
    ]
    
    print("📁 Creating directory structure...")
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"   ✅ {directory}/")

def copy_fixed_files():
    """Copy the fixed files to proper locations"""
    file_mapping = {
        "market_data_agent_fixed.py": "agents/market_data_agent.py",
        "sentiment_agent_fixed.py": "agents/sentiment_agent.py", 
        "run_demo_fixed.py": "examples/run_demo.py",
        "validate_and_test.py": "scripts/validate_setup.py"
    }
    
    print("\\n📋 Setting up fixed files...")
    
    for source, dest in file_mapping.items():
        if os.path.exists(source):
            # Create destination directory if needed
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            
            # Copy file
            shutil.copy2(source, dest)
            print(f"   ✅ {source} → {dest}")
        else:
            print(f"   ⚠️ {source} not found - you'll need to create this manually")

def create_config_file():
    """Create a configuration file for the system"""
    config = {
        "agents": {
            "market_data": {
                "port": 8001,
                "data_source": "AggregatedMarketCapTop25_Sample.csv",
                "sleep_time": 0.01,
                "max_buffer": 120
            },
            "sentiment": {
                "port": 8004,
                "data_source": "synthetic_sentiment_dataset_875.csv",
                "model": "all-MiniLM-L6-v2"
            },
            "trading": {
                "port": 8002,
                "risk_threshold": 0.1
            },
            "risk": {
                "port": 8003,
                "var_confidence": 0.95
            }
        },
        "system": {
            "log_file": "dfam_fixed.log",
            "log_level": "INFO",
            "startup_timeout": 120
        },
        "datasets": {
            "market_data_columns": [
                "BTCUSDT", "ETHUSDT", "BNBUSDT", "XRPUSDT", "DOGEUSDT", 
                "ADAUSDT", "MATICUSDT", "LTCUSDT", "TRXUSDT", "DOTUSDT"
            ],
            "sentiment_required_columns": ["text", "sentiment_score", "matched_symbol"]
        }
    }
    
    with open("config.py", "w",encoding="utf-8") as f:
        f.write(f"# DFAM Configuration\\nCONFIG = {json.dumps(config, indent=4)}")
    
    print("   ✅ config.py")

def validate_datasets_final():
    """Final validation of datasets"""
    print("\\n🔍 Final dataset validation...")
    
    issues = []
    
    # Check market data
    market_file = "AggregatedMarketCapTop25_Sample.csv"
    if os.path.exists(market_file):
        try:
            df = pd.read_csv(market_file)
            print(f"   ✅ Market data: {df.shape[0]} records, {df.shape[1]} columns")
            
            # Check for key symbols
            key_symbols = ["BTCUSDT", "ETHUSDT", "BNBUSDT"]
            missing_symbols = [s for s in key_symbols if s not in df.columns]
            if missing_symbols:
                issues.append(f"Missing key symbols: {missing_symbols}")
            
        except Exception as e:
            issues.append(f"Market data error: {e}")
    else:
        issues.append(f"Market data file not found: {market_file}")
    
    # Check sentiment data
    sentiment_file = "synthetic_sentiment_dataset_875.csv"
    if os.path.exists(sentiment_file):
        try:
            df = pd.read_csv(sentiment_file)
            print(f"   ✅ Sentiment data: {df.shape[0]} records, {df.shape[1]} columns")
            
            # Check required columns
            required_cols = ["text", "sentiment_score", "matched_symbol"]
            missing_cols = [c for c in required_cols if c not in df.columns]
            if missing_cols:
                issues.append(f"Missing sentiment columns: {missing_cols}")
                
        except Exception as e:
            issues.append(f"Sentiment data error: {e}")
    else:
        issues.append(f"Sentiment data file not found: {sentiment_file}")
    
    return issues

def create_run_script():
    """Create a simple run script"""
    run_script = '''#!/bin/bash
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
'''
    
    with open("run_dfam.sh", "w",encoding="utf-8") as f:
        f.write(run_script)
    
    # Make executable on Unix systems
    try:
        os.chmod("run_dfam.sh", 0o755)
    except:
        pass  # Windows doesn't support chmod
    
    print("   ✅ run_dfam.sh")

def main():
    """Main setup function"""
    print("🔧 DFAM COMPLETE SETUP SCRIPT")
    print("=" * 50)
    
    # Step 1: Create directories
    create_directory_structure()
    
    # Step 2: Copy fixed files to proper locations
    copy_fixed_files()
    
    # Step 3: Create configuration
    print("\\n⚙️ Creating configuration files...")
    create_config_file()
    create_run_script()
    
    # Step 4: Final validation
    issues = validate_datasets_final()
    
    # Step 5: Summary
    print("\\n🎯 SETUP SUMMARY")
    print("=" * 50)
    
    if not issues:
        print("✅ SETUP COMPLETE - All systems ready!")
        print("\\n📋 Next steps:")
        print("   1. Install dependencies: pip install -r requirements_fixed.txt")
        print("   2. Run the system:")
        print("      - Linux/Mac: ./run_dfam.sh") 
        print("      - Windows: python examples/run_demo.py")
        print("   3. Monitor logs: tail -f dfam_fixed.log")
        
        print("\\n📁 Directory structure created:")
        print("   agents/          - Agent implementations")
        print("   examples/        - Demo scripts") 
        print("   scripts/         - Utility scripts")
        print("   config.py        - System configuration")
        print("   run_dfam.sh      - Startup script")
        
    else:
        print("⚠️ SETUP COMPLETED WITH ISSUES:")
        for issue in issues:
            print(f"   - {issue}")
        print("\\nFix these issues before running the system.")
    
    print("\\n💡 For detailed instructions, see QUICK_START.md")
    
    return len(issues) == 0

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)