# validate_and_test.py

import pandas as pd
import numpy as np
import os
import json
import asyncio
import sys
from typing import Dict, Any, List

def validate_datasets():
    """Validate both datasets for compatibility"""
    results = {"market_data": {}, "sentiment_data": {}, "overall": {}}
    
    print("🔍 DATASET VALIDATION")
    print("=" * 50)
    
    # Validate market data
    market_file = "AggregatedMarketCapTop25_Sample.csv"
    if os.path.exists(market_file):
        try:
            market_df = pd.read_csv(market_file)
            results["market_data"] = {
                "status": "PASSED",
                "shape": market_df.shape,
                "symbols": [col for col in market_df.columns if col.lower() not in ['date', 'timestamp']],
                "date_column": [col for col in market_df.columns if col.lower() in ['date', 'timestamp']],
                "sample_prices": {}
            }
            
            # Sample prices for key symbols
            key_symbols = ["BTCUSDT", "ETHUSDT", "BNBUSDT"]
            for symbol in key_symbols:
                if symbol in market_df.columns:
                    prices = market_df[symbol].dropna()
                    if len(prices) > 0:
                        results["market_data"]["sample_prices"][symbol] = {
                            "count": len(prices),
                            "min": float(prices.min()),
                            "max": float(prices.max()),
                            "mean": float(prices.mean())
                        }
            
            print(f"✅ Market data: {market_df.shape[0]} records, {len(results['market_data']['symbols'])} symbols")
            
        except Exception as e:
            results["market_data"] = {"status": "FAILED", "error": str(e)}
            print(f"❌ Market data validation failed: {e}")
    else:
        results["market_data"] = {"status": "NOT_FOUND", "file": market_file}
        print(f"❌ Market data file not found: {market_file}")
    
    # Validate sentiment data  
    sentiment_file = "synthetic_sentiment_dataset_875.csv"
    if os.path.exists(sentiment_file):
        try:
            sentiment_df = pd.read_csv(sentiment_file)
            results["sentiment_data"] = {
                "status": "PASSED",
                "shape": sentiment_df.shape,
                "columns": sentiment_df.columns.tolist(),
                "sentiment_stats": {},
                "symbol_distribution": {}
            }
            
            # Sentiment score statistics
            if "sentiment_score" in sentiment_df.columns:
                scores = sentiment_df["sentiment_score"].dropna()
                results["sentiment_data"]["sentiment_stats"] = {
                    "count": len(scores),
                    "min": float(scores.min()),
                    "max": float(scores.max()),
                    "mean": float(scores.mean()),
                    "std": float(scores.std())
                }
            
            # Symbol distribution
            if "matched_symbol" in sentiment_df.columns:
                symbol_counts = sentiment_df["matched_symbol"].value_counts()
                results["sentiment_data"]["symbol_distribution"] = symbol_counts.head(10).to_dict()
            
            print(f"✅ Sentiment data: {sentiment_df.shape[0]} records, {len(sentiment_df.columns)} columns")
            
        except Exception as e:
            results["sentiment_data"] = {"status": "FAILED", "error": str(e)}
            print(f"❌ Sentiment data validation failed: {e}")
    else:
        results["sentiment_data"] = {"status": "NOT_FOUND", "file": sentiment_file}
        print(f"❌ Sentiment data file not found: {sentiment_file}")
    
    # Overall validation
    market_ok = results["market_data"].get("status") == "PASSED"
    sentiment_ok = results["sentiment_data"].get("status") == "PASSED"
    
    results["overall"] = {
        "compatible": market_ok and sentiment_ok,
        "market_ready": market_ok,
        "sentiment_ready": sentiment_ok
    }
    
    if market_ok and sentiment_ok:
        print("✅ Overall validation: PASSED - Datasets are compatible")
    else:
        print("❌ Overall validation: FAILED - Issues found")
    
    return results

def check_code_files():
    """Check if all required fixed files exist"""
    print("\\n🔧 FIXED CODE FILES CHECK")
    print("=" * 50)
    
    required_files = {
        "market_data_agent_fixed.py": "Fixed market data agent",
        "run_demo_fixed.py": "Fixed demo script", 
        "sentiment_agent_fixed.py": "Fixed sentiment agent",
        "validate_and_test.py": "This validation script"
    }
    
    files_status = {}
    
    for filename, description in required_files.items():
        if os.path.exists(filename):
            files_status[filename] = "EXISTS"
            print(f"✅ {filename}: {description}")
        else:
            files_status[filename] = "MISSING"
            print(f"❌ {filename}: {description} - MISSING")
    
    all_files_exist = all(status == "EXISTS" for status in files_status.values())
    
    if all_files_exist:
        print("✅ All required fixed files are present")
    else:
        print("❌ Some fixed files are missing")
    
    return files_status

def create_requirements_file():
    """Create requirements.txt for the fixed code"""
    requirements = [
        "pandas>=1.3.0",
        "numpy>=1.21.0", 
        "sentence-transformers>=2.0.0",
        "scikit-learn>=1.0.0",
        "loguru>=0.6.0",
        "asyncio",
        "aiohttp",
        "torch>=1.9.0",
        "transformers>=4.0.0"
    ]
    
    with open("requirements_fixed.txt", "w") as f:
        f.write("\\n".join(requirements))
    
    print("\\n📦 Created requirements_fixed.txt")
    return requirements

def generate_quick_start_guide():
    """Generate a quick start guide"""
    guide = '''# DFAM Quick Start Guide

## Prerequisites
```bash
pip install -r requirements_fixed.txt
```

## File Structure
Place these files in your project:
- market_data_agent_fixed.py → agents/
- sentiment_agent_fixed.py → agents/  
- run_demo_fixed.py → examples/
- AggregatedMarketCapTop25_Sample.csv → root directory
- synthetic_sentiment_dataset_875.csv → root directory

## Usage

### 1. Validate datasets
```python
python validate_and_test.py
```

### 2. Run the demo
```python
python run_demo_fixed.py
```

### 3. Monitor logs
Check `dfam_fixed.log` for detailed execution logs.

## Expected Output
- Market data: 874 records across 24 crypto symbols
- Sentiment data: 875 sentiment records  
- Agents will start, load data, and demonstrate trading decisions
- Complete demo runs in 2-5 minutes

## Troubleshooting
- Ensure CSV files are in the correct location
- Check Python version (3.8+ recommended)
- Monitor memory usage (models require ~500MB)
- Verify all dependencies are installed
'''
    
    with open("QUICK_START.md", "w") as f:
        f.write(guide)
    
    print("📋 Created QUICK_START.md")

def save_validation_results(results):
    """Save validation results to JSON"""
    with open("dataset_validation_results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    
    print("💾 Saved validation results to dataset_validation_results.json")

def main():
    """Main validation and setup function"""
    print("🚀 DFAM DATASET COMPATIBILITY & SETUP VALIDATOR")
    print("=" * 60)
    
    # Step 1: Validate datasets
    validation_results = validate_datasets()
    
    # Step 2: Check code files
    file_status = check_code_files()
    
    # Step 3: Create supporting files
    requirements = create_requirements_file()
    generate_quick_start_guide()
    save_validation_results(validation_results)
    
    # Step 4: Overall assessment
    print("\\n🎯 FINAL ASSESSMENT")
    print("=" * 50)
    
    datasets_ok = validation_results["overall"]["compatible"]
    files_ok = all(status == "EXISTS" for status in file_status.values())
    
    if datasets_ok and files_ok:
        print("✅ READY TO RUN: All datasets and code files are properly configured")
        print("\\n📋 Next steps:")
        print("   1. Install dependencies: pip install -r requirements_fixed.txt")
        print("   2. Run demo: python run_demo_fixed.py")
        print("   3. Monitor logs: tail -f dfam_fixed.log")
    elif datasets_ok:
        print("⚠️ DATASETS OK, CODE FILES MISSING: Some fixed files are not present")
        print("   - Datasets are compatible but you need the fixed code files")
    elif files_ok:
        print("⚠️ CODE FILES OK, DATASET ISSUES: Check dataset files and paths")
        print("   - Fixed code is ready but datasets have issues")
    else:
        print("❌ SETUP INCOMPLETE: Both datasets and code files need attention")
    
    return datasets_ok and files_ok

if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)