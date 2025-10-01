import os
import pandas as pd
import numpy as np
import json
import asyncio
import sys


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
    """Check if all required fixed files exist in their proper subdirectories"""
    print("\n🔧 FIXED CODE FILES CHECK")
    print("=" * 50)

    required_files = {
        "agents/market_data_agent_fixed.py": "Fixed market data agent",
        "examples/run_demo_fixed.py": "Fixed demo script",
        "agents/sentiment_agent_fixed.py": "Fixed sentiment agent",
        "validate_and_test.py": "This validation script"
    }

    missing_files = False
    for rel_path, description in required_files.items():
        abs_path = os.path.abspath(rel_path)
        exists = os.path.exists(abs_path)
        print(f"Checking {rel_path} - Absolute path: {abs_path} - Exists: {exists}")
        if not exists:
            print(f"❌ Missing: {rel_path} - {description}")
            missing_files = True
        else:
            print(f"✅ Found: {rel_path} - {description}")

    return not missing_files


def main():
    print("🚀 DFAM DATASET COMPATIBILITY & SETUP VALIDATOR")
    print("=" * 60)

    # Step 1: Validate datasets
    validation_results = validate_datasets()

    # Step 2: Check code files
    code_files_ready = check_code_files()

    # Step 3: Overall outcome
    print("\n🎯 FINAL ASSESSMENT")
    print("=" * 60)

    datasets_ok = validation_results["overall"]["compatible"]

    if datasets_ok and code_files_ready:
        print("✅ READY TO RUN: All datasets and code files are properly configured")
        print("\n📋 Next steps:")
        print("   1. Install dependencies: pip install -r requirements_fixed.txt")
        print("   2. Run demo: python examples/run_demo_fixed.py")
        print("   3. Monitor logs: tail -f dfam_fixed.log")
        return True

    if datasets_ok and not code_files_ready:
        print("⚠️ DATASETS OK, CODE FILES MISSING: Some fixed files are not present")
        print("   - Datasets are compatible but you need the fixed code files")
        return False

    if not datasets_ok and code_files_ready:
        print("⚠️ CODE FILES OK, DATASET ISSUES: Check dataset files and paths")
        print("   - Fixed code is ready but datasets have issues")
        return False

    print("❌ SETUP INCOMPLETE: Both datasets and code files need attention")
    return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
