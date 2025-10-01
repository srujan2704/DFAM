# DFAM Quick Start Guide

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
