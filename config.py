# DFAM Configuration\nCONFIG = {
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
            "BTCUSDT",
            "ETHUSDT",
            "BNBUSDT",
            "XRPUSDT",
            "DOGEUSDT",
            "ADAUSDT",
            "MATICUSDT",
            "LTCUSDT",
            "TRXUSDT",
            "DOTUSDT"
        ],
        "sentiment_required_columns": [
            "text",
            "sentiment_score",
            "matched_symbol"
        ]
    }
}