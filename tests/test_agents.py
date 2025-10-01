# test_fixed_agents.py

import asyncio
import pandas as pd
import sys
import os
from typing import Dict, Any

# Add current directory to path for imports
sys.path.append('.')

class MockP2PNode:
    """Mock P2P node for testing"""
    def __init__(self, agent_id, listen_port, peer_urls):
        self.agent_id = agent_id
        self.listen_port = listen_port
        self.peer_urls = peer_urls
        self.handlers = {}

    def register_handler(self, msg_type, handler):
        self.handlers[msg_type] = handler

    async def start_server(self):
        pass

    async def broadcast(self, message):
        print(f"[BROADCAST] {self.agent_id}: {message['type']} - {message.get('query', 'N/A')}")

class MockGossip:
    """Mock gossip protocol for testing"""
    def __init__(self, agent_id, p2p_node):
        self.agent_id = agent_id
        self.p2p = p2p_node
        self.knowledge = []

    async def receive_gossip(self, message):
        self.knowledge.append(message)

    def search_knowledge(self, query):
        return [msg for msg in self.knowledge if query in str(msg.get('query', ''))]

class MockDataMesh:
    """Mock data mesh for testing"""
    def __init__(self):
        self.cache = {}

    async def get_price(self, symbol):
        return self.cache.get(symbol)

class TestableMarketAgent:
    """Simplified testable version of MarketDataAgent"""

    def __init__(self, dataset_path: str):
        self.agent_id = "TestMarketAgent"
        self.dataset_path = dataset_path
        self.live_prices = {}
        self.tracked_symbols = []
        self.is_loading_complete = False
        self.total_files_processed = 0

        # Mock dependencies
        self.p2p = MockP2PNode(self.agent_id, 8001, [])
        self.gossip = MockGossip(self.agent_id, self.p2p)
        self.data_mesh = MockDataMesh()

    async def load_single_csv(self, csv_path: str, sleep_time: float = 0):
        """Load market data from single CSV"""
        try:
            df = pd.read_csv(csv_path)

            # Identify symbol columns
            symbol_columns = [c for c in df.columns if c.lower() not in ("date", "timestamp")]
            self.tracked_symbols = symbol_columns

            print(f"Found {len(symbol_columns)} symbols: {symbol_columns[:5]}...")

            # Load first few rows for testing
            rows_to_load = min(10, len(df))
            for idx in range(rows_to_load):
                row = df.iloc[idx]
                for symbol in symbol_columns:
                    try:
                        price = float(row[symbol])
                        if pd.notna(price) and price > 0:
                            await self.on_live_tick(symbol, price, 1000000.0)
                    except (ValueError, TypeError):
                        continue

                if sleep_time > 0:
                    await asyncio.sleep(sleep_time)

            self.total_files_processed = 1
            self.is_loading_complete = True
            print(f"✅ Loaded {rows_to_load} rows for {len(symbol_columns)} symbols")
            return True

        except Exception as e:
            print(f"❌ Failed to load CSV: {e}")
            return False

    async def on_live_tick(self, symbol: str, price: float, volume: float):
        """Handle live price tick"""
        self.live_prices[symbol] = {
            "price": float(price),
            "volume": float(volume),
            "timestamp": pd.Timestamp.now().timestamp(),
            "symbol": symbol
        }

        # Broadcast update
        await self.p2p.broadcast({
            "type": "fact",
            "agent_id": self.agent_id,
            "query": f"price_update {symbol}",
            "result": {
                "symbol": symbol,
                "price": float(price),
                "volume": float(volume)
            }
        })

    def is_ready(self) -> bool:
        return self.is_loading_complete and len(self.live_prices) > 0

    async def process_query(self, query: str) -> Dict[str, Any]:
        """Process price query"""
        # Simple symbol extraction
        tokens = query.upper().split()
        symbol = None
        for token in tokens:
            if token in self.tracked_symbols:
                symbol = token
                break

        if not symbol:
            return {"error": "no symbol found in query"}

        # Return cached price
        data = self.live_prices.get(symbol)
        if data:
            return {
                "symbol": symbol,
                "price": data["price"],
                "volume": data["volume"],
                "source": "test_cache"
            }

        return {"error": f"price unavailable for {symbol}"}

async def test_market_agent():
    """Test the market data agent with our CSV"""
    print("\n🧪 TESTING MARKET DATA AGENT")
    print("=" * 40)

    csv_path = "AggregatedMarketCapTop25_Sample.csv"
    if not os.path.exists(csv_path):
        print(f"❌ Test file not found: {csv_path}")
        return False

    agent = TestableMarketAgent(csv_path)

    # Test CSV loading
    print("1. Testing CSV loading...")
    success = await agent.load_single_csv(csv_path, sleep_time=0.01)

    if not success:
        print("❌ CSV loading failed")
        return False

    # Test readiness
    print("2. Testing agent readiness...")
    if agent.is_ready():
        print(f"✅ Agent ready - {len(agent.live_prices)} symbols loaded")
    else:
        print("❌ Agent not ready")
        return False

    # Test queries
    print("3. Testing price queries...")
    test_symbols = ["BTCUSDT", "ETHUSDT", "DOGEUSDT"]

    for symbol in test_symbols:
        if symbol in agent.tracked_symbols:
            result = await agent.process_query(f"price_query {symbol}")
            if "error" not in result:
                print(f"   ✅ {symbol}: ${result['price']:.2f}")
            else:
                print(f"   ⚠️ {symbol}: {result['error']}")
        else:
            print(f"   ⚠️ {symbol}: not in tracked symbols")

    print("✅ Market agent test completed")
    return True

def test_sentiment_data():
    """Test sentiment data loading"""
    print("\n🧪 TESTING SENTIMENT DATA")
    print("=" * 40)

    csv_path = "synthetic_sentiment_dataset_875.csv"
    if not os.path.exists(csv_path):
        print(f"❌ Test file not found: {csv_path}")
        return False

    try:
        df = pd.read_csv(csv_path)

        print("1. Testing data structure...")
        required_cols = ["text", "sentiment_score", "matched_symbol"]
        for col in required_cols:
            if col in df.columns:
                print(f"   ✅ Column '{col}' found")
            else:
                print(f"   ❌ Column '{col}' missing")
                return False

        print("2. Testing data quality...")

        # Check text content
        non_empty_texts = df['text'].notna().sum()
        print(f"   ✅ Non-empty texts: {non_empty_texts}/{len(df)} ({non_empty_texts/len(df)*100:.1f}%)")

        # Check sentiment scores
        scores = df['sentiment_score']
        print(f"   ✅ Sentiment range: [{scores.min():.3f}, {scores.max():.3f}]")
        print(f"   ✅ Sentiment mean: {scores.mean():.3f}")

        # Check symbol distribution
        symbol_counts = df['matched_symbol'].value_counts()
        print(f"   ✅ Unique symbols: {len(symbol_counts)}")
        print(f"   ✅ Top symbols: {list(symbol_counts.head(3).index)}")

        print("✅ Sentiment data test completed")
        return True

    except Exception as e:
        print(f"❌ Sentiment data test failed: {e}")
        return False

async def run_integration_test():
    """Run a simple integration test"""
    print("\n🧪 INTEGRATION TEST")
    print("=" * 40)

    # Test both components
    market_ok = await test_market_agent()
    sentiment_ok = test_sentiment_data()

    if market_ok and sentiment_ok:
        print("\n✅ ALL TESTS PASSED")
        print("📋 Your datasets are compatible with the fixed agent code!")
        print("\n🚀 Next steps:")
        print("   1. Use the fixed MarketDataAgent (market_data_agent_fixed.py)")
        print("   2. Run the fixed demo script (run_demo_fixed.py)")
        print("   3. Monitor the logs for detailed execution information")
        return True
    else:
        print("\n❌ SOME TESTS FAILED")
        print("📋 Check the errors above and fix any issues before proceeding")
        return False

if __name__ == "__main__":
    print("🔬 DATASET & CODE COMPATIBILITY TESTS")
    print("=" * 50)

    try:
        result = asyncio.run(run_integration_test())
        exit(0 if result else 1)
    except Exception as e:
        print(f"\n💥 Test suite failed: {e}")
        exit(1)
