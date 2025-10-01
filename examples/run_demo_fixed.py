# examples/run_demo_fixed.py

import os
import time
import asyncio
from loguru import logger

from agents.market_data_agent_fixed import MarketDataAgent
from agents.trading_agent import TradingAgent
from agents.risk_agent import RiskAgent
from agents.sentiment_agent_fixed import SentimentAgent

# Logger configuration
logger.remove()
logger.add("dfam_fixed.log", rotation="10 MB", retention="7 days", level="DEBUG", encoding="utf-8")
logger.add(lambda msg: print(msg, end=""), level="INFO", format="{message}")

# === CONFIGURATION: Choose symbols to test from your CSV dataset ===
TEST_SYMBOLS = [
    "BTCUSDT", "ETHUSDT", "BNBUSDT", "XRPUSDT", "DOGEUSDT", "ADAUSDT",
    "MATICUSDT", "LTCUSDT", "TRXUSDT", "DOTUSDT", "SOLUSDT", "AVAXUSDT",
    "XMRUSDT", "ATOMUSDT", "ETCUSDT", "BCHUSDT", "XLMUSDT", "ALGOUSDT",
    "VETUSDT", "FILUSDT", "NEARUSDT", "EOSUSDT", "HBARUSDT", "THETAUSDT"
]

# Choose how many symbols to test in each phase
MARKET_DATA_SYMBOLS = TEST_SYMBOLS  # Test all symbols for market data
SENTIMENT_SYMBOLS = TEST_SYMBOLS[:6]  # Test first 6 for sentiment analysis
TRADING_SYMBOLS = TEST_SYMBOLS[:4]    # Test first 4 for trading simulation

def get_dataset_paths():
    """Dynamically find dataset files"""
    dataset_sources = {}
    
    # Look for market data CSV
    market_candidates = [
        "AggregatedMarketCapTop25_Sample.csv",
        "data/AggregatedMarketCapTop25_Sample.csv", 
        "data/crypto/AggregatedMarketCapTop25_Sample.csv",
        "../AggregatedMarketCapTop25_Sample.csv"
    ]
    
    for path in market_candidates:
        if os.path.exists(path):
            dataset_sources["crypto"] = path
            logger.info(f"✅ Found market data: {path}")
            break
    else:
        logger.error("❌ Market data CSV not found!")
        return None
    
    # Look for sentiment data CSV
    sentiment_candidates = [
        "synthetic_sentiment_dataset_875.csv",
        "data/synthetic_sentiment_dataset_875.csv",
        "data/sentiments/synthetic_sentiment_dataset_875.csv",
        "../synthetic_sentiment_dataset_875.csv"
    ]
    
    for path in sentiment_candidates:
        if os.path.exists(path):
            dataset_sources["sentiment"] = path
            logger.info(f"✅ Found sentiment data: {path}")
            break
    else:
        logger.warning("⚠️ Sentiment data CSV not found - will use defaults")
        dataset_sources["sentiment"] = "data"  # fallback directory
    
    return dataset_sources

async def wait_for_critical_agents_ready(agents, timeout=120):
    """Wait for all agents to complete initialization"""
    logger.info("⏳ Waiting for agents to complete data loading...")
    
    start_time = time.time()
    while time.time() - start_time < timeout:
        ready_count = 0
        status_msgs = []
        
        for agent_name, agent in agents.items():
            try:
                if hasattr(agent, "is_ready") and callable(agent.is_ready):
                    if agent.is_ready():
                        ready_count += 1
                        if hasattr(agent, "total_files_processed"):
                            status_msgs.append(f"{agent_name}: ✅ Ready ({agent.total_files_processed} records)")
                        elif hasattr(agent, "total_sentiment_records"):
                            status_msgs.append(f"{agent_name}: ✅ Ready ({agent.total_sentiment_records} records)")
                        else:
                            status_msgs.append(f"{agent_name}: ✅ Ready")
                    else:
                        status_msgs.append(f"{agent_name}: 🔄 Loading...")
                else:
                    # Fallback for agents without is_ready method
                    if hasattr(agent, "is_loading_complete") and agent.is_loading_complete:
                        ready_count += 1
                        status_msgs.append(f"{agent_name}: ✅ Complete")
                    else:
                        status_msgs.append(f"{agent_name}: 🔄 Loading...")
                        
            except Exception as e:
                status_msgs.append(f"{agent_name}: ❌ Error: {e}")
        
        logger.info(f"Agent status ({ready_count}/{len(agents)} ready):")
        for msg in status_msgs:
            logger.info(f"   {msg}")
        
        if ready_count == len(agents):
            logger.info(f"🎉 All {len(agents)} agents ready in {time.time() - start_time:.1f}s!")
            return True
        
        await asyncio.sleep(3)
    
    logger.warning(f"⚠️ Timeout after {timeout}s - {ready_count}/{len(agents)} agents ready")
    return False

async def setup_direct_data_bridge(market_agent, trading_agent):
    """Setup direct data bridge between MarketDataAgent and TradingAgent"""
    logger.info("🌉 Setting up direct data bridge between agents...")
    
    try:
        # Get all prices from MarketDataAgent
        total_bridged = 0
        
        for symbol in TEST_SYMBOLS:
            try:
                # Direct query to MarketDataAgent
                result = await market_agent.process_query(f"price_query {symbol}")
                
                if "error" not in result and "price" in result:
                    price = float(result["price"])
                    
                    # Direct injection to TradingAgent
                    trading_agent.last_prices[symbol] = price
                    await trading_agent._feed_price_to_policy(symbol, price)
                    
                    total_bridged += 1
                    logger.info(f"   🌉 Bridged {symbol}: ${price}")
                    
            except Exception as e:
                logger.debug(f"   ⚠️ Bridge failed for {symbol}: {e}")
        
        logger.info(f"✅ Data bridge established: {total_bridged} symbols bridged")
        return total_bridged
        
    except Exception as e:
        logger.error(f"❌ Data bridge setup failed: {e}")
        return 0

async def cleanup_agents(agents):
    """Clean shutdown of all agents"""
    logger.info("🧹 Cleaning up agents...")
    
    cleanup_tasks = []
    for agent_name, agent in agents.items():
        try:
            if hasattr(agent, 'stop'):
                cleanup_tasks.append(agent.stop())
        except Exception as e:
            logger.debug(f"Error stopping {agent_name}: {e}")
    
    if cleanup_tasks:
        try:
            await asyncio.wait_for(asyncio.gather(*cleanup_tasks, return_exceptions=True), timeout=10.0)
        except asyncio.TimeoutError:
            logger.debug("Agent cleanup timed out, forcing exit")

async def start_fixed_demo():
    """Start demo with direct data bridge (P2P fallback)"""
    
    dataset_sources = get_dataset_paths()
    if not dataset_sources:
        logger.error("❌ Cannot start demo - missing required datasets")
        return
    
    logger.info("\\n🤖 Creating agents with dataset paths:")
    for name, path in dataset_sources.items():
        logger.info(f"   {name}: {path}")
    
    logger.info(f"\\n🎯 Demo will test {len(MARKET_DATA_SYMBOLS)} symbols for market data")
    logger.info(f"🎯 Demo will test {len(SENTIMENT_SYMBOLS)} symbols for sentiment")
    logger.info(f"🎯 Demo will test {len(TRADING_SYMBOLS)} symbols for trading")
    logger.info("\\n🌉 Using DIRECT DATA BRIDGE (with P2P attempt)")
    
    # Create agents
    market_agent = MarketDataAgent(
        "MarketDataAgent", 8001, [], 
        dataset_sources={"local": dataset_sources["crypto"]}
    )
    
    trading_agent = TradingAgent("TradingAgent", 8002, [])
    risk_agent = RiskAgent("RiskAgent", 8003, [])
    
    sentiment_agent = SentimentAgent(
        "SentimentAgent", 8004, [],
        dataset_sources={"local": dataset_sources["sentiment"]}
    )
    
    agents = {
        "MarketDataAgent": market_agent,
        "TradingAgent": trading_agent, 
        "RiskAgent": risk_agent,
        "SentimentAgent": sentiment_agent,
    }
    
    try:
        logger.info("🚀 Starting DFAM agents...")
        
        # Start all agents concurrently
        start_tasks = [
            market_agent.start(),
            trading_agent.start(), 
            risk_agent.start(),
            sentiment_agent.start(),
        ]
        
        await asyncio.gather(*start_tasks)
        
        # Wait for agents to be ready
        agents_ready = await wait_for_critical_agents_ready(agents, timeout=120)
        
        if not agents_ready:
            logger.warning("⚠️ Not all critical agents ready - continuing anyway")
        
        # Run demonstration with direct data bridge
        await run_demo_phases_with_bridge(market_agent, trading_agent, risk_agent, sentiment_agent)
        
    finally:
        # Always cleanup, even if demo fails
        await cleanup_agents(agents)

async def run_demo_phases_with_bridge(market_agent, trading_agent, risk_agent, sentiment_agent):
    """Run comprehensive demonstration phases with direct data bridge"""
    
    logger.info("\\n🔥 === DFAM DEMONSTRATION WITH DATA BRIDGE ===\\n")
    
    # Try P2P communication first
    logger.info("🌐 Attempting P2P price feeds from MarketDataAgent...")
    await asyncio.sleep(3)  # Give P2P time
    
    p2p_price_count = len(trading_agent.last_prices)
    logger.info(f"📊 P2P Result: {p2p_price_count} prices received via P2P")
    
    if p2p_price_count < 4:  # Need at least 4 for trading simulation
        logger.info("🌉 P2P insufficient - establishing direct data bridge...")
        bridged_count = await setup_direct_data_bridge(market_agent, trading_agent)
        
        final_price_count = len(trading_agent.last_prices)
        logger.info(f"✅ Final price count: {final_price_count} (P2P: {p2p_price_count}, Bridge: {bridged_count})")
        
        if final_price_count >= 4:
            logger.info("🎉 Data bridge successful - trading simulation can proceed!")
        else:
            logger.warning("⚠️ Insufficient prices even with data bridge")
    else:
        logger.info("✅ P2P communication successful - no bridge needed!")

    # Phase 1: Comprehensive Market Data Testing
    logger.info(f"\\n📊 Phase 1: Market Data Queries - Testing {len(MARKET_DATA_SYMBOLS)} Symbols")
    successful_prices = {}
    failed_prices = []
    
    for i, symbol in enumerate(MARKET_DATA_SYMBOLS, 1):
        try:
            result = await market_agent.process_query(f"price_query {symbol}")
            if "error" in result:
                logger.info(f"   [{i:2d}/{len(MARKET_DATA_SYMBOLS)}] ⚠️ {symbol}: {result['error']}")
                failed_prices.append(symbol)
            else:
                price = result.get('price', 'N/A')
                source = result.get('source', 'unknown')
                successful_prices[symbol] = price
                logger.info(f"   [{i:2d}/{len(MARKET_DATA_SYMBOLS)}] ✅ {symbol}: ${price} (source: {source})")
        except Exception as e:
            logger.info(f"   [{i:2d}/{len(MARKET_DATA_SYMBOLS)}] ❌ {symbol}: Error - {e}")
            failed_prices.append(symbol)
        await asyncio.sleep(0.1)
    
    logger.info(f"\\n📈 Market Data Summary: {len(successful_prices)} successful, {len(failed_prices)} failed")
    if successful_prices:
        logger.info("   Top 5 prices retrieved:")
        for symbol, price in list(successful_prices.items())[:5]:
            logger.info(f"     {symbol}: ${price}")
    
    # Phase 2: Sentiment Analysis for Multiple Symbols
    logger.info(f"\\n💭 Phase 2: Sentiment Analysis - Testing {len(SENTIMENT_SYMBOLS)} Symbols")
    sentiment_results = {}
    
    for i, symbol in enumerate(SENTIMENT_SYMBOLS, 1):
        try:
            result = await sentiment_agent.process_query(f"sentiment {symbol}")
            if "error" in result:
                logger.warning(f"   [{i:2d}/{len(SENTIMENT_SYMBOLS)}] ⚠️ {symbol}: {result['error']}")
            else:
                score = result.get("sentiment_score", 0)
                confidence = result.get("confidence", 0)
                sentiment_results[symbol] = {"score": score, "confidence": confidence}
                
                # Color coding for sentiment
                if score > 0.1:
                    sentiment_emoji = "🟢"  # Positive
                elif score < -0.1:
                    sentiment_emoji = "🔴"  # Negative
                else:
                    sentiment_emoji = "🟡"  # Neutral
                    
                logger.info(f"   [{i:2d}/{len(SENTIMENT_SYMBOLS)}] ✅ {symbol}: {sentiment_emoji} score={score:.3f}, confidence={confidence:.3f}")
        except Exception as e:
            logger.error(f"   [{i:2d}/{len(SENTIMENT_SYMBOLS)}] ❌ {symbol}: Error - {e}")
        await asyncio.sleep(0.3)
    
    # Sentiment Summary
    if sentiment_results:
        avg_sentiment = sum(r["score"] for r in sentiment_results.values()) / len(sentiment_results)
        positive_count = sum(1 for r in sentiment_results.values() if r["score"] > 0.1)
        negative_count = sum(1 for r in sentiment_results.values() if r["score"] < -0.1)
        logger.info(f"\\n💭 Sentiment Summary: Avg={avg_sentiment:.3f}, Positive={positive_count}, Negative={negative_count}")
    
    # Phase 3: Trading Simulation with Data Bridge
    logger.info(f"\\n💰 Phase 3: Data Bridge Trading Simulation - Testing {len(TRADING_SYMBOLS)} Symbols")
    
    # Final check for prices
    final_price_count = len(trading_agent.last_prices)
    logger.info(f"🔗 TradingAgent cache before trading: {final_price_count} symbols available")
    
    if final_price_count > 0:
        available_symbols = list(trading_agent.last_prices.keys())
        logger.info(f"   Available symbols: {available_symbols[:10]}...")  # Show first 10
    
    trading_results = {}
    
    for i, symbol in enumerate(TRADING_SYMBOLS, 1):
        query = f"trade {symbol}"
        try:
            result = await trading_agent.process_query(query)
            if "error" in result:
                logger.warning(f"   [{i:2d}/{len(TRADING_SYMBOLS)}] ⚠️ {query}: {result['error']}")
                if "price unavailable" in result.get("error", ""):
                    logger.info(f"      💡 Even data bridge couldn't provide price for {symbol}")
            else:
                signal = result.get("signal", "HOLD")
                action = result.get("action_code", 0)
                confidence = result.get("consensus", {}).get("confidence", 0)
                executed = result.get("trade_executed", False)
                price = result.get("price", 0)
                
                trading_results[symbol] = {
                    "signal": signal,
                    "action": action,
                    "executed": executed,
                    "confidence": confidence,
                    "price": price
                }
                
                # Signal emoji
                signal_emoji = {"BUY": "🟢", "SELL": "🔴", "HOLD": "🟡"}.get(signal, "⚪")
                exec_status = "✅" if executed else "⏸️"
                
                logger.info(f"   [{i:2d}/{len(TRADING_SYMBOLS)}] {exec_status} {query}: {signal_emoji} {signal} @${price} (action={action}, executed={executed}, confidence={confidence:.3f})")
        except Exception as e:
            logger.error(f"   [{i:2d}/{len(TRADING_SYMBOLS)}] ❌ {query}: Error - {e}")
        await asyncio.sleep(1.0)
    
    # Trading Summary
    if trading_results:
        buy_count = sum(1 for r in trading_results.values() if r["signal"] == "BUY")
        sell_count = sum(1 for r in trading_results.values() if r["signal"] == "SELL")
        hold_count = sum(1 for r in trading_results.values() if r["signal"] == "HOLD")
        executed_count = sum(1 for r in trading_results.values() if r["executed"])
        
        logger.info(f"\\n💰 Trading Summary: BUY={buy_count}, SELL={sell_count}, HOLD={hold_count}, Executed={executed_count}")
        
        if executed_count > 0:
            logger.info("   📈 Executed trades:")
            for symbol, result in trading_results.items():
                if result["executed"]:
                    logger.info(f"     {symbol}: {result['signal']} @${result['price']}")
    
    # Phase 4: Risk Assessment
    logger.info("\\n⚠️ Phase 4: Risk Assessment")
    try:
        result = await risk_agent.process_query("risk_query portfolio")
        if "error" in result:
            logger.warning(f"   ⚠️ Risk query: {result['error']}")
        else:
            metrics = result.get("portfolio_metrics", {})
            alerts = result.get("risk_alerts", [])
            exposure = metrics.get('total_exposure', 0)
            
            risk_emoji = "🔴" if exposure > 0.7 else "🟡" if exposure > 0.3 else "🟢"
            logger.info(f"   ✅ Risk metrics: {risk_emoji} exposure={exposure:.3f}")
            logger.info(f"   ✅ Active alerts: {len(alerts)}")
    except Exception as e:
        logger.error(f"   ❌ Risk assessment: Error - {e}")
    
    # Final Summary
    logger.info("\\n🎯 === DATA BRIDGE DFAM DEMO SUMMARY ===")
    logger.info(f"📊 Market Data: {len(successful_prices)}/{len(MARKET_DATA_SYMBOLS)} symbols successful")
    logger.info(f"💭 Sentiment: {len(sentiment_results)}/{len(SENTIMENT_SYMBOLS)} symbols analyzed")
    logger.info(f"💰 Trading: {len(trading_results)}/{len(TRADING_SYMBOLS)} symbols processed")
    logger.info(f"🌉 Data Bridge: {final_price_count} symbols available for trading")
    
    if final_price_count >= len(TRADING_SYMBOLS):
        logger.info("🎉 DFAM system fully operational with data bridge!")
    else:
        logger.info("⚠️ DFAM system needs further optimization")

if __name__ == "__main__":
    try:
        asyncio.run(start_fixed_demo())
    except KeyboardInterrupt:
        logger.info("\\n👋 Demo interrupted by user")
    except Exception as e:
        logger.error(f"\\n❌ Demo failed: {e}")
        raise
    finally:
        # Force cleanup any remaining threads
        import threading
        logger.info(f"Active threads at exit: {threading.active_count()}")
