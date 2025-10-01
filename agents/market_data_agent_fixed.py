# agents/market_data_agent_fixed.py

import asyncio
import time
import pandas as pd
import numpy as np
from typing import Dict, Any
from loguru import logger
from agents.autonomous_base_agent import AutonomousBaseAgent


class MarketDataAgent(AutonomousBaseAgent):
    """
    MarketDataAgent with proper P2P broadcasting for TradingAgent communication
    """

    def __init__(self, agent_id: str, listen_port: int, peer_urls: list, dataset_sources: dict):
        capabilities = ["market_data", "price_feed", "price_query"]
        super().__init__(agent_id, listen_port, peer_urls, capabilities)
        
        self.dataset_sources = dataset_sources or {}
        self.live_prices: Dict[str, float] = {}
        self.price_history: Dict[str, list] = {}
        self.is_loading_complete = False
        self.total_files_processed = 0
        self._feed_task = None

    async def start(self):
        """Start the agent and begin dataset loading"""
        await super().start()
        
        # Wait a moment for P2P network to stabilize
        await asyncio.sleep(1)
        
        # Start dataset feeding as a background task
        self._feed_task = asyncio.create_task(self._start_dataset_feeds())
        
        logger.info(f"{self.agent_id}: MarketDataAgent started and dataset loading initiated")

    async def _start_dataset_feeds(self):
        """Load CSV data and broadcast price updates with proper messaging"""
        try:
            csv_path = self.dataset_sources.get("local")
            if not csv_path:
                logger.error(f"{self.agent_id}: No CSV dataset path provided")
                return

            logger.info(f"{self.agent_id}: Loading market data from {csv_path}")
            
            # Read CSV with proper handling
            df = pd.read_csv(csv_path)
            logger.info(f"{self.agent_id}: Loaded CSV with {len(df)} rows and {len(df.columns)} columns")
            
            # Extract symbol columns (exclude 'date' column)
            symbol_columns = [col for col in df.columns if col != 'date']
            logger.info(f"{self.agent_id}: Found {len(symbol_columns)} symbols: {symbol_columns[:5]}...")
            
            # Process each row (date) and broadcast prices
            for idx, row in df.iterrows():
                date_str = row.get('date', f'row_{idx}')
                
                # Process each symbol in this row
                for symbol in symbol_columns:
                    try:
                        price = float(row[symbol])
                        
                        # Skip invalid prices
                        if pd.isna(price) or price <= 0:
                            continue
                            
                        # Store latest price
                        self.live_prices[symbol] = price
                        
                        # Store in price history
                        if symbol not in self.price_history:
                            self.price_history[symbol] = []
                        self.price_history[symbol].append({
                            'date': date_str,
                            'price': price,
                            'timestamp': time.time()
                        })
                        
                        # Keep only last 100 entries per symbol
                        if len(self.price_history[symbol]) > 100:
                            self.price_history[symbol] = self.price_history[symbol][-100:]
                        
                        # Broadcast price update with PROPER P2P messaging
                        await self._broadcast_price_update_p2p(symbol, price, date_str)
                        
                    except (ValueError, TypeError) as e:
                        # Skip invalid price data
                        continue
                
                # Small delay to simulate live feed pacing
                await asyncio.sleep(0.001)  # Very fast processing
                
                # Progress logging every 100 rows
                if (idx + 1) % 100 == 0:
                    logger.info(f"{self.agent_id}: Processed {idx + 1}/{len(df)} price records")

            self.total_files_processed = len(df)
            self.is_loading_complete = True
            
            logger.info(f"{self.agent_id}: Dataset loading completed!")
            logger.info(f"  - Total records processed: {len(df)}")
            logger.info(f"  - Symbols with prices: {len(self.live_prices)}")
            logger.info(f"  - Broadcasting prices to P2P network...")
            
        except Exception as e:
            logger.error(f"{self.agent_id}: Error loading dataset: {e}")
            self.is_loading_complete = False

    async def _broadcast_price_update_p2p(self, symbol: str, price: float, date_str: str):
        """Broadcast price update using BOTH P2P and Gossip networks"""
        try:
            # Create the price update message in the correct format
            price_fact = {
                "type": "fact",
                "sender": self.agent_id,
                "agent_id": self.agent_id,
                "query": f"price_update {symbol}",
                "result": {
                    "symbol": symbol,
                    "price": float(price),
                    "date": date_str,
                    "timestamp": time.time(),
                    "source": "csv_dataset"
                },
                "timestamp": time.time(),
                "performative": "INFORM"
            }
            
            # Broadcast via P2P network to all connected agents
            if hasattr(self.p2p, 'broadcast') and callable(self.p2p.broadcast):
                await self.p2p.broadcast(price_fact)
            
            # Also add to gossip knowledge for TradingAgent to find
            if hasattr(self.gossip, 'receive_gossip') and callable(self.gossip.receive_gossip):
                await self.gossip.receive_gossip(price_fact)
            
        except Exception as e:
            logger.debug(f"{self.agent_id}: Error broadcasting price for {symbol}: {e}")

    def is_ready(self) -> bool:
        """Check if MarketDataAgent is ready for queries"""
        has_prices = len(self.live_prices) > 0
        is_complete = self.is_loading_complete
        return is_complete and has_prices

    async def process_query(self, query: str) -> Dict[str, Any]:
        """
        Process price queries for specific symbols.
        Query format: 'price_query SYMBOL'
        """
        try:
            tokens = query.strip().split()
            if len(tokens) < 2 or tokens[0] != "price_query":
                return {"error": "invalid query format, expected: price_query SYMBOL"}
            
            symbol = tokens[1].upper()
            
            # Check if we have this symbol
            if symbol not in self.live_prices:
                available = list(self.live_prices.keys())[:5]  # Show first 5
                return {
                    "error": f"price unavailable for {symbol}",
                    "available_symbols": available
                }
            
            price = self.live_prices[symbol]
            
            # Get recent history if available
            history = []
            if symbol in self.price_history:
                history = self.price_history[symbol][-5:]  # Last 5 entries
            
            return {
                "symbol": symbol,
                "price": float(price),
                "source": "live_cache",
                "history": history,
                "timestamp": time.time()
            }
            
        except Exception as e:
            logger.error(f"{self.agent_id}: Error processing query '{query}': {e}")
            return {"error": f"query processing error: {str(e)}"}

    async def get_price(self, symbol: str) -> float:
        """Direct price lookup method"""
        return self.live_prices.get(symbol.upper(), None)

    async def stop(self):
        """Clean shutdown"""
        if self._feed_task and not self._feed_task.done():
            self._feed_task.cancel()
            try:
                await self._feed_task
            except asyncio.CancelledError:
                pass
        await super().stop()
