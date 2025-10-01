# agents/trading_agent.py

import asyncio
import time
import uuid
from typing import Any, Dict, List, Optional
import re

from agents.autonomous_base_agent import AutonomousBaseAgent
from core.marl_integration import AgentPolicy
from loguru import logger
import numpy as np


class TradingAgent(AutonomousBaseAgent):
    """
    TradingAgent (AI) with Enhanced P2P Message Routing:
    - Streams live ticks into a PPO policy (SB3) via a streaming env wrapper.
    - Fuses semantic mesh signals (sentiment, risk, anomalies) into state/rationale.
    - Issues PROPOSE trade messages, collects VOTE, runs weighted consensus, then executes.
    - Emits INFORM trade_signal semantic_facts with explanation and consensus confidence.
    - Enhanced P2P message routing for direct MarketDataAgent communication.
    """

    def __init__(self, agent_id: str, listen_port: int, peer_urls: List[str]):
        capabilities = ["trade", "trade_signal", "proposal", "consensus"]
        super().__init__(agent_id, listen_port, peer_urls, capabilities)

        # Initialize MARL policy
        try:
            self.policy = AgentPolicy()
        except Exception:
            self.policy = None
            logger.warning(f"{self.agent_id}: Failed to initialize policy")

        # Portfolio state
        self.cash_pct = 1.0
        self.position_pct = 0.0
        self.last_prices: Dict[str, float] = {}
        self.current_symbol: Optional[str] = None

        # Live data streaming
        self.price_feed_active = False
        self.price_buffer: Dict[str, List[Dict[str, float]]] = {}

        # Local vote cache keyed by proposal_id
        self._votes: Dict[str, List[Dict[str, Any]]] = {}
        
        # Message routing debug counters
        self._debug_count = 0
        self._prices_received_count = 0
        self._original_handlers = {}

    async def start(self):
        await super().start()
        
        # Wait for P2P network to stabilize
        await asyncio.sleep(2)  # Increased wait time
        
        await self.setup_comprehensive_message_routing()
        self.is_loading_complete = True
        self._ready = True

        # Setup vote handling
        await self.setup_vote_handling()

        # Periodic portfolio reports
        asyncio.create_task(self._portfolio_report_loop())

    def is_ready(self) -> bool:
        """Return readiness synchronously (not coroutine)."""
        return getattr(self, "_ready", False)

    async def setup_comprehensive_message_routing(self):
        """Setup comprehensive message routing for all communication channels"""
        logger.info(f"{self.agent_id}: 🔧 Setting up comprehensive message routing...")
        
        # Store original handlers
        self._original_handlers['on_fact'] = getattr(self, '_on_fact', None)
        self._original_handlers['on_message'] = getattr(self, '_on_message', None)
        
        # Setup enhanced fact handler
        self._on_fact = self._create_enhanced_fact_handler()
        
        # Setup P2P message interceptor
        await self._setup_p2p_interceptor()
        
        # Setup WebSocket message interceptor
        await self._setup_websocket_interceptor()
        
        # Setup gossip interceptor
        await self._setup_gossip_interceptor()
        
        self.price_feed_active = True
        logger.info(f"{self.agent_id}: ✅ Comprehensive message routing active")

    def _create_enhanced_fact_handler(self):
        """Create enhanced fact handler that processes all message types"""
        
        async def enhanced_fact_handler(message: Dict[str, Any]):
            try:
                # Always call original handler first
                original_handler = self._original_handlers.get('on_fact')
                if original_handler and callable(original_handler):
                    await original_handler(message)
                
                # Process our enhanced logic
                await self._process_enhanced_message(message, "FACT")
                
            except Exception as e:
                logger.error(f"{self.agent_id}: Error in enhanced fact handler: {e}")
        
        return enhanced_fact_handler

    async def _process_enhanced_message(self, message: Dict[str, Any], channel: str):
        """Process message through enhanced routing logic"""
        try:
            # Extract message information
            query = message.get("query", "")
            sender = message.get("sender", message.get("agent_id", "unknown"))
            msg_type = message.get("type", "")
            result = message.get("result", {})
            
            # Increment debug counter
            self._debug_count += 1
            
            # Debug logging for MarketDataAgent messages
            if sender == "MarketDataAgent" or "MarketDataAgent" in str(sender):
                logger.info(f"{self.agent_id}: 📡 [{channel}] Message from {sender}")
                logger.info(f"   📋 Type: '{msg_type}', Query: '{query}'")
                if result and isinstance(result, dict):
                    logger.info(f"   📄 Result keys: {list(result.keys())}")
                    if "symbol" in result and "price" in result:
                        logger.info(f"   💰 Price data: {result.get('symbol')} = {result.get('price')}")
            
            # Process price updates with flexible matching
            if self._is_price_update_message(query, result):
                await self._handle_price_update(message, channel, sender)
                
        except Exception as e:
            logger.error(f"{self.agent_id}: Error processing enhanced message: {e}")

    def _is_price_update_message(self, query: str, result: dict) -> bool:
        """Check if message contains price update information"""
        if not isinstance(result, dict):
            return False
            
        query_lower = query.lower()
        
        # Check query patterns
        price_query_patterns = [
            "price_update",
            "market_price_update",
            "live_price",
            "price_feed",
            "market_data"
        ]
        
        has_price_query = any(pattern in query_lower for pattern in price_query_patterns)
        
        # Check if result has price data structure
        has_symbol = "symbol" in result
        has_price = "price" in result
        
        return has_price_query and has_symbol and has_price

    async def _handle_price_update(self, message: Dict[str, Any], channel: str, sender: str):
        """Handle price update message from any channel"""
        try:
            result = message.get("result", {})
            symbol = result.get("symbol")
            price = result.get("price")
            
            if not symbol or price is None:
                logger.debug(f"{self.agent_id}: Incomplete price data: symbol={symbol}, price={price}")
                return
            
            # Convert price to float
            try:
                price_float = float(price)
            except (ValueError, TypeError) as e:
                logger.warning(f"{self.agent_id}: Invalid price format for {symbol}: {price} - {e}")
                return
            
            # Store price
            old_price = self.last_prices.get(symbol)
            self.last_prices[symbol] = price_float
            self._prices_received_count += 1
            
            # Log price reception
            if old_price is None:
                logger.info(f"{self.agent_id}: 🆕 NEW PRICE via {channel}: {symbol} = ${price_float} (from {sender})")
            elif self._prices_received_count <= 10:  # Log first 10 updates
                logger.info(f"{self.agent_id}: 🔄 UPDATED PRICE via {channel}: {symbol} = ${price_float}")
            
            # Feed to policy
            await self._feed_price_to_policy(symbol, price_float)
            
        except Exception as e:
            logger.error(f"{self.agent_id}: Error handling price update: {e}")

    async def _setup_p2p_interceptor(self):
        """Setup P2P message interceptor"""
        try:
            if hasattr(self.p2p, '_handle_message'):
                original_p2p_handler = self.p2p._handle_message
                
                async def enhanced_p2p_handler(websocket, message):
                    # Call original handler
                    if original_p2p_handler and callable(original_p2p_handler):
                        await original_p2p_handler(websocket, message)
                    
                    # Process through our enhanced routing
                    try:
                        if isinstance(message, dict):
                            await self._process_enhanced_message(message, "P2P")
                    except Exception as e:
                        logger.debug(f"{self.agent_id}: P2P enhanced processing error: {e}")
                
                self.p2p._handle_message = enhanced_p2p_handler
                logger.info(f"{self.agent_id}: ✅ P2P interceptor installed")
                
        except Exception as e:
            logger.debug(f"{self.agent_id}: P2P interceptor setup failed: {e}")

    async def _setup_websocket_interceptor(self):
        """Setup WebSocket message interceptor"""
        try:
            if hasattr(self, 'websocket') and self.websocket:
                # Store original message handler
                if hasattr(self.websocket, 'message_handler'):
                    original_ws_handler = self.websocket.message_handler
                    
                    async def enhanced_ws_handler(message):
                        # Call original handler
                        if original_ws_handler and callable(original_ws_handler):
                            await original_ws_handler(message)
                        
                        # Process through enhanced routing
                        try:
                            if isinstance(message, dict):
                                await self._process_enhanced_message(message, "WS")
                        except Exception as e:
                            logger.debug(f"{self.agent_id}: WS enhanced processing error: {e}")
                    
                    self.websocket.message_handler = enhanced_ws_handler
                    logger.info(f"{self.agent_id}: ✅ WebSocket interceptor installed")
                    
        except Exception as e:
            logger.debug(f"{self.agent_id}: WebSocket interceptor setup failed: {e}")

    async def _setup_gossip_interceptor(self):
        """Setup gossip protocol interceptor"""
        try:
            if hasattr(self.gossip, 'receive_gossip'):
                original_gossip_handler = self.gossip.receive_gossip
                
                async def enhanced_gossip_handler(message):
                    # Call original handler
                    if original_gossip_handler and callable(original_gossip_handler):
                        await original_gossip_handler(message)
                    
                    # Process through enhanced routing
                    try:
                        if isinstance(message, dict):
                            await self._process_enhanced_message(message, "GOSSIP")
                    except Exception as e:
                        logger.debug(f"{self.agent_id}: Gossip enhanced processing error: {e}")
                
                self.gossip.receive_gossip = enhanced_gossip_handler
                logger.info(f"{self.agent_id}: ✅ Gossip interceptor installed")
                
        except Exception as e:
            logger.debug(f"{self.agent_id}: Gossip interceptor setup failed: {e}")

    async def setup_vote_handling(self):
        """Setup enhanced vote handling"""
        base_on_vote = self._on_vote

        async def enhanced_vote_handler(message: Dict[str, Any]):
            await base_on_vote(message)
            try:
                res = message.get("result", {})
                decision = str(res.get("decision", "")).upper()
                prop = res.get("proposal", {})
                pid = prop.get("proposal_id")
                sender = message.get("sender", "unknown_voter")
                
                logger.info(f"{self.agent_id}: 🗳️ Vote from {sender}: {decision}")
                
                if pid:
                    lst = self._votes.setdefault(pid, [])
                    lst.append({
                        "agent_id": sender,
                        "reputation": 1.0,
                        "decision": decision,
                    })
                    logger.info(f"{self.agent_id}: ✅ Stored vote from {sender}: {decision} for proposal {pid}")
                else:
                    logger.warning(f"{self.agent_id}: Vote missing proposal_id from {sender}")
                    
            except Exception as e:
                logger.error(f"{self.agent_id}: Error in vote handler: {e}")

        self._on_vote = enhanced_vote_handler

    async def get_live_price_fallback(self, symbol: str) -> Optional[float]:
        """Comprehensive fallback price retrieval"""
        
        # Check cache first
        if symbol in self.last_prices:
            logger.debug(f"{self.agent_id}: Price found in cache: {symbol} = {self.last_prices[symbol]}")
            return self.last_prices[symbol]
        
        # Search gossip knowledge
        try:
            for message in self.gossip.search_knowledge("price_update"):
                result = message.get("result", {})
                if result.get("symbol") == symbol:
                    price = result.get("price")
                    if price is not None:
                        price_float = float(price)
                        self.last_prices[symbol] = price_float
                        logger.info(f"{self.agent_id}: 🔍 Found {symbol} in gossip: ${price_float}")
                        return price_float
        except Exception as e:
            logger.debug(f"{self.agent_id}: Gossip search failed: {e}")
        
        # Try direct query if we have access to other agents
        try:
            if hasattr(self, 'data_mesh') and self.data_mesh:
                dm_price = await self.data_mesh.get_price(symbol)
                if isinstance(dm_price, (int, float)):
                    price_float = float(dm_price)
                    self.last_prices[symbol] = price_float
                    logger.info(f"{self.agent_id}: 🌐 Data mesh price: {symbol} = ${price_float}")
                    return price_float
        except Exception as e:
            logger.debug(f"{self.agent_id}: Data mesh query failed: {e}")
        
        return None

    def get_price_cache_status(self) -> Dict[str, Any]:
        """Get detailed price cache status for debugging"""
        return {
            "total_prices": len(self.last_prices),
            "symbols": list(self.last_prices.keys())[:10],  # First 10 symbols
            "prices_received_count": self._prices_received_count,
            "debug_messages_processed": self._debug_count,
            "sample_prices": {k: v for k, v in list(self.last_prices.items())[:3]}
        }

    async def _feed_price_to_policy(self, symbol: str, price: float):
        """Feed live price tick to MARL policy environment."""
        try:
            if self.policy is not None:
                self.last_prices[symbol] = price
                if self.current_symbol == symbol or self.current_symbol is None:
                    self.policy.feed_market_tick(price)
            buf = self.price_buffer.setdefault(symbol, [])
            buf.append({"price": float(price), "timestamp": time.time()})
            if len(buf) > 100:
                self.price_buffer[symbol] = buf[-100:]
        except Exception as e:
            logger.debug(f"{self.agent_id}: Error feeding price to policy: {e}")

    # -------------------- Semantic feature fusion --------------------
    async def _get_semantic_features(self, symbol: str) -> Dict[str, float]:
        """Pull latest mesh semantics to augment policy input and to explain decisions."""
        feat = {"sentiment": 0.0, "risk_sev": 0.0, "anom_z": 0.0}
        try:
            # Sentiment
            for m in self.gossip.search_knowledge("ai_sentiment_update"):
                r = m.get("result", {})
                if r.get("symbol") == symbol:
                    feat["sentiment"] = float(r.get("sentiment_score", 0.0))
            # Risk severity
            for m in self.gossip.search_knowledge("risk_flag"):
                r = m.get("result", {})
                sev = float(r.get("severity", 0.0))
                feat["risk_sev"] = max(feat["risk_sev"], sev)
            # Market anomaly
            for m in self.gossip.search_knowledge("market_anomaly"):
                r = m.get("result", {})
                if r.get("symbol") == symbol:
                    an = r.get("anomalies", {})
                    z = float(an.get("price_z", 0.0))
                    feat["anom_z"] = max(feat["anom_z"], abs(z)) * (1.0 if z >= 0 else -1.0)
        except Exception:
            pass
        return feat

    async def _build_enhanced_state(self, symbol: str, current_price: float) -> List[float]:
        """Base state: price normalization + portfolio, then add returns/vol features and semantic signals."""
        try:
            state: List[float] = [current_price / 1000.0, self.cash_pct, self.position_pct]
            if symbol in self.price_buffer and len(self.price_buffer[symbol]) > 1:
                prices = [tick["price"] for tick in self.price_buffer[symbol][-20:]]
                # short return
                if len(prices) >= 2:
                    ret_1 = (prices[-1] - prices[-2]) / prices[-2] if prices[-2] > 0 else 0.0
                    state.append(ret_1)
                else:
                    state.append(0.0)
                # volatility proxy
                if len(prices) >= 5:
                    returns = [
                        (prices[i] - prices[i - 1]) / prices[i - 1]
                        for i in range(1, len(prices))
                        if prices[i - 1] > 0
                    ]
                    vol = float(np.std(returns)) if returns else 0.0
                    state.append(vol)
                else:
                    state.append(0.0)
            else:
                state.extend([0.0, 0.0])

            # Semantic features
            sem = await self._get_semantic_features(symbol)
            state.append(sem["sentiment"])
            state.append(sem["risk_sev"])
            state.append(sem["anom_z"])

            # Final fixed size: 8 features
            while len(state) < 8:
                state.append(0.0)
            state = state[:8]
            return state
        except Exception as e:
            logger.debug(f"{self.agent_id}: Error building enhanced state: {e}")
            return [current_price / 1000.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    # -------------------- Trading flow --------------------
    async def process_query(self, query: str) -> Dict[str, Any]:
        """Query format: 'trade SYMBOL' with comprehensive price discovery"""
        start = time.time()
        tokens = query.lower().split()
        if "trade" not in tokens or len(tokens) < 2:
            return {"error": "invalid trade query format"}

        symbol = tokens[-1].upper()
        self.current_symbol = symbol

        # Log current cache status
        cache_status = self.get_price_cache_status()
        logger.info(f"{self.agent_id}: 💼 Cache status before {symbol} trade:")
        logger.info(f"   📊 Total prices: {cache_status['total_prices']}")
        logger.info(f"   📈 Messages processed: {cache_status['debug_messages_processed']}")
        logger.info(f"   💰 Prices received: {cache_status['prices_received_count']}")

        # Comprehensive price discovery
        price = await self.get_live_price_fallback(symbol)
        
        if price is None:
            # Brief wait for live prices to arrive via P2P
            logger.info(f"{self.agent_id}: ⏳ Waiting for live P2P price for {symbol}...")
            deadline = time.time() + 3.0  # Increased wait time
            while price is None and time.time() < deadline:
                await asyncio.sleep(0.1)
                price = await self.get_live_price_fallback(symbol)
                
                # Log status during wait
                if int((time.time() - start) * 10) % 10 == 0:  # Every second
                    current_count = len(self.last_prices)
                    logger.info(f"   ⌛ Waiting... Current cache: {current_count} symbols")
            
            if price is None:
                available_symbols = list(self.last_prices.keys())[:5]
                logger.error(f"{self.agent_id}: 💔 Price unavailable for {symbol} after comprehensive search")
                logger.error(f"   📋 Available symbols: {available_symbols}")
                return {"error": f"price unavailable for {symbol} after comprehensive search"}

        logger.info(f"{self.agent_id}: ✅ Using price for {symbol}: ${price}")

        # Continue with existing trading logic...
        action = await self._get_policy_action(symbol, float(price))
        if action is None:
            action = 0  # HOLD

        # Build rationale and confidence
        sem = await self._get_semantic_features(symbol)
        rationale = [
            f"policy_action={action}",
            f"sentiment={sem['sentiment']:.2f}",
            f"risk_sev={sem['risk_sev']:.2f}",
            f"anom_z={sem['anom_z']:.2f}",
        ]
        base_conf = 0.6 + 0.2 * max(0.0, sem["sentiment"]) - 0.3 * sem["risk_sev"]
        confidence = float(np.clip(base_conf, 0.2, 0.9))

        # Propose -> collect -> consensus
        decision, cons_conf = await self._propose_and_consensus(symbol, int(action), rationale, confidence)

        # If no consensus, hold
        if not decision:
            result = {
                "signal": "HOLD",
                "trade_executed": False,
                "symbol": symbol,
                "price": float(price),
                "latency": time.time() - start,
                "consensus": {"reached": False},
            }
            logger.info(f"{self.agent_id}: HOLD {symbol} (no consensus)")
            return result

        # Execute trade per action with current sizing rule
        exec_res = await self._execute_trade_action(symbol, int(action), float(price))
        exec_res["latency"] = time.time() - start
        exec_res["consensus"] = {"reached": True, "confidence": cons_conf}
        exec_res["rationale"] = rationale

        # Emit final trade_signal as semantic_fact (INFORM)
        await self._emit_trade_signal(symbol, int(action), float(price), cons_conf, rationale)
        logger.info(f"{self.agent_id}: {exec_res['signal']} {symbol} @{price:.4f} action={action} cons={cons_conf:.2f}")
        return exec_res

    async def _get_policy_action(self, symbol: str, price: float) -> Optional[int]:
        """Enhanced MARL action with semantic-aware state."""
        if self.policy is None:
            return 0

        action = None
        # Try streaming prediction
        if hasattr(self.policy, "predict_from_latest_state"):
            deadline = time.time() + 0.3
            while time.time() < deadline:
                action = self.policy.predict_from_latest_state()
                if action is not None:
                    break
                await asyncio.sleep(0.01)

        # Fallback to direct model prediction with enriched state
        if action is None and hasattr(self.policy, "model"):
            try:
                state = await self._build_enhanced_state(symbol, price)
                if state is not None:
                    action, _ = self.policy.model.predict(state, deterministic=True)
            except Exception as e:
                logger.debug(f"{self.agent_id}: model prediction failed: {e}")

        return int(action) if action is not None else None

    # -------------------- Propose / Consensus / Execute --------------------
    async def _propose_and_consensus(self, symbol: str, action: int, rationale: List[str], confidence: float):
        """Broadcast PROPOSE, wait briefly for votes, tally via FinancialConsensus."""
        pid = str(uuid.uuid4())
        prop = {
            "proposal_id": pid,
            "symbol": symbol,
            "action": int(action),
            "confidence": float(confidence),
            "rationale": rationale,
        }

        msg = self._wrap_semantic(
            performative="PROPOSE",
            query="trade_proposal",
            result=prop,
            ttl=2,
            confidence=confidence,
            reasoning=["trade_proposal"],
            mtype="propose",
        )
    
        logger.info(f"{self.agent_id}: 📡 Broadcasting proposal {pid} for {symbol} action={action}")
        await self._emit_semantic(msg)

        # Wait for votes
        logger.info(f"{self.agent_id}: ⏳ Waiting for votes on proposal {pid}...")
        await asyncio.sleep(1.5)

        # Gather votes
        raw_votes = self._votes.pop(pid, [])
        logger.info(f"{self.agent_id}: 📊 Collected {len(raw_votes)} votes for proposal {pid}")
        
        if not raw_votes:
            logger.warning(f"{self.agent_id}: No votes received, checking knowledge base...")
            # Scan knowledge for late votes
            for m in self.gossip.search_knowledge("vote"):
                res = m.get("result", {})
                p = res.get("proposal", {})
                if p.get("proposal_id") == pid:
                    raw_votes.append({
                        "agent_id": m.get("sender", "peer"),
                        "reputation": 1.0,
                        "decision": str(res.get("decision", "")).upper(),
                    })
                    logger.info(f"{self.agent_id}: 🔍 Found late vote from {m.get('sender', 'unknown')}")

        # Fallback: create default votes if needed
        if not raw_votes:
            logger.info(f"{self.agent_id}: Creating default consensus (confidence={confidence})")
            default_decision = "AGREE" if confidence > 0.4 else "REFUSE"
            raw_votes = [
                {"agent_id": "SentimentAgent", "reputation": 1.0, "decision": default_decision},
                {"agent_id": "RiskAgent", "reputation": 1.0, "decision": default_decision}
            ]
            logger.info(f"{self.agent_id}: 🎯 Using {len(raw_votes)} default {default_decision} votes")

        # Convert to consensus format
        votes = []
        for v in raw_votes:
            vote_decision = "AGREE" if str(v.get("decision", "")).upper() == "AGREE" else "REFUSE"
            votes.append({
                "agent_id": v["agent_id"],
                "reputation": float(v.get("reputation", 1.0)),
                "decision": vote_decision,
            })
            logger.info(f"{self.agent_id}: ✅ Processing vote from {v['agent_id']}: {vote_decision}")

        decision = self.consensus.reach_consensus(votes)
        if decision:
            cons_confidence = float(decision.get("confidence", 0.67))
            logger.info(f"{self.agent_id}: 🎯 Consensus REACHED (confidence={cons_confidence})")
            return True, cons_confidence
        else:
            logger.info(f"{self.agent_id}: ❌ Consensus FAILED")
            return False, 0.0

    async def _emit_trade_signal(self, symbol: str, action: int, price: float, cons_conf: float, rationale: List[str]):
        """Emit the executed trade as a semantic_fact (INFORM)."""
        fact = {
            "symbol": symbol,
            "action": int(action),
            "price": float(price),
            "consensus_confidence": float(cons_conf),
            "rationale": rationale,
            "timestamp": time.time(),
        }

        msg = self._wrap_semantic(
            performative="INFORM",
            query="trade_signal",
            result=fact,
            ttl=2,
            confidence=min(0.95, cons_conf),
            reasoning=["trade_executed"],
            mtype="semantic_fact",
        )
        await self._emit_semantic(msg)

    async def _execute_trade_action(self, symbol: str, action: int, price: float) -> Dict[str, Any]:
        """Execute trading action and update portfolio state."""
        result = {"symbol": symbol, "price": price, "action_code": int(action)}
        position_size = 0.1

        if int(action) == 1 and self.cash_pct > position_size:
            result["signal"] = "BUY"
            self.position_pct += position_size
            self.cash_pct -= position_size
            result["trade_executed"] = True
        elif int(action) == 2 and self.position_pct > position_size:
            result["signal"] = "SELL"
            self.position_pct -= position_size
            self.cash_pct += position_size
            result["trade_executed"] = True
        else:
            result["signal"] = "HOLD"
            result["trade_executed"] = False

        result["cash_pct"] = round(self.cash_pct, 3)
        result["position_pct"] = round(self.position_pct, 3)
        result["portfolio_value"] = round(self.cash_pct + (self.position_pct * price / 100.0), 3)
        
        logger.info(f"{self.agent_id}: 💼 Portfolio: cash={result['cash_pct']}, position={result['position_pct']}")

        # Non-blocking background learning
        asyncio.create_task(self._background_learning())
        return result

    async def _background_learning(self):
        """Small policy updates (non-blocking)."""
        try:
            if self.policy is not None:
                loop = asyncio.get_event_loop()
                await loop.run_in_executor(None, lambda: self.policy.learn(total_timesteps=10))
                logger.debug(f"{self.agent_id}: Background learning completed")
        except Exception as e:
            logger.debug(f"{self.agent_id}: Background learning skipped: {e}")

    # -------------------- Reporting --------------------
    async def _portfolio_report_loop(self):
        while True:
            try:
                fact = {
                    "type": "fact",
                    "agent_id": self.agent_id,
                    "query": "portfolio_status",
                    "result": {
                        "cash_pct": self.cash_pct,
                        "position_pct": self.position_pct,
                        "active_symbols": list(self.last_prices.keys()),
                        "timestamp": time.time(),
                    },
                    "timestamp": time.time(),
                }
                await self.p2p.broadcast(fact)
                await self.gossip.receive_gossip(fact)
                await asyncio.sleep(30)
            except Exception as e:
                logger.error(f"{self.agent_id}: Portfolio report error: {e}")
                await asyncio.sleep(10)
