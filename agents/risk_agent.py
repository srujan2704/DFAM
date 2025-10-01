# agents/risk_agent.py

import asyncio
import time
from typing import Any, Dict, List, Tuple

from agents.autonomous_base_agent import AutonomousBaseAgent
from loguru import logger
import math

class RiskAgent(AutonomousBaseAgent):
    """
    RiskAgent (AI): real-time EWMA volatility + VaR, online calibration via exceedances,
    portfolio concentration (HHI), liquidity proxy, and explainable risk_flag semantics.
    Severe risk triggers PROPOSE hedges; all over gossip with TTL/hops/dedupe.
    """

    def __init__(self, agent_id: str, listen_port: int, peer_urls: List[str]):
        capabilities = ["risk_assessment", "portfolio_monitoring", "risk_alerts", "trading_voter"]
        super().__init__(agent_id, listen_port, peer_urls, capabilities)
        self.policy = None

        # Risk parameters (tunable at runtime)
        self.var_alpha = 0.99                    # 99% VaR
        self.z_99 = 2.33                         # normal quantile approx
        self.ewma_lambda = 0.94                  # RiskMetrics lambda
        self.max_drawdown = 0.15                 # 15%
        self.max_position_exposure = 0.25        # 25% per position
        self.max_daily_var = 0.05                # 5% of portfolio
        self.hhi_warn = 0.20                     # concentration warning level (sum w^2)

        # Online calibration for VaR (regulatory-style multiplier)
        self.var_multiplier = 1.0
        self.exceed_win = 250                    # approx trading days
        self.exceedances: List[Tuple[float, float]] = []  # [(ts, loss), ...]

        # Live tracking
        self.portfolio_positions: Dict[str, Dict[str, float]] = {}   # {symbol: {size, value, timestamp, type}}
        self.price_history: Dict[str, List[Dict[str, float]]] = {}   # {symbol: [{"price":p,"timestamp":t}]}
        self.vol_ewma: Dict[str, float] = {}                         # symbol -> sigma (stdev)
        self.risk_alerts: List[Dict[str, Any]] = []
        self.portfolio_metrics: Dict[str, Any] = {}

    # ------------------- lifecycle -------------------

    async def start(self):
        await super().start()
        await self.start_risk_monitoring()
        self.is_loading_complete = True
        self._ready = True
        logger.info(f"{self.agent_id}: Risk monitoring active (EWMA+VaR online)")
        
        base_on_propose = getattr(self, '_on_propose', None)
        async def on_propose_vote(message: Dict[str, Any]):
            if base_on_propose:
                await base_on_propose(message)
            
            # Vote on trading proposals
            await self._vote_on_trading_proposal(message)
        
        self._on_propose = on_propose_vote
        logger.info(f"{self.agent_id}: Enabled voting on trading proposals")

    async def _vote_on_trading_proposal(self, message: Dict[str, Any]):
        """Vote on trading proposals based on risk assessment"""
        try:
            result = message.get("result", {})
            symbol = result.get("symbol")
            action = result.get("action", 0)
            proposal_confidence = result.get("confidence", 0.5)
            
            if not symbol:
                return
            
            # Calculate risk-based vote
            decision = "REFUSE"  # Default conservative
            voter_confidence = 0.5
            
            # Get current portfolio exposure (simplified)
            current_exposure = getattr(self, 'total_exposure', 0.0)
            risk_tolerance = 0.7  # Maximum exposure tolerance
            
            if action == 1:  # BUY action
                # Check if buying increases risk too much
                estimated_new_exposure = current_exposure + 0.1  # Assume 10% position
                
                if estimated_new_exposure < risk_tolerance:
                    decision = "AGREE"
                    voter_confidence = min(0.8, 0.7 - (estimated_new_exposure / risk_tolerance) * 0.3)
                else:
                    decision = "REFUSE"  # Too much risk
                    voter_confidence = 0.7
                    
            elif action == 2:  # SELL action
                # Selling reduces risk - generally good
                if current_exposure > 0.3:  # If we have significant exposure
                    decision = "AGREE"
                    voter_confidence = min(0.8, 0.5 + (current_exposure / risk_tolerance) * 0.3)
                else:
                    decision = "AGREE" if proposal_confidence > 0.5 else "REFUSE"
                    voter_confidence = 0.6
                    
            else:  # HOLD action - always safe from risk perspective
                decision = "AGREE"
                voter_confidence = 0.8
            
            # Send vote message
            vote_msg = self._wrap_semantic(
                performative="VOTE",
                query="trade_vote",
                result={
                    "proposal": result,
                    "decision": decision,
                    "voter_confidence": voter_confidence,
                    "current_exposure": current_exposure,
                    "reasoning": f"risk_based_vote_for_{['HOLD','BUY','SELL'][action]}"
                },
                ttl=1,
                confidence=voter_confidence,
                reasoning=[f"risk_analysis_{decision.lower()}"],
                mtype="vote"
            )
            await self._emit_semantic(vote_msg)
            
            logger.info(f"{self.agent_id}: Voted {decision} on {symbol} {['HOLD','BUY','SELL'][action]} (exposure={current_exposure:.3f}, confidence={voter_confidence:.3f})")
            
        except Exception as e:
            logger.debug(f"{self.agent_id}: Error voting on trading proposal: {e}")
        
    async def is_ready(self):
        return getattr(self, "_ready", False)
    

    async def start_risk_monitoring(self):
        # Enhance fact handler to ingest live facts
        base_on_fact = self._on_fact

        async def on_fact_plus(message: Dict[str, Any]):
            await base_on_fact(message)
            await self._process_risk_relevant_fact(message)

        self._on_fact = on_fact_plus

        # Main loop
        asyncio.create_task(self._continuous_risk_calculation())
        logger.info(f"{self.agent_id}: Started continuous risk monitoring")

    # ------------------- ingestion -------------------

    async def _process_risk_relevant_fact(self, message: Dict[str, Any]):
        try:
            query = (message.get("query") or "").lower()
            result = message.get("result", {})
            source_agent = message.get("agent_id", "") or message.get("sender", "")

            if "portfolio_status" in query and source_agent.lower().startswith("trading"):
                await self._update_portfolio_positions(result)

            elif "price_update" in query and isinstance(result, dict):
                await self._update_price_history(result)

            # Optionally ingest trade signals, hedges, etc.
        except Exception as e:
            logger.debug(f"{self.agent_id}: error processing risk fact: {e}")

    async def _update_portfolio_positions(self, portfolio_data: Dict[str, Any]):
        try:
            self.portfolio_positions["CASH"] = {
                "size": float(portfolio_data.get("cash_pct", 0)),
                "value": float(portfolio_data.get("cash_pct", 0)),
                "timestamp": time.time(),
                "type": "cash",
            }
            position_pct = float(portfolio_data.get("position_pct", 0))
            if position_pct > 0:
                active_symbols = portfolio_data.get("active_symbols", [])
                if active_symbols:
                    per_symbol = position_pct / max(1, len(active_symbols))
                    for symbol in active_symbols:
                        self.portfolio_positions[symbol] = {
                            "size": float(per_symbol),
                            "value": float(per_symbol),
                            "timestamp": time.time(),
                            "type": "equity",
                        }
        except Exception as e:
            logger.error(f"{self.agent_id}: update_portfolio_positions error: {e}")

    async def _update_price_history(self, price_data: Dict[str, Any]):
        try:
            symbol = price_data.get("symbol")
            price = price_data.get("price")
            if not symbol or price is None:
                return
            lst = self.price_history.setdefault(symbol, [])
            lst.append({"price": float(price), "timestamp": time.time()})
            if len(lst) > 1000:
                self.price_history[symbol] = lst[-1000:]

            # Update EWMA volatility incrementally if possible
            if len(lst) >= 2:
                r = (lst[-1]["price"] - lst[-2]["price"]) / max(1e-12, lst[-2]["price"])
                prev_var = (self.vol_ewma.get(symbol, 0.0) ** 2)
                new_var = self.ewma_lambda * prev_var + (1.0 - self.ewma_lambda) * (r ** 2)
                self.vol_ewma[symbol] = math.sqrt(max(new_var, 1e-16))
        except Exception as e:
            logger.debug(f"{self.agent_id}: update_price_history error: {e}")

    # ------------------- risk engine -------------------

    async def _continuous_risk_calculation(self):
        while True:
            try:
                await self._calculate_portfolio_metrics()
                await self._check_risk_limits_and_emit()
                await asyncio.sleep(30)
            except Exception as e:
                logger.error(f"{self.agent_id}: risk loop error: {e}")
                await asyncio.sleep(60)

    async def _calculate_portfolio_metrics(self):
        try:
            metrics = {
                "total_exposure": 0.0,
                "position_concentration": 0.0,
                "estimated_var": 0.0,
                "liquidity_score": 1.0,
                "timestamp": time.time(),
                "hhi": 0.0,
            }

            # Exposure and HHI concentration
            eq = {k: v for k, v in self.portfolio_positions.items() if v.get("type") == "equity"}
            total_eq = sum(p["size"] for p in eq.values())
            metrics["total_exposure"] = total_eq

            hhi = sum((p["size"] / max(total_eq, 1e-12)) ** 2 for p in eq.values()) if total_eq > 0 else 0.0
            metrics["hhi"] = round(hhi, 4)
            metrics["position_concentration"] = max((p["size"] for p in eq.values()), default=0.0)

            # Portfolio VaR using EWMA vol and z-quantile
            port_var = 0.0
            for sym, p in eq.items():
                sigma = self.vol_ewma.get(sym, 0.0)
                var_sym = p["size"] * sigma * self.z_99 * self.var_multiplier
                port_var += var_sym  # conservative sum
            metrics["estimated_var"] = float(port_var)

            # Liquidity proxy: 1 - 0.8 * exposure
            metrics["liquidity_score"] = max(0.1, 1.0 - (total_eq * 0.8))
            self.portfolio_metrics = metrics
        except Exception as e:
            logger.error(f"{self.agent_id}: calc metrics error: {e}")
            self.portfolio_metrics = {"error": str(e), "timestamp": time.time()}

    async def _check_risk_limits_and_emit(self):
        try:
            m = self.portfolio_metrics
            if not m or "error" in m:
                return

            alerts = []
            # Position concentration limit
            if m.get("position_concentration", 0.0) > self.max_position_exposure:
                alerts.append({
                    "type": "PositionConcentration",
                    "description": f"Max position {m['position_concentration']:.2%} > limit {self.max_position_exposure:.2%}",
                    "severity": "HIGH",
                    "metric": m["position_concentration"],
                    "limit": self.max_position_exposure,
                })
            # VaR limit
            if m.get("estimated_var", 0.0) > self.max_daily_var:
                alerts.append({
                    "type": "VaR_Breach",
                    "description": f"Estimated VaR {m['estimated_var']:.2%} > limit {self.max_daily_var:.2%}",
                    "severity": "MEDIUM",
                    "metric": m["estimated_var"],
                    "limit": self.max_daily_var,
                })
            # HHI concentration
            if m.get("hhi", 0.0) > self.hhi_warn:
                alerts.append({
                    "type": "ConcentrationHHI",
                    "description": f"HHI {m['hhi']:.3f} > warn {self.hhi_warn:.3f}",
                    "severity": "MEDIUM",
                    "metric": m["hhi"],
                    "limit": self.hhi_warn,
                })

            self.risk_alerts = alerts

            # Severity score 0..1
            sev_var = min(1.0, m.get("estimated_var", 0.0) / max(self.max_daily_var, 1e-6))
            sev_pos = min(1.0, m.get("position_concentration", 0.0) / max(self.max_position_exposure, 1e-6))
            sev_hhi = min(1.0, m.get("hhi", 0.0) / max(self.hhi_warn, 1e-6)) if self.hhi_warn > 0 else 0.0
            severity = float(0.5 * sev_var + 0.3 * sev_pos + 0.2 * sev_hhi)

            # Emit INFORM risk_flag
            reasoning = [
                f"EWMA lambda={self.ewma_lambda}",
                f"VaR x multiplier={self.var_multiplier:.2f}",
                f"HHI={m.get('hhi',0):.3f}",
            ]
            msg = self._wrap_semantic(
                performative="INFORM",
                query="risk_flag",
                result={"severity": severity, "metrics": m, "alerts": alerts},
                ttl=2,
                confidence=min(0.95, 0.5 + 0.5 * severity),
                reasoning=reasoning,
                mtype="semantic_fact",
            )
            await self._emit_semantic(msg)

            # If severe, propose hedge/trim action
            if severity >= 0.8:
                prop = self._wrap_semantic(
                    performative="PROPOSE",
                    query="hedge_proposal",
                    result={"action": "TRIM", "target": "HIGH_RISK", "delta": 0.1, "reason": "risk_severity_high"},
                    ttl=2,
                    confidence=0.8,
                    reasoning=["severity>=0.8"],
                    mtype="propose",
                )
                await self._emit_semantic(prop)

        except Exception as e:
            logger.error(f"{self.agent_id}: risk emit error: {e}")

    # ------------------- backtesting (online) -------------------

    def _register_exceedance(self, loss_abs: float):
        self.exceedances.append((time.time(), loss_abs))
        # keep window
        cutoff = time.time() - 60 * 60 * 24 * 365  # trailing year approx
        self.exceedances = [(t, x) for (t, x) in self.exceedances if t >= cutoff]

    def _adjust_var_multiplier(self):
        # simple Basel-like adjustment: >5 exceedances -> bump multiplier, else decay toward 1
        K = len(self.exceedances)
        if K > 5:
            self.var_multiplier = min(3.0, self.var_multiplier * 1.05)
        else:
            self.var_multiplier = max(1.0, self.var_multiplier * 0.995)

    # ------------------- query API -------------------

    async def process_query(self, query: str) -> Dict[str, Any]:
        start = time.time()
        try:
            await self._calculate_portfolio_metrics()
            await self._check_risk_limits_and_emit()
            res = {
                "portfolio_metrics": self.portfolio_metrics,
                "risk_alerts": self.risk_alerts,
                "risk_limits": {
                    "max_position_exposure": self.max_position_exposure,
                    "max_daily_var": self.max_daily_var,
                    "max_drawdown": self.max_drawdown,
                },
                "calibration": {
                    "var_multiplier": self.var_multiplier,
                    "exceedances_window": self.exceed_win,
                    "exceedances_count": len(self.exceedances),
                },
                "latency": time.time() - start,
            }
            # Emit a semantic status as well (optional)
            msg = self._wrap_semantic(
                performative="INFORM",
                query="risk_status_update",
                result=res,
                ttl=2,
                confidence=0.7,
                reasoning=["status_snapshot"],
                mtype="semantic_fact",
            )
            await self._emit_semantic(msg)
            return res
        except Exception as e:
            logger.error(f"{self.agent_id}: risk query error: {e}")
            return {"error": str(e), "latency": time.time() - start, "timestamp": time.time()}
