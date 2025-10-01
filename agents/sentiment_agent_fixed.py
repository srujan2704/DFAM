import asyncio
import time
import json
import random
import re
import os
import pandas as pd
import numpy as np
from typing import Any, Dict, List, Optional
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from agents.autonomous_base_agent import AutonomousBaseAgent  # Replace with correct import
from loguru import logger

class SentimentAgent(AutonomousBaseAgent):
    def __init__(self, agent_id: str, listen_port: int, peer_urls: List[str], dataset_sources: Dict[str, str] = None):
        capabilities = ['sentiment_query', 'sentiment_analysis', 'market_sentiment', 'news_sentiment']
        super().__init__(agent_id, listen_port, peer_urls, capabilities)
        self.dataset_sources = dataset_sources or {}
        self.sentiment_data = []
        self.embeddings = None
        self.model = None
        self.total_sentiment_records = 0
        self.is_loading_complete = False
        self._model_loading = False

    async def start(self):
        await super().start()
        asyncio.create_task(self.start_dataset())
        base_on_propose = getattr(self, '_on_propose', None)
    
        async def on_propose_vote(message: Dict[str, Any]):
            if base_on_propose:
                await base_on_propose(message)
            
            # Vote on trading proposals
            await self._vote_on_trading_proposal(message)
        
        self._on_propose = on_propose_vote
        logger.info(f"{self.agent_id}: Enabled voting on trading proposals")

    async def _vote_on_trading_proposal(self, message: Dict[str, Any]):
        """Vote on trading proposals based on sentiment analysis"""
        try:
            result = message.get("result", {})
            symbol = result.get("symbol")
            action = result.get("action", 0)
            proposal_confidence = result.get("confidence", 0.5)
            
            if not symbol:
                return
                
            # Get current sentiment for the symbol
            sentiment_result = await self.get_symbol_sentiment(symbol, f"sentiment {symbol}")
            sentiment_score = sentiment_result.get("sentiment_score", 0.0)
            
            # Sentiment-based voting logic
            decision = "REFUSE"  # Default
            voter_confidence = 0.5
            
            if action == 1:  # BUY action
                if sentiment_score > 0.1:  # Positive sentiment supports buying
                    decision = "AGREE"
                    voter_confidence = min(0.8, 0.5 + abs(sentiment_score) * 0.4)
                elif sentiment_score < -0.3:  # Very negative sentiment opposes buying
                    decision = "REFUSE"
                    voter_confidence = min(0.8, 0.5 + abs(sentiment_score) * 0.3)
                else:  # Neutral sentiment - mild agreement
                    decision = "AGREE" if proposal_confidence > 0.6 else "REFUSE"
                    voter_confidence = 0.4
                    
            elif action == 2:  # SELL action
                if sentiment_score < -0.1:  # Negative sentiment supports selling
                    decision = "AGREE"
                    voter_confidence = min(0.8, 0.5 + abs(sentiment_score) * 0.4)
                elif sentiment_score > 0.3:  # Very positive sentiment opposes selling
                    decision = "REFUSE"
                    voter_confidence = min(0.8, 0.5 + abs(sentiment_score) * 0.3)
                else:  # Neutral sentiment - defer to proposal confidence
                    decision = "AGREE" if proposal_confidence > 0.6 else "REFUSE"
                    voter_confidence = 0.4
                    
            else:  # HOLD action - generally agree
                decision = "AGREE"
                voter_confidence = 0.6
            
            # Send vote message
            vote_msg = self._wrap_semantic(
                performative="VOTE",
                query="trade_vote",
                result={
                    "proposal": result,
                    "decision": decision,
                    "voter_confidence": voter_confidence,
                    "sentiment_score": sentiment_score,
                    "reasoning": f"sentiment_based_vote_for_{['HOLD','BUY','SELL'][action]}"
                },
                ttl=1,
                confidence=voter_confidence,
                reasoning=[f"sentiment_analysis_{decision.lower()}"],
                mtype="vote"
            )
            await self._emit_semantic(vote_msg)
            
            logger.info(f"{self.agent_id}: Voted {decision} on {symbol} {['HOLD','BUY','SELL'][action]} (sentiment={sentiment_score:.3f}, confidence={voter_confidence:.3f})")
            
        except Exception as e:
            logger.debug(f"{self.agent_id}: Error voting on trading proposal: {e}")

    async def start_dataset(self):
        logger.info(f'{self.agent_id}: Starting dataset loading...')
        source = self.dataset_sources.get('local', 'synthetic_sentiment_dataset_875.csv')
        if os.path.isfile(source):
            await self.load_csv(source)
        elif os.path.isdir(source):
            files = [f for f in os.listdir(source) if f.endswith('.csv')]
            if files:
                await self.load_csv(os.path.join(source, files[0]))
            else:
                await self.load_default_sentiments()
        else:
            await self.load_default_sentiments()
        self.is_loading_complete = True
        logger.info(f'{self.agent_id}: Dataset loaded.')

    async def load_csv(self, path):
        try:
            df = pd.read_csv(path)
            req_cols = ['text', 'sentiment_score', 'matched_symbol']
            for c in req_cols:
                if c not in df.columns:
                    logger.warning(f'Missing column {c} in sentiments csv.')
            self.sentiment_data = df.to_dict('records')
            self.total_sentiment_records = len(self.sentiment_data)
            logger.info(f'{self.agent_id}: Loaded {self.total_sentiment_records} sentiment records.')
            await self.prepare_embeddings()
        except Exception as e:
            logger.error(f'Error loading sentiment csv: {e}')
            await self.load_default_sentiments()

    async def load_default_sentiments(self):
        samples = [
            {'text': 'Bitcoin strong momentum', 'sentiment_score': 0.8, 'matched_symbol': 'BTCUSDT'},
            {'text': 'Ethereum upgrade positive', 'sentiment_score': 0.6, 'matched_symbol': 'ETHUSDT'},
            {'text': 'DeFi sector resilience', 'sentiment_score': 0.4, 'matched_symbol': 'ETHUSDT'},
            {'text': 'Market volatility high', 'sentiment_score': -0.2, 'matched_symbol': 'BTCUSDT'},
        ]
        self.sentiment_data = samples
        self.total_sentiment_records = len(samples)
        logger.info(f'{self.agent_id}: Loaded default sentiment samples.')
        await self.prepare_embeddings()

    async def prepare_embeddings(self):
        if not self.sentiment_data:
            return
        if self._model_loading:
            return
        self._model_loading = True
        logger.info(f'{self.agent_id}: Loading embedding model...')
        try:
            self.model = SentenceTransformer('all-MiniLM-L6-v2')
            texts = [s['text'] for s in self.sentiment_data]
            self.embeddings = self.model.encode(texts)
            logger.info(f'{self.agent_id}: Embeddings prepared for {len(texts)} texts.')
        except Exception as e:
            logger.error(f'{self.agent_id}: Error preparing embeddings: {e}')
            self.embeddings = None
            self.model = None
        self._model_loading = False

    async def process_query(self, query: str) -> Dict[str, Any]:
        try:
            logger.debug(f'{self.agent_id}: Processing query: {query}')
            symbol = 'BTCUSDT'
            match = re.search(r'([A-Z]{3,10}USDT)', query.upper())
            if match:
                symbol = match.group(1)
            if 'sentiment' in query.lower():
                return await self.get_symbol_sentiment(symbol, query)
            if 'market' in query.lower():
                return await self.get_market_sentiment()
            # default fallback:
            return await self.get_symbol_sentiment(symbol, query)
        except Exception as e:
            logger.error(f'{self.agent_id}: Error in process_query: {e}')
            return {'error': str(e)}

    async def get_symbol_sentiment(self, symbol, query):
        try:
            filtered = [s for s in self.sentiment_data if s.get('matched_symbol','') == symbol]
            if not filtered:
                filtered = self.sentiment_data[:5]
            scores = np.array([s['sentiment_score'] for s in filtered])
            # Proper conditional checks to avoid ambiguity:
            if scores.size == 0:
                avg_score = 0.0
                std_dev = 0.0
            else:
                avg_score = np.mean(scores)
                std_dev = np.std(scores) if scores.size > 1 else 0.0
            confidence = min(0.9, 0.5 + abs(avg_score)*0.4)
            return {
                'symbol': symbol,
                'sentiment_score': float(avg_score),
                'confidence': float(confidence),
                'sentiment_std': float(std_dev),
                'sample_count': len(filtered),
                'source': 'dataset'
            }
        except Exception as e:
            logger.error(f'{self.agent_id}: Error in get_symbol_sentiment: {e}')
            return {'error': str(e)}

    async def get_market_sentiment(self):
        try:
            scores = np.array([s['sentiment_score'] for s in self.sentiment_data])
            if scores.size == 0:
                avg_score = 0.0
            else:
                avg_score = np.mean(scores)
            count_pos = np.sum(scores > 0.1)
            count_neg = np.sum(scores < -0.1)
            count_neu = scores.size - count_pos - count_neg
            confidence = min(0.9, 0.5 + abs(avg_score)*0.4)
            return {
                'sentiment_score': float(avg_score),
                'count_positive': int(count_pos),
                'count_negative': int(count_neg),
                'count_neutral': int(count_neu),
                'confidence': float(confidence),
                'source': 'dataset'
            }
        except Exception as e:
            logger.error(f'{self.agent_id}: Error in get_market_sentiment: {e}')
            return {'error': str(e)}
