"""
ALFA Trading Environment - CORRECTED
=====================================
Environnement Gymnasium compatible pour le trading EUR/USD M15.

CORRECTIONS v2:
- Reset deterministe en mode validation/test pour reproductibilite
- Meilleur tracking des metriques
- Option pour forcer des start indices specifiques

Author: ALFA Project
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional, Any, List
from pathlib import Path
import gymnasium as gym
from gymnasium import spaces
import logging

# Configuration du logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DifferentialSharpeRatio:
    """
    Implementation du Differential Sharpe Ratio (DSR).
    
    DSR est une approximation du Sharpe Ratio qui peut etre calculee
    de maniere incrementale, ideale pour le reinforcement learning.
    
    Reference: Moody & Saffell (2001)
    """
    
    def __init__(self, eta: float = 0.004, warmup_steps: int = 200):
        """
        Args:
            eta: Taux d'adaptation (0.001-0.01)
            warmup_steps: Nombre de steps avant d'utiliser DSR
        """
        self.eta = eta
        self.warmup_steps = warmup_steps
        self.reset()
    
    def reset(self):
        """Reset les moments exponentiels."""
        self.A = 0.0  # Premier moment (moyenne des returns)
        self.B = 0.0  # Second moment (moyenne des returns^2)
        self.step_count = 0
        self._returns_buffer = []
    
    def update(self, return_t: float) -> float:
        """
        Calcule le DSR pour le return courant.
        
        Args:
            return_t: Return de la periode courante
            
        Returns:
            Reward DSR
        """
        self.step_count += 1
        
        # Periode de warmup: accumuler les returns
        if self.step_count <= self.warmup_steps:
            self._returns_buffer.append(return_t)
            
            # A la fin du warmup, initialiser A et B
            if self.step_count == self.warmup_steps:
                returns = np.array(self._returns_buffer)
                self.A = np.mean(returns)
                self.B = np.mean(returns ** 2)
                self._returns_buffer = []  # Liberer la memoire
            
            # Pendant warmup, retourner le return simple
            return return_t
        
        # Calcul des deltas
        delta_A = return_t - self.A
        delta_B = return_t ** 2 - self.B
        
        # Mise a jour des moments (moyenne mobile exponentielle)
        self.A = self.A + self.eta * delta_A
        self.B = self.B + self.eta * delta_B
        
        # Calcul du DSR
        variance = self.B - self.A ** 2
        
        if variance <= 1e-10:
            return return_t
        
        denominator = variance ** 1.5
        numerator = (self.B - self.eta * delta_B) * delta_A - \
                    0.5 * (self.A - self.eta * delta_A) * delta_B
        
        dsr = numerator / denominator
        
        return dsr
    
    def get_current_sharpe(self) -> float:
        """Retourne le Sharpe Ratio estime courant."""
        variance = self.B - self.A ** 2
        if variance <= 1e-10:
            return 0.0
        return self.A / np.sqrt(variance)


class TradingEnvironment(gym.Env):
    """
    Environnement de trading pour EUR/USD M15.
    
    Actions:
        0: SHORT (-1)
        1: HOLD (0)
        2: LONG (+1)
    
    Observations:
        Fenetre de `sequence_length` candles x `n_features`
        
    CORRECTIONS:
    - Reset avec seed pour reproductibilite en validation/test
    - Meilleur tracking des metriques
    """
    
    metadata = {"render_modes": ["human", "rgb_array"]}
    
    def __init__(
        self,
        data: pd.DataFrame,
        config: Dict[str, Any],
        mode: str = "train",
        render_mode: Optional[str] = None,
        max_episode_steps: int = 5000
    ):
        """
        Args:
            data: DataFrame avec les features et OHLC
            config: Configuration depuis alfa_config.yaml
            mode: 'train', 'validation', ou 'test'
            render_mode: Mode de rendu ('human' ou None)
            max_episode_steps: Nombre max de steps par episode
        """
        super().__init__()
        
        self.config = config
        self.mode = mode
        self.render_mode = render_mode
        
        # Configuration de l'environnement
        env_config = config.get('environment', {})
        self.sequence_length = env_config.get('sequence_length', 60)
        self.feature_names = env_config.get('features', [])
        
        # Max steps par episode
        self.max_episode_steps = env_config.get('max_episode_steps', max_episode_steps)
        
        # Couts de transaction
        self.spread_pips = env_config.get('spread_pips', 1.0)
        self.slippage_pips = env_config.get('slippage_pips', 0.5)
        self.pip_value = env_config.get('pip_value', 0.0001)
        self.transaction_cost = (self.spread_pips + self.slippage_pips) * self.pip_value
        
        # Capital
        self.initial_balance = env_config.get('initial_balance', 10000.0)
        self.position_size_pct = env_config.get('position_size_pct', 0.02)
        self.leverage = env_config.get('leverage', 30)
        
        # Penalites
        self.holding_penalty = env_config.get('holding_penalty', 0.0001)
        self.transaction_penalty = env_config.get('transaction_penalty', 0.0005)
        
        # Reward
        reward_config = config.get('reward', {})
        self.reward_scaling = reward_config.get('reward_scaling', 1.0)
        self.clip_reward = reward_config.get('clip_reward', 10.0)
        
        # DSR
        self.dsr = DifferentialSharpeRatio(
            eta=reward_config.get('eta', 0.004),
            warmup_steps=reward_config.get('warmup_steps', 200)
        )
        
        # Preparer les donnees
        self._prepare_data(data)
        
        # Espaces d'action et d'observation
        self.action_space = spaces.Discrete(3)  # SHORT, HOLD, LONG
        
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.sequence_length, self.n_features),
            dtype=np.float32
        )
        
        # Compteur de reset pour validation deterministe
        self.reset_counter = 0
        
        # Etat interne
        self.reset()
        
        logger.info(f"TradingEnvironment initialise: {len(self.data)} steps, "
                   f"{self.n_features} features, mode={mode}")
    
    def _prepare_data(self, data: pd.DataFrame):
        """Prepare les donnees pour l'environnement."""
        # Extraire les features
        if self.feature_names:
            available = [f for f in self.feature_names if f in data.columns]
            missing = set(self.feature_names) - set(available)
            if missing:
                logger.warning(f"Features manquantes: {missing}")
            self.feature_names = available
        else:
            ohlc = ['open', 'high', 'low', 'close']
            self.feature_names = [c for c in data.columns if c not in ohlc]
        
        self.n_features = len(self.feature_names)
        
        # Stocker les donnees
        self.data = data[self.feature_names].values.astype(np.float32)
        
        # Prix pour le trading
        self.prices_open = data['open'].values.astype(np.float64)
        self.prices_close = data['close'].values.astype(np.float64)
        self.timestamps = data.index.tolist()
        
        # Verifier les NaN
        nan_count = np.isnan(self.data).sum()
        if nan_count > 0:
            logger.warning(f"{nan_count} NaN detectes dans les features")
            self.data = np.nan_to_num(self.data, 0.0)
        
        # Indices valides
        self.start_idx = self.sequence_length
        self.end_idx = len(self.data) - 1
    
    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict] = None
    ) -> Tuple[np.ndarray, Dict]:
        """
        Reset l'environnement.
        
        CORRECTION: Utilise la seed fournie pour reproductibilite.
        En mode validation/test, utilise des positions deterministes.
        """
        super().reset(seed=seed)
        
        self.reset_counter += 1
        
        # Position de depart
        if self.mode == "train":
            # Depart aleatoire pour le training
            self.current_idx = self.np_random.integers(
                self.start_idx, 
                max(self.start_idx + 1, self.end_idx - self.max_episode_steps)
            )
        elif self.mode == "validation":
            # CORRECTION: Position deterministe basee sur seed ou counter
            if seed is not None:
                # Utiliser la seed pour determiner le start
                rng = np.random.default_rng(seed)
                self.current_idx = rng.integers(
                    self.start_idx,
                    max(self.start_idx + 1, self.end_idx - self.max_episode_steps)
                )
            else:
                # Fallback: utiliser le counter pour diversite
                n_possible_starts = max(1, (self.end_idx - self.max_episode_steps - self.start_idx))
                self.current_idx = self.start_idx + (self.reset_counter * 1000) % n_possible_starts
        else:
            # Mode test: depart au debut pour backtest reproductible
            self.current_idx = self.start_idx
        
        # Reset de l'etat
        self.position = 0  # -1=SHORT, 0=HOLD, 1=LONG
        self.balance = self.initial_balance
        self.equity = self.initial_balance
        self.entry_price = 0.0
        self.total_pnl = 0.0
        self.n_trades = 0
        self.holding_steps = 0
        self.episode_steps = 0
        
        # Metriques de trading detaillees
        self.winning_trades = 0
        self.losing_trades = 0
        self.total_trade_pnl = 0.0
        self.current_trade_pnl = 0.0
        self.position_changes = 0
        self.long_count = 0
        self.short_count = 0
        self.hold_count = 0
        
        # Reset DSR
        self.dsr.reset()
        
        # Historique pour metriques
        self.returns_history = []
        self.equity_history = [self.initial_balance]
        self.position_history = []
        self.action_history = []
        
        # Observation initiale
        obs = self._get_observation()
        info = self._get_info()
        
        return obs, info
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        Execute une action dans l'environnement.
        
        Args:
            action: 0=SHORT, 1=HOLD, 2=LONG
            
        Returns:
            observation, reward, terminated, truncated, info
        """
        # Convertir action en position desiree
        desired_position = action - 1  # 0->-1, 1->0, 2->1
        
        # Tracker les actions
        if desired_position == -1:
            self.short_count += 1
        elif desired_position == 0:
            self.hold_count += 1
        else:
            self.long_count += 1
        
        # Prix OPEN actuel et OPEN suivant
        current_open = self.prices_open[self.current_idx]
        
        # Avancer d'un step
        self.current_idx += 1
        next_open = self.prices_open[self.current_idx]
        
        # Calculer le return de marche
        price_return = (next_open - current_open) / current_open
        
        # PnL avec levier
        position_return = self.position * price_return * self.leverage
        
        # Convertir en pips
        pnl_pips = (self.position * price_return * 10000) * self.leverage
        
        # Accumuler le PnL du trade en cours
        if self.position != 0:
            self.current_trade_pnl += pnl_pips
        
        # === GESTION DES CHANGEMENTS DE POSITION ===
        transaction_cost_pips = 0.0
        trade_closed = False
        
        if desired_position != self.position:
            self.position_changes += 1
            
            # Fermer la position existante
            if self.position != 0:
                self.n_trades += 1
                trade_closed = True
                
                if self.current_trade_pnl > 0:
                    self.winning_trades += 1
                else:
                    self.losing_trades += 1
                
                self.total_trade_pnl += self.current_trade_pnl
                self.current_trade_pnl = 0.0
            
            # Cout de transaction
            position_change = abs(desired_position - self.position)
            transaction_cost_pips = position_change * (self.spread_pips + self.slippage_pips)
            
            # Mettre a jour la position
            self.position = desired_position
            if desired_position != 0:
                self.entry_price = next_open
            else:
                self.entry_price = 0.0
            self.holding_steps = 0
        else:
            self.holding_steps += 1
        
        # === REWARD ===
        reward = pnl_pips - transaction_cost_pips
        
        # Petit bonus pour fermer un trade gagnant
        if trade_closed and self.current_trade_pnl > 0:
            reward += 0.5
        
        # === EQUITY TRACKING ===
        position_value = self.initial_balance * self.position_size_pct * self.leverage
        pnl_dollars = position_value * (self.position * price_return)
        transaction_cost_dollars = position_value * (transaction_cost_pips * self.pip_value)
        
        net_pnl = pnl_dollars - transaction_cost_dollars
        self.equity += net_pnl
        self.total_pnl = self.equity - self.initial_balance
        
        # Clip le reward
        reward = np.clip(reward, -self.clip_reward, self.clip_reward)
        
        # Historique
        self.returns_history.append(pnl_pips / 10000)
        self.equity_history.append(self.equity)
        self.position_history.append(self.position)
        self.action_history.append(action)
        self.episode_steps += 1
        
        # Conditions de fin
        terminated = False
        truncated = False
        
        # Fin si equity trop basse
        max_drawdown_pct = 0.90 if self.mode == "train" else 0.50
        if self.equity < self.initial_balance * (1 - max_drawdown_pct):
            terminated = True
            reward -= 10.0
        
        # Fin si on atteint la fin des donnees
        if self.current_idx >= self.end_idx:
            truncated = True
        
        # Fin si episode trop long
        if self.episode_steps >= self.max_episode_steps:
            truncated = True
        
        # Observation
        obs = self._get_observation()
        info = self._get_info()
        
        return obs, float(reward), terminated, truncated, info
    
    def _get_observation(self) -> np.ndarray:
        """Retourne l'observation courante."""
        start = self.current_idx - self.sequence_length
        end = self.current_idx
        
        obs = self.data[start:end].copy()
        
        return obs.astype(np.float32)
    
    def _get_info(self) -> Dict[str, Any]:
        """Retourne les informations supplementaires."""
        win_rate = 0.0
        if self.n_trades > 0:
            win_rate = self.winning_trades / self.n_trades
        
        info = {
            'timestamp': self.timestamps[self.current_idx],
            'price': self.prices_open[self.current_idx],
            'position': self.position,
            'balance': self.balance,
            'equity': self.equity,
            'total_pnl': self.total_pnl,
            'n_trades': self.n_trades,
            'current_idx': self.current_idx,
            'holding_steps': self.holding_steps,
            'winning_trades': self.winning_trades,
            'losing_trades': self.losing_trades,
            'win_rate': win_rate,
            'total_trade_pnl_pips': self.total_trade_pnl,
            'position_changes': self.position_changes,
            'long_count': self.long_count,
            'short_count': self.short_count,
            'hold_count': self.hold_count,
            'current_trade_pnl': self.current_trade_pnl,
        }
        
        # Metriques de performance
        if len(self.returns_history) > 0:
            returns = np.array(self.returns_history)
            info['sharpe_ratio'] = self._calculate_sharpe(returns)
            info['max_drawdown'] = self._calculate_max_drawdown()
            info['win_rate'] = self._calculate_win_rate()
            info['dsr_sharpe'] = self.dsr.get_current_sharpe()
        
        return info
    
    def _calculate_sharpe(self, returns: np.ndarray, annual_factor: float = 252 * 24 * 4) -> float:
        """Calcule le Sharpe Ratio annualise."""
        if len(returns) < 2:
            return 0.0
        
        mean_return = np.mean(returns)
        std_return = np.std(returns)
        
        if std_return < 1e-10:
            return 0.0
        
        sharpe = (mean_return / std_return) * np.sqrt(annual_factor)
        
        return float(sharpe)
    
    def _calculate_max_drawdown(self) -> float:
        """Calcule le Maximum Drawdown."""
        if len(self.equity_history) < 2:
            return 0.0
        
        equity = np.array(self.equity_history)
        peak = np.maximum.accumulate(equity)
        drawdown = (peak - equity) / peak
        
        return float(np.max(drawdown))
    
    def _calculate_win_rate(self) -> float:
        """Calcule le Win Rate."""
        if len(self.returns_history) == 0:
            return 0.0
        
        returns = np.array(self.returns_history)
        wins = np.sum(returns > 0)
        
        return float(wins / len(returns))
    
    def get_metrics(self) -> Dict[str, float]:
        """Retourne toutes les metriques de performance."""
        if len(self.returns_history) == 0:
            return {
                'sharpe_ratio': 0.0,
                'sortino_ratio': 0.0,
                'max_drawdown': 0.0,
                'win_rate': 0.0,
                'profit_factor': 0.0,
                'total_return': 0.0,
                'calmar_ratio': 0.0,
                'n_trades': 0,
                'final_equity': self.initial_balance,
                'total_pnl': 0.0,
                'winning_trades': 0,
                'losing_trades': 0,
                'trade_win_rate': 0.0,
                'total_trade_pnl_pips': 0.0,
                'avg_trade_pnl_pips': 0.0,
                'position_changes': 0,
                'pct_long': 0.0,
                'pct_short': 0.0,
                'pct_hold': 0.0,
            }
        
        returns = np.array(self.returns_history)
        equity = np.array(self.equity_history)
        
        # Sharpe Ratio
        sharpe = self._calculate_sharpe(returns)
        
        # Sortino Ratio
        negative_returns = returns[returns < 0]
        if len(negative_returns) > 0:
            downside_std = np.std(negative_returns)
            sortino = (np.mean(returns) / downside_std) * np.sqrt(252 * 24 * 4) if downside_std > 0 else 0
        else:
            sortino = sharpe
        
        # Max Drawdown
        max_dd = self._calculate_max_drawdown()
        
        # Win Rate
        win_rate = self._calculate_win_rate()
        
        # Profit Factor
        gains = returns[returns > 0].sum()
        losses = abs(returns[returns < 0].sum())
        profit_factor = gains / losses if losses > 0 else float('inf')
        
        # Total Return
        total_return = (equity[-1] - equity[0]) / equity[0]
        
        # Calmar Ratio
        calmar = total_return / max_dd if max_dd > 0 else 0
        
        return {
            'sharpe_ratio': sharpe,
            'sortino_ratio': sortino,
            'max_drawdown': max_dd,
            'win_rate': win_rate,
            'profit_factor': min(profit_factor, 100),
            'total_return': total_return,
            'calmar_ratio': calmar,
            'n_trades': self.n_trades,
            'final_equity': equity[-1],
            'total_pnl': self.total_pnl,
            'winning_trades': self.winning_trades,
            'losing_trades': self.losing_trades,
            'trade_win_rate': self.winning_trades / self.n_trades if self.n_trades > 0 else 0.0,
            'total_trade_pnl_pips': self.total_trade_pnl,
            'avg_trade_pnl_pips': self.total_trade_pnl / self.n_trades if self.n_trades > 0 else 0.0,
            'position_changes': self.position_changes,
            'pct_long': self.long_count / max(1, self.episode_steps),
            'pct_short': self.short_count / max(1, self.episode_steps),
            'pct_hold': self.hold_count / max(1, self.episode_steps),
        }
    
    def render(self):
        """Affiche l'etat de l'environnement."""
        if self.render_mode == "human":
            info = self._get_info()
            print(f"\n{'='*50}")
            print(f"Step: {self.current_idx} | {info['timestamp']}")
            print(f"Price: {info['price']:.5f}")
            print(f"Position: {['SHORT', 'HOLD', 'LONG'][self.position + 1]}")
            print(f"Equity: ${info['equity']:.2f} (PnL: ${info['total_pnl']:.2f})")
            print(f"Trades: {info['n_trades']}")
            if 'sharpe_ratio' in info:
                print(f"Sharpe: {info['sharpe_ratio']:.3f}")
            print(f"{'='*50}")
    
    def close(self):
        """Nettoie les ressources."""
        pass


def make_env(
    config: Dict[str, Any],
    data: Optional[pd.DataFrame] = None,
    mode: str = "train",
    seed: int = 42
) -> TradingEnvironment:
    """
    Factory function pour creer un environnement.
    """
    # Charger les donnees si non fournies
    if data is None:
        data_path = config['environment']['data_path']
        feature_key = config['environment'].get('feature_key', 'features')
        
        logger.info(f"Chargement des donnees depuis {data_path}")
        data = pd.read_hdf(data_path, key=feature_key)
    
    # Filtrer par periode selon le mode
    splits = config.get('data_splits', {})
    if mode in splits:
        start = splits[mode].get('start')
        end = splits[mode].get('end')
        
        if start:
            data = data[data.index >= start]
        if end:
            data = data[data.index <= end]
        
        logger.info(f"Mode {mode}: {len(data)} samples ({start} -> {end})")
    
    # Creer l'environnement
    env = TradingEnvironment(data, config, mode=mode)
    env.reset(seed=seed)
    
    return env


if __name__ == "__main__":
    import yaml
    
    # Charger la config
    with open("alfa_config.yaml", "r") as f:
        config = yaml.safe_load(f)
    
    # Creer des donnees de test
    n_samples = 1000
    n_features = len(config['environment']['features'])
    
    dates = pd.date_range("2024-01-01", periods=n_samples, freq="15min")
    
    # Donnees synthetiques
    data = pd.DataFrame(
        np.random.randn(n_samples, n_features),
        index=dates,
        columns=config['environment']['features']
    )
    data['close'] = 1.1 + np.cumsum(np.random.randn(n_samples) * 0.0001)
    data['open'] = data['close'].shift(1).fillna(1.1)
    data['high'] = data[['open', 'close']].max(axis=1) + 0.0005
    data['low'] = data[['open', 'close']].min(axis=1) - 0.0005
    
    # Creer l'environnement
    env = TradingEnvironment(data, config, mode="train")
    
    print(f"Observation space: {env.observation_space.shape}")
    print(f"Action space: {env.action_space}")
    
    # Test quelques steps
    obs, info = env.reset()
    print(f"Initial obs shape: {obs.shape}")
    
    total_reward = 0
    for i in range(100):
        action = env.action_space.sample()
        obs, reward, term, trunc, info = env.step(action)
        total_reward += reward
        
        if term or trunc:
            break
    
    print(f"\nApres 100 steps:")
    print(f"Total reward: {total_reward:.4f}")
    metrics = env.get_metrics()
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")
