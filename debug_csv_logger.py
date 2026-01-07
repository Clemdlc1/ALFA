"""
ALFA Debug CSV Logger - Version Améliorée
==========================================
Logging détaillé pour le debug de l'agent ALFA avec:
- Observation space (features clés)
- Probabilités recalculées à chaque step
- Advantages/returns après calcul GAE
- Métriques supplémentaires (entropie, confiance, etc.)

Author: ALFA Project
"""

import csv
import os
import numpy as np
from pathlib import Path
from typing import Dict, Any, List, Optional
from datetime import datetime


class DebugCSVLogger:
    """
    Logger CSV amélioré pour le debug de l'entrainement ALFA.
    
    Génère des fichiers CSV séparés pour:
    - Évaluation: Chaque épisode d'évaluation
    - Training: Chaque N épisodes de training
    
    Colonnes améliorées incluant:
    - Observation space (features principales)
    - Probabilités dynamiques
    - Métriques de confiance et entropie
    - Advantages/returns calculés correctement
    """
    
    # Colonnes pour évaluation
    EVAL_COLUMNS = [
        # Identifiants
        'step', 'timestamp',
        # Actions et rewards
        'action', 'action_name', 'reward', 'cum_reward',
        # Probabilités (recalculées à chaque step)
        'prob_short', 'prob_hold', 'prob_long',
        # Métriques de confiance
        'max_prob', 'entropy', 'confidence',
        # Position et trading
        'position', 'position_name', 'equity', 'n_trades', 'pnl_pips',
        # Observation space - Features clés
        'obs_price_diff', 'obs_returns', 'obs_volatility',
        'obs_rsi', 'obs_macd', 'obs_ao',
        # Contexte marché
        'obs_mean', 'obs_std', 'obs_min', 'obs_max'
    ]
    
    # Colonnes pour training
    TRAIN_COLUMNS = [
        # Identifiants
        'step', 'timestamp', 'episode_step',
        # Actions et rewards
        'action', 'action_name', 'reward', 'cum_reward',
        # Probabilités
        'prob_short', 'prob_hold', 'prob_long',
        # Métriques de confiance
        'max_prob', 'entropy', 'confidence',
        # PPO métriques
        'value', 'log_prob', 'advantage', 'return_target',
        'td_error', 'gae_delta',
        # Position et trading
        'position', 'equity', 'n_trades',
        # Observation space
        'obs_price_diff', 'obs_returns', 'obs_volatility',
        'obs_mean', 'obs_std'
    ]
    
    # Noms des actions
    ACTION_NAMES = {0: 'SHORT', 1: 'HOLD', 2: 'LONG'}
    POSITION_NAMES = {-1: 'SHORT', 0: 'FLAT', 1: 'LONG'}
    
    def __init__(
        self,
        log_dir: str = "debug_logs",
        eval_enabled: bool = True,
        train_enabled: bool = True,
        train_log_interval: int = 10,  # Log every N episodes
        feature_indices: Optional[Dict[str, int]] = None
    ):
        """
        Args:
            log_dir: Répertoire pour les fichiers CSV
            eval_enabled: Activer le logging d'évaluation
            train_enabled: Activer le logging de training
            train_log_interval: Interval d'épisodes pour logger le training
            feature_indices: Mapping nom_feature -> index dans observation
        """
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        self.eval_enabled = eval_enabled
        self.train_enabled = train_enabled
        self.train_log_interval = train_log_interval
        
        # Mapping des features dans l'observation
        # Par défaut, assume un ordre standard
        self.feature_indices = feature_indices or {
            'price_diff': 0,      # eurusd_frac_diff
            'returns': 1,         # log returns
            'volatility': 2,      # ATR ou std
            'rsi': 3,             # RSI normalisé
            'macd': 4,            # MACD signal
            'ao': 5,              # Awesome Oscillator
        }
        
        # Compteurs
        self.eval_episode_count = 0
        self.train_episode_count = 0
        
        # Fichiers actuels
        self._current_eval_file = None
        self._current_eval_writer = None
        self._current_train_file = None
        self._current_train_writer = None
    
    def _compute_entropy(self, probs: np.ndarray) -> float:
        """Calcule l'entropie de la distribution."""
        # Éviter log(0)
        probs = np.clip(probs, 1e-8, 1.0)
        return -np.sum(probs * np.log(probs))
    
    def _compute_confidence(self, probs: np.ndarray) -> float:
        """
        Calcule la confiance: différence entre max_prob et second_max_prob.
        Plus la valeur est haute, plus l'agent est "sûr" de son choix.
        """
        sorted_probs = np.sort(probs)[::-1]
        return sorted_probs[0] - sorted_probs[1]
    
    def _extract_obs_features(self, obs: np.ndarray) -> Dict[str, float]:
        """
        Extrait les features clés de l'observation.
        
        Args:
            obs: Observation array (seq_len, n_features) ou (n_features,)
        """
        # Si séquence, prendre le dernier timestep
        if obs.ndim == 2:
            obs_last = obs[-1]  # Dernier timestep
            obs_flat = obs.flatten()
        else:
            obs_last = obs
            obs_flat = obs
        
        features = {}
        
        # Extraire les features spécifiques si disponibles
        for name, idx in self.feature_indices.items():
            if idx < len(obs_last):
                features[f'obs_{name}'] = float(obs_last[idx])
            else:
                features[f'obs_{name}'] = 0.0
        
        # Statistiques générales de l'observation
        features['obs_mean'] = float(np.mean(obs_flat))
        features['obs_std'] = float(np.std(obs_flat))
        features['obs_min'] = float(np.min(obs_flat))
        features['obs_max'] = float(np.max(obs_flat))
        
        return features
    
    # =========================================================================
    # Logging d'Évaluation
    # =========================================================================
    
    def start_eval_episode(self, timesteps: int, episode: int):
        """Démarre un nouvel épisode d'évaluation."""
        if not self.eval_enabled:
            return
        
        self.eval_episode_count += 1
        filename = f"eval_{timesteps:08d}_ep{episode:02d}.csv"
        filepath = self.log_dir / filename
        
        self._current_eval_file = open(filepath, 'w', newline='')
        self._current_eval_writer = csv.DictWriter(
            self._current_eval_file,
            fieldnames=self.EVAL_COLUMNS
        )
        self._current_eval_writer.writeheader()
        
        self._eval_step = 0
        self._eval_cum_reward = 0.0
    
    def log_eval_step(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        probs: np.ndarray,
        position: int,
        equity: float,
        n_trades: int,
        pnl_pips: float
    ):
        """Log un step d'évaluation avec observation space."""
        if not self.eval_enabled or self._current_eval_writer is None:
            return
        
        self._eval_cum_reward += reward
        
        # Extraire les features de l'observation
        obs_features = self._extract_obs_features(obs)
        
        # Calculer métriques de confiance
        max_prob = float(np.max(probs))
        entropy = self._compute_entropy(probs)
        confidence = self._compute_confidence(probs)
        
        row = {
            'step': self._eval_step,
            'timestamp': datetime.now().isoformat(),
            'action': action,
            'action_name': self.ACTION_NAMES.get(action, 'UNKNOWN'),
            'reward': f'{reward:.4f}',
            'cum_reward': f'{self._eval_cum_reward:.4f}',
            'prob_short': f'{probs[0]:.4f}',
            'prob_hold': f'{probs[1]:.4f}',
            'prob_long': f'{probs[2]:.4f}',
            'max_prob': f'{max_prob:.4f}',
            'entropy': f'{entropy:.4f}',
            'confidence': f'{confidence:.4f}',
            'position': position,
            'position_name': self.POSITION_NAMES.get(position, 'UNKNOWN'),
            'equity': f'{equity:.2f}',
            'n_trades': n_trades,
            'pnl_pips': f'{pnl_pips:.2f}',
            # Features d'observation
            'obs_price_diff': f'{obs_features.get("obs_price_diff", 0):.6f}',
            'obs_returns': f'{obs_features.get("obs_returns", 0):.6f}',
            'obs_volatility': f'{obs_features.get("obs_volatility", 0):.6f}',
            'obs_rsi': f'{obs_features.get("obs_rsi", 0):.4f}',
            'obs_macd': f'{obs_features.get("obs_macd", 0):.6f}',
            'obs_ao': f'{obs_features.get("obs_ao", 0):.6f}',
            'obs_mean': f'{obs_features.get("obs_mean", 0):.6f}',
            'obs_std': f'{obs_features.get("obs_std", 0):.6f}',
            'obs_min': f'{obs_features.get("obs_min", 0):.6f}',
            'obs_max': f'{obs_features.get("obs_max", 0):.6f}',
        }
        
        self._current_eval_writer.writerow(row)
        self._eval_step += 1
    
    def end_eval_episode(self):
        """Termine l'épisode d'évaluation."""
        if self._current_eval_file:
            self._current_eval_file.close()
            self._current_eval_file = None
            self._current_eval_writer = None
    
    # =========================================================================
    # Logging de Training
    # =========================================================================
    
    def should_log_train_episode(self, episode: int) -> bool:
        """Vérifie si cet épisode de training doit être loggé."""
        return self.train_enabled and (episode % self.train_log_interval == 0)
    
    def start_train_episode(self, timesteps: int, episode: int):
        """Démarre un nouvel épisode de training."""
        if not self.train_enabled:
            return
        
        self.train_episode_count += 1
        filename = f"train_{timesteps:08d}_ep{episode:04d}.csv"
        filepath = self.log_dir / filename
        
        self._current_train_file = open(filepath, 'w', newline='')
        self._current_train_writer = csv.DictWriter(
            self._current_train_file,
            fieldnames=self.TRAIN_COLUMNS
        )
        self._current_train_writer.writeheader()
        
        self._train_step = 0
        self._train_cum_reward = 0.0
        self._train_episode_step = 0
    
    def log_train_step(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        value: float,
        log_prob: float,
        advantage: float,
        return_target: float,
        probs: np.ndarray,
        position: int,
        equity: float,
        n_trades: int,
        td_error: float = 0.0,
        gae_delta: float = 0.0
    ):
        """Log un step de training avec toutes les métriques PPO."""
        if not self.train_enabled or self._current_train_writer is None:
            return
        
        self._train_cum_reward += reward
        
        # Extraire les features
        obs_features = self._extract_obs_features(obs)
        
        # Métriques de confiance
        max_prob = float(np.max(probs))
        entropy = self._compute_entropy(probs)
        confidence = self._compute_confidence(probs)
        
        row = {
            'step': self._train_step,
            'timestamp': datetime.now().isoformat(),
            'episode_step': self._train_episode_step,
            'action': action,
            'action_name': self.ACTION_NAMES.get(action, 'UNKNOWN'),
            'reward': f'{reward:.4f}',
            'cum_reward': f'{self._train_cum_reward:.4f}',
            'prob_short': f'{probs[0]:.4f}',
            'prob_hold': f'{probs[1]:.4f}',
            'prob_long': f'{probs[2]:.4f}',
            'max_prob': f'{max_prob:.4f}',
            'entropy': f'{entropy:.4f}',
            'confidence': f'{confidence:.4f}',
            'value': f'{value:.4f}',
            'log_prob': f'{log_prob:.4f}',
            'advantage': f'{advantage:.4f}',
            'return_target': f'{return_target:.4f}',
            'td_error': f'{td_error:.4f}',
            'gae_delta': f'{gae_delta:.4f}',
            'position': position,
            'equity': f'{equity:.2f}',
            'n_trades': n_trades,
            'obs_price_diff': f'{obs_features.get("obs_price_diff", 0):.6f}',
            'obs_returns': f'{obs_features.get("obs_returns", 0):.6f}',
            'obs_volatility': f'{obs_features.get("obs_volatility", 0):.6f}',
            'obs_mean': f'{obs_features.get("obs_mean", 0):.6f}',
            'obs_std': f'{obs_features.get("obs_std", 0):.6f}',
        }
        
        self._current_train_writer.writerow(row)
        self._train_step += 1
        self._train_episode_step += 1
    
    def end_train_episode(self):
        """Termine l'épisode de training."""
        if self._current_train_file:
            self._current_train_file.close()
            self._current_train_file = None
            self._current_train_writer = None
    
    def new_episode(self):
        """Appelé au début d'un nouvel épisode de training."""
        self._train_episode_step = 0
    
    # =========================================================================
    # Méthodes utilitaires
    # =========================================================================
    
    def close(self):
        """Ferme tous les fichiers ouverts."""
        self.end_eval_episode()
        self.end_train_episode()
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False


class RolloutLogger:
    """
    Logger spécialisé pour capturer les données pendant collect_rollouts.
    Stocke les données en mémoire puis écrit après le calcul GAE.
    """
    
    def __init__(self):
        self.data = []
        self.enabled = False
    
    def enable(self, timesteps: int, episode: int, log_dir: str = "debug_logs"):
        """Active le logging pour cet épisode."""
        self.enabled = True
        self.data = []
        self.timesteps = timesteps
        self.episode = episode
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
    
    def disable(self):
        """Désactive le logging."""
        self.enabled = False
        self.data = []
    
    def add_step(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        value: float,
        log_prob: float,
        probs: np.ndarray,
        position: int,
        equity: float,
        n_trades: int
    ):
        """Stocke les données d'un step (sans advantage/return qui seront ajoutés après)."""
        if not self.enabled:
            return
        
        self.data.append({
            'obs': obs.copy(),
            'action': action,
            'reward': reward,
            'value': value,
            'log_prob': log_prob,
            'probs': probs.copy(),
            'position': position,
            'equity': equity,
            'n_trades': n_trades,
        })
    
    def finalize_and_write(
        self,
        advantages: np.ndarray,
        returns: np.ndarray,
        feature_indices: Optional[Dict[str, int]] = None
    ):
        """
        Finalise le logging en ajoutant les advantages/returns et écrit le CSV.
        
        Cette méthode doit être appelée APRÈS le calcul GAE.
        """
        if not self.enabled or len(self.data) == 0:
            return
        
        feature_indices = feature_indices or {
            'price_diff': 0,
            'returns': 1,
            'volatility': 2,
        }
        
        # Créer le fichier
        filename = f"train_{self.timesteps:08d}_ep{self.episode:04d}.csv"
        filepath = self.log_dir / filename
        
        columns = [
            'step', 'action', 'action_name', 'reward', 'cum_reward',
            'prob_short', 'prob_hold', 'prob_long',
            'max_prob', 'entropy', 'confidence',
            'value', 'log_prob', 'advantage', 'return_target',
            'position', 'equity', 'n_trades',
            'obs_mean', 'obs_std', 'obs_min', 'obs_max'
        ]
        
        ACTION_NAMES = {0: 'SHORT', 1: 'HOLD', 2: 'LONG'}
        
        with open(filepath, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
            
            cum_reward = 0.0
            
            for i, step_data in enumerate(self.data):
                cum_reward += step_data['reward']
                probs = step_data['probs']
                obs = step_data['obs']
                
                # Calculer métriques
                max_prob = float(np.max(probs))
                probs_clipped = np.clip(probs, 1e-8, 1.0)
                entropy = -np.sum(probs_clipped * np.log(probs_clipped))
                sorted_probs = np.sort(probs)[::-1]
                confidence = sorted_probs[0] - sorted_probs[1]
                
                # Stats observation
                obs_flat = obs.flatten() if obs.ndim > 1 else obs
                
                row = {
                    'step': i,
                    'action': step_data['action'],
                    'action_name': ACTION_NAMES.get(step_data['action'], 'UNK'),
                    'reward': f"{step_data['reward']:.4f}",
                    'cum_reward': f"{cum_reward:.4f}",
                    'prob_short': f"{probs[0]:.4f}",
                    'prob_hold': f"{probs[1]:.4f}",
                    'prob_long': f"{probs[2]:.4f}",
                    'max_prob': f"{max_prob:.4f}",
                    'entropy': f"{entropy:.4f}",
                    'confidence': f"{confidence:.4f}",
                    'value': f"{step_data['value']:.4f}",
                    'log_prob': f"{step_data['log_prob']:.4f}",
                    'advantage': f"{advantages[i]:.4f}",
                    'return_target': f"{returns[i]:.4f}",
                    'position': step_data['position'],
                    'equity': f"{step_data['equity']:.2f}",
                    'n_trades': step_data['n_trades'],
                    'obs_mean': f"{np.mean(obs_flat):.6f}",
                    'obs_std': f"{np.std(obs_flat):.6f}",
                    'obs_min': f"{np.min(obs_flat):.6f}",
                    'obs_max': f"{np.max(obs_flat):.6f}",
                }
                
                writer.writerow(row)
        
        self.disable()