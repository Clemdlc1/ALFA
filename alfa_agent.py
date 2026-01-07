"""
ALFA Agent - Bi-LSTM + Multi-Head Attention + PPO
=================================================
Agent de trading utilisant:
- Bi-LSTM pour capturer les dependances temporelles
- Multi-Head Attention pour ponderer les timesteps importants
- PPO pour l'apprentissage stable

Author: ALFA Project
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from typing import Dict, Tuple, Optional, List, Any
from pathlib import Path
import logging
from dataclasses import dataclass
from collections import deque
import time

# Configuration du logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Import du logger CSV debug (optionnel)
try:
    from debug_csv_logger import DebugCSVLogger, RolloutLogger
    DEBUG_CSV_AVAILABLE = True
except ImportError:
    DEBUG_CSV_AVAILABLE = False
    DebugCSVLogger = None
    RolloutLogger = None


# ============================================================
# Architecture Neuronale
# ============================================================

class MultiHeadAttention(nn.Module):
    """
    Multi-Head Self-Attention pour sequences temporelles.
    
    Permet au modele de ponderer l'importance de differents
    timesteps dans la sequence.
    """
    
    def __init__(
        self,
        embed_dim: int,
        num_heads: int = 4,
        dropout: float = 0.1
    ):
        super().__init__()
        
        assert embed_dim % num_heads == 0, "embed_dim doit etre divisible par num_heads"
        
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        # Projections Q, K, V
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        
        # Projection de sortie
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        
        self.dropout = nn.Dropout(dropout)
        
        # Pour visualisation (optionnel)
        self.attention_weights = None
    
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: Tensor (batch, seq_len, embed_dim)
            mask: Optionnel, masque d'attention
            
        Returns:
            Tensor (batch, seq_len, embed_dim)
        """
        batch_size, seq_len, _ = x.shape
        
        # Projections
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        
        # Reshape pour multi-head: (batch, num_heads, seq_len, head_dim)
        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Attention scores: (batch, num_heads, seq_len, seq_len)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        
        # Softmax et dropout
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # Sauvegarder pour visualisation
        self.attention_weights = attn_weights.detach()
        
        # Appliquer l'attention aux valeurs
        context = torch.matmul(attn_weights, v)
        
        # Reshape: (batch, seq_len, embed_dim)
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, self.embed_dim)
        
        # Projection de sortie
        output = self.out_proj(context)
        
        return output


class BiLSTMAttentionNetwork(nn.Module):
    """
    Architecture Bi-LSTM + Multi-Head Attention pour le trading.
    
    Structure:
    1. Input Dropout
    2. Bi-LSTM (2 couches)
    3. Multi-Head Attention
    4. Global Average Pooling
    5. Actor-Critic heads
    """
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        
        # Configuration
        model_config = config.get('model', {})
        env_config = config.get('environment', {})
        
        # Dimensions d'entree
        self.input_dim = len(env_config.get('features', [])) or 18
        self.sequence_length = env_config.get('sequence_length', 60)
        
        # LSTM config
        lstm_config = model_config.get('lstm', {})
        self.hidden_size = lstm_config.get('hidden_size', 64)
        self.num_layers = lstm_config.get('num_layers', 2)
        self.lstm_dropout = lstm_config.get('dropout', 0.3)
        self.bidirectional = lstm_config.get('bidirectional', True)
        
        # Attention config
        attn_config = model_config.get('attention', {})
        self.num_heads = attn_config.get('num_heads', 4)
        self.attn_dropout = attn_config.get('dropout', 0.1)
        
        # Regularisation
        reg_config = model_config.get('regularization', {})
        self.input_dropout_rate = reg_config.get('input_dropout', 0.3)
        
        # Actor/Critic config
        actor_config = model_config.get('actor', {})
        critic_config = model_config.get('critic', {})
        
        # Calculer les dimensions
        self.lstm_output_dim = self.hidden_size * (2 if self.bidirectional else 1)
        
        # Couches
        self.input_dropout = nn.Dropout(self.input_dropout_rate)
        
        # Bi-LSTM
        self.lstm = nn.LSTM(
            input_size=self.input_dim,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=self.lstm_dropout if self.num_layers > 1 else 0,
            bidirectional=self.bidirectional
        )
        
        # Layer Normalization apres LSTM
        self.lstm_norm = nn.LayerNorm(self.lstm_output_dim)
        
        # Multi-Head Attention
        self.attention = MultiHeadAttention(
            embed_dim=self.lstm_output_dim,
            num_heads=self.num_heads,
            dropout=self.attn_dropout
        )
        
        # Layer Normalization apres Attention (residual connection)
        self.attn_norm = nn.LayerNorm(self.lstm_output_dim)
        
        # Actor head (policy)
        actor_dims = actor_config.get('hidden_dims', [128, 64])
        self.actor = self._build_mlp(
            self.lstm_output_dim,
            actor_dims,
            output_dim=3,  # 3 actions: SHORT, HOLD, LONG
            activation=actor_config.get('activation', 'relu')
        )
        
        # Critic head (value function)
        critic_dims = critic_config.get('hidden_dims', [128, 64])
        self.critic = self._build_mlp(
            self.lstm_output_dim,
            critic_dims,
            output_dim=1,
            activation=critic_config.get('activation', 'relu')
        )
        
        # Initialisation des poids
        self._init_weights()
        
        logger.info(f"BiLSTMAttentionNetwork cree: input={self.input_dim}, "
                   f"hidden={self.hidden_size}, heads={self.num_heads}")
    
    def _build_mlp(
        self,
        input_dim: int,
        hidden_dims: List[int],
        output_dim: int,
        activation: str = 'relu'
    ) -> nn.Sequential:
        """Construit un MLP avec les dimensions specifiees."""
        layers = []
        prev_dim = input_dim
        
        act_fn = nn.ReLU if activation == 'relu' else nn.Tanh
        
        for dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, dim))
            layers.append(act_fn())
            layers.append(nn.Dropout(0.1))
            prev_dim = dim
        
        layers.append(nn.Linear(prev_dim, output_dim))
        
        return nn.Sequential(*layers)
    
    def _init_weights(self):
        """Initialisation orthogonale des poids (recommande pour RL)."""
        for name, param in self.named_parameters():
            if 'weight' in name and param.dim() >= 2:
                # Initialisation orthogonale uniquement pour tenseurs 2D+
                if 'lstm' in name:
                    nn.init.orthogonal_(param)
                else:
                    nn.init.orthogonal_(param, gain=np.sqrt(2))
            elif 'bias' in name:
                nn.init.zeros_(param)
    
    def forward(
        self,
        x: torch.Tensor,
        hidden: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, Tuple]:
        """
        Forward pass.
        
        Args:
            x: Tensor (batch, seq_len, input_dim)
            hidden: Etat cache LSTM optionnel
            
        Returns:
            action_logits: (batch, 3)
            value: (batch, 1)
            hidden: Etat cache LSTM
        """
        batch_size = x.size(0)
        
        # Input dropout
        x = self.input_dropout(x)
        
        # Bi-LSTM
        if hidden is None:
            lstm_out, hidden = self.lstm(x)
        else:
            lstm_out, hidden = self.lstm(x, hidden)
        
        # Layer Norm
        lstm_out = self.lstm_norm(lstm_out)
        
        # Multi-Head Attention avec residual connection
        attn_out = self.attention(lstm_out)
        attn_out = self.attn_norm(lstm_out + attn_out)
        
        # Global Average Pooling sur la dimension temporelle
        pooled = attn_out.mean(dim=1)  # (batch, lstm_output_dim)
        
        # Actor et Critic
        action_logits = self.actor(pooled)
        value = self.critic(pooled)
        
        return action_logits, value, hidden
    
    def get_action_and_value(
        self,
        x: torch.Tensor,
        action: Optional[torch.Tensor] = None,
        hidden: Optional[Tuple] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Tuple]:
        """
        Retourne l'action, log_prob, entropie et valeur.
        
        Utilise pendant le rollout et l'update PPO.
        """
        action_logits, value, hidden = self.forward(x, hidden)
        
        # Distribution categorielle
        probs = F.softmax(action_logits, dim=-1)
        dist = Categorical(probs)
        
        if action is None:
            action = dist.sample()
        
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        
        return action, log_prob, entropy, value.squeeze(-1), hidden
    
    def get_value(self, x: torch.Tensor, hidden: Optional[Tuple] = None) -> torch.Tensor:
        """Retourne uniquement la value (pour bootstrap)."""
        _, value, _ = self.forward(x, hidden)
        return value.squeeze(-1)


# ============================================================
# Buffer de Rollout
# ============================================================



@dataclass
class RolloutBuffer:
    """
    Buffer pour stocker les transitions pendant le rollout.
    
    VERSION CORRIGEE: Stocke également les advantages et returns
    après le calcul GAE pour éviter le double calcul.
    """
    
    observations: List[np.ndarray] = None
    actions: List[int] = None
    rewards: List[float] = None
    values: List[float] = None
    log_probs: List[float] = None
    dones: List[bool] = None
    # NOUVEAU: Stockage des advantages et returns après GAE
    advantages: np.ndarray = None
    returns: np.ndarray = None
    gae_computed: bool = False
    
    def __post_init__(self):
        self.reset()
    
    def reset(self):
        self.observations = []
        self.actions = []
        self.rewards = []
        self.values = []
        self.log_probs = []
        self.dones = []
        self.advantages = None
        self.returns = None
        self.gae_computed = False
    
    def add(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        value: float,
        log_prob: float,
        done: bool
    ):
        self.observations.append(obs)
        self.actions.append(action)
        self.rewards.append(reward)
        self.values.append(value)
        self.log_probs.append(log_prob)
        self.dones.append(done)
    
    def store_gae(self, advantages: np.ndarray, returns: np.ndarray):
        """
        Stocke les advantages et returns calculés par GAE.
        Cette méthode doit être appelée APRÈS _compute_gae dans collect_rollouts.
        """
        self.advantages = advantages.copy()
        self.returns = returns.copy()
        self.gae_computed = True
    
    def __len__(self):
        return len(self.rewards)
    
    def get_batches(
        self,
        advantages: np.ndarray,
        returns: np.ndarray,
        batch_size: int,
        device: torch.device
    ):
        """Genere des mini-batches pour l'update PPO."""
        n_samples = len(self)
        indices = np.random.permutation(n_samples)
        
        for start in range(0, n_samples, batch_size):
            end = start + batch_size
            batch_indices = indices[start:end]
            
            yield (
                torch.FloatTensor(np.array([self.observations[i] for i in batch_indices])).to(device),
                torch.LongTensor([self.actions[i] for i in batch_indices]).to(device),
                torch.FloatTensor([self.log_probs[i] for i in batch_indices]).to(device),
                torch.FloatTensor(advantages[batch_indices]).to(device),
                torch.FloatTensor(returns[batch_indices]).to(device),
            )


# ============================================================
# Agent PPO
# ============================================================

class ALFAAgent:
    """
    Agent ALFA utilisant PPO pour l'apprentissage.
    
    Features:
    - Bi-LSTM + Multi-Head Attention
    - GAE pour estimation des avantages
    - PPO clipping pour updates stables
    - Support checkpoint/resume
    - Debug CSV logging (probabilités, advantages, observations)
    """
    
    def __init__(
        self,
        config: Dict[str, Any],
        device: Optional[torch.device] = None,
        debug_csv_logger: Optional['DebugCSVLogger'] = None,
        debug_logging: bool = False
    ):
        self.config = config
        
        # Device
        if device is None:
            use_cuda = config.get('device', {}).get('use_cuda', True)
            cuda_device = config.get('device', {}).get('cuda_device', 0)
            self.device = torch.device(
                f"cuda:{cuda_device}" if use_cuda and torch.cuda.is_available() else "cpu"
            )
        else:
            self.device = device
        
        logger.info(f"Device: {self.device}")
        
        # Debug CSV Logger
        self.debug_logging = debug_logging
        if debug_csv_logger is not None:
            self.debug_csv_logger = debug_csv_logger
        elif debug_logging and DEBUG_CSV_AVAILABLE:
            from debug_csv_logger import DebugCSVLogger
            self.debug_csv_logger = DebugCSVLogger(
                log_dir="debug_logs",
                eval_enabled=True,
                train_enabled=True,
                train_log_interval=10
            )
            logger.info("Debug CSV logging: ENABLED (debug_logs/)")
        else:
            self.debug_csv_logger = None
        
        self.rollout_logger = RolloutLogger() if DEBUG_CSV_AVAILABLE else None
        
        # PPO config
        ppo_config = config.get('ppo', {})
        self.learning_rate = ppo_config.get('learning_rate', 3e-4)
        self.gamma = ppo_config.get('gamma', 0.99)
        self.gae_lambda = ppo_config.get('gae_lambda', 0.95)
        self.clip_range = ppo_config.get('clip_range', 0.2)
        self.clip_range_vf = ppo_config.get('clip_range_vf', None)
        self.entropy_coef = ppo_config.get('entropy_coef', 0.01)
        self.value_coef = ppo_config.get('value_coef', 0.5)
        self.max_grad_norm = ppo_config.get('max_grad_norm', 0.5)
        self.n_epochs = ppo_config.get('n_epochs', 10)
        self.batch_size = ppo_config.get('batch_size', 64)
        self.n_steps = ppo_config.get('n_steps', 2048)
        self.normalize_advantage = ppo_config.get('normalize_advantage', True)
        self.target_kl = ppo_config.get('target_kl', 0.03)
        
        # Learning rate schedule
        self.lr_schedule = ppo_config.get('lr_schedule', 'linear')
        self.min_lr = ppo_config.get('min_lr', 1e-5)
        
        # Network
        self.network = BiLSTMAttentionNetwork(config).to(self.device)
        
        # Optimizer avec weight decay (L2)
        l2_weight = config.get('model', {}).get('regularization', {}).get('l2_weight', 0.001)
        self.optimizer = torch.optim.Adam(
            self.network.parameters(),
            lr=self.learning_rate,
            weight_decay=l2_weight,
            eps=1e-5
        )
        
        # Scheduler
        training_config = config.get('training', {})
        total_timesteps = training_config.get('total_timesteps', 1_000_000)
        self.total_updates = total_timesteps // self.n_steps
        
        if self.lr_schedule == 'linear':
            self.scheduler = torch.optim.lr_scheduler.LinearLR(
                self.optimizer,
                start_factor=1.0,
                end_factor=self.min_lr / self.learning_rate,
                total_iters=self.total_updates
            )
        elif self.lr_schedule == 'cosine':
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=self.total_updates,
                eta_min=self.min_lr
            )
        else:
            self.scheduler = None
        
        # Buffer
        self.buffer = RolloutBuffer()
        
        # Metriques
        self.num_updates = 0
        self.num_timesteps = 0
        self.episode_rewards = deque(maxlen=100)
        self.episode_lengths = deque(maxlen=100)
        
        # Pour logging
        self.last_log_stats = {}
    
    def predict(
        self,
        obs: np.ndarray,
        deterministic: bool = False
    ) -> Tuple[int, Optional[float]]:
        """
        Predit une action pour une observation.
        
        Args:
            obs: Observation (seq_len, n_features) ou (batch, seq_len, n_features)
            deterministic: Si True, retourne l'action avec la plus haute probabilite
            
        Returns:
            action, value
        """
        self.network.eval()
        
        with torch.no_grad():
            # Ajouter dimension batch si necessaire
            if obs.ndim == 2:
                obs = obs[np.newaxis, ...]
            
            obs_tensor = torch.FloatTensor(obs).to(self.device)
            action_logits, value, _ = self.network(obs_tensor)
            
            probs = F.softmax(action_logits, dim=-1)
            
            # FIX: Si la distribution est quasi-uniforme en mode déterministe,
            # utiliser le sampling pour éviter le HOLD systématique
            if deterministic:
                entropy = -(probs * torch.log(probs + 1e-8)).sum(dim=-1)
                max_entropy = np.log(3)  # Entropie max pour 3 actions
                
                if entropy.item() > 0.95 * max_entropy:
                    # Distribution quasi-uniforme: utiliser sampling
                    dist = Categorical(probs)
                    action = dist.sample()
                else:
                    action = probs.argmax(dim=-1)
            else:
                dist = Categorical(probs)
                action = dist.sample()
        
        return action.cpu().item(), value.cpu().item()
    
    def get_action_probs(self, obs: np.ndarray) -> np.ndarray:
        """
        Retourne les probabilités d'action pour une observation.
        
        IMPORTANT: Cette méthode recalcule les probabilités à chaque appel,
        elle doit être utilisée pour le logging CSV afin d'avoir des valeurs
        différentes à chaque step.
        """
        self.network.eval()
        
        with torch.no_grad():
            if obs.ndim == 2:
                obs = obs[np.newaxis, ...]
            
            obs_tensor = torch.FloatTensor(obs).to(self.device)
            action_logits, _, _ = self.network(obs_tensor)
            probs = F.softmax(action_logits, dim=-1)
        
        return probs.cpu().numpy()[0]
    
    def collect_rollouts(
        self,
        env,
        n_steps: int,
        show_progress: bool = False,
        log_episode: int = None  # Pour le logging CSV
    ) -> Dict[str, float]:
        """
        Collecte n_steps d'experience.
        
        CORRECTION: Les advantages et returns sont stockés dans le buffer
        après le calcul GAE pour être réutilisés dans update().
        
        Returns:
            Statistiques du rollout
        """
        self.network.eval()
        self.buffer.reset()
        
        obs, info = env.reset()
        episode_reward = 0
        episode_length = 0
        
        # Activer le logging CSV si demandé
        should_log = (log_episode is not None and 
                      self.rollout_logger is not None and
                      log_episode % 10 == 0)  # Log every 10 episodes
        
        if should_log:
            self.rollout_logger.enable(self.num_timesteps, log_episode)
        
        # Progress bar optionnelle
        iterator = range(n_steps)
        if show_progress:
            try:
                from tqdm import tqdm
                iterator = tqdm(iterator, desc="Rollout", leave=False, ncols=80)
            except ImportError:
                pass
        
        for _ in iterator:
            with torch.no_grad():
                obs_tensor = torch.FloatTensor(obs[np.newaxis, ...]).to(self.device)
                action, log_prob, _, value, _ = self.network.get_action_and_value(obs_tensor)
                
                # Récupérer les probabilités pour le logging
                action_logits, _, _ = self.network(obs_tensor)
                probs = F.softmax(action_logits, dim=-1).cpu().numpy()[0]
            
            action = action.cpu().item()
            log_prob = log_prob.cpu().item()
            value = value.cpu().item()
            
            # Executer l'action
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            # Stocker la transition
            self.buffer.add(obs, action, reward, value, log_prob, done)
            
            # Logging CSV (données brutes, advantages seront ajoutées après GAE)
            if should_log:
                metrics = env.get_metrics() if hasattr(env, 'get_metrics') else {}
                self.rollout_logger.add_step(
                    obs=obs,
                    action=action,
                    reward=reward,
                    value=value,
                    log_prob=log_prob,
                    probs=probs,
                    position=info.get('position', 0),
                    equity=metrics.get('equity', 10000.0),
                    n_trades=metrics.get('n_trades', 0)
                )
            
            episode_reward += reward
            episode_length += 1
            self.num_timesteps += 1
            
            if done:
                self.episode_rewards.append(episode_reward)
                self.episode_lengths.append(episode_length)
                obs, info = env.reset()
                episode_reward = 0
                episode_length = 0
            else:
                obs = next_obs
        
        # Calculer la value du dernier etat (pour bootstrap)
        with torch.no_grad():
            obs_tensor = torch.FloatTensor(obs[np.newaxis, ...]).to(self.device)
            last_value = self.network.get_value(obs_tensor).cpu().item()
        
        # Calculer les advantages et returns avec GAE
        advantages, returns = self._compute_gae(last_value)
        
        # CORRECTION CRITIQUE: Stocker dans le buffer pour réutilisation dans update()
        self.buffer.store_gae(advantages, returns)
        
        # Finaliser le logging CSV APRÈS le calcul GAE
        if should_log and self.rollout_logger is not None:
            self.rollout_logger.finalize_and_write(advantages, returns)
        
        # Calculer distribution des actions
        actions = np.array(self.buffer.actions)
        action_counts = np.bincount(actions, minlength=3)
        action_pct = action_counts / len(actions) * 100
        
        return {
            'mean_reward': np.mean(self.episode_rewards) if self.episode_rewards else 0,
            'mean_length': np.mean(self.episode_lengths) if self.episode_lengths else 0,
            'n_episodes': len(self.episode_rewards),
            'last_ep_reward': self.episode_rewards[-1] if self.episode_rewards else 0,
            'action_short_pct': action_pct[0],
            'action_hold_pct': action_pct[1],
            'action_long_pct': action_pct[2],
            'mean_step_reward': np.mean(self.buffer.rewards),
            'total_step_reward': np.sum(self.buffer.rewards),
        }
    
    def _compute_gae(self, last_value: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calcule les Generalized Advantage Estimates.
        """
        rewards = np.array(self.buffer.rewards)
        values = np.array(self.buffer.values)
        dones = np.array(self.buffer.dones)
        
        n_steps = len(rewards)
        advantages = np.zeros(n_steps)
        last_gae = 0
        
        # Parcourir en sens inverse
        for t in reversed(range(n_steps)):
            if t == n_steps - 1:
                next_value = last_value
                next_non_terminal = 1.0 - float(dones[t])
            else:
                next_value = values[t + 1]
                next_non_terminal = 1.0 - float(dones[t])
            
            delta = rewards[t] + self.gamma * next_value * next_non_terminal - values[t]
            advantages[t] = last_gae = delta + self.gamma * self.gae_lambda * next_non_terminal * last_gae
        
        returns = advantages + values
        
        return advantages, returns
    
    def update(self) -> Dict[str, float]:
        """
        Met a jour le reseau avec PPO.
        
        CORRECTION: Utilise les advantages/returns déjà calculés et stockés
        dans le buffer par collect_rollouts(), au lieu de recalculer avec last_value=0.
        
        Returns:
            Statistiques de l'update
        """
        self.network.train()
        
        # CORRECTION CRITIQUE: Utiliser les advantages/returns du buffer
        # au lieu de recalculer avec last_value=0
        if self.buffer.gae_computed:
            advantages = self.buffer.advantages
            returns = self.buffer.returns
        else:
            # Fallback: recalculer (ne devrait pas arriver si le code est correct)
            logger.warning("GAE non calculé dans le buffer, recalcul avec last_value=0")
            advantages, returns = self._compute_gae(0)
        
        # Normaliser les advantages
        if self.normalize_advantage and len(advantages) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # Stats pour logging
        pg_losses = []
        value_losses = []
        entropy_losses = []
        clip_fractions = []
        approx_kl_divs = []
        
        # Multiple epochs sur les donnees
        for epoch in range(self.n_epochs):
            for batch in self.buffer.get_batches(
                advantages, returns, self.batch_size, self.device
            ):
                obs_batch, actions_batch, old_log_probs, adv_batch, returns_batch = batch
                
                # Forward pass
                _, new_log_probs, entropy, new_values, _ = self.network.get_action_and_value(
                    obs_batch, actions_batch
                )
                
                # Ratio pour PPO
                ratio = torch.exp(new_log_probs - old_log_probs)
                
                # Clipped surrogate loss
                pg_loss1 = -adv_batch * ratio
                pg_loss2 = -adv_batch * torch.clamp(ratio, 1 - self.clip_range, 1 + self.clip_range)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()
                
                # Value loss
                if self.clip_range_vf is not None:
                    # Clipped value loss
                    old_values = torch.FloatTensor(
                        [self.buffer.values[i] for i in range(len(obs_batch))]
                    ).to(self.device)
                    value_clipped = old_values + torch.clamp(
                        new_values - old_values, -self.clip_range_vf, self.clip_range_vf
                    )
                    value_loss1 = F.mse_loss(new_values, returns_batch)
                    value_loss2 = F.mse_loss(value_clipped, returns_batch)
                    value_loss = torch.max(value_loss1, value_loss2)
                else:
                    value_loss = F.mse_loss(new_values, returns_batch)
                
                # Entropy loss
                entropy_loss = -entropy.mean()
                
                # Total loss
                loss = pg_loss + self.value_coef * value_loss + self.entropy_coef * entropy_loss
                
                # Backward
                self.optimizer.zero_grad()
                loss.backward()
                
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(self.network.parameters(), self.max_grad_norm)
                
                self.optimizer.step()
                
                # Stats
                with torch.no_grad():
                    pg_losses.append(pg_loss.item())
                    value_losses.append(value_loss.item())
                    entropy_losses.append(entropy_loss.item())
                    
                    clip_fraction = ((ratio - 1).abs() > self.clip_range).float().mean().item()
                    clip_fractions.append(clip_fraction)
                    
                    approx_kl = ((ratio - 1) - (new_log_probs - old_log_probs)).mean().item()
                    approx_kl_divs.append(approx_kl)
            
            # Early stopping si KL trop grand
            if self.target_kl is not None and np.mean(approx_kl_divs) > self.target_kl:
                logger.debug(f"Early stopping epoch {epoch} due to KL divergence")
                break
        
        # Learning rate schedule
        if self.scheduler:
            self.scheduler.step()
        
        self.num_updates += 1
        
        return {
            'policy_loss': np.mean(pg_losses),
            'value_loss': np.mean(value_losses),
            'entropy': -np.mean(entropy_losses),
            'clip_fraction': np.mean(clip_fractions),
            'approx_kl': np.mean(approx_kl_divs),
            'learning_rate': self.optimizer.param_groups[0]['lr'],
        }
    
    def evaluate(
        self,
        env,
        n_episodes: int = 10,
        max_steps_per_episode: int = 5000,
        log_to_csv: bool = False,
        timesteps: int = 0
    ) -> Dict[str, float]:
        """
        Evalue l'agent sur plusieurs episodes.
        
        CORRECTION: Log les probabilités à CHAQUE step (pas une seule fois).
        
        Args:
            env: Environnement d'evaluation
            n_episodes: Nombre d'episodes
            max_steps_per_episode: Limite de steps par episode
            log_to_csv: Si True, génère des fichiers CSV pour le debug
            timesteps: Timestep actuel (pour nommer les fichiers CSV)
        """
        self.network.eval()
        
        episode_rewards = []
        episode_sharpes = []
        episode_max_dds = []
        episode_trades = []
        episode_win_rates = []
        episode_pnl_pips = []
        
        # Distribution des actions sur tous les épisodes
        all_action_counts = np.zeros(3)
        
        logger.info(f"[EVAL] Debut evaluation ({n_episodes} episodes, max {max_steps_per_episode} steps/ep)")
        
        for ep in range(n_episodes):
            # Reset avec seed déterministe
            seed = 42 + ep + timesteps // 10000
            obs, info = env.reset(seed=seed)
            done = False
            total_reward = 0
            steps = 0
            episode_action_counts = np.zeros(3)
            
            # Démarrer le logging CSV pour cet épisode
            if log_to_csv and self.debug_csv_logger is not None:
                self.debug_csv_logger.start_eval_episode(timesteps, ep)
            
            while not done and steps < max_steps_per_episode:
                # CORRECTION: Calculer les probabilités à CHAQUE step
                probs = self.get_action_probs(obs)
                
                action, _ = self.predict(obs, deterministic=True)
                next_obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                total_reward += reward
                steps += 1
                
                episode_action_counts[action] += 1
                
                # Logging CSV avec probabilités fraîchement calculées
                if log_to_csv and self.debug_csv_logger is not None:
                    metrics = env.get_metrics() if hasattr(env, 'get_metrics') else {}
                    self.debug_csv_logger.log_eval_step(
                        obs=obs,
                        action=action,
                        reward=reward,
                        probs=probs,  # Probabilités recalculées à chaque step!
                        position=info.get('position', 0),
                        equity=metrics.get('equity', 10000.0),
                        n_trades=metrics.get('n_trades', 0),
                        pnl_pips=metrics.get('total_trade_pnl_pips', 0.0)
                    )
                
                obs = next_obs
            
            # Fin du logging CSV pour cet épisode
            if log_to_csv and self.debug_csv_logger is not None:
                self.debug_csv_logger.end_eval_episode()
            
            episode_rewards.append(total_reward)
            all_action_counts += episode_action_counts
            
            # Recuperer les metriques de l'environnement
            metrics = env.get_metrics()
            episode_sharpes.append(metrics.get('sharpe_ratio', 0))
            episode_max_dds.append(metrics.get('max_drawdown', 0))
            episode_trades.append(metrics.get('n_trades', 0))
            episode_win_rates.append(metrics.get('trade_win_rate', 0))
            episode_pnl_pips.append(metrics.get('total_trade_pnl_pips', 0))
            
            logger.debug(f"[EVAL] Episode {ep+1}/{n_episodes}: reward={total_reward:.1f}, "
                        f"trades={metrics.get('n_trades', 0)}, "
                        f"WR={metrics.get('trade_win_rate', 0):.1%}")
        
        # Calculer la distribution des actions
        total_actions = all_action_counts.sum()
        action_pct = all_action_counts / total_actions * 100 if total_actions > 0 else np.zeros(3)
        
        return {
            'mean_reward': np.mean(episode_rewards),
            'std_reward': np.std(episode_rewards),
            'mean_sharpe': np.mean(episode_sharpes),
            'mean_max_dd': np.mean(episode_max_dds),
            'mean_trades': np.mean(episode_trades),
            'mean_win_rate': np.mean(episode_win_rates),
            'mean_pnl_pips': np.mean(episode_pnl_pips),
            'action_short_pct': action_pct[0],
            'action_hold_pct': action_pct[1],
            'action_long_pct': action_pct[2],
        }
    
    def save(self, path: str):
        """Sauvegarde le modele et l'etat de l'optimiseur."""
        path = Path(path)
        
        checkpoint = {
            'network_state_dict': self.network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'num_timesteps': self.num_timesteps,
            'num_updates': self.num_updates,
            'config': self.config,
        }
        
        torch.save(checkpoint, path)
        logger.info(f"Modele sauvegarde: {path}")
    
    def load(self, path: str, load_optimizer: bool = True):
        """Charge le modele depuis un checkpoint."""
        path = Path(path)
        
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint non trouve: {path}")
        
        checkpoint = torch.load(path, map_location=self.device)
        
        self.network.load_state_dict(checkpoint['network_state_dict'])
        
        if load_optimizer and 'optimizer_state_dict' in checkpoint:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if self.scheduler and checkpoint.get('scheduler_state_dict'):
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        self.num_timesteps = checkpoint.get('num_timesteps', 0)
        self.num_updates = checkpoint.get('num_updates', 0)
        
        logger.info(f"Modele charge: {path} (timesteps: {self.num_timesteps})")
    
    def set_debug_csv_logger(self, logger: 'DebugCSVLogger'):
        """Configure le logger CSV pour le debug."""
        self.debug_csv_logger = logger
    
    def learn(
        self,
        env,
        total_timesteps: int,
        callback=None,
        log_interval: int = 1,
        eval_env=None,
        eval_freq: int = 10000,
        n_eval_episodes: int = 10,
        save_freq: int = 50000,
        checkpoint_dir: str = "checkpoints",
        verbose: int = 1,
        debug_csv_log_dir: str = "debug_logs"
    ) -> Dict[str, List]:
        """
        Boucle d'entrainement principale.
        
        CORRECTION: Intègre le debug CSV logging pour le training et l'évaluation.
        
        Args:
            env: Environnement de training
            total_timesteps: Nombre total de timesteps
            callback: Callback optionnel
            log_interval: Intervalle de logging
            eval_env: Environnement d'evaluation
            eval_freq: Frequence d'evaluation
            n_eval_episodes: Episodes par evaluation
            save_freq: Frequence de sauvegarde
            checkpoint_dir: Repertoire des checkpoints
            verbose: Niveau de verbosite
            debug_csv_log_dir: Répertoire pour les CSV de debug
            
        Returns:
            Historique des metriques
        """
        history = {
            'timesteps': [],
            'mean_reward': [],
            'policy_loss': [],
            'value_loss': [],
            'entropy': [],
            'eval_reward': [],
            'eval_sharpe': [],
        }
        
        # Creer le repertoire de checkpoints
        checkpoint_path = Path(checkpoint_dir)
        checkpoint_path.mkdir(parents=True, exist_ok=True)
        
        # Initialiser le debug CSV logger si disponible
        if DEBUG_CSV_AVAILABLE and self.debug_csv_logger is None:
            from debug_csv_logger import DebugCSVLogger
            self.debug_csv_logger = DebugCSVLogger(
                log_dir=debug_csv_log_dir,
                eval_enabled=True,
                train_enabled=True,
                train_log_interval=10
            )
            logger.info(f"  Debug CSV logging: ENABLED ({debug_csv_log_dir}/)")
        
        start_time = time.time()
        n_updates = 0
        episode_count = 0
        best_eval_reward = float('-inf')
        
        logger.info(f"Debut de l'entrainement: {total_timesteps} timesteps")
        
        # Progress bar principale
        try:
            from tqdm import tqdm
            pbar = tqdm(total=total_timesteps, desc="Training", unit="steps", ncols=100)
            pbar.update(self.num_timesteps)  # Si on reprend
        except ImportError:
            pbar = None
        
        while self.num_timesteps < total_timesteps:
            # Collecter les rollouts avec logging CSV si activé
            rollout_stats = self.collect_rollouts(
                env, 
                self.n_steps,
                log_episode=episode_count  # Passer le numéro d'épisode pour le logging
            )
            episode_count += rollout_stats.get('n_episodes', 1)
            
            # Update
            update_stats = self.update()
            n_updates += 1
            
            # Update progress bar
            if pbar is not None:
                pbar.update(self.n_steps)
                pbar.set_postfix({
                    'EpR': f"{rollout_stats['mean_reward']:.1f}",
                    'StepR': f"{rollout_stats['mean_step_reward']:.2f}",
                    'Ent': f"{update_stats['entropy']:.2f}",
                    'Eps': rollout_stats['n_episodes']
                })
            
            # Logging
            if verbose >= 1 and n_updates % log_interval == 0:
                elapsed = time.time() - start_time
                fps = self.num_timesteps / elapsed
                
                logger.info(
                    f"Steps: {self.num_timesteps:,} | "
                    f"Eps: {rollout_stats['n_episodes']} | "
                    f"EpR: {rollout_stats['mean_reward']:.1f} | "
                    f"StepR: {rollout_stats['mean_step_reward']:.2f} | "
                    f"S/H/L: {rollout_stats['action_short_pct']:.0f}/{rollout_stats['action_hold_pct']:.0f}/{rollout_stats['action_long_pct']:.0f}% | "
                    f"Ent: {update_stats['entropy']:.3f} | "
                    f"PLoss: {update_stats['policy_loss']:.4f} | "
                    f"VLoss: {update_stats['value_loss']:.2f}"
                )
            
            # Historique
            history['timesteps'].append(self.num_timesteps)
            history['mean_reward'].append(rollout_stats['mean_reward'])
            history['policy_loss'].append(update_stats['policy_loss'])
            history['value_loss'].append(update_stats['value_loss'])
            history['entropy'].append(update_stats['entropy'])
            
            # Evaluation avec logging CSV
            if eval_env is not None and self.num_timesteps % eval_freq < self.n_steps:
                # Activer le logging CSV pour l'évaluation
                eval_stats = self.evaluate(
                    eval_env, 
                    n_eval_episodes,
                    log_to_csv=True,
                    timesteps=self.num_timesteps
                )
                history['eval_reward'].append(eval_stats['mean_reward'])
                history['eval_sharpe'].append(eval_stats.get('mean_sharpe', 0))
                
                if verbose >= 1:
                    logger.info(
                        f"[EVAL] R: {eval_stats['mean_reward']:.1f} | "
                        f"Sharpe: {eval_stats.get('mean_sharpe', 0):.2f} | "
                        f"DD: {eval_stats.get('mean_max_dd', 0):.1%} | "
                        f"Trades: {eval_stats.get('mean_trades', 0):.0f} | "
                        f"WR: {eval_stats.get('mean_win_rate', 0):.0%} | "
                        f"PnL: {eval_stats.get('mean_pnl_pips', 0):.1f} pips | "
                        f"S/H/L: {eval_stats.get('action_short_pct', 0):.0f}/{eval_stats.get('action_hold_pct', 0):.0f}/{eval_stats.get('action_long_pct', 0):.0f}%"
                    )
                
                # Sauvegarder le meilleur modele
                if eval_stats['mean_reward'] > best_eval_reward:
                    best_eval_reward = eval_stats['mean_reward']
                    self.save(checkpoint_path / "best_model.pt")
                    logger.info(f"Nouveau meilleur modele sauvegarde (reward: {best_eval_reward:.3f})")
            
            # Checkpoint periodique
            if self.num_timesteps % save_freq < self.n_steps:
                self.save(checkpoint_path / f"checkpoint_{self.num_timesteps}.pt")
            
            # Callback
            if callback is not None:
                if not callback(self, locals()):
                    logger.info("Arret demande par le callback")
                    break
        
        # Fermer la progress bar
        if pbar is not None:
            pbar.close()
        
        # Fermer le logger CSV
        if self.debug_csv_logger is not None:
            self.debug_csv_logger.close()
        
        # Sauvegarde finale
        self.save(checkpoint_path / "final_model.pt")
        logger.info(f"Entrainement termine: {self.num_timesteps:,} timesteps, {n_updates} updates")
        
        return history


# ============================================================
# Test
# ============================================================

if __name__ == "__main__":
    # Test basique
    config = {
        'environment': {'lookback_window': 48, 'n_features': 18},
        'model': {'lstm': {'hidden_size': 64}, 'attention': {'num_heads': 4}},
        'ppo': {'learning_rate': 3e-4, 'n_steps': 2048, 'batch_size': 64}
    }
    
    agent = ALFAAgent(config)
    print(f"Agent cree avec {sum(p.numel() for p in agent.network.parameters())} parametres")
    
    # Test prediction
    obs = np.random.randn(48, 18).astype(np.float32)
    action, value = agent.predict(obs)
    print(f"Action: {action}, Value: {value:.2f}")
    
    # Test get_action_probs
    probs = agent.get_action_probs(obs)
    print(f"Probs: SHORT={probs[0]:.3f}, HOLD={probs[1]:.3f}, LONG={probs[2]:.3f}")