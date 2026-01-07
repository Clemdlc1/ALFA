#!/usr/bin/env python3
"""
ALFA Training Script - CORRECTED
==================================
Script principal pour entrainer, reprendre et evaluer l'agent ALFA.

CORRECTIONS v2:
- Meilleur logging
- Support CSV debug
- Affichage des distributions d'actions en eval

Usage:
    python train.py --mode train
    python train.py --mode resume --checkpoint checkpoints/checkpoint_100000.pt
    python train.py --mode evaluate --checkpoint checkpoints/best_model.pt
    python train.py --mode backtest --checkpoint checkpoints/best_model.pt

Author: ALFA Project
"""

import argparse
import yaml
import signal
import sys
import os
from pathlib import Path
from datetime import datetime
import logging
import json
import numpy as np
import pandas as pd
from typing import Dict, Any, Optional


def setup_logging(log_dir: str, verbose: int = 1):
    """Configure le logging avec fichier et console."""
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f"training_{timestamp}.log"
    
    level = logging.DEBUG if verbose >= 2 else logging.INFO
    
    logging.basicConfig(
        level=level,
        format='%(asctime)s | %(levelname)s | %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(sys.stdout)
        ]
    )
    
    return logging.getLogger(__name__)


class GracefulShutdown:
    """Gere l'arret propre de l'entrainement (Ctrl+C)."""
    
    def __init__(self):
        self.should_stop = False
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
    
    def _signal_handler(self, signum, frame):
        if self.should_stop:
            print("\nArret force!")
            sys.exit(1)
        
        print("\n[!] Arret demande, sauvegarde en cours...")
        self.should_stop = True


class TrainingCallback:
    """
    Callback pour l'entrainement avec:
    - Arret gracieux (Ctrl+C)
    - Early stopping sur Sharpe ratio
    - Logging TensorBoard
    """
    
    def __init__(
        self,
        shutdown: GracefulShutdown,
        checkpoint_dir: str,
        early_stopping_config: Dict[str, Any],
        tensorboard_log: Optional[str] = None,
        logger=None
    ):
        self.shutdown = shutdown
        self.checkpoint_dir = Path(checkpoint_dir)
        self.logger = logger or logging.getLogger(__name__)
        
        # Early stopping
        es_config = early_stopping_config or {}
        self.early_stopping_enabled = es_config.get('enabled', True)
        self.patience = es_config.get('patience', 10)
        self.min_delta = es_config.get('min_delta', 0.01)
        self.metric_name = es_config.get('metric', 'sharpe_ratio')
        
        self.best_metric = float('-inf')
        self.patience_counter = 0
        
        # TensorBoard
        self.writer = None
        if tensorboard_log:
            try:
                from torch.utils.tensorboard import SummaryWriter
                self.writer = SummaryWriter(tensorboard_log)
                self.logger.info(f"TensorBoard: {tensorboard_log}")
            except ImportError:
                self.logger.warning("TensorBoard non disponible")
    
    def __call__(self, agent, locals_dict: Dict) -> bool:
        """
        Appele apres chaque update.
        
        Returns:
            False pour arreter l'entrainement
        """
        # Verifier l'arret gracieux
        if self.shutdown.should_stop:
            agent.save(self.checkpoint_dir / "interrupted_checkpoint.pt")
            self.logger.info("Entrainement interrompu, checkpoint sauvegarde")
            return False
        
        # Logging TensorBoard
        if self.writer is not None:
            timesteps = agent.num_timesteps
            stats = agent.last_log_stats
            
            # Losses
            self.writer.add_scalar('train/policy_loss', stats.get('policy_loss', 0), timesteps)
            self.writer.add_scalar('train/value_loss', stats.get('value_loss', 0), timesteps)
            self.writer.add_scalar('train/entropy', stats.get('entropy', 0), timesteps)
            
            # PPO stats
            self.writer.add_scalar('train/clip_fraction', stats.get('clip_fraction', 0), timesteps)
            self.writer.add_scalar('train/approx_kl', stats.get('approx_kl', 0), timesteps)
            self.writer.add_scalar('train/learning_rate', stats.get('learning_rate', 0), timesteps)
            
            # Rewards
            if 'mean_reward' in locals_dict.get('rollout_stats', {}):
                self.writer.add_scalar(
                    'train/mean_reward',
                    locals_dict['rollout_stats']['mean_reward'],
                    timesteps
                )
            
            # Evaluation
            if 'eval_stats' in locals_dict:
                eval_stats = locals_dict['eval_stats']
                self.writer.add_scalar('eval/mean_reward', eval_stats['mean_reward'], timesteps)
                self.writer.add_scalar('eval/sharpe_ratio', eval_stats.get('mean_sharpe', 0), timesteps)
                self.writer.add_scalar('eval/max_drawdown', eval_stats.get('mean_max_dd', 0), timesteps)
                self.writer.add_scalar('eval/trades', eval_stats.get('mean_trades', 0), timesteps)
        
        # Early stopping
        if self.early_stopping_enabled and 'eval_stats' in locals_dict:
            metric_value = locals_dict['eval_stats'].get(self.metric_name, None)
            
            if metric_value is not None:
                if metric_value > self.best_metric + self.min_delta:
                    self.best_metric = metric_value
                    self.patience_counter = 0
                else:
                    self.patience_counter += 1
                
                if self.patience_counter >= self.patience:
                    self.logger.info(f"Early stopping: {self.metric_name} n'a pas ameliore depuis {self.patience} evaluations")
                    return False
        
        return True
    
    def close(self):
        """Ferme les ressources."""
        if self.writer is not None:
            self.writer.close()


def load_config(config_path: str) -> Dict[str, Any]:
    """Charge la configuration depuis un fichier YAML."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def load_data(config: Dict[str, Any], mode: str = 'train') -> pd.DataFrame:
    """Charge les donnees depuis le fichier HDF5."""
    data_path = config['environment']['data_path']
    feature_key = config['environment'].get('feature_key', 'features')
    
    logger = logging.getLogger(__name__)
    logger.info(f"Chargement des donnees: {data_path}")
    
    data = pd.read_hdf(data_path, key=feature_key)
    
    # Filtrer par periode
    splits = config.get('data_splits', {})
    if mode in splits:
        start = splits[mode].get('start')
        end = splits[mode].get('end')
        
        if start:
            data = data[data.index >= start]
        if end:
            data = data[data.index <= end]
    
    logger.info(f"Donnees {mode}: {len(data)} samples ({data.index[0]} -> {data.index[-1]})")
    
    return data


def train(args, config: Dict[str, Any]):
    """Lance l'entrainement."""
    from trading_env import TradingEnvironment
    from alfa_agent import ALFAAgent
    
    logger = logging.getLogger(__name__)
    
    # Configuration
    training_config = config.get('training', {})
    total_timesteps = training_config.get('total_timesteps', 1_000_000)
    eval_freq = training_config.get('eval_freq', 10000)
    n_eval_episodes = training_config.get('n_eval_episodes', 5)  # Reduit pour plus de vitesse
    save_freq = training_config.get('save_freq', 50000)
    checkpoint_dir = training_config.get('checkpoint_dir', 'checkpoints')
    log_interval = training_config.get('log_interval', 1)
    verbose = training_config.get('verbose', 1)
    tensorboard_log = training_config.get('tensorboard_log', None)
    seed = training_config.get('seed', 42)
    
    # Charger les donnees
    train_data = load_data(config, 'train')
    val_data = load_data(config, 'validation')
    
    # Creer les environnements
    logger.info("Creation des environnements...")
    train_env = TradingEnvironment(train_data, config, mode='train')
    val_env = TradingEnvironment(val_data, config, mode='validation')
    
    # Reset avec seed
    train_env.reset(seed=seed)
    val_env.reset(seed=seed + 1)
    
    # Creer l'agent avec debug logging
    logger.info("Creation de l'agent ALFA...")
    agent = ALFAAgent(config, debug_logging=True)
    
    # Charger un checkpoint si mode resume
    if args.mode == 'resume' and args.checkpoint:
        agent.load(args.checkpoint)
        logger.info(f"Reprise depuis: {args.checkpoint}")
    
    # Configuration affichee
    logger.info("=" * 60)
    logger.info("Configuration de l'entrainement")
    logger.info("=" * 60)
    logger.info(f"  Total timesteps: {total_timesteps:,}")
    logger.info(f"  Batch size: {agent.batch_size}")
    logger.info(f"  N steps: {agent.n_steps}")
    logger.info(f"  Learning rate: {agent.learning_rate}")
    logger.info(f"  Gamma: {agent.gamma}")
    logger.info(f"  GAE Lambda: {agent.gae_lambda}")
    logger.info(f"  Clip range: {agent.clip_range}")
    logger.info(f"  Entropy coef: {agent.entropy_coef}")
    logger.info(f"  Value coef: {agent.value_coef}")
    logger.info(f"  LSTM hidden: {agent.network.hidden_size}")
    logger.info(f"  Attention heads: {agent.network.num_heads}")
    logger.info(f"  Device: {agent.device}")
    logger.info(f"  Debug CSV logging: ENABLED (debug_logs/)")
    logger.info("=" * 60)
    
    # Callback
    shutdown = GracefulShutdown()
    callback = TrainingCallback(
        shutdown=shutdown,
        checkpoint_dir=checkpoint_dir,
        early_stopping_config=training_config.get('early_stopping', {}),
        tensorboard_log=tensorboard_log,
        logger=logger
    )
    
    try:
        # Entrainement
        history = agent.learn(
            env=train_env,
            total_timesteps=total_timesteps,
            callback=callback,
            log_interval=log_interval,
            eval_env=val_env,
            eval_freq=eval_freq,
            n_eval_episodes=n_eval_episodes,
            save_freq=save_freq,
            checkpoint_dir=checkpoint_dir,
            verbose=verbose
        )
        
        # Sauvegarder l'historique
        history_path = Path(checkpoint_dir) / "training_history.json"
        with open(history_path, 'w') as f:
            json_history = {k: [float(v) for v in vals] for k, vals in history.items()}
            json.dump(json_history, f, indent=2)
        logger.info(f"Historique sauvegarde: {history_path}")
        
    finally:
        callback.close()
        train_env.close()
        val_env.close()


def evaluate(args, config: Dict[str, Any]):
    """Evalue un modele sauvegarde."""
    from trading_env import TradingEnvironment
    from alfa_agent import ALFAAgent
    
    logger = logging.getLogger(__name__)
    
    if not args.checkpoint:
        logger.error("--checkpoint requis pour l'evaluation")
        return
    
    # Charger les donnees de test
    test_data = load_data(config, 'test')
    
    # Creer l'environnement
    test_env = TradingEnvironment(test_data, config, mode='test')
    
    # Creer et charger l'agent
    agent = ALFAAgent(config, debug_logging=True)
    agent.load(args.checkpoint, load_optimizer=False)
    
    # Evaluer
    n_episodes = args.n_episodes or 10
    logger.info(f"Evaluation sur {n_episodes} episodes...")
    
    results = agent.evaluate(test_env, n_episodes=n_episodes, save_csv=True)
    
    logger.info("=" * 60)
    logger.info("Resultats de l'evaluation")
    logger.info("=" * 60)
    for key, value in results.items():
        if isinstance(value, float):
            if 'reward' in key or 'sharpe' in key or 'return' in key:
                logger.info(f"  {key}: {value:.4f}")
            elif 'max_dd' in key or 'rate' in key:
                logger.info(f"  {key}: {value:.2%}")
            else:
                logger.info(f"  {key}: {value:.4f}")
        else:
            logger.info(f"  {key}: {value}")
    logger.info("=" * 60)
    logger.info("CSV detailles sauvegardes dans debug_logs/")
    
    test_env.close()


def backtest(args, config: Dict[str, Any]):
    """Effectue un backtest complet."""
    from trading_env import TradingEnvironment
    from alfa_agent import ALFAAgent
    
    logger = logging.getLogger(__name__)
    
    if not args.checkpoint:
        logger.error("--checkpoint requis pour le backtest")
        return
    
    # Charger les donnees de test
    test_data = load_data(config, 'test')
    
    # Creer l'environnement
    test_env = TradingEnvironment(test_data, config, mode='test')
    
    # Creer et charger l'agent
    agent = ALFAAgent(config, debug_logging=True)
    agent.load(args.checkpoint, load_optimizer=False)
    
    logger.info("Debut du backtest...")
    
    # Executer un episode complet
    obs, info = test_env.reset()
    done = False
    step = 0
    
    # Pour tracking
    all_actions = []
    all_rewards = []
    all_probs = []
    
    while not done:
        probs = agent.get_action_probs(obs)
        action, _ = agent.predict(obs, deterministic=True)
        
        all_probs.append(probs)
        all_actions.append(action)
        
        obs, reward, terminated, truncated, info = test_env.step(action)
        all_rewards.append(reward)
        done = terminated or truncated
        step += 1
        
        if step % 1000 == 0:
            logger.info(f"Step {step}: Equity=${info['equity']:.2f}, Trades={info['n_trades']}")
    
    # Metriques finales
    metrics = test_env.get_metrics()
    
    # Distribution des actions
    action_counts = np.bincount(all_actions, minlength=3)
    action_pct = action_counts / len(all_actions) * 100
    
    logger.info("=" * 60)
    logger.info("Resultats du Backtest")
    logger.info("=" * 60)
    logger.info(f"  Periode: {test_data.index[0]} -> {test_data.index[-1]}")
    logger.info(f"  Steps: {step}")
    logger.info(f"  Capital initial: ${config['environment']['initial_balance']:,.2f}")
    logger.info(f"  Capital final: ${metrics['final_equity']:,.2f}")
    logger.info(f"  Return total: {metrics['total_return']:.2%}")
    logger.info(f"  Sharpe Ratio: {metrics['sharpe_ratio']:.3f}")
    logger.info(f"  Sortino Ratio: {metrics['sortino_ratio']:.3f}")
    logger.info(f"  Max Drawdown: {metrics['max_drawdown']:.2%}")
    logger.info(f"  Win Rate: {metrics['win_rate']:.2%}")
    logger.info(f"  Profit Factor: {metrics['profit_factor']:.2f}")
    logger.info(f"  Calmar Ratio: {metrics['calmar_ratio']:.3f}")
    logger.info(f"  Nombre de trades: {metrics['n_trades']}")
    logger.info(f"  Distribution S/H/L: {action_pct[0]:.1f}%/{action_pct[1]:.1f}%/{action_pct[2]:.1f}%")
    logger.info("=" * 60)
    
    # Sauvegarder les resultats
    results_dir = Path(args.output_dir or "results")
    results_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_file = results_dir / f"backtest_{timestamp}.json"
    
    with open(results_file, 'w') as f:
        json.dump({
            'checkpoint': str(args.checkpoint),
            'period': {
                'start': str(test_data.index[0]),
                'end': str(test_data.index[-1])
            },
            'metrics': {k: float(v) if isinstance(v, (int, float, np.floating)) else v 
                       for k, v in metrics.items()},
            'action_distribution': {
                'short': float(action_pct[0]),
                'hold': float(action_pct[1]),
                'long': float(action_pct[2])
            },
            'equity_history': [float(e) for e in test_env.equity_history],
            'position_history': test_env.position_history,
        }, f, indent=2)
    
    logger.info(f"Resultats sauvegardes: {results_file}")
    
    # Sauvegarder CSV detaille
    backtest_csv = results_dir / f"backtest_{timestamp}_details.csv"
    import csv
    with open(backtest_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['step', 'action', 'reward', 'prob_short', 'prob_hold', 'prob_long'])
        for i in range(len(all_actions)):
            probs = all_probs[i] if i < len(all_probs) else [0, 0, 0]
            writer.writerow([i, all_actions[i], f"{all_rewards[i]:.4f}", 
                           f"{probs[0]:.4f}", f"{probs[1]:.4f}", f"{probs[2]:.4f}"])
    logger.info(f"Details CSV: {backtest_csv}")
    
    test_env.close()


def main():
    parser = argparse.ArgumentParser(
        description='ALFA Trading Agent - Training Script (CORRECTED)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemples:
  # Nouvel entrainement
  python train.py --mode train
  
  # Reprendre un entrainement
  python train.py --mode resume --checkpoint checkpoints/checkpoint_100000.pt
  
  # Evaluer un modele
  python train.py --mode evaluate --checkpoint checkpoints/best_model.pt --n-episodes 20
  
  # Backtest
  python train.py --mode backtest --checkpoint checkpoints/best_model.pt
        """
    )
    
    parser.add_argument(
        '--mode',
        type=str,
        required=True,
        choices=['train', 'resume', 'evaluate', 'backtest'],
        help='Mode d\'execution'
    )
    
    parser.add_argument(
        '--config',
        type=str,
        default='alfa_config.yaml',
        help='Chemin vers le fichier de configuration'
    )
    
    parser.add_argument(
        '--checkpoint',
        type=str,
        default=None,
        help='Chemin vers un checkpoint'
    )
    
    parser.add_argument(
        '--n-episodes',
        type=int,
        default=None,
        help='Nombre d\'episodes pour l\'evaluation'
    )
    
    parser.add_argument(
        '--output-dir',
        type=str,
        default=None,
        help='Repertoire de sortie pour les resultats'
    )
    
    parser.add_argument(
        '--log-dir',
        type=str,
        default='logs',
        help='Repertoire des logs'
    )
    
    parser.add_argument(
        '--verbose',
        type=int,
        default=1,
        choices=[0, 1, 2],
        help='Niveau de verbosite'
    )
    
    args = parser.parse_args()
    
    # Setup logging
    logger = setup_logging(args.log_dir, args.verbose)
    
    # Charger la configuration
    logger.info(f"Chargement de la configuration: {args.config}")
    config = load_config(args.config)
    
    # Override verbose si specifie
    if args.verbose is not None:
        config.setdefault('training', {})['verbose'] = args.verbose
    
    # Executer le mode approprie
    if args.mode == 'train':
        train(args, config)
    elif args.mode == 'resume':
        if not args.checkpoint:
            logger.error("--checkpoint requis pour mode resume")
            sys.exit(1)
        train(args, config)
    elif args.mode == 'evaluate':
        evaluate(args, config)
    elif args.mode == 'backtest':
        backtest(args, config)


if __name__ == "__main__":
    main()
