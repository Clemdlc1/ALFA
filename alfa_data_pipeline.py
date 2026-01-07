#!/usr/bin/env python3
"""
ALFA Trading Agent - Data Pipeline
===================================
Script pour télécharger les données FX-1-Minute-Data,
resampler en M15, et générer les features.

Auteur: Clément
Date: 2025
"""

import os
import sys
import requests
import zipfile
import io
import glob
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller
from tqdm import tqdm

# ============================================================
# CONFIGURATION
# ============================================================

CONFIG = {
    # Paires à télécharger
    'pairs': [
        'EURUSD', 'USDJPY', 'GBPUSD', 'USDCAD', 
        'USDSEK', 'USDCHF', 'EURGBP', 'EURJPY',
        'XAUUSD', 'SPXUSD'
    ],
    
    # Années à télécharger
    'years': list(range(2011, 2026)),
    
    # Répertoires
    'raw_data_dir': './data/raw',
    'processed_data_dir': './data/processed',
    
    # Timeframe cible
    'target_timeframe': '15min',
    
    # Fractional Differentiation
    'frac_diff': {
        'd_initial': 0.35,
        'd_range': np.linspace(0.1, 0.6, 11),
        'threshold': 1e-5,
        'adf_pvalue_max': 0.05,
        'correlation_min': 0.90
    },
    
    # Rolling windows
    'windows': {
        'zscore': 60,
        'ema_short': 20,
        'ema_long': 50,
        'bollinger': 20,
        'atr': 14,
        'rsi': 7,
        'ao_fast': 5,
        'ao_slow': 34,
        'roc': 14,
        'garman_klass': 20
    },
    
    # DXY weights (ICE formula)
    'dxy_weights': {
        'EURUSD': -0.576,
        'USDJPY': 0.136,
        'GBPUSD': -0.119,
        'USDCAD': 0.091,
        'USDSEK': 0.042,
        'USDCHF': 0.036
    },
    'dxy_constant': 50.14348112
}


# ============================================================
# PARTIE 1: TÉLÉCHARGEMENT DES DONNÉES
# ============================================================

class FXDataDownloader:
    """
    Télécharge les données depuis histdata.com via le package histdata
    ou depuis Google Drive si disponible
    """
    
    # Mapping des noms de paires pour histdata
    PAIR_MAPPING = {
        'EURUSD': 'eurusd',
        'USDJPY': 'usdjpy', 
        'GBPUSD': 'gbpusd',
        'USDCAD': 'usdcad',
        'USDSEK': 'usdsek',
        'USDCHF': 'usdchf',
        'EURGBP': 'eurgbp',
        'EURJPY': 'eurjpy',
        'XAUUSD': 'xauusd',
        'SPXUSD': 'spxusd'
    }
    
    def __init__(self, output_dir: str):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._check_histdata_package()
    
    def _check_histdata_package(self):
        """Vérifie si le package histdata est installé"""
        try:
            from histdata import download_hist_data
            from histdata.api import Platform, TimeFrame
            self.histdata_available = True
            self.download_hist_data = download_hist_data
            self.Platform = Platform
            self.TimeFrame = TimeFrame
            print("✓ Package histdata disponible")
        except ImportError:
            self.histdata_available = False
            print("⚠️ Package histdata non installé. Installation...")
            os.system("pip install histdata --break-system-packages -q")
            try:
                from histdata import download_hist_data
                from histdata.api import Platform, TimeFrame
                self.histdata_available = True
                self.download_hist_data = download_hist_data
                self.Platform = Platform
                self.TimeFrame = TimeFrame
            except:
                print("❌ Impossible d'installer histdata. Utilisation du fallback.")
                self.histdata_available = False
    
    def download_pair_year_month(self, pair: str, year: int, month: int) -> Optional[str]:
        """
        Télécharge les données pour une paire, année et mois via histdata API
        Retourne le chemin du fichier téléchargé
        """
        if not self.histdata_available:
            return None
        
        pair_lower = self.PAIR_MAPPING.get(pair, pair.lower())
        output_subdir = self.output_dir / pair
        output_subdir.mkdir(exist_ok=True)
        
        try:
            # Télécharger via l'API histdata
            result = self.download_hist_data(
                year=str(year),
                month=str(month),
                pair=pair_lower,
                platform=self.Platform.GENERIC_ASCII,
                time_frame=self.TimeFrame.ONE_MINUTE,
                output_directory=str(output_subdir)
            )
            return result
        except Exception as e:
            # Silencieux pour les mois non disponibles
            return None
    
    def download_pair_year(self, pair: str, year: int) -> Optional[pd.DataFrame]:
        """
        Télécharge les données pour une paire et une année complète
        """
        pair_lower = self.PAIR_MAPPING.get(pair, pair.lower())
        
        # Vérifier si le fichier combiné existe déjà (HDF5)
        combined_file = self.output_dir / pair / f"{year}_combined.h5"
        if combined_file.exists():
            print(f"  [CACHE] {pair} {year}")
            return pd.read_hdf(combined_file, key='data')
        
        # Créer le répertoire
        (self.output_dir / pair).mkdir(exist_ok=True)
        
        all_dfs = []
        
        # Télécharger mois par mois
        for month in range(1, 13):
            # Vérifier si on dépasse la date actuelle
            if year == datetime.now().year and month > datetime.now().month:
                break
            
            result = self.download_pair_year_month(pair, year, month)
            
            if result:
                # Charger le fichier téléchargé
                df = self._load_histdata_file(result, pair)
                if df is not None:
                    all_dfs.append(df)
        
        if all_dfs:
            combined = pd.concat(all_dfs).sort_index()
            combined = combined[~combined.index.duplicated(keep='first')]
            
            # Sauvegarder le fichier combiné en HDF5
            combined.to_hdf(combined_file, key='data', mode='w', 
                           format='table', complevel=5, complib='blosc')
            
            return combined
        
        return None
    
    def _load_histdata_file(self, filepath: str, pair: str) -> Optional[pd.DataFrame]:
        """Charge un fichier CSV histdata"""
        try:
            # Format histdata: YYYYMMDD HHMMSS;OPEN;HIGH;LOW;CLOSE;VOLUME
            if filepath.endswith('.zip'):
                import zipfile
                with zipfile.ZipFile(filepath, 'r') as z:
                    # Trouver le fichier CSV dans le zip
                    csv_files = [f for f in z.namelist() if f.endswith('.csv')]
                    if csv_files:
                        with z.open(csv_files[0]) as f:
                            df = pd.read_csv(
                                f,
                                sep=';',
                                names=['datetime', 'open', 'high', 'low', 'close', 'volume'],
                                dtype={'datetime': str}
                            )
            else:
                df = pd.read_csv(
                    filepath,
                    sep=';',
                    names=['datetime', 'open', 'high', 'low', 'close', 'volume'],
                    dtype={'datetime': str}
                )
            
            # Parser le datetime
            df['timestamp'] = pd.to_datetime(df['datetime'], format='%Y%m%d %H%M%S')
            df = df.set_index('timestamp')[['open', 'high', 'low', 'close', 'volume']]
            df['pair'] = pair
            
            return df
            
        except Exception as e:
            return None
    
    def download_from_csv_fallback(self, pair: str, years: List[int]) -> Optional[pd.DataFrame]:
        """
        Fallback: charger depuis des fichiers CSV locaux si disponibles
        ou créer des données de test
        """
        print(f"  [FALLBACK] Création de données de test pour {pair}...")
        
        # Créer des données synthétiques pour les tests
        # À REMPLACER par le téléchargement manuel depuis Google Drive
        
        date_range = pd.date_range(
            start=f'{years[0]}-01-01',
            end=f'{years[-1]}-12-31',
            freq='1min'
        )
        
        # Filtrer les weekends (forex fermé)
        date_range = date_range[date_range.dayofweek < 5]
        
        # Prix de base selon la paire
        base_prices = {
            'EURUSD': 1.10,
            'USDJPY': 110.0,
            'GBPUSD': 1.25,
            'USDCAD': 1.35,
            'USDSEK': 10.5,
            'USDCHF': 0.92,
            'EURGBP': 0.85,
            'EURJPY': 130.0,
            'XAUUSD': 1800.0,
            'SPXUSD': 4000.0
        }
        
        base = base_prices.get(pair, 1.0)
        n = len(date_range)
        
        # Random walk avec volatilité réaliste
        np.random.seed(42 + hash(pair) % 1000)
        returns = np.random.normal(0, 0.0001, n)
        prices = base * np.exp(np.cumsum(returns))
        
        # Créer OHLC
        df = pd.DataFrame(index=date_range)
        df['close'] = prices
        df['open'] = np.roll(prices, 1)
        df['open'].iloc[0] = prices[0]
        
        # High/Low avec spread réaliste
        spread = 0.0002 * base
        df['high'] = df[['open', 'close']].max(axis=1) + np.abs(np.random.normal(0, spread, n))
        df['low'] = df[['open', 'close']].min(axis=1) - np.abs(np.random.normal(0, spread, n))
        df['volume'] = 0
        df['pair'] = pair
        
        return df
    
    def download_all(self, pairs: List[str], years: List[int]) -> Dict[str, pd.DataFrame]:
        """Télécharge toutes les données demandées"""
        all_data = {}
        
        for pair in pairs:
            print(f"\n📥 Téléchargement {pair}...")
            pair_dfs = []
            
            for year in tqdm(years, desc=f"  {pair}"):
                df = self.download_pair_year(pair, year)
                if df is not None:
                    pair_dfs.append(df)
            
            if pair_dfs:
                all_data[pair] = pd.concat(pair_dfs).sort_index()
                all_data[pair] = all_data[pair][~all_data[pair].index.duplicated(keep='first')]
                print(f"  ✓ {pair}: {len(all_data[pair]):,} barres M1")
            else:
                # Utiliser le fallback
                all_data[pair] = self.download_from_csv_fallback(pair, years)
                if all_data[pair] is not None:
                    print(f"  ⚠️ {pair}: {len(all_data[pair]):,} barres (données de test)")
                else:
                    print(f"  ✗ {pair}: Aucune donnée")
        
        return all_data


# ============================================================
# PARTIE 2: RESAMPLING EN M15
# ============================================================

class DataResampler:
    """Resample les données M1 en M15"""
    
    @staticmethod
    def resample_ohlc(df: pd.DataFrame, timeframe: str = '15min') -> pd.DataFrame:
        """
        Resample OHLC data vers un timeframe supérieur
        """
        # Supprimer la colonne pair si présente
        if 'pair' in df.columns:
            pair = df['pair'].iloc[0]
            df = df.drop(columns=['pair'])
        else:
            pair = None
        
        # Règles d'agrégation OHLC
        ohlc_dict = {
            'open': 'first',
            'high': 'max',
            'low': 'min',
            'close': 'last',
            'volume': 'sum'
        }
        
        # Filtrer les colonnes existantes
        cols_to_resample = {k: v for k, v in ohlc_dict.items() if k in df.columns}
        
        # Resample
        resampled = df.resample(timeframe).agg(cols_to_resample)
        
        # Supprimer les lignes avec NaN (weekends, etc.)
        resampled = resampled.dropna()
        
        if pair:
            resampled['pair'] = pair
        
        return resampled
    
    @staticmethod
    def resample_all(data: Dict[str, pd.DataFrame], timeframe: str = '15min') -> Dict[str, pd.DataFrame]:
        """Resample toutes les paires"""
        resampled_data = {}
        
        print(f"\n🔄 Resampling vers {timeframe}...")
        for pair, df in tqdm(data.items()):
            resampled_data[pair] = DataResampler.resample_ohlc(df, timeframe)
            print(f"  {pair}: {len(df):,} M1 → {len(resampled_data[pair]):,} {timeframe}")
        
        return resampled_data


# ============================================================
# PARTIE 3: CALCUL DU DXY
# ============================================================

class DXYCalculator:
    """Calcule le Dollar Index à partir des paires disponibles"""
    
    def __init__(self, weights: Dict[str, float], constant: float):
        self.weights = weights
        self.constant = constant
    
    def calculate(self, data: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """
        Calcule le DXY via la moyenne géométrique pondérée
        
        DXY = 50.14348112 × EURUSD^(-0.576) × USDJPY^(0.136) × 
              GBPUSD^(-0.119) × USDCAD^(0.091) × USDSEK^(0.042) × USDCHF^(0.036)
        """
        print("\n💵 Calcul du DXY...")
        
        # Aligner tous les index
        common_index = None
        for pair in self.weights.keys():
            if pair in data:
                if common_index is None:
                    common_index = data[pair].index
                else:
                    common_index = common_index.intersection(data[pair].index)
        
        if common_index is None or len(common_index) == 0:
            raise ValueError("Pas assez de données pour calculer le DXY")
        
        # Calculer le DXY
        dxy = pd.DataFrame(index=common_index)
        dxy['close'] = self.constant
        dxy['open'] = self.constant
        dxy['high'] = self.constant
        dxy['low'] = self.constant
        
        for pair, weight in self.weights.items():
            if pair in data:
                pair_data = data[pair].loc[common_index]
                dxy['close'] *= pair_data['close'] ** weight
                dxy['open'] *= pair_data['open'] ** weight
                dxy['high'] *= pair_data['high'] ** weight
                dxy['low'] *= pair_data['low'] ** weight
        
        print(f"  ✓ DXY calculé: {len(dxy):,} barres")
        return dxy


# ============================================================
# PARTIE 4: DIFFÉRENTIATION FRACTIONNAIRE
# ============================================================

class FractionalDifferentiator:
    """Implémente la différentiation fractionnaire (López de Prado, 2018)"""
    
    @staticmethod
    def get_weights_ffd(d: float, threshold: float = 1e-5) -> np.ndarray:
        """
        Calcule les poids pour la méthode Fixed-Width Window (FFD)
        """
        weights = [1.]
        k = 1
        while abs(weights[-1]) > threshold:
            weights.append(-weights[-1] * (d - k + 1) / k)
            k += 1
        weights = np.array(weights[::-1]).reshape(-1, 1)
        return weights
    
    @staticmethod
    def frac_diff_ffd(series: pd.Series, d: float, threshold: float = 1e-5) -> pd.Series:
        """
        Applique la différentiation fractionnaire FFD
        """
        weights = FractionalDifferentiator.get_weights_ffd(d, threshold)
        width = len(weights) - 1
        
        # Convertir en array pour la vitesse
        values = series.values
        result = np.full(len(values), np.nan)
        
        for i in range(width, len(values)):
            result[i] = np.dot(weights.T, values[i-width:i+1].reshape(-1, 1))[0, 0]
        
        return pd.Series(result, index=series.index)
    
    @staticmethod
    def find_optimal_d(series: pd.Series, 
                       d_range: np.ndarray = np.linspace(0.1, 0.6, 11),
                       adf_pvalue_max: float = 0.05,
                       correlation_min: float = 0.90,
                       threshold: float = 1e-5) -> Tuple[float, float, float]:
        """
        Trouve le d minimum qui rend la série stationnaire
        tout en préservant la corrélation avec l'original
        """
        for d in d_range:
            diff_series = FractionalDifferentiator.frac_diff_ffd(series, d, threshold)
            diff_series = diff_series.dropna()
            
            if len(diff_series) < 100:
                continue
            
            # Test ADF
            try:
                adf_result = adfuller(diff_series, maxlag=1, regression='c', autolag=None)
                adf_pvalue = adf_result[1]
            except:
                continue
            
            # Corrélation avec original
            original_aligned = series.loc[diff_series.index]
            corr = np.corrcoef(original_aligned.values, diff_series.values)[0, 1]
            
            if adf_pvalue < adf_pvalue_max and corr > correlation_min:
                return d, adf_pvalue, corr
        
        # Si aucun d trouvé, retourner le dernier testé
        return d_range[-1], adf_pvalue, corr
    
    @staticmethod
    def process_series(series: pd.Series, 
                       d_initial: float = 0.35,
                       find_optimal: bool = True,
                       **kwargs) -> Tuple[pd.Series, float]:
        """
        Traite une série avec différentiation fractionnaire
        """
        if find_optimal:
            d_opt, pval, corr = FractionalDifferentiator.find_optimal_d(series, **kwargs)
            print(f"    d optimal = {d_opt:.2f} (ADF p-value: {pval:.4f}, corr: {corr:.4f})")
        else:
            d_opt = d_initial
        
        diff_series = FractionalDifferentiator.frac_diff_ffd(series, d_opt)
        return diff_series, d_opt


# ============================================================
# PARTIE 5: FEATURE ENGINEERING
# ============================================================

class FeatureEngineer:
    """Génère toutes les features pour ALFA"""
    
    def __init__(self, config: dict):
        self.config = config
        self.windows = config['windows']
    
    # ----- Indicateurs de Tendance -----
    
    def ema(self, series: pd.Series, period: int) -> pd.Series:
        """Exponential Moving Average"""
        return series.ewm(span=period, adjust=False).mean()
    
    def bollinger_bands(self, series: pd.Series, period: int = 20, std_dev: float = 2.0) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """Bandes de Bollinger"""
        middle = series.rolling(window=period).mean()
        std = series.rolling(window=period).std()
        upper = middle + (std * std_dev)
        lower = middle - (std * std_dev)
        return upper, middle, lower
    
    def atr(self, high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
        """Average True Range"""
        tr1 = high - low
        tr2 = abs(high - close.shift(1))
        tr3 = abs(low - close.shift(1))
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        return tr.rolling(window=period).mean()
    
    def garman_klass_volatility(self, high: pd.Series, low: pd.Series, 
                                 close: pd.Series, open_: pd.Series, 
                                 window: int = 20) -> pd.Series:
        """
        Volatilité Garman-Klass (8x plus efficiente que close-to-close)
        σ² = 0.5 * ln(H/L)² - (2*ln(2)-1) * ln(C/O)²
        """
        log_hl = np.log(high / low) ** 2
        log_co = np.log(close / open_) ** 2
        gk = 0.5 * log_hl - (2 * np.log(2) - 1) * log_co
        return gk.rolling(window=window).mean()
    
    # ----- Indicateurs de Momentum -----
    
    def rsi(self, series: pd.Series, period: int = 14) -> pd.Series:
        """Relative Strength Index"""
        delta = series.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        return 100 - (100 / (1 + rs))
    
    def awesome_oscillator(self, high: pd.Series, low: pd.Series, 
                           fast: int = 5, slow: int = 34) -> pd.Series:
        """
        Awesome Oscillator (Bill Williams)
        Utilise le prix médian (H+L)/2
        """
        median_price = (high + low) / 2
        ao = median_price.rolling(window=fast).mean() - median_price.rolling(window=slow).mean()
        return ao
    
    def roc(self, series: pd.Series, period: int = 14) -> pd.Series:
        """Rate of Change"""
        return ((series - series.shift(period)) / series.shift(period)) * 100
    
    # ----- Microstructure des Bougies -----
    
    def candle_features(self, open_: pd.Series, high: pd.Series, 
                        low: pd.Series, close: pd.Series) -> Dict[str, pd.Series]:
        """
        Extrait les caractéristiques des bougies
        """
        body = close - open_
        body_size = abs(body)
        candle_range = high - low
        
        # Éviter division par zéro
        candle_range = candle_range.replace(0, np.nan)
        
        upper_wick = high - pd.concat([open_, close], axis=1).max(axis=1)
        lower_wick = pd.concat([open_, close], axis=1).min(axis=1) - low
        
        return {
            'body_size': body_size / candle_range,
            'upper_wick': upper_wick / candle_range,
            'lower_wick': lower_wick / candle_range
        }
    
    # ----- Encodage Temporel -----
    
    def time_encoding(self, index: pd.DatetimeIndex) -> Dict[str, pd.Series]:
        """
        Encodage Sin/Cos pour l'heure et le jour de la semaine
        
        Note: Le forex trade du lundi (0) au vendredi (4), donc on utilise /5
        pour couvrir le cycle complet des jours de trading.
        """
        hour = index.hour
        day = index.dayofweek  # 0=Lundi, 4=Vendredi
        
        return {
            'hour_sin': np.sin(2 * np.pi * hour / 24),
            'hour_cos': np.cos(2 * np.pi * hour / 24),
            'day_sin': np.sin(2 * np.pi * day / 5),  # /5 car forex = Lun-Ven
            'day_cos': np.cos(2 * np.pi * day / 5)   # /5 car forex = Lun-Ven
        }
    
    # ----- Normalisations -----
    
    def rolling_zscore(self, series: pd.Series, window: int = 60) -> pd.Series:
        """Normalisation Z-Score roulante (causale)"""
        mean = series.rolling(window=window).mean()
        std = series.rolling(window=window).std()
        return (series - mean) / std
    
    def minmax_scale(self, series: pd.Series, min_val: float = 0, max_val: float = 100) -> pd.Series:
        """Normalisation Min-Max pour indicateurs bornés"""
        return (series - min_val) / (max_val - min_val)
    
    # ----- Pipeline Principal -----
    
    def engineer_features(self, data: Dict[str, pd.DataFrame], 
                          dxy: pd.DataFrame,
                          target_pair: str = 'EURUSD') -> pd.DataFrame:
        """
        Pipeline principal de feature engineering
        
        IMPORTANT: Toutes les normalisations sont ROLLING (causales) pour éviter le lookahead bias.
        """
        print("\n🔧 Feature Engineering...")
        
        # ===== ÉTAPE 0: Alignement des timestamps =====
        print("\n  🔗 Alignement des timestamps...")
        
        # Trouver l'intersection de tous les index disponibles
        target_df = data[target_pair].copy()
        common_index = target_df.index
        
        # Aligner avec DXY
        dxy_index = dxy.index
        common_index = common_index.intersection(dxy_index)
        
        # Aligner avec toutes les autres paires
        for pair, df in data.items():
            if pair != target_pair:
                common_index = common_index.intersection(df.index)
        
        # Filtrer pour ne garder que les timestamps communs
        print(f"    Timestamps avant alignement: {len(target_df)}")
        print(f"    Timestamps après alignement: {len(common_index)}")
        removed = len(target_df) - len(common_index)
        if removed > 0:
            print(f"    ⚠️ {removed} timestamps retirés (données manquantes)")
        
        # Reindexer tous les DataFrames
        target_df = target_df.loc[common_index]
        dxy = dxy.loc[common_index]
        aligned_data = {pair: df.loc[common_index] for pair, df in data.items()}
        
        # DataFrame pour stocker toutes les features
        features = pd.DataFrame(index=common_index)
        
        # ===== GROUPE 1: Prix avec Différentiation Fractionnaire =====
        # IMPORTANT: Les frac_diff sont normalisés avec rolling Z-score car les échelles de prix diffèrent
        print("\n  📊 Groupe 1: Features de Prix (Frac Diff + Z-Score)...")
        
        # EUR/USD
        print(f"    Processing EURUSD...")
        eurusd_diff, d_eurusd = FractionalDifferentiator.process_series(
            target_df['close'],
            **self.config['frac_diff']
        )
        # Normalisation rolling Z-score pour éviter lookahead
        features['eurusd_frac_diff'] = self.rolling_zscore(eurusd_diff, self.windows['zscore'])
        
        # DXY - IMPORTANT: valeurs ~100 donc doit être normalisé
        print(f"    Processing DXY...")
        dxy_diff, d_dxy = FractionalDifferentiator.process_series(
            dxy['close'],
            **self.config['frac_diff']
        )
        features['dxy_frac_diff'] = self.rolling_zscore(dxy_diff, self.windows['zscore'])
        
        # XAU/USD (Gold) - IMPORTANT: valeurs ~1900 donc doit être normalisé
        if 'XAUUSD' in aligned_data:
            print(f"    Processing XAUUSD...")
            xau_diff, d_xau = FractionalDifferentiator.process_series(
                aligned_data['XAUUSD']['close'],
                **self.config['frac_diff']
            )
            features['xauusd_frac_diff'] = self.rolling_zscore(xau_diff, self.windows['zscore'])
        
        # SPX/USD (S&P 500) - IMPORTANT: valeurs ~4000+ donc doit être normalisé
        if 'SPXUSD' in aligned_data:
            print(f"    Processing SPXUSD...")
            spx_diff, d_spx = FractionalDifferentiator.process_series(
                aligned_data['SPXUSD']['close'],
                **self.config['frac_diff']
            )
            features['spxusd_frac_diff'] = self.rolling_zscore(spx_diff, self.windows['zscore'])
        
        # ===== GROUPE 2: Tendance/Volatilité (Rolling Z-Score) =====
        print("\n  📈 Groupe 2: Features de Tendance...")
        
        close = target_df['close']
        high = target_df['high']
        low = target_df['low']
        open_ = target_df['open']
        
        # EMAs
        ema_20 = self.ema(close, self.windows['ema_short'])
        ema_50 = self.ema(close, self.windows['ema_long'])
        features['ema_20_zscore'] = self.rolling_zscore(ema_20, self.windows['zscore'])
        features['ema_50_zscore'] = self.rolling_zscore(ema_50, self.windows['zscore'])
        
        # Bollinger Bands
        bb_upper, bb_middle, bb_lower = self.bollinger_bands(close, self.windows['bollinger'])
        features['bollinger_upper_zscore'] = self.rolling_zscore(bb_upper, self.windows['zscore'])
        features['bollinger_lower_zscore'] = self.rolling_zscore(bb_lower, self.windows['zscore'])
        
        # ATR
        atr_values = self.atr(high, low, close, self.windows['atr'])
        features['atr_zscore'] = self.rolling_zscore(atr_values, self.windows['zscore'])
        
        # Garman-Klass Volatility
        gk_vol = self.garman_klass_volatility(high, low, close, open_, self.windows['garman_klass'])
        features['garman_klass_zscore'] = self.rolling_zscore(gk_vol, self.windows['zscore'])
        
        # ===== GROUPE 3: Momentum =====
        # NOTE: RSI retiré - AO est supérieur pour ALFA (utilise prix médian, non borné)
        print("\n  🚀 Groupe 3: Features de Momentum...")
        
        # Awesome Oscillator (Z-Score car non borné) - PRÉFÉRÉ pour ALFA
        ao_values = self.awesome_oscillator(high, low, self.windows['ao_fast'], self.windows['ao_slow'])
        features['ao_zscore'] = self.rolling_zscore(ao_values, self.windows['zscore'])
        
        # ROC (Z-Score car non borné)
        roc_values = self.roc(close, self.windows['roc'])
        features['roc_zscore'] = self.rolling_zscore(roc_values, self.windows['zscore'])
        
        # ===== GROUPE 4: Microstructure des Bougies =====
        print("\n  🕯️ Groupe 4: Features de Microstructure...")
        
        candle_feats = self.candle_features(open_, high, low, close)
        features['upper_wick_zscore'] = self.rolling_zscore(candle_feats['upper_wick'], self.windows['zscore'])
        features['lower_wick_zscore'] = self.rolling_zscore(candle_feats['lower_wick'], self.windows['zscore'])
        features['body_size_zscore'] = self.rolling_zscore(candle_feats['body_size'], self.windows['zscore'])
        
        # ===== GROUPE 5: Encodage Temporel =====
        print("\n  🕐 Groupe 5: Features Temporelles...")
        
        time_feats = self.time_encoding(features.index)
        for name, values in time_feats.items():
            features[name] = values
        
        # ===== Prix OHLC originaux (pour backtesting) =====
        features['open'] = open_
        features['high'] = high
        features['low'] = low
        features['close'] = close
        
        # Supprimer les lignes avec NaN (période de warm-up des indicateurs)
        initial_len = len(features)
        features = features.dropna()
        warmup_removed = initial_len - len(features)
        
        print(f"\n  ✓ Features générées: {len(features.columns)} colonnes, {len(features):,} lignes")
        print(f"    (Warm-up period: {warmup_removed} lignes retirées)")
        
        return features


# ============================================================
# PARTIE 7: UTILITAIRES DE CHARGEMENT HDF5
# ============================================================

class DataLoader:
    """
    Utilitaires pour charger les données HDF5 de manière efficace
    """
    
    def __init__(self, processed_dir: str = './data/processed'):
        self.processed_dir = Path(processed_dir)
        self.features_path = self.processed_dir / "features_EURUSD_M15.h5"
        self.ohlc_path = self.processed_dir / "fx_data_M15.h5"
    
    def load_features(self, 
                      start_date: str = None, 
                      end_date: str = None,
                      columns: List[str] = None) -> pd.DataFrame:
        """
        Charge les features avec filtrage optionnel par date et colonnes
        
        Args:
            start_date: Date de début (ex: '2020-01-01')
            end_date: Date de fin (ex: '2024-12-31')
            columns: Liste des colonnes à charger
        
        Returns:
            DataFrame avec les features demandées
        """
        if not self.features_path.exists():
            raise FileNotFoundError(f"Fichier non trouvé: {self.features_path}")
        
        # Construire la requête where pour filtrage par date
        where = None
        if start_date or end_date:
            conditions = []
            if start_date:
                conditions.append(f"index >= '{start_date}'")
            if end_date:
                conditions.append(f"index <= '{end_date}'")
            where = " & ".join(conditions)
        
        # Charger avec filtrage
        df = pd.read_hdf(
            self.features_path, 
            key='features',
            where=where,
            columns=columns
        )
        
        return df
    
    def load_ohlc(self, pair: str, 
                  start_date: str = None, 
                  end_date: str = None) -> pd.DataFrame:
        """
        Charge les données OHLC pour une paire
        """
        if not self.ohlc_path.exists():
            raise FileNotFoundError(f"Fichier non trouvé: {self.ohlc_path}")
        
        where = None
        if start_date or end_date:
            conditions = []
            if start_date:
                conditions.append(f"index >= '{start_date}'")
            if end_date:
                conditions.append(f"index <= '{end_date}'")
            where = " & ".join(conditions)
        
        return pd.read_hdf(self.ohlc_path, key=f'ohlc/{pair}', where=where)
    
    def list_pairs(self) -> List[str]:
        """Liste les paires disponibles"""
        if not self.ohlc_path.exists():
            return []
        
        with pd.HDFStore(self.ohlc_path, mode='r') as store:
            keys = store.keys()
            return [k.replace('/ohlc/', '') for k in keys if k.startswith('/ohlc/')]
    
    def get_date_range(self) -> Tuple[str, str]:
        """Retourne la plage de dates disponible"""
        df = self.load_features(columns=['close'])
        return str(df.index[0]), str(df.index[-1])
    
    def load_train_test_split(self, 
                              train_end: str = '2022-12-31',
                              val_start: str = '2023-01-01',
                              val_end: str = '2023-12-31',
                              test_start: str = '2024-01-01') -> Dict[str, pd.DataFrame]:
        """
        Charge les données avec split train/val/test
        """
        return {
            'train': self.load_features(end_date=train_end),
            'val': self.load_features(start_date=val_start, end_date=val_end),
            'test': self.load_features(start_date=test_start)
        }
    
    def benchmark_loading(self) -> Dict[str, float]:
        """
        Benchmark des temps de chargement
        """
        import time
        
        results = {}
        
        # Full load
        start = time.time()
        _ = self.load_features()
        results['full_load'] = time.time() - start
        
        # Partial load (1 year)
        start = time.time()
        _ = self.load_features(start_date='2023-01-01', end_date='2023-12-31')
        results['partial_load_1y'] = time.time() - start
        
        # Column subset
        start = time.time()
        _ = self.load_features(columns=['close', 'rsi_7_minmax', 'ao_zscore'])
        results['column_subset'] = time.time() - start
        
        return results


# ============================================================
# PARTIE 8: PIPELINE PRINCIPAL
# ============================================================

def print_download_instructions():
    """Affiche les instructions pour télécharger les données manuellement"""
    print("""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    📥 INSTRUCTIONS DE TÉLÉCHARGEMENT                         ║
╠══════════════════════════════════════════════════════════════════════════════╣
║                                                                              ║
║  Les données FX M1 sont disponibles sur Google Drive:                        ║
║                                                                              ║
║  🔗 https://drive.google.com/drive/folders/1IG_5SM3SLsxVeaDJlmL2qskex5EsTwjG ║
║                                                                              ║
║  1. Téléchargez les fichiers ZIP pour les paires souhaitées:                 ║
║     - EURUSD, USDJPY, GBPUSD, USDCAD, USDSEK, USDCHF                         ║
║     - EURGBP, EURJPY, XAUUSD, SPXUSD                                         ║
║                                                                              ║
║  2. Décompressez les fichiers dans ./data/raw/<PAIR>/                        ║
║     Exemple: ./data/raw/EURUSD/DAT_ASCII_EURUSD_M1_2023.csv                  ║
║                                                                              ║
║  3. Relancez ce script                                                       ║
║                                                                              ║
╚══════════════════════════════════════════════════════════════════════════════╝
    """)


def load_local_histdata_files(raw_dir: str, pair: str, years: List[int]) -> Optional[pd.DataFrame]:
    """
    Charge les fichiers histdata téléchargés manuellement depuis Google Drive
    Format attendu: DAT_ASCII_{PAIR}_M1_{YEAR}.csv ou {PAIR}_M1_{YEAR}.csv
    """
    pair_dir = Path(raw_dir) / pair
    all_dfs = []
    
    if not pair_dir.exists():
        return None
    
    # Chercher les fichiers CSV
    patterns = [
        f"DAT_ASCII_{pair}_M1_*.csv",
        f"DAT_ASCII_{pair.lower()}_M1_*.csv",
        f"{pair}_*.csv",
        f"{pair.lower()}_*.csv",
        "*.csv"
    ]
    
    csv_files = []
    for pattern in patterns:
        csv_files.extend(pair_dir.glob(pattern))
    
    # Filtrer par années demandées
    for csv_file in csv_files:
        # Extraire l'année du nom de fichier
        filename = csv_file.name
        for year in years:
            if str(year) in filename:
                try:
                    # Format histdata: YYYYMMDD HHMMSS;OPEN;HIGH;LOW;CLOSE;VOLUME
                    df = pd.read_csv(
                        csv_file,
                        sep=';',
                        names=['datetime', 'open', 'high', 'low', 'close', 'volume'],
                        dtype={'datetime': str}
                    )
                    
                    # Parser le datetime
                    df['timestamp'] = pd.to_datetime(df['datetime'], format='%Y%m%d %H%M%S')
                    df = df.set_index('timestamp')[['open', 'high', 'low', 'close', 'volume']]
                    df['pair'] = pair
                    
                    all_dfs.append(df)
                    print(f"    ✓ Chargé: {csv_file.name}")
                    break
                except Exception as e:
                    print(f"    ⚠️ Erreur lecture {csv_file.name}: {e}")
    
    if all_dfs:
        combined = pd.concat(all_dfs).sort_index()
        combined = combined[~combined.index.duplicated(keep='first')]
        return combined
    
    return None


def main(use_test_data: bool = False, test_years: List[int] = None):
    """
    Pipeline principal
    
    Args:
        use_test_data: Si True, utilise des données synthétiques pour les tests
        test_years: Liste d'années à traiter (None = toutes)
    """
    
    print("=" * 60)
    print("🤖 ALFA Trading Agent - Data Pipeline")
    print("=" * 60)
    
    # Configuration
    years = test_years if test_years else CONFIG['years']
    pairs = CONFIG['pairs']
    
    # 1. Créer les répertoires
    os.makedirs(CONFIG['raw_data_dir'], exist_ok=True)
    os.makedirs(CONFIG['processed_data_dir'], exist_ok=True)
    
    # 2. Essayer de charger les données locales d'abord
    print("\n📂 Recherche de données locales...")
    raw_data = {}
    missing_pairs = []
    
    for pair in pairs:
        local_data = load_local_histdata_files(CONFIG['raw_data_dir'], pair, years)
        if local_data is not None and len(local_data) > 0:
            raw_data[pair] = local_data
            print(f"  ✓ {pair}: {len(local_data):,} barres M1 (local)")
        else:
            missing_pairs.append(pair)
    
    # 3. Pour les paires manquantes, essayer le téléchargement ou utiliser des données de test
    if missing_pairs:
        if use_test_data:
            print(f"\n⚠️ Utilisation de données de test pour: {missing_pairs}")
            downloader = FXDataDownloader(CONFIG['raw_data_dir'])
            for pair in missing_pairs:
                raw_data[pair] = downloader.download_from_csv_fallback(pair, years)
                if raw_data[pair] is not None:
                    print(f"  ✓ {pair}: {len(raw_data[pair]):,} barres (test)")
        else:
            print(f"\n📥 Téléchargement des paires manquantes: {missing_pairs}")
            downloader = FXDataDownloader(CONFIG['raw_data_dir'])
            downloaded = downloader.download_all(missing_pairs, years)
            raw_data.update(downloaded)
    
    if not raw_data:
        print("\n❌ Aucune donnée disponible!")
        print_download_instructions()
        return None
    
    # 4. Resampler en M15
    resampler = DataResampler()
    m15_data = resampler.resample_all(raw_data, CONFIG['target_timeframe'])
    
    # 5. Calculer le DXY si possible
    dxy_calc = DXYCalculator(CONFIG['dxy_weights'], CONFIG['dxy_constant'])
    try:
        # Vérifier qu'on a les paires nécessaires pour le DXY
        required_pairs = set(CONFIG['dxy_weights'].keys())
        available_pairs = set(m15_data.keys())
        
        if required_pairs.issubset(available_pairs):
            dxy = dxy_calc.calculate(m15_data)
            m15_data['DXY'] = dxy
            print(f"\n✓ DXY calculé: {len(dxy):,} barres")
        else:
            missing = required_pairs - available_pairs
            print(f"\n⚠️ DXY non calculé (paires manquantes: {missing})")
            # Créer un DXY basé sur EUR/USD inverse comme proxy
            if 'EURUSD' in m15_data:
                dxy = m15_data['EURUSD'][['open', 'high', 'low', 'close']].copy()
                dxy = 100 / dxy  # Proxy simplifié
                dxy['high'], dxy['low'] = dxy['low'].copy(), dxy['high'].copy()
                m15_data['DXY'] = dxy
                print("  → DXY approximé via inverse EUR/USD")
            else:
                dxy = None
    except Exception as e:
        print(f"\n⚠️ Erreur calcul DXY: {e}")
        dxy = None
    
    # 6. Feature Engineering
    if 'EURUSD' in m15_data:
        engineer = FeatureEngineer(CONFIG)
        
        if 'DXY' in m15_data:
            features = engineer.engineer_features(m15_data, m15_data['DXY'], target_pair='EURUSD')
        else:
            print("\n⚠️ Feature engineering sans DXY")
            # Créer un DXY factice
            fake_dxy = m15_data['EURUSD'][['close']].copy()
            fake_dxy['open'] = fake_dxy['close']
            fake_dxy['high'] = fake_dxy['close']
            fake_dxy['low'] = fake_dxy['close']
            features = engineer.engineer_features(m15_data, fake_dxy, target_pair='EURUSD')
    else:
        print("\n❌ EUR/USD non disponible, feature engineering impossible")
        features = None
    
    # 7. Sauvegarder les données
    print("\n💾 Sauvegarde des données (format HDF5)...")
    
    # Fichier HDF5 unique pour toutes les données M15
    m15_store_path = Path(CONFIG['processed_data_dir']) / "fx_data_M15.h5"
    
    with pd.HDFStore(m15_store_path, mode='w', complevel=5, complib='blosc') as store:
        for pair, df in m15_data.items():
            # Supprimer la colonne 'pair' si présente pour la sauvegarde
            df_save = df.drop(columns=['pair'], errors='ignore')
            store.put(f'ohlc/{pair}', df_save, format='table', data_columns=True)
            print(f"  {pair}: ohlc/{pair}")
    
    print(f"  → Fichier: {m15_store_path}")
    size_mb = m15_store_path.stat().st_size / (1024 * 1024)
    print(f"  → Taille: {size_mb:.2f} MB")
    
    # Sauvegarder les features dans un fichier séparé pour accès rapide
    if features is not None:
        features_path = Path(CONFIG['processed_data_dir']) / "features_EURUSD_M15.h5"
        
        # Sauvegarder avec compression optimisée
        features.to_hdf(
            features_path,
            key='features',
            mode='w',
            format='table',
            complib='blosc',
            complevel=5,
            data_columns=['close']  # Colonnes indexées pour requêtes
        )
        print(f"  Features: {features_path}")
        
        # Taille du fichier
        size_mb = features_path.stat().st_size / (1024 * 1024)
        print(f"  → Taille: {size_mb:.2f} MB")
        
        # Aussi en CSV pour inspection (sample)
        features_csv_path = Path(CONFIG['processed_data_dir']) / "features_EURUSD_M15_sample.csv"
        features.tail(1000).to_csv(features_csv_path)
        print(f"  Features (sample CSV): {features_csv_path}")
    
    # 8. Résumé
    print("\n" + "=" * 60)
    print("✅ Pipeline terminé!")
    print("=" * 60)
    
    if features is not None:
        print(f"\n📊 Résumé des features:")
        print(f"  - Période: {features.index[0]} → {features.index[-1]}")
        print(f"  - Nombre de barres: {len(features):,}")
        print(f"  - Nombre de features: {len(features.columns)}")
        print(f"\n  Features disponibles:")
        
        # Grouper par type
        feature_groups = {
            'Prix (Frac Diff + Z-Score)': [c for c in features.columns if 'frac_diff' in c],
            'Tendance': [c for c in features.columns if any(x in c for x in ['ema', 'bollinger', 'atr', 'garman'])],
            'Momentum': [c for c in features.columns if any(x in c for x in ['ao_', 'roc'])],  # AO préféré à RSI
            'Microstructure': [c for c in features.columns if 'wick' in c or 'body' in c],
            'Temporel': [c for c in features.columns if any(x in c for x in ['hour', 'day'])],
            'OHLC': ['open', 'high', 'low', 'close']
        }
        
        for group_name, cols in feature_groups.items():
            existing_cols = [c for c in cols if c in features.columns]
            if existing_cols:
                print(f"\n    {group_name}:")
                for col in existing_cols:
                    print(f"      • {col}")
    
    return features


# ============================================================
# POINT D'ENTRÉE
# ============================================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='ALFA Trading Agent - Data Pipeline')
    parser.add_argument('--test', action='store_true', 
                        help='Utiliser des données de test synthétiques')
    parser.add_argument('--years', type=str, default=None,
                        help='Années à traiter (ex: "2020,2021,2022" ou "2020-2024")')
    parser.add_argument('--pairs', type=str, default=None,
                        help='Paires à traiter (ex: "EURUSD,GBPUSD")')
    
    args = parser.parse_args()
    
    # Parser les années
    test_years = None
    if args.years:
        if '-' in args.years:
            start, end = args.years.split('-')
            test_years = list(range(int(start), int(end) + 1))
        else:
            test_years = [int(y.strip()) for y in args.years.split(',')]
    
    # Parser les paires
    if args.pairs:
        CONFIG['pairs'] = [p.strip().upper() for p in args.pairs.split(',')]
    
    # Exécuter le pipeline
    features = main(use_test_data=args.test, test_years=test_years)