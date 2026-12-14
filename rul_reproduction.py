"""
FBE900 Term Project: Reproducing and Replicating a Defence-Industry Study
Paper: Interpretable ensemble RUL prediction enables dynamic maintenance
       scheduling for aircraft engines (Scientific Reports, 2025)
Dataset: NASA C-MAPSS (FD001 for Phase 1, FD004 for Phase 2)
"""

import pandas as pd
import numpy as np
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

# ============================================
# CONFIGURATION
# ============================================
RANDOM_SEED = 42
WINDOW_SIZE = 30
STEP_SIZE = 5
RUL_CAP = 130
SELECTED_SENSORS = ['sensor_2', 'sensor_3', 'sensor_4', 'sensor_7', 'sensor_8',
                    'sensor_9', 'sensor_11', 'sensor_12', 'sensor_13', 'sensor_14',
                    'sensor_15', 'sensor_17', 'sensor_20', 'sensor_21']

# ============================================
# DATA LOADING
# ============================================
def load_data(fd='FD001'):
    """Load C-MAPSS data for specified subset"""
    columns = ['unit_number', 'time_in_cycles', 'operational_setting_1',
               'operational_setting_2', 'operational_setting_3'] + [f'sensor_{i}' for i in range(1, 22)]

    train = pd.read_csv(f'./CMAPSS/train_{fd}.txt', sep=r'\s+', header=None, names=columns)
    test = pd.read_csv(f'./CMAPSS/test_{fd}.txt', sep=r'\s+', header=None, names=columns)
    rul = pd.read_csv(f'./CMAPSS/RUL_{fd}.txt', sep=r'\s+', header=None, names=['RUL'])

    return train, test, rul

# ============================================
# FEATURE ENGINEERING
# ============================================
def create_features(df, window=30, step=5, is_test=False):
    """Extract sliding window features from sensor data"""
    features_list = []

    for motor_id, group in df.groupby('unit_number'):
        group = group.sort_values('time_in_cycles').reset_index(drop=True)
        max_cycle = group['time_in_cycles'].max()

        if is_test:
            end_cycles = [max_cycle]
        else:
            end_cycles = range(window, max_cycle - window, step)

        for end_cycle in end_cycles:
            recent = group[group['time_in_cycles'] <= end_cycle].tail(window)
            if len(recent) < window:
                continue

            feat = {'motor_id': motor_id, 'current_cycle': end_cycle}
            if not is_test:
                feat['cycles_remaining'] = max_cycle - end_cycle

            for sensor in SELECTED_SENSORS:
                values = recent[sensor].values
                feat[f'{sensor}_mean'] = np.mean(values)
                feat[f'{sensor}_std'] = np.std(values)
                feat[f'{sensor}_min'] = np.min(values)
                feat[f'{sensor}_max'] = np.max(values)
                feat[f'{sensor}_last'] = values[-1]

                x = np.arange(len(values))
                feat[f'{sensor}_slope'] = np.polyfit(x, values, 1)[0]
                feat[f'{sensor}_change'] = values[-1] - values[0]

                if len(values) >= 20:
                    feat[f'{sensor}_recent_diff'] = np.mean(values[-10:]) - np.mean(values[:10])
                else:
                    feat[f'{sensor}_recent_diff'] = 0

            features_list.append(feat)

    return pd.DataFrame(features_list)

# ============================================
# MODEL TRAINING
# ============================================
def train_models(X_train, y_train):
    """Train LightGBM, XGBoost, CatBoost models"""

    lgb_model = lgb.LGBMRegressor(
        n_estimators=1000, learning_rate=0.03, max_depth=7,
        num_leaves=63, min_child_samples=20, subsample=0.8,
        colsample_bytree=0.8, random_state=RANDOM_SEED, verbose=-1
    )

    xgb_model = xgb.XGBRegressor(
        n_estimators=800, learning_rate=0.03, max_depth=6,
        subsample=0.8, colsample_bytree=0.8, random_state=RANDOM_SEED, verbosity=0
    )

    cat_model = CatBoostRegressor(
        iterations=800, learning_rate=0.03, depth=6,
        random_seed=RANDOM_SEED, verbose=0
    )

    print("Training LightGBM...")
    lgb_model.fit(X_train, y_train)

    print("Training XGBoost...")
    xgb_model.fit(X_train, y_train)

    print("Training CatBoost...")
    cat_model.fit(X_train, y_train)

    return lgb_model, xgb_model, cat_model

def ensemble_predict(models, X):
    """Average predictions from all models"""
    predictions = [m.predict(X) for m in models]
    return np.mean(predictions, axis=0)

# ============================================
# EVALUATION
# ============================================
def evaluate(y_true, y_pred, dataset_name):
    """Calculate RMSE and MAE"""
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    print(f"{dataset_name}: RMSE = {rmse:.2f}, MAE = {mae:.2f}")
    return rmse, mae

# ============================================
# MAIN PIPELINE
# ============================================
def run_experiment(fd='FD001', phase=1):
    """Run full experiment for specified dataset"""
    print(f"\n{'='*50}")
    print(f"PHASE {phase}: {fd}")
    print(f"{'='*50}")

    # Load data
    train_df, test_df, rul_df = load_data(fd)
    print(f"Train: {len(train_df)} rows, {train_df['unit_number'].nunique()} motors")
    print(f"Test: {len(test_df)} rows, {test_df['unit_number'].nunique()} motors")

    # Create features
    print("\nExtracting features...")
    train_features = create_features(train_df, WINDOW_SIZE, STEP_SIZE, is_test=False)
    train_features['RUL_capped'] = train_features['cycles_remaining'].clip(upper=RUL_CAP)
    test_features = create_features(test_df, WINDOW_SIZE, is_test=True)

    print(f"Train features: {len(train_features)}")
    print(f"Test features: {len(test_features)}")

    # Handle missing test motors
    if len(test_features) != len(rul_df):
        present = set(test_features['motor_id'].unique())
        all_motors = set(test_df['unit_number'].unique())
        missing = sorted(all_motors - present)
        print(f"Warning: {len(missing)} motors excluded (<{WINDOW_SIZE} cycles)")
        rul_df = rul_df[~rul_df.index.isin([m-1 for m in missing])].reset_index(drop=True)

    # Prepare data
    feature_cols = [c for c in train_features.columns
                   if c not in ['motor_id', 'cycles_remaining', 'RUL_capped']]
    X_train = train_features[feature_cols]
    y_train = train_features['RUL_capped']
    X_test = test_features[feature_cols]
    y_test = rul_df['RUL'].values[:len(test_features)]

    # Train models
    models = train_models(X_train, y_train)

    # Evaluate individual models
    results = {}
    names = ['LightGBM', 'XGBoost', 'CatBoost']
    for name, model in zip(names, models):
        y_pred = model.predict(X_test)
        rmse, mae = evaluate(y_test, y_pred, f"{fd} - {name}")
        results[name] = {'rmse': rmse, 'mae': mae, 'predictions': y_pred}

    # Ensemble
    y_ens = ensemble_predict(models, X_test)
    rmse_ens, mae_ens = evaluate(y_test, y_ens, f"{fd} - ENSEMBLE")
    results['Ensemble'] = {'rmse': rmse_ens, 'mae': mae_ens, 'predictions': y_ens}

    return results, y_test

# ============================================
# EXECUTION
# ============================================
if __name__ == "__main__":
    # Phase 1: FD001
    results_001, y_test_001 = run_experiment('FD001', phase=1)

    # Phase 2: FD004
    results_004, y_test_004 = run_experiment('FD004', phase=2)

    # Summary
    print("\n" + "="*50)
    print("SUMMARY")
    print("="*50)
    print(f"{'Model':<12} {'FD001 RMSE':<12} {'FD004 RMSE':<12} {'Degradation':<12}")
    print("-"*50)
    for model in ['LightGBM', 'XGBoost', 'CatBoost', 'Ensemble']:
        rmse_001 = results_001[model]['rmse']
        rmse_004 = results_004[model]['rmse']
        deg = ((rmse_004 - rmse_001) / rmse_001) * 100
        print(f"{model:<12} {rmse_001:<12.2f} {rmse_004:<12.2f} {deg:+.1f}%")
