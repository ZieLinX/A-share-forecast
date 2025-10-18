import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
from pathlib import Path
import optuna  # 引入Optuna
from sklearn.model_selection import train_test_split  # 用于在调优时分割验证集


# 函数 create_features, preprocess_features 保持不变
def create_features(df):
    """基于量价数据创建因子（特征）"""
    print("开始创建特征...")
    df = df.sort_values(by=['股票代码', '日期']).copy()
    for lag in [1, 2, 3, 5, 10, 20]:
        df[f'涨跌幅_lag_{lag}'] = df.groupby('股票代码')['涨跌幅'].transform(lambda x: x.shift(lag))
    for window in [5, 10, 20]:
        df[f'波动率_{window}D'] = df.groupby('股票代码')['涨跌幅'].transform(
            lambda x: x.rolling(window=window).std().shift(1))
        df[f'换手率_{window}D_mean'] = df.groupby('股票代码')['换手率'].transform(
            lambda x: x.rolling(window=window).mean().shift(1))
    df['MA5'] = df.groupby('股票代码')['收盘'].transform(lambda x: x.rolling(window=5).mean())
    df['MA20'] = df.groupby('股票代码')['收盘'].transform(lambda x: x.rolling(window=20).mean())
    df['MA_diff'] = (df['MA5'] - df['MA20']).shift(1)
    print("特征创建完成。")
    return df


def preprocess_features(df, feature_cols):
    """对特征进行截面预处理 (去极值、标准化)"""
    print("开始数据预处理...")
    df_processed = df.copy()

    def cross_sectional_standardize(group):
        valid_cols = [col for col in feature_cols if not group[col].isnull().all()]
        if not valid_cols: return group
        scaler = StandardScaler()
        group[valid_cols] = scaler.fit_transform(group[valid_cols])
        return group

    tqdm.pandas(desc="截面标准化")
    df_processed = df_processed.dropna(subset=feature_cols, how='all').groupby('日期', group_keys=False).progress_apply(
        cross_sectional_standardize)
    print("数据预处理完成。")
    return df_processed


def main():
    # --- 0. 路径和参数设置 ---
    SCRIPT_DIR = Path(__file__).parent
    ROOT_DIR = SCRIPT_DIR.parent.parent
    DATA_DIR = ROOT_DIR / "data"
    TRAIN_CSV_PATH = DATA_DIR / "train.csv"
    TEST_CSV_PATH = DATA_DIR / "test.csv"
    OUTPUT_CSV_PATH = ROOT_DIR / "result.csv"

    # 【优化1: 滚动训练】设置训练窗口大小
    TRAINING_WINDOW_DAYS = 365 * 2  # 使用最近两年的数据

    print(f"项目根目录: {ROOT_DIR}\n数据目录: {DATA_DIR}\n输出路径: {OUTPUT_CSV_PATH}")

    # --- 1. 数据加载 ---
    print("加载指定的训练和测试集...")
    try:
        train_df_full = pd.read_csv(TRAIN_CSV_PATH, dtype={'股票代码': str})
        test_df = pd.read_csv(TEST_CSV_PATH, dtype={'股票代码': str})
    except FileNotFoundError as e:
        print(f"错误: 文件未找到 - {e}。")
        return

    train_df_full['日期'] = pd.to_datetime(train_df_full['日期'])
    test_df['日期'] = pd.to_datetime(test_df['日期'])

    # --- 2. 应用滚动训练窗口 ---
    print(f"\n应用滚动训练窗口，只使用最近 {TRAINING_WINDOW_DAYS} 天的数据...")
    last_train_date = train_df_full['日期'].max()
    rolling_start_date = last_train_date - pd.Timedelta(days=TRAINING_WINDOW_DAYS)
    train_df = train_df_full[train_df_full['日期'] >= rolling_start_date].copy()
    print(f"滚动训练数据范围: {train_df['日期'].min().date()} 到 {train_df['日期'].max().date()}")

    # --- 3. 特征工程 & 标签定义 ---
    train_df = create_features(train_df)
    test_df = create_features(test_df)
    train_df['target'] = train_df.groupby('股票代码')['涨跌幅'].shift(-1)

    feature_cols = [col for col in train_df.columns if any(s in col for s in ['_lag_', '_D', 'MA_diff'])]
    print("\n使用的特征列:", feature_cols)

    inference_date_str = '2025-04-25'
    inference_df = test_df[test_df['日期'] == inference_date_str].copy()
    if inference_df.empty:
        print(f"错误: 在 test.csv 的 {inference_date_str} 没有找到数据。")
        return

    # --- 4. 数据预处理 ---
    train_df = preprocess_features(train_df, feature_cols)
    inference_df = preprocess_features(inference_df, feature_cols)

    train_df.dropna(subset=feature_cols + ['target'], inplace=True)
    inference_df.dropna(subset=feature_cols, inplace=True)

    # --- 5. 【优化2: Optuna超参数调优】 ---
    print("\n开始使用Optuna进行超参数调优...")

    # 从滚动数据中再分出一部分作为验证集，用于调优
    X = train_df[feature_cols]
    y = train_df['target']
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

    def objective(trial):
        params = {
            'objective': 'regression_l1',
            'metric': 'l1',
            'n_estimators': 1000,
            'verbosity': -1,
            'n_jobs': -1,
            'seed': 42,
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1),
            'num_leaves': trial.suggest_int('num_leaves', 20, 100),
            'max_depth': trial.suggest_int('max_depth', 5, 20),
            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
            'reg_alpha': trial.suggest_float('reg_alpha', 0.0, 1.0),
            'reg_lambda': trial.suggest_float('reg_lambda', 0.0, 1.0),
        }

        model = lgb.LGBMRegressor(**params)
        model.fit(X_train, y_train,
                  eval_set=[(X_val, y_val)],
                  eval_metric='l1',
                  callbacks=[lgb.early_stopping(50, verbose=False)])

        preds = model.predict(X_val)
        loss = np.mean(np.abs(preds - y_val))  # L1 loss
        return loss

    study = optuna.create_study(direction='minimize')
    study.optimize(objective, n_trials=50)  # 运行50次试验

    best_params = study.best_params
    print(f"Optuna找到的最佳参数: {best_params}")
    print(f"最佳验证集L1损失: {study.best_value}")

    # --- 6. 最终模型训练 ---
    print("\n使用最佳参数训练最终模型...")
    final_model = lgb.LGBMRegressor(objective='regression_l1', n_estimators=1000, **best_params)
    final_model.fit(X, y,  # 在全部滚动数据上训练
                    eval_set=[(X_val, y_val)],
                    callbacks=[lgb.early_stopping(100, verbose=True)])

    # --- 7. 推理与预测 ---
    next_trading_day = pd.to_datetime(inference_date_str) + pd.Timedelta(days=3)
    print(f"\n对 {inference_date_str} 的数据进行推理，预测 {next_trading_day.date()} 的表现...")
    X_inference = inference_df[feature_cols]
    inference_df['score'] = final_model.predict(X_inference)

    # --- 8. 结果生成 ---
    ranked_results = inference_df.sort_values(by='score', ascending=False)
    top_10, bottom_10 = ranked_results.head(10), ranked_results.tail(10)

    print("\n预测涨幅最大的10支股票:")
    print(top_10[['股票代码', 'score']])
    print("\n预测涨幅最小的10支股票:")
    print(bottom_10[['股票代码', 'score']])

    top_10_codes, bottom_10_codes = top_10['股票代码'].str.zfill(6).values, bottom_10['股票代码'].iloc[::-1].str.zfill(
        6).values
    result_df = pd.DataFrame({'涨幅最大股票代码': top_10_codes, '涨幅最小股票代码': bottom_10_codes})
    result_df.to_csv(OUTPUT_CSV_PATH, index=False)
    print(f"\n结果已成功保存到 {OUTPUT_CSV_PATH} 文件中。")


if __name__ == '__main__':
    main()