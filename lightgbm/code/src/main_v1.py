import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
from pathlib import Path


def create_features(df):
    """基于量价数据创建因子（特征）"""
    print("开始创建特征...")
    df = df.sort_values(by=['股票代码', '日期']).copy()

    # 动量因子 (Momentum)
    for lag in [1, 2, 3, 5, 10, 20]:
        df[f'涨跌幅_lag_{lag}'] = df.groupby('股票代码')['涨跌幅'].transform(lambda x: x.shift(lag))

    # 波动率因子 (Volatility)
    for window in [5, 10, 20]:
        df[f'波动率_{window}D'] = df.groupby('股票代码')['涨跌幅'].transform(
            lambda x: x.rolling(window=window).std().shift(1)
        )

    # 成交量/换手率因子 (Volume/Turnover)
    for window in [5, 10, 20]:
        df[f'换手率_{window}D_mean'] = df.groupby('股票代码')['换手率'].transform(
            lambda x: x.rolling(window=window).mean().shift(1)
        )

    # 技术指标: 移动平均线差值 (MACD-like)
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
        if not valid_cols:
            return group

        scaler = StandardScaler()
        group[valid_cols] = scaler.fit_transform(group[valid_cols])
        return group

    tqdm.pandas(desc="截面标准化")
    df_processed = df_processed.dropna(subset=feature_cols, how='all').groupby(
        '日期',
        group_keys=False
    ).progress_apply(cross_sectional_standardize)

    print("数据预处理完成。")
    return df_processed


def main():
    # --- 0. 路径设置 ---
    SCRIPT_DIR = Path(__file__).parent
    ROOT_DIR = SCRIPT_DIR.parent.parent
    DATA_DIR = ROOT_DIR / "data"
    TRAIN_CSV_PATH = DATA_DIR / "train.csv"
    TEST_CSV_PATH = DATA_DIR / "test.csv"
    OUTPUT_CSV_PATH = ROOT_DIR / "result.csv"

    print(f"项目根目录: {ROOT_DIR}")
    print(f"数据目录: {DATA_DIR}")
    print(f"输出路径: {OUTPUT_CSV_PATH}")

    # --- 1. 数据加载 ---
    print("加载指定的训练和测试集...")
    try:
        train_df = pd.read_csv(TRAIN_CSV_PATH, dtype={'股票代码': str})
        test_df = pd.read_csv(TEST_CSV_PATH, dtype={'股票代码': str})
    except FileNotFoundError as e:
        print(f"错误: 文件未找到 - {e}。请确认您的目录结构是否正确。")
        return

    train_df['日期'] = pd.to_datetime(train_df['日期'])
    test_df['日期'] = pd.to_datetime(test_df['日期'])

    # --- 2. 创建特征 ---
    train_df = create_features(train_df)
    test_df = create_features(test_df)

    # --- 3. 定义标签 (只在训练集上) ---
    print("在训练集上创建标签...")
    train_df['target'] = train_df.groupby('股票代码')['涨跌幅'].shift(-1)

    feature_cols = [col for col in train_df.columns if any(s in col for s in ['_lag_', '_D', 'MA_diff'])]
    print("\n使用的特征列:")
    print(feature_cols)

    inference_date_str = '2025-04-25'
    inference_df = test_df[test_df['日期'] == inference_date_str].copy()

    if inference_df.empty:
        print(f"错误: 在 test.csv 的 {inference_date_str} 没有找到任何数据用于推理。")
        return

    # --- 5. 数据预处理 ---
    train_df = preprocess_features(train_df, feature_cols)
    inference_df = preprocess_features(inference_df, feature_cols)

    train_df.dropna(subset=feature_cols + ['target'], inplace=True)
    inference_df.dropna(subset=feature_cols, inplace=True)

    # --- 6. 模型训练 ---
    print("\n开始训练LGBMRegressor模型...")
    X_train = train_df[feature_cols]
    y_train = train_df['target']

    model = lgb.LGBMRegressor(
        objective='regression_l1',  # 使用L1损失，对异常值更鲁棒
        n_estimators=1000,
        learning_rate=0.05,
        num_leaves=31,
        verbose=-1,
        random_state=42,
        n_jobs=-1,
    )

    model.fit(
        X_train, y_train,
        eval_set=[(X_train, y_train)],
        eval_metric='l1',  # 评估指标也相应修改
        callbacks=[lgb.early_stopping(100, verbose=True)]
    )

    # --- 7. 推理与预测 ---
    next_trading_day = pd.to_datetime(inference_date_str) + pd.Timedelta(days=3)
    print(f"\n对 {inference_date_str} 的数据进行推理，预测 {next_trading_day.date()} 的表现...")

    X_inference = inference_df[feature_cols]
    # 'score' 现在是模型预测出的具体涨跌幅值
    inference_df['score'] = model.predict(X_inference)

    # --- 8. 结果生成 ---
    # 根据预测出的分数（预测涨跌幅）进行排序
    ranked_results = inference_df.sort_values(by='score', ascending=False)

    top_10 = ranked_results.head(10)
    bottom_10 = ranked_results.tail(10)

    print("\n预测涨幅最大的10支股票:")
    print(top_10[['股票代码', 'score']])

    print("\n预测涨幅最小的10支股票:")
    print(bottom_10[['股票代码', 'score']])

    top_10_codes = top_10['股票代码'].str.zfill(6).values
    bottom_10_codes = bottom_10['股票代码'].iloc[::-1].str.zfill(6).values

    result_df = pd.DataFrame({
        '涨幅最大股票代码': top_10_codes,
        '涨幅最小股票代码': bottom_10_codes
    })

    result_df.to_csv(OUTPUT_CSV_PATH, index=False)
    print(f"\n结果已成功保存到 {OUTPUT_CSV_PATH} 文件中。")


if __name__ == '__main__':
    main()