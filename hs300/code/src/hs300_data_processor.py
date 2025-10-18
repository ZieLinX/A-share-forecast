import random
import numpy as np
import pickle as pkl
import json
import os
from datetime import datetime
import torch
import pandas as pd
from sklearn.preprocessing import StandardScaler


def process_hs300_data(data_dir='./data'):
    """处理沪深300数据，参考原始process_eod_data函数"""
    data_path = os.path.join(os.getcwd(), data_dir)
    
    # 读取训练和测试数据
    train_df = pd.read_csv(os.path.join(data_path, 'train.csv'))
    test_df = pd.read_csv(os.path.join(data_path, 'test.csv'))
    
    # 合并数据
    all_df = pd.concat([train_df, test_df], ignore_index=True)
    
    # 标准化列名
    column_mapping = {
        '股票代码': 'stock_code',
        '日期': 'date',
        '开盘': 'open',
        '收盘': 'close', 
        '最高': 'high',
        '最低': 'low',
        '成交量': 'volume',
        '成交额': 'amount',
        '振幅': 'amplitude',
        '涨跌额': 'change_amount',
        '换手率': 'turnover_rate',
        '涨跌幅': 'change_rate'
    }
    
    all_df = all_df.rename(columns=column_mapping)
    
    # 转换日期格式
    all_df['date'] = pd.to_datetime(all_df['date'])
    
    # 获取所有股票代码
    tickers = all_df['stock_code'].unique()
    print(f'#tickers selected: {len(tickers)}')
    
    # 按股票分组处理数据
    all_features = {}
    
    for ticker in tickers:
        stock_data = all_df[all_df['stock_code'] == ticker].sort_values('date')
        
        if len(stock_data) < 30:  # 至少需要30天数据
            continue
            
        # 计算移动平均特征，参考原始代码
        features = calculate_moving_averages(stock_data)
        all_features[ticker] = features
    
    # 保存处理后的数据
    save_data = {
        'all_features': all_features,
        'tickers': list(all_features.keys())
    }
    
    with open(os.path.join(data_path, 'HS300_all_features.pkl'), 'wb') as fw:
        pkl.dump(save_data, fw)
    
    print(f"数据处理完成，共处理 {len(all_features)} 只股票")
    return all_features


def calculate_moving_averages(stock_data):
    """计算移动平均特征，完全参考原始代码逻辑"""
    # 提取价格数据：Open, High, Low, Close, Volume
    prices = stock_data[['open', 'high', 'low', 'close', 'volume']].values
    
    # 计算移动平均线
    mov_aver_features = np.zeros([len(prices), 4 * 5], dtype=float)
    
    # 4 columns refers to 5-, 10-, 20-, 30-days average for 5 prices Open, High, Low, Close, Volume
    # 5-Open, 10-Open, 20-Open, 30-Open, 5-High, 10-High, 20-High, 30-High, ...
    
    for row in range(30, len(prices)):  # 从第30天开始计算
        aver_5, aver_10, aver_20, aver_30 = [0.0] * 5, [0.0] * 5, [0.0] * 5, [0.0] * 5
        count_5, count_10, count_20, count_30 = 0, 0, 0, 0
        
        for offset in range(30):
            if row - offset >= 0:
                if offset < 5:
                    count_5 += 1
                    for price_index in range(5):
                        aver_5[price_index] += prices[row - offset][price_index]
                if offset < 10:
                    count_10 += 1
                    for price_index in range(5):
                        aver_10[price_index] += prices[row - offset][price_index]
                if offset < 20:
                    count_20 += 1
                    for price_index in range(5):
                        aver_20[price_index] += prices[row - offset][price_index]
                if offset < 30:
                    count_30 += 1
                    for price_index in range(5):
                        aver_30[price_index] += prices[row - offset][price_index]
        
        # 计算平均值
        for price_index in range(5):
            if count_5 > 0:
                mov_aver_features[row][4 * price_index + 0] = aver_5[price_index] / count_5
            if count_10 > 0:
                mov_aver_features[row][4 * price_index + 1] = aver_10[price_index] / count_10
            if count_20 > 0:
                mov_aver_features[row][4 * price_index + 2] = aver_20[price_index] / count_20
            if count_30 > 0:
                mov_aver_features[row][4 * price_index + 3] = aver_30[price_index] / count_30
    
    # 标准化特征，参考原始代码
    price_min = np.min(prices[30:, :5], 0)
    price_max = np.max(prices[30:, :5], 0)
    for price_index in range(5):
        if price_max[price_index] > 0:
            mov_aver_features[:, 4 * price_index: 4 * price_index + 4] = (
                mov_aver_features[:, 4 * price_index: 4 * price_index + 4] / price_max[price_index])
    
    # 构建最终特征矩阵，参考原始代码
    # 5 columns refers to 5-, 10-, 20-, 30-days average, ori_value for 5 prices Open, High, Low, Close, Volume
    # 5-Open, 10-Open, 20-Open, 30-Open, Open, 5-High, 10-High, 20-High, 30-High, High, ...
    features = np.ones([len(prices), 1+5*5], dtype=float) * -1234
    
    # 设置时间索引
    for row in range(len(prices)):
        features[row][0] = row
    
    # 填充特征
    for row in range(30, len(prices)):
        for price_index in range(5):
            features[row][1+5*price_index: 1+5*price_index+4] = \
                mov_aver_features[row][4*price_index: 4*price_index+4]
            # 原始价格值（标准化后）
            if price_max[price_index] > 0:
                features[row][1+5*price_index+4] = prices[row][price_index] / price_max[price_index]
    
    return features


class HS300DataLoader():
    """沪深300数据加载器，完全参考原始MyDataLoader"""
    def __init__(self, args, seq_len, feature_describe, save_memory, device):
        self.args = args
        self.save_memory = save_memory
        self.device = device
        self.index_tra_dates = None
        self.tra_dates_index = None
        
        # 设置验证和测试起始索引
        self.valid_start_index = 756  # 参考原始设置
        self.test_start_index = 1008  # 参考原始设置
        
        stocksl_data_file = ('./data/stocksl_data_market-HS300_days-' + str(seq_len)
                             + '_feauture-' + feature_describe + '_seed-' + str(args.seed)+'.pkl')
        print('Making stocksl data')
        
        train_x, train_y, train_mask, valid_x, valid_y, valid_mask, test_x, test_y, test_mask \
            = self.make_stocksel_dataset(seq_len, feature_describe)
        
        if self.save_memory:
            device = 'cpu'
        
        self.train_x = torch.Tensor(train_x).to(device)
        self.train_y = torch.Tensor(train_y).to(device)
        self.train_mask = torch.Tensor(train_mask).to(device)
        self.valid_x = torch.Tensor(valid_x).to(device)
        self.valid_y = torch.Tensor(valid_y).to(device)
        self.valid_mask = torch.Tensor(valid_mask).to(device)
        self.test_x = torch.Tensor(test_x).to(device)
        self.test_y = torch.Tensor(test_y).to(device)
        self.test_mask = torch.Tensor(test_mask).to(device)

        self.batch_x = ''
        self.batch_y = ''
        self.batch_mask = ''

    def move_device(self):
        self.batch_x = self.batch_x.to(self.device)
        self.batch_y = self.batch_y.to(self.device)
        self.batch_mask = self.batch_mask.to(self.device)

    def get_train_data(self, shuffle=False):
        if shuffle:
            rand_id = list(range(len(self.train_x)))
            random.shuffle(rand_id)
            self.batch_x = self.train_x[rand_id]
            self.batch_y = self.train_y[rand_id]
            self.batch_mask = self.train_mask[rand_id]
        else:
            self.batch_x = self.train_x
            self.batch_y = self.train_y
            self.batch_mask = self.train_mask
        if self.save_memory:
            self.move_device()

    def get_valid_data(self, shuffle=False):
        if shuffle:
            rand_id = list(range(len(self.valid_x)))
            random.shuffle(rand_id)
            self.batch_x = self.valid_x[rand_id]
            self.batch_y = self.valid_y[rand_id]
            self.batch_mask = self.valid_mask[rand_id]
        else:
            self.batch_x = self.valid_x
            self.batch_y = self.valid_y
            self.batch_mask = self.valid_mask
        if self.save_memory:
            self.move_device()

    def get_test_data(self, shuffle=False):
        if shuffle:
            rand_id = list(range(len(self.test_x)))
            random.shuffle(rand_id)
            self.batch_x = self.test_x[rand_id]
            self.batch_y = self.test_y[rand_id]
            self.batch_mask = self.test_mask[rand_id]
        else:
            self.batch_x = self.test_x
            self.batch_y = self.test_y
            self.batch_mask = self.test_mask
        if self.save_memory:
            self.move_device()

    def get_train_valid_data(self, shuffle=False):
        train_valid_x = torch.cat((self.train_x, self.valid_x), 0)
        train_valid_y = torch.cat((self.train_y, self.valid_y), 0)
        train_valid_mask = torch.cat((self.train_mask, self.valid_mask), 0)
        if shuffle:
            rand_id = list(range(len(train_valid_x)))
            random.shuffle(rand_id)
            self.batch_x = train_valid_x[rand_id]
            self.batch_y = train_valid_y[rand_id]
            self.batch_mask = train_valid_mask[rand_id]
        else:
            self.batch_x = train_valid_x
            self.batch_y = train_valid_y
            self.batch_mask = train_valid_mask
        if self.save_memory:
            self.move_device()

    def make_stocksel_dataset(self, seq_len, feature_describe):
        """制作股票选择数据集，完全参考原始make_stocksel_dataset"""
        data_path = os.path.join(os.getcwd(), './data')
        
        # 如果特征文件不存在，先处理数据
        if not os.path.exists(os.path.join(data_path, 'HS300_all_features.pkl')):
            process_hs300_data()
        
        with open(os.path.join(data_path, 'HS300_all_features.pkl'), 'rb') as fr:
            data = pkl.load(fr)
        all_stock_features = data['all_features']

        all_features = [all_stock_features[stock][:-1, 1:] for stock in all_stock_features.keys()]
        all_features = np.stack(all_features)
        
        # 5 prices Open, High, Low, Close, Volume
        # 5-Open, 10-Open, 20-Open, 30-Open, 5-High, 10-High, 20-High, 30-High, ...

        # the index is for y
        valid_start_index = self.valid_start_index
        test_start_index = self.test_start_index
        label_dim = 19  # 收盘价位置
        if feature_describe == 'all':
            feature_dim = list(range(25))
        elif feature_describe == 'close_only':
            feature_dim = [15, 16, 17, 18, 19]  # 收盘价相关特征
        else:
            feature_dim = feature_describe
            
        train_x, train_y, valid_x, valid_y, test_x, test_y = [], [], [], [], [], []
        for i in range(seq_len, all_features.shape[1]):
            if i < valid_start_index:
                train_x.append(all_features[:, i-seq_len: i, feature_dim])
                train_y.append(all_features[:, i-1: i+1, label_dim])
            elif i < test_start_index:
                valid_x.append(all_features[:, i-seq_len: i, feature_dim])
                valid_y.append(all_features[:, i-1: i+1, label_dim])
            else:
                test_x.append(all_features[:, i - seq_len: i, feature_dim])
                test_y.append(all_features[:, i-1: i+1, label_dim])
                
        train_x = np.stack(train_x)
        train_y = np.stack(train_y)
        valid_x = np.stack(valid_x)
        valid_y = np.stack(valid_y)
        test_x = np.stack(test_x)
        test_y = np.stack(test_y)

        train_mask = ((train_x == -1234).sum(3).sum(2) + (train_y == -1234).sum(2) == 0).astype(float)
        valid_mask = ((valid_x == -1234).sum(3).sum(2) + (valid_y == -1234).sum(2) == 0).astype(float)
        test_mask = ((test_x == -1234).sum(3).sum(2) + (test_y == -1234).sum(2) == 0).astype(float)
        
        return train_x, train_y, train_mask, valid_x, valid_y, valid_mask, test_x, test_y, test_mask


if __name__ == "__main__":
    # 测试数据处理
    print("开始处理沪深300数据...")
    all_features = process_hs300_data()
    print("数据处理完成！") 