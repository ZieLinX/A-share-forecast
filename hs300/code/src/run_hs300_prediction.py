#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
沪深300股票预测系统 - 主运行脚本
完全基于原始run_task.py架构
"""

import torch
import torch.nn as nn
import torch.optim as optim
import os
import time
import argparse
import numpy as np

# 导入自定义模块
from hs300_data_processor import HS300DataLoader, process_hs300_data
from hs300_model import HS300StockSelection
from utils import get_args, random_seed_control


def setup_device():
    """设置设备"""
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"使用GPU: {torch.cuda.get_device_name()}")
    else:
        device = torch.device('cpu')
        print("使用CPU")
    return device


def main():
    """主函数"""
    # 获取参数
    args = get_args()
    
    # 设置随机种子
    random_seed_control(args.seed)
    
    # 设置设备
    device = setup_device()
    
    # 处理数据（如果还没有处理过）
    data_path = os.path.join(os.getcwd(), './data')
    if not os.path.exists(os.path.join(data_path, 'HS300_all_features.pkl')):
        print("开始处理沪深300数据...")
        process_hs300_data()
        print("数据处理完成！")
    
    # 创建数据加载器
    print("创建数据加载器...")
    stocksl_dataloader = HS300DataLoader(
        args=args,
        seq_len=args.days,
        feature_describe=args.feature_describe,
        save_memory=args.save_memory,
        device=device
    )
    
    # 创建股票选择器
    print("创建股票选择器...")
    stock_selection = HS300StockSelection(
        args=args,
        stocksl_dataloader=stocksl_dataloader,
        device=device
    )
    
    # 运行实验
    print("开始训练模型...")
    test_pnls, test_srs = stock_selection.run_stocksl_exp(finetune=False)
    
    if test_pnls is not None:
        print(f"最终测试结果 - PnL: {test_pnls[0]:.4f}, SR: {test_srs[0]:.4f}")
    
    # 预测涨幅最大和最小的股票
    print("\n预测2025年4月28日涨幅最大和最小的股票...")
    top_stocks, bottom_stocks = stock_selection.predict_top_stocks()
    
    # 打印预测结果
    print("\n" + "=" * 50)
    print("预测结果 - 2025年4月28日")
    print("=" * 50)
    
    print(f"\n预测涨幅最大的10支股票:")
    print("-" * 40)
    for i, (stock_code, pred_return) in enumerate(top_stocks, 1):
        print(f"{i:2d}. {stock_code}: {pred_return:.4f} ({pred_return*100:.2f}%)")
    
    print(f"\n预测涨幅最小的10支股票:")
    print("-" * 40)
    for i, (stock_code, pred_return) in enumerate(bottom_stocks, 1):
        print(f"{i:2d}. {stock_code}: {pred_return:.4f} ({pred_return*100:.2f}%)")
    
    # 保存结果
    save_results(top_stocks, bottom_stocks)
    
    print("\n预测完成！")


def save_results(top_stocks, bottom_stocks):
    """保存预测结果"""
    import json
    import pandas as pd
    
    results = {
        'prediction_date': '2025-04-28',
        'top_stocks': [{'rank': i+1, 'stock_code': code, 'predicted_return': float(ret)} 
                      for i, (code, ret) in enumerate(top_stocks)],
        'bottom_stocks': [{'rank': i+1, 'stock_code': code, 'predicted_return': float(ret)} 
                         for i, (code, ret) in enumerate(bottom_stocks)]
    }
    
    # 保存JSON格式
    with open('hs300_prediction_results.json', 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    # 保存CSV格式
    top_df = pd.DataFrame([
        {'rank': i+1, 'stock_code': code, 'predicted_return': ret, 'return_percent': ret*100}
        for i, (code, ret) in enumerate(top_stocks)
    ])
    
    bottom_df = pd.DataFrame([
        {'rank': i+1, 'stock_code': code, 'predicted_return': ret, 'return_percent': ret*100}
        for i, (code, ret) in enumerate(bottom_stocks)
    ])
    
    top_df.to_csv('hs300_top_stocks.csv', index=False, encoding='utf-8-sig')
    bottom_df.to_csv('hs300_bottom_stocks.csv', index=False, encoding='utf-8-sig')
    
    print(f"\n预测结果已保存到:")
    print(f"  JSON: hs300_prediction_results.json")
    print(f"  CSV: hs300_top_stocks.csv")
    print(f"  CSV: hs300_bottom_stocks.csv")


if __name__ == "__main__":
    main() 