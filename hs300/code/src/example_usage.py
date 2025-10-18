#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
沪深300股票预测系统 - 使用示例
"""

import os
import sys

def main():
    """主函数 - 展示系统使用方法"""
    
    print("沪深300股票预测系统 - 使用示例")
    print("=" * 50)
    
    print("\n1. 首先安装依赖包:")
    print("   pip install -r requirements.txt")
    
    print("\n2. 生成示例数据（如果没有真实数据）:")
    print("   python generate_sample_data.py")
    
    print("\n3. 运行系统测试:")
    print("   python test_system.py")
    
    print("\n4. 训练模型并预测:")
    print("   python run_hs300_prediction.py --mode train_and_predict")
    
    print("\n5. 仅训练模型:")
    print("   python run_hs300_prediction.py --mode train")
    
    print("\n6. 仅进行预测（需要已有训练好的模型）:")
    print("   python run_hs300_prediction.py --mode predict")
    
    print("\n7. 自定义参数训练:")
    print("   python run_hs300_prediction.py \\")
    print("       --data_dir ./data \\")
    print("       --train_file train.csv \\")
    print("       --test_file test.csv \\")
    print("       --hidden_size 256 \\")
    print("       --num_layers 3 \\")
    print("       --batch_size 64 \\")
    print("       --epochs 200 \\")
    print("       --learning_rate 0.0005 \\")
    print("       --top_k 10 \\")
    print("       --mode train_and_predict")
    
    print("\n8. 查看预测结果:")
    print("   - prediction_results.json (JSON格式)")
    print("   - prediction_results_top_stocks.csv (涨幅最大股票)")
    print("   - prediction_results_bottom_stocks.csv (涨幅最小股票)")
    
    print("\n" + "=" * 50)
    print("数据格式要求:")
    print("CSV文件应包含以下列:")
    print("  - stock_code: 股票代码 (如: 000001.SZ)")
    print("  - date: 日期 (格式: YYYY-MM-DD)")
    print("  - open: 开盘价")
    print("  - close: 收盘价")
    print("  - high: 最高价")
    print("  - low: 最低价")
    print("  - volume: 成交量")
    print("  - amount: 成交额")
    print("  - turnover_rate: 换手率")
    print("  - change_rate: 涨跌幅")
    
    print("\n时间范围要求:")
    print("  - 训练数据: 2015-04-20 到 2025-04-20")
    print("  - 测试数据: 2015-04-20 到 2025-04-25")
    print("  - 预测目标: 2025-04-28 (周一)")
    
    print("\n" + "=" * 50)
    print("系统特点:")
    print("✓ 自动特征工程 (技术指标)")
    print("✓ Transformer深度学习模型")
    print("✓ GPU加速支持")
    print("✓ 早停机制防止过拟合")
    print("✓ 自动保存最佳模型")
    print("✓ 多种输出格式")
    
    print("\n" + "=" * 50)
    print("注意事项:")
    print("⚠️  确保数据完整，无缺失值")
    print("⚠️  股票代码使用标准格式")
    print("⚠️  日期格式为YYYY-MM-DD")
    print("⚠️  数值精度: 价格2位小数，比率4位小数")
    
    print("\n" + "=" * 50)
    print("故障排除:")
    print("内存不足: 减少 --batch_size")
    print("训练慢: 减少 --epochs 或使用GPU")
    print("结果不理想: 调整模型参数")
    
    print("\n" + "=" * 50)
    print("开始使用:")
    print("1. 准备数据文件 train.csv 和 test.csv")
    print("2. 运行: python run_hs300_prediction.py --mode train_and_predict")
    print("3. 查看预测结果文件")


if __name__ == "__main__":
    main() 