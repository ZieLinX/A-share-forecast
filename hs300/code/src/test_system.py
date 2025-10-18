#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
系统测试脚本
验证沪深300股票预测系统的各个组件是否正常工作
"""

import os
import sys
import torch
import numpy as np
import pandas as pd
from datetime import datetime

def test_imports():
    """测试导入"""
    print("=" * 50)
    print("测试模块导入...")
    
    try:
        from hs300_data_processor import HS300DataProcessor
        print("✓ HS300DataProcessor 导入成功")
    except ImportError as e:
        print(f"✗ HS300DataProcessor 导入失败: {e}")
        return False
    
    try:
        from hs300_model import HS300Transformer, HS300Predictor
        print("✓ HS300Transformer 导入成功")
        print("✓ HS300Predictor 导入成功")
    except ImportError as e:
        print(f"✗ 模型模块导入失败: {e}")
        return False
    
    try:
        import torch
        print(f"✓ PyTorch 版本: {torch.__version__}")
    except ImportError as e:
        print(f"✗ PyTorch 导入失败: {e}")
        return False
    
    try:
        import pandas as pd
        print(f"✓ Pandas 版本: {pd.__version__}")
    except ImportError as e:
        print(f"✗ Pandas 导入失败: {e}")
        return False
    
    try:
        import numpy as np
        print(f"✓ NumPy 版本: {np.__version__}")
    except ImportError as e:
        print(f"✗ NumPy 导入失败: {e}")
        return False
    
    return True


def test_data_generation():
    """测试数据生成"""
    print("\n" + "=" * 50)
    print("测试数据生成...")
    
    try:
        from generate_sample_data import generate_sample_data
        train_df, test_df = generate_sample_data()
        
        print(f"✓ 训练数据生成成功: {len(train_df)} 条记录")
        print(f"✓ 测试数据生成成功: {len(test_df)} 条记录")
        
        # 检查数据格式
        required_columns = ['stock_code', 'date', 'open', 'close', 'high', 'low', 
                          'volume', 'amount', 'turnover_rate', 'change_rate']
        
        for col in required_columns:
            if col in train_df.columns and col in test_df.columns:
                print(f"✓ 列 '{col}' 存在")
            else:
                print(f"✗ 列 '{col}' 缺失")
                return False
        
        return True
        
    except Exception as e:
        print(f"✗ 数据生成失败: {e}")
        return False


def test_data_processing():
    """测试数据处理"""
    print("\n" + "=" * 50)
    print("测试数据处理...")
    
    try:
        from hs300_data_processor import HS300DataProcessor
        
        processor = HS300DataProcessor(data_dir='./data')
        
        # 测试数据加载
        train_df, test_df = processor.load_data()
        print("✓ 数据加载成功")
        
        # 测试特征创建
        features_df = processor.create_features(train_df.head(1000))
        print("✓ 特征创建成功")
        
        # 测试序列准备
        sequences, stock_codes, target_prices = processor.prepare_sequences(
            features_df.head(100), sequence_length=10
        )
        print(f"✓ 序列准备成功: {len(sequences)} 个序列")
        
        # 测试标准化
        sequences_normalized = processor.normalize_features(sequences)
        print("✓ 特征标准化成功")
        
        return True
        
    except Exception as e:
        print(f"✗ 数据处理失败: {e}")
        return False


def test_model():
    """测试模型"""
    print("\n" + "=" * 50)
    print("测试模型...")
    
    try:
        from hs300_model import HS300Transformer
        
        # 创建模型
        input_size = 20  # 示例特征维度
        model = HS300Transformer(
            input_size=input_size,
            hidden_size=64,
            num_layers=1,
            num_heads=4,
            sequence_length=10
        )
        print("✓ 模型创建成功")
        
        # 测试前向传播
        batch_size = 4
        x = torch.randn(batch_size, 10, input_size)
        output = model(x)
        
        print(f"✓ 前向传播成功: 输入形状 {x.shape}, 输出形状 {output.shape}")
        
        # 测试模型参数
        total_params = sum(p.numel() for p in model.parameters())
        print(f"✓ 模型参数数量: {total_params:,}")
        
        return True
        
    except Exception as e:
        print(f"✗ 模型测试失败: {e}")
        return False


def test_training():
    """测试训练流程"""
    print("\n" + "=" * 50)
    print("测试训练流程...")
    
    try:
        from hs300_data_processor import HS300DataProcessor
        from hs300_model import HS300Transformer, HS300Predictor, create_data_loaders
        
        # 准备数据
        processor = HS300DataProcessor(data_dir='./data')
        X_train, y_train, stock_codes_train = processor.prepare_training_data(
            sequence_length=10  # 使用较短的序列进行快速测试
        )
        
        if X_train is None or y_train is None:
            print("✗ 训练数据准备失败")
            return False
        
        print(f"✓ 训练数据准备成功: X={X_train.shape}, y={y_train.shape}")
        
        # 创建数据加载器
        train_loader, val_loader, _, _ = create_data_loaders(
            X_train, y_train, stock_codes_train, 
            batch_size=8, train_ratio=0.8
        )
        print("✓ 数据加载器创建成功")
        
        # 创建模型
        input_size = X_train.shape[-1]
        model = HS300Transformer(
            input_size=input_size,
            hidden_size=64,
            num_layers=1,
            num_heads=4,
            sequence_length=10
        )
        
        # 创建预测器
        device = torch.device('cpu')  # 使用CPU进行测试
        predictor = HS300Predictor(model, device)
        
        # 测试一个训练轮次
        model.train()
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            
            outputs = model(batch_x)
            loss = torch.nn.MSELoss()(outputs, batch_y)
            
            print(f"✓ 训练轮次测试成功: 损失={loss.item():.6f}")
            break
        
        return True
        
    except Exception as e:
        print(f"✗ 训练流程测试失败: {e}")
        return False


def test_prediction():
    """测试预测流程"""
    print("\n" + "=" * 50)
    print("测试预测流程...")
    
    try:
        from hs300_data_processor import HS300DataProcessor
        from hs300_model import HS300Transformer, HS300Predictor, InferenceDataLoader
        
        # 准备推理数据
        processor = HS300DataProcessor(data_dir='./data')
        X_test, stock_codes_test = processor.prepare_inference_data(
            sequence_length=10
        )
        
        if X_test is None:
            print("✗ 推理数据准备失败")
            return False
        
        print(f"✓ 推理数据准备成功: X={X_test.shape}")
        
        # 创建模型
        input_size = X_test.shape[-1]
        model = HS300Transformer(
            input_size=input_size,
            hidden_size=64,
            num_layers=1,
            num_heads=4,
            sequence_length=10
        )
        
        # 创建预测器
        device = torch.device('cpu')
        predictor = HS300Predictor(model, device)
        
        # 创建推理数据加载器
        test_loader = InferenceDataLoader(X_test, stock_codes_test, batch_size=8)
        
        # 测试预测
        model.eval()
        with torch.no_grad():
            for batch_x, batch_stock_codes in test_loader:
                batch_x = batch_x.to(device)
                outputs = model(batch_x)
                
                print(f"✓ 预测测试成功: 批次大小={len(batch_x)}, 预测形状={outputs.shape}")
                break
        
        # 测试获取top预测
        predictions = np.random.randn(20)  # 模拟预测结果
        stock_codes = [f"stock_{i:03d}" for i in range(20)]
        
        top_stocks, bottom_stocks = predictor.get_top_predictions(
            predictions, stock_codes, top_k=5
        )
        
        print(f"✓ Top预测测试成功: 涨幅最大={len(top_stocks)}支, 涨幅最小={len(bottom_stocks)}支")
        
        return True
        
    except Exception as e:
        print(f"✗ 预测流程测试失败: {e}")
        return False


def main():
    """主测试函数"""
    print("沪深300股票预测系统 - 系统测试")
    print("=" * 50)
    
    tests = [
        ("模块导入", test_imports),
        ("数据生成", test_data_generation),
        ("数据处理", test_data_processing),
        ("模型测试", test_model),
        ("训练流程", test_training),
        ("预测流程", test_prediction)
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        try:
            if test_func():
                passed += 1
                print(f"✓ {test_name} 通过")
            else:
                print(f"✗ {test_name} 失败")
        except Exception as e:
            print(f"✗ {test_name} 异常: {e}")
    
    print("\n" + "=" * 50)
    print(f"测试结果: {passed}/{total} 通过")
    
    if passed == total:
        print("🎉 所有测试通过！系统可以正常使用。")
        print("\n下一步:")
        print("1. 准备真实数据或使用示例数据")
        print("2. 运行: python run_hs300_prediction.py --mode train_and_predict")
    else:
        print("⚠️  部分测试失败，请检查错误信息。")
    
    return passed == total


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1) 