# 沪深300股票预测系统

基于Transformer深度学习模型预测沪深300指数成分股未来股价涨幅的系统。

## 项目概述

本项目基于现有的时间序列预训练模型架构，专门针对沪深300指数成分股进行股价预测。系统能够：

- 处理历史股价数据（开盘价、收盘价、最高价、最低价、成交量、成交额、换手率、涨跌幅）
- 自动生成技术指标特征（移动平均线、RSI、布林带、动量指标等）
- 使用Transformer模型进行时间序列预测
- 预测2025年4月28日涨幅最大和最小的股票各10支

## 系统架构

```
├── hs300_data_processor.py    # 数据处理器
├── hs300_model.py            # Transformer模型
├── run_hs300_prediction.py   # 主运行脚本
├── generate_sample_data.py   # 示例数据生成器
├── requirements.txt          # 依赖包列表
└── data/                    # 数据目录
    ├── train.csv            # 训练数据
    └── test.csv             # 测试数据
```

## 数据格式要求

### 训练数据 (train.csv)
- 时间范围：2015年4月20日至2025年4月20日
- 字段：股票代码、日期、开盘价、收盘价、最高价、最低价、成交量、成交额、换手率、涨跌幅

### 测试数据 (test.csv)
- 时间范围：2015年4月20日至2025年4月25日
- 字段：与训练数据相同

## 安装依赖

```bash
# 创建conda环境
conda create -n hs300_prediction python=3.8
conda activate hs300_prediction

# 安装依赖包
pip install -r requirements.txt
```

## 使用方法

### 1. 生成示例数据（可选）

如果您没有真实数据，可以使用示例数据生成器：

```bash
python generate_sample_data.py
```

这将生成符合格式要求的示例数据文件。

### 2. 训练模型并预测

```bash
# 训练模型并预测
python run_hs300_prediction.py --mode train_and_predict

# 仅训练模型
python run_hs300_prediction.py --mode train

# 仅进行预测（需要已有训练好的模型）
python run_hs300_prediction.py --mode predict
```

### 3. 自定义参数

```bash
python run_hs300_prediction.py \
    --data_dir ./data \
    --train_file train.csv \
    --test_file test.csv \
    --hidden_size 128 \
    --num_layers 2 \
    --num_heads 8 \
    --batch_size 32 \
    --epochs 100 \
    --learning_rate 0.001 \
    --sequence_length 32 \
    --top_k 10 \
    --mode train_and_predict
```

## 参数说明

### 数据参数
- `--data_dir`: 数据目录路径
- `--train_file`: 训练数据文件名
- `--test_file`: 测试数据文件名

### 模型参数
- `--hidden_size`: 隐藏层大小 (默认: 128)
- `--num_layers`: Transformer层数 (默认: 2)
- `--num_heads`: 注意力头数 (默认: 8)
- `--dropout`: Dropout率 (默认: 0.1)
- `--sequence_length`: 时间序列长度 (默认: 32)

### 训练参数
- `--batch_size`: 批次大小 (默认: 32)
- `--epochs`: 训练轮数 (默认: 100)
- `--learning_rate`: 学习率 (默认: 0.001)
- `--patience`: 早停耐心值 (默认: 10)
- `--train_ratio`: 训练集比例 (默认: 0.8)

### 预测参数
- `--top_k`: 预测股票数量 (默认: 10)

### 文件路径
- `--model_path`: 模型保存路径 (默认: hs300_model.pth)
- `--scaler_path`: 标准化器保存路径 (默认: scaler.pkl)
- `--output_path`: 预测结果保存路径 (默认: prediction_results.json)

## 输出结果

系统会生成以下文件：

1. **模型文件**: `hs300_model.pth` - 训练好的模型
2. **标准化器**: `scaler.pkl` - 特征标准化器
3. **预测结果**: 
   - `prediction_results.json` - JSON格式的预测结果
   - `prediction_results_top_stocks.csv` - 涨幅最大股票列表
   - `prediction_results_bottom_stocks.csv` - 涨幅最小股票列表

### 预测结果示例

```json
{
  "prediction_date": "2025-04-28",
  "top_stocks": [
    {"rank": 1, "stock_code": "000001.SZ", "predicted_return": 0.0856},
    {"rank": 2, "stock_code": "000002.SZ", "predicted_return": 0.0743},
    ...
  ],
  "bottom_stocks": [
    {"rank": 1, "stock_code": "600000.SH", "predicted_return": -0.0234},
    {"rank": 2, "stock_code": "600036.SH", "predicted_return": -0.0187},
    ...
  ]
}
```

## 技术特点

### 1. 特征工程
- **技术指标**: 移动平均线、RSI、布林带、动量指标
- **价格特征**: 开盘价、收盘价、最高价、最低价
- **交易特征**: 成交量、成交额、换手率、涨跌幅
- **衍生特征**: 价格位置、成交量比率、波动率

### 2. 模型架构
- **Transformer编码器**: 多头自注意力机制
- **位置编码**: 时间序列位置信息
- **特征嵌入**: 将原始特征映射到高维空间
- **全局池化**: 时间维度平均池化

### 3. 训练策略
- **早停机制**: 防止过拟合
- **学习率调度**: 自适应学习率调整
- **数据标准化**: 特征标准化处理
- **交叉验证**: 训练/验证集分割

## 性能优化

### GPU加速
系统自动检测GPU并优先使用：

```python
if torch.cuda.is_available():
    device = torch.device('cuda')
    print(f"使用GPU: {torch.cuda.get_device_name()}")
else:
    device = torch.device('cpu')
    print("使用CPU")
```

### 内存优化
- 批次处理减少内存占用
- 数据加载器支持内存优化模式
- 梯度累积支持大模型训练

## 注意事项

1. **数据质量**: 确保输入数据完整，无缺失值
2. **时间对齐**: 确保训练和测试数据时间范围正确
3. **股票代码**: 使用标准格式（如：000001.SZ）
4. **日期格式**: 使用YYYY-MM-DD格式
5. **数值精度**: 价格保留2位小数，比率保留4位小数

## 故障排除

### 常见问题

1. **内存不足**
   ```bash
   # 减少批次大小
   python run_hs300_prediction.py --batch_size 16
   ```

2. **训练时间过长**
   ```bash
   # 减少训练轮数
   python run_hs300_prediction.py --epochs 50
   ```

3. **预测结果不理想**
   ```bash
   # 调整模型参数
   python run_hs300_prediction.py --hidden_size 256 --num_layers 3
   ```

## 扩展功能

### 1. 多时间尺度预测
可以扩展支持多个预测时间点：

```python
# 预测多个日期
prediction_dates = ['2025-04-28', '2025-04-29', '2025-04-30']
```

### 2. 行业分类预测
可以添加行业分类信息进行分组预测：

```python
# 按行业分组预测
industry_groups = ['金融', '科技', '消费', '医药']
```

### 3. 风险评估
可以添加风险评估功能：

```python
# 计算预测置信度
confidence_scores = model.get_confidence_scores()
```

## 许可证

本项目基于MIT许可证开源。

## 贡献

欢迎提交Issue和Pull Request来改进这个项目。

## 联系方式

如有问题，请通过GitHub Issues联系。 