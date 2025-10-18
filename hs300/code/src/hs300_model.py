import pdb
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class SelfAttentionLayer(nn.Module):
    def __init__(self, hidden_size, num_heads):
        super(SelfAttentionLayer, self).__init__()
        assert hidden_size % num_heads == 0, "Hidden size must be divisible by the number of heads."
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads

        self.fc_q = nn.Linear(hidden_size, hidden_size)
        self.fc_k = nn.Linear(hidden_size, hidden_size)
        self.fc_v = nn.Linear(hidden_size, hidden_size)

        self.fc_o = nn.Linear(hidden_size, hidden_size)

    def forward(self, query, key, value, mask=None):
        batch_size = query.shape[0]

        Q = self.fc_q(query)  # (batch_size, seq_len, hidden_size)
        K = self.fc_k(key)  # (batch_size, seq_len, hidden_size)
        V = self.fc_v(value)  # (batch_size, seq_len, hidden_size)

        Q = Q.view(batch_size, -1, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        K = K.view(batch_size, -1, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        V = V.view(batch_size, -1, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        energy = torch.matmul(Q, K.permute(0, 1, 3, 2)) / torch.sqrt(
            torch.tensor(self.head_dim).float())

        if mask is not None:
            energy = energy.masked_fill(mask == 0, float("-1e20"))

        attention = F.softmax(energy, dim=-1)
        output = torch.matmul(attention, V)
        output = output.permute(0, 2, 1, 3).contiguous().view(batch_size, -1,
                                                              self.hidden_size)
        output = self.fc_o(output)

        return output


class PositionwiseFeedforward(nn.Module):
    def __init__(self, hidden_size, ff_hidden_size):
        super(PositionwiseFeedforward, self).__init__()
        self.fc1 = nn.Linear(hidden_size, ff_hidden_size)
        self.fc2 = nn.Linear(ff_hidden_size, hidden_size)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x


class FeatExtractor(nn.Module):
    def __init__(self, input_size, hidden_size, num_feat_att_layers, num_heads, days, dropout=0.1):
        super(FeatExtractor, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_feat_att_layers = num_feat_att_layers
        self.num_heads = num_heads
        self.days = days

        self.embedding = nn.Linear(input_size, hidden_size)
        self.positional_encoding = nn.Parameter(torch.randn(1, days, hidden_size))
        self.attention_layers = nn.ModuleList(
            [SelfAttentionLayer(hidden_size, num_heads) for _ in range(num_feat_att_layers)])
        self.feedforward_layers = nn.ModuleList(
            [PositionwiseFeedforward(hidden_size, hidden_size * 4) for _ in range(num_feat_att_layers)])

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        embedded = self.embedding(x)
        embedded += self.positional_encoding[:, :x.size(1), :]

        for i in range(self.num_feat_att_layers):
            attention_output = self.attention_layers[i](embedded, embedded, embedded)
            embedded = embedded + self.dropout(attention_output)
            feedforward_output = self.feedforward_layers[i](embedded)
            embedded = embedded + self.dropout(feedforward_output)

        return embedded


class HS300TransformerStockPrediction(nn.Module):
    """沪深300股票预测模型，完全基于原始TransformerStockPrediction"""
    def __init__(self, input_size, num_class, hidden_size, num_feat_att_layers, num_pre_att_layers, num_heads, days, dropout=0.1):
        super(HS300TransformerStockPrediction, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_feat_att_layers = num_feat_att_layers
        self.num_pre_att_layers = num_pre_att_layers
        self.num_heads = num_heads
        self.days = days

        self.feature_extractor = FeatExtractor(input_size, hidden_size, num_feat_att_layers, num_heads, days, dropout)
        self.attention_layers = nn.ModuleList(
            [SelfAttentionLayer(hidden_size, num_heads) for _ in range(num_pre_att_layers)])
        self.feedforward_layers = nn.ModuleList(
            [PositionwiseFeedforward(hidden_size, hidden_size * 4) for _ in range(num_pre_att_layers)])
        self.fc = nn.Linear(hidden_size, num_class)
        # Pretrain output layer
        self.pretrain_task = ''
        self.pretrain_outlayers = nn.ModuleDict({})
        self.finetune = False

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x shape: (batch_size, sequence_length, input_size)
        embedded = self.feature_extractor(x)

        for i in range(self.num_pre_att_layers):
            attention_output = self.attention_layers[i](embedded, embedded, embedded)
            embedded = embedded + self.dropout(attention_output)
            feedforward_output = self.feedforward_layers[i](embedded)
            embedded = embedded + self.dropout(feedforward_output)

        pooled = torch.mean(embedded, dim=1)

        if self.pretrain_task == '':
            output = self.fc(pooled)
        else:
            output = self.pretrain_outlayers[self.pretrain_task](pooled)

        return output

    def add_outlayer(self, name, num_class, device):
        if name not in self.pretrain_outlayers:
            self.pretrain_outlayers[name] = nn.Linear(self.hidden_size, num_class).to(device)
        else:
            print(f"Output layer '{name}' already exists.")

    def change_finetune_mode(self, mode, freezing='embedding'):
        self.finetune = mode
        if mode:
            if freezing == 'all':
                for param in self.feature_extractor.parameters():
                    param.requires_grad = False

            elif freezing == 'embedding':
                for param in self.feature_extractor.embedding.parameters():
                    param.requires_grad = False

            elif freezing == 'embedding_attention':
                for param in self.feature_extractor.embedding.parameters():
                    param.requires_grad = False
                for param in self.feature_extractor.attention_layers.parameters():
                    param.requires_grad = False
        else:
            for param in self.feature_extractor.parameters():
                param.requires_grad = True

    def save_model(self, file_path):
        torch.save(self.state_dict(), file_path)

    def load_model(self, file_path):
        self.load_state_dict(torch.load(file_path))


class HS300StockSelection():
    """沪深300股票选择类，基于原始Stock_Selection"""
    def __init__(self, args, stocksl_dataloader, device):
        self.args = args
        self.device = device
        self.train_epochs = args.epoch
        self.stocksl_dataloader = stocksl_dataloader
        self.loss_reg = True
        self.loss_rank = True
        self.loss_alpha = args.loss_alpha
        self.topk = args.topk
        self.train_shuffle = args.shuffle
        self.train_train = args.train_train
        self.train_valid = args.train_valid
        
        if self.train_train:
            self.model_tt = HS300TransformerStockPrediction(
                input_size=self.stocksl_dataloader.train_x.shape[3],
                num_class=1, 
                hidden_size=args.hidden_size,
                num_feat_att_layers=args.num_feat_att_layers,
                num_pre_att_layers=args.num_pre_att_layers,
                num_heads=args.num_heads, 
                days=args.days, 
                dropout=args.dropout
            ).to(device)
            
        if self.train_valid:
            self.model_tv = HS300TransformerStockPrediction(
                input_size=self.stocksl_dataloader.train_x.shape[3],
                num_class=1, 
                hidden_size=args.hidden_size,
                num_feat_att_layers=args.num_feat_att_layers,
                num_pre_att_layers=args.num_pre_att_layers,
                num_heads=args.num_heads, 
                days=args.days, 
                dropout=args.dropout
            ).to(device)
            
        if self.train_train:
            self.optimizer_tt = torch.optim.Adam(self.model_tt.parameters(), lr=args.lr)
        if self.train_valid:
            self.optimizer_tv = torch.optim.Adam(self.model_tv.parameters(), lr=args.lr)
            
        self.classification_loss = nn.CrossEntropyLoss()

    def loss(self, pred, train_label, train_mask):
        """损失函数，完全参考原始实现"""
        base_price = train_label[:, 0:1]
        obj_price = train_label[:, 1:2]
        pred_ratio = (pred - base_price) / base_price
        obj_ratio = (obj_price - base_price) / base_price

        losses = {}
        all_loss = 0.0
        if self.loss_reg:
            reg_loss = (train_mask * ((pred_ratio - obj_ratio) ** 2).squeeze()).sum() / train_mask.sum()
            losses['reg_loss'] = reg_loss
            all_loss += reg_loss
        if self.loss_rank:
            all_ones = torch.ones(len(pred), 1).to(self.device)
            pre_pw_dif = (torch.matmul(pred_ratio, torch.transpose(all_ones, 0, 1))
                          - torch.matmul(all_ones, torch.transpose(pred_ratio, 0, 1)))
            gt_pw_dif = (torch.matmul(all_ones, torch.transpose(pred_ratio, 0, 1))
                         - torch.matmul(obj_ratio, torch.transpose(all_ones, 0, 1)))
            mask_pw = torch.matmul(train_mask.unsqueeze(1), train_mask.unsqueeze(0))
            rank_loss = (nn.functional.relu(pre_pw_dif * gt_pw_dif * mask_pw)).sum() / mask_pw.sum()
            losses['rank_loss'] = rank_loss
            all_loss += self.loss_alpha * rank_loss
        losses['train_loss'] = all_loss
        return losses

    def train_epoch(self, train_data, train_label, train_mask, model, optimizer):
        """训练一个epoch"""
        model.train()
        if self.loss_reg:
            reg_loss = 0.0
        if self.loss_rank:
            rank_loss = 0.0
        train_loss = 0.0
        for i in range(len(train_data)):
            outputs = model(train_data[i])
            optimizer.zero_grad()
            losses = self.loss(outputs, train_label[i], train_mask[i])
            loss = losses['train_loss']
            loss.backward()
            optimizer.step()
            if self.loss_reg:
                reg_loss += losses['reg_loss'].item()
            if self.loss_rank:
                rank_loss += losses['rank_loss'].item()
            train_loss += loss.item()
        train_loss = train_loss / len(train_data)
        print('Train Loss: {:.7f}'.format(train_loss), end='   ')
        if self.loss_reg:
            reg_loss = reg_loss / len(train_data)
            print('Regression Loss: {:.7f}'.format(reg_loss), end='   ')
        if self.loss_rank:
            rank_loss = rank_loss / len(train_data)
            print('Ranking Loss: {:.7f}'.format(rank_loss), end='   ')
        print('')
        return train_loss

    def valid(self, valid_data, valid_label, valid_mask, model):
        """验证"""
        model.eval()
        all_outputs = []
        if self.loss_reg:
            reg_loss = 0.0
        if self.loss_rank:
            rank_loss = 0.0
        valid_loss = 0.0
        with torch.no_grad():
            for i in range(len(valid_data)):
                outputs = model(valid_data[i])
                all_outputs.append(outputs)
                losses = self.loss(outputs, valid_label[i], valid_mask[i])
                if self.loss_reg:
                    reg_loss += losses['reg_loss'].item()
                if self.loss_rank:
                    rank_loss += losses['rank_loss'].item()
                valid_loss += losses['train_loss'].item()
        all_outputs = torch.cat(all_outputs, 1).transpose(0, 1)
        
        # 计算评估指标
        pnls, srs = self.return_eval(all_outputs, valid_label, valid_mask, self.topk)

        valid_loss = valid_loss / len(valid_data)
        print('Valid Loss: {:.7f}'.format(valid_loss), end='   ')
        if self.loss_reg:
            reg_loss = reg_loss / len(valid_data)
            print('Regression Loss: {:.7f}'.format(reg_loss), end='   ')
        if self.loss_rank:
            rank_loss = rank_loss / len(valid_data)
            print('Ranking Loss: {:.7f}'.format(rank_loss), end='   ')
        print('')
        print('Valid', end='   ')
        for topk_id in range(len(self.topk)):
            print('|Top', self.topk[topk_id], end='|: ')
            print('PnL: {:.4f}'.format(pnls[topk_id]), end=' ')
            print('SR: {:.4f}'.format(srs[topk_id]), end='   ')
        print('')
        return pnls, srs

    def test(self, test_data, test_label, test_mask, model):
        """测试"""
        model.eval()
        all_outputs = []
        with torch.no_grad():
            for i in range(len(test_data)):
                outputs = model(test_data[i])
                all_outputs.append(outputs)
        all_outputs = torch.cat(all_outputs, 1).transpose(0, 1)
        pnls, srs = self.return_eval(all_outputs, test_label, test_mask, self.topk)
        print('Test', end='   ')
        for topk_id in range(len(self.topk)):
            print('|Top', self.topk[topk_id], end='|: ')
            print('PnL: {:.4f}'.format(pnls[topk_id]), end=' ')
            print('SR: {:.4f}'.format(srs[topk_id]), end='   ')
        print('')
        return pnls, srs

    def return_eval(self, all_pred_close, all_labels, all_mask, topks):
        """评估函数，参考原始metrics.py"""
        cul_ratios = []
        srs = []
        for topk in topks:
            cul_ratio = 1.0
            sr = []
            for i in range(len(all_pred_close)):
                pred_close = all_pred_close[i].cpu().detach().numpy().squeeze()
                labels = all_labels[i].cpu().detach().numpy()
                mask = all_mask[i].cpu().detach().numpy()
                base_price = labels[:, 0]
                obj_price = labels[:, 1]
                pred_ratio = (pred_close - base_price) / base_price
                obj_ratio = (obj_price - base_price) / base_price

                rank_pre = np.argsort(pred_ratio)[::-1]
                pre_topk = []
                for j in range(len(pred_close)):
                    if mask[rank_pre[j]] < 0.5:
                        continue
                    if len(pre_topk) < topk:
                        pre_topk.append(rank_pre[j])
                    if len(pre_topk) == topk:
                        break

                topk_return_ratio = 0
                for pre in pre_topk:
                    topk_return_ratio += obj_ratio[pre]
                topk_return_ratio = topk_return_ratio / topk

                cul_ratio *= (1 + topk_return_ratio)
                sr.append(topk_return_ratio)
            cul_ratio = cul_ratio - 1
            sr = np.array(sr)
            sr = (np.mean(sr) / np.std(sr)) * 15.87  # To annualize
            cul_ratios.append(cul_ratio)
            srs.append(sr)
        return cul_ratios, srs

    def run_stocksl_exp(self, finetune=False):
        """运行股票选择实验"""
        if finetune:
            self.model_tv.change_finetune_mode(True, self.args.freezing)
        
        best_val_pnl = 0
        best_val_sr = 0
        best_epoch = 0
        
        for epoch in range(self.train_epochs):
            print('Epoch:', epoch)
            
            if self.train_train:
                self.stocksl_dataloader.get_train_data(shuffle=self.train_shuffle)
                self.train_epoch(self.stocksl_dataloader.batch_x, self.stocksl_dataloader.batch_y, 
                               self.stocksl_dataloader.batch_mask, self.model_tt, self.optimizer_tt)
            
            if self.train_valid:
                self.stocksl_dataloader.get_valid_data(shuffle=False)
                val_pnls, val_srs = self.valid(self.stocksl_dataloader.batch_x, self.stocksl_dataloader.batch_y,
                                              self.stocksl_dataloader.batch_mask, self.model_tv)
                
                # 保存最佳模型
                if val_pnls[0] > best_val_pnl:
                    best_val_pnl = val_pnls[0]
                    best_val_sr = val_srs[0]
                    best_epoch = epoch
                    if self.train_valid:
                        self.model_tv.save_model(f'hs300_best_model.pth')
        
        print(f'Best validation PnL: {best_val_pnl:.4f}, SR: {best_val_sr:.4f} at epoch {best_epoch}')
        
        # 测试最佳模型
        if self.train_valid:
            self.model_tv.load_model(f'hs300_best_model.pth')
            self.stocksl_dataloader.get_test_data(shuffle=False)
            test_pnls, test_srs = self.test(self.stocksl_dataloader.batch_x, self.stocksl_dataloader.batch_y,
                                           self.stocksl_dataloader.batch_mask, self.model_tv)
            return test_pnls, test_srs
        
        return None, None

    def predict_top_stocks(self, model_path='hs300_best_model.pth'):
        """预测涨幅最大和最小的股票"""
        # 加载模型
        if self.train_valid:
            self.model_tv.load_model(model_path)
        
        # 获取测试数据
        self.stocksl_dataloader.get_test_data(shuffle=False)
        
        # 进行预测
        model = self.model_tv if self.train_valid else self.model_tt
        model.eval()
        
        all_predictions = []
        all_stock_codes = []
        
        with torch.no_grad():
            for i in range(len(self.stocksl_dataloader.batch_x)):
                outputs = model(self.stocksl_dataloader.batch_x[i])
                all_predictions.append(outputs)
        
        # 合并预测结果
        all_predictions = torch.cat(all_predictions, 1).transpose(0, 1)
        
        # 获取股票代码（这里需要根据实际数据结构调整）
        # 假设我们有股票代码列表
        stock_codes = [f"stock_{i}" for i in range(all_predictions.shape[1])]
        
        # 获取预测结果
        predictions = all_predictions[-1].cpu().numpy()  # 取最后一个时间点的预测
        
        # 获取涨幅最大和最小的股票
        top_indices = np.argsort(predictions)[-10:][::-1]  # 涨幅最大的10只
        bottom_indices = np.argsort(predictions)[:10]  # 涨幅最小的10只
        
        top_stocks = [(stock_codes[i], predictions[i]) for i in top_indices]
        bottom_stocks = [(stock_codes[i], predictions[i]) for i in bottom_indices]
        
        return top_stocks, bottom_stocks 