import torch
import torch.nn.functional as F
from torch_geometric.nn import GATConv

# 定义InfoNCE对比损失函数 (从原始model.py复制过来)
class InfoNCELoss(torch.nn.Module):
    def __init__(self, temperature=0.5):
        super(InfoNCELoss, self).__init__()
        self.temperature = temperature
        
    def forward(self, anchor, positive, negative=None):
        """
        计算InfoNCE损失
        
        参数:
            anchor: 锚点嵌入 [batch_size, dim]
            positive: 正样本嵌入 [batch_size, dim]
            negative: 负样本嵌入 [batch_size, n_neg, dim] 或 None (使用批次内其他样本作为负样本)
        """
        # 确保所有张量在同一设备上
        device = anchor.device
        
        # 计算锚点和正样本的相似度
        pos_sim = torch.sum(anchor * positive, dim=-1) / self.temperature
        
        if negative is None:
            # 修复的批次内负样本处理
            batch_size = anchor.shape[0]
            # 计算锚点与所有正样本的相似度矩阵
            sim_matrix = torch.matmul(anchor, positive.t()) / self.temperature
            
            # 创建标签：对角线元素为正样本
            labels = torch.arange(batch_size, device=device)
            
            # 计算对比损失
            loss = F.cross_entropy(sim_matrix, labels)
        else:
            # 使用提供的负样本
            neg_sim = torch.sum(anchor.unsqueeze(1) * negative, dim=-1) / self.temperature
            
            # 整合正负样本相似度
            logits = torch.cat([pos_sim.unsqueeze(1), neg_sim], dim=1)
            
            # 正样本标签为0
            labels = torch.zeros(anchor.shape[0], dtype=torch.long, device=device)
            
            # 计算对比损失
            loss = F.cross_entropy(logits, labels)
            
        return loss

class GATModel(torch.nn.Module):
    def __init__(self, args, num_features, hidden_dim=128, output_dim=64, heads=8, dropout=0.5):
        super(GATModel, self).__init__()
        # 模型配置
        self.num_layers = 2
        self.output_dim = output_dim
        self.contrastive = args.contrastive if hasattr(args, 'contrastive') else False
        self.temperature = args.temperature if hasattr(args, 'temperature') else 0.5
        
        # GAT层
        self.conv1 = GATConv(num_features, hidden_dim // heads, heads=heads, dropout=dropout)
        self.conv2 = GATConv(hidden_dim, output_dim, heads=1, concat=False, dropout=dropout)
        
        # Dropout
        self.dropout = torch.nn.Dropout(dropout)
        
        # 对比学习损失
        if self.contrastive:
            self.infonce_loss = InfoNCELoss(temperature=self.temperature)
            
            # 投影头
            self.projector = torch.nn.Linear(self.output_dim, self.output_dim)

    def encode(self, data, use_projector=False):
        """编码函数，获取节点嵌入"""
        x, edge_index = data.x, data.edge_index
        
        # 第一层GAT
        x = self.conv1(x, edge_index)
        x = F.elu(x)
        x = self.dropout(x)
                
        # 第二层GAT
        x = self.conv2(x, edge_index)
        
        # L2归一化
        x = F.normalize(x, p=2, dim=1)
        
        # 投影头 (如果需要)
        if use_projector and self.contrastive:
            x = self.projector(x)
            x = F.normalize(x, p=2, dim=1)
            
        return x
    
    def forward(self, data):
        """标准前向传播"""
        return self.encode(data, use_projector=False)
    
    # 保留原有的对比学习方法
    def contrastive_learning(self, data_view1, data_view2):
        if not self.contrastive:
            raise ValueError("对比学习未启用，请在模型初始化时设置contrastive=True")
        
        z1 = self.encode(data_view1, use_projector=True)
        z2 = self.encode(data_view2, use_projector=True)
        
        loss1 = self.infonce_loss(z1, z2)
        loss2 = self.infonce_loss(z2, z1)
        
        return (loss1 + loss2) / 2.0
    
    def node_contrastive_learning(self, data_view1, data_view2, pos_pairs, neg_pairs=None):
        z1 = self.encode(data_view1, use_projector=True)
        z2 = self.encode(data_view2, use_projector=True)
        
        anchors = z1[pos_pairs[0]]
        positives = z2[pos_pairs[1]]
        
        if neg_pairs is not None:
            negatives = z2[neg_pairs[:, :, 1]] 
            return self.infonce_loss(anchors, positives, negatives)
        else:
            return self.infonce_loss(anchors, positives) 