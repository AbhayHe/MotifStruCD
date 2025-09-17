import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


# 定义InfoNCE对比损失函数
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


class SimpleGCN(torch.nn.Module):
    def __init__(self, args, num_features, hidden_dim=128, output_dim=64, num_layers=2):
        super(SimpleGCN, self).__init__()
        # 模型配置
        self.num_layers = num_layers
        self.output_dim = output_dim
        self.contrastive = args.contrastive if hasattr(args, 'contrastive') else False
        self.temperature = args.temperature if hasattr(args, 'temperature') else 0.5
        dropout = args.dropout if hasattr(args, 'dropout') else 0.5
        
        # GCN层
        self.convs = torch.nn.ModuleList()
        
        # 第一层
        self.convs.append(GCNConv(num_features, hidden_dim))
        
        # 中间层 (如果有)
        for _ in range(num_layers - 2):
            self.convs.append(GCNConv(hidden_dim, hidden_dim))
            
        # 最后一层
        self.convs.append(GCNConv(hidden_dim, output_dim))
        
        # Dropout
        self.dropout = torch.nn.Dropout(dropout)
        
        # 对比学习损失
        if self.contrastive:
            self.infonce_loss = InfoNCELoss(temperature=self.temperature)
            
            # 投影头 (简化版，仅一个线性层)
            self.projector = torch.nn.Linear(self.output_dim, self.output_dim)

    def encode(self, data, use_projector=False):
        """编码函数，获取节点嵌入"""
        x, edge_index = data.x, data.edge_index
        
        # 通过GCN层
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i < len(self.convs) - 1:  # 非最后一层
                x = F.relu(x)
                x = self.dropout(x)
                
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
    
    def contrastive_learning(self, data_view1, data_view2):
        """图视图对比学习"""
        if not self.contrastive:
            raise ValueError("对比学习未启用，请在模型初始化时设置contrastive=True")
        
        # 获取两个视图的节点嵌入
        z1 = self.encode(data_view1, use_projector=True)
        z2 = self.encode(data_view2, use_projector=True)
        
        # 计算对比损失 - 双向
        loss1 = self.infonce_loss(z1, z2)
        loss2 = self.infonce_loss(z2, z1)
        
        return (loss1 + loss2) / 2.0
    
    def node_contrastive_learning(self, data_view1, data_view2, pos_pairs, neg_pairs=None):
        """节点级对比学习
        
        参数:
            data_view1, data_view2: 两个图视图
            pos_pairs: 正样本对的索引 [2, num_pairs]
            neg_pairs: 负样本对的索引 [num_anchors, num_negs, 2] 或 None
        """
        # 获取节点嵌入
        z1 = self.encode(data_view1, use_projector=True)
        z2 = self.encode(data_view2, use_projector=True)
        
        # 获取正样本对
        anchors = z1[pos_pairs[0]]  # [num_pairs, dim]
        positives = z2[pos_pairs[1]]  # [num_pairs, dim]
        
        # 获取负样本对
        if neg_pairs is not None:
            negatives = z2[neg_pairs[:, :, 1]]  # [num_anchors, num_negs, dim]
            return self.infonce_loss(anchors, positives, negatives)
        else:
            return self.infonce_loss(anchors, positives)

