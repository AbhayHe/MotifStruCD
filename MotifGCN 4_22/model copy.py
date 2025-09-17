import torch
import torch.nn.functional as F
import numpy as np
import motifcluster.motifadjacency as motif
from torch_geometric.utils import to_dense_adj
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
            # 使用批次内其他样本作为负样本 (batch作为负样本)
            # 计算锚点与所有样本的相似度矩阵
            all_samples = torch.cat([positive, anchor], dim=0)
            sim_matrix = torch.matmul(anchor, all_samples.t()) / self.temperature
            
            # 创建标签：对角线元素为正样本
            batch_size = anchor.shape[0]
            labels = torch.arange(batch_size, device=device)
            
            # 计算对比损失
            loss = F.cross_entropy(sim_matrix, labels)
        else:
            # 使用提供的负样本
            # 整合所有样本 [batch_size, 1+n_neg, dim]
            neg_sim = torch.sum(anchor.unsqueeze(1) * negative, dim=-1) / self.temperature
            
            # 整合正负样本相似度 [batch_size, 1+n_neg]
            logits = torch.cat([pos_sim.unsqueeze(1), neg_sim], dim=1)
            
            # 正样本标签为0
            labels = torch.zeros(anchor.shape[0], dtype=torch.long, device=device)
            
            # 计算对比损失
            loss = F.cross_entropy(logits, labels)
            
        return loss


# 新增加的EdgeAttrGCN类，可以直接使用edge_attr作为边特征
class EdgeAttrGCNConv(torch.nn.Module):
    def __init__(self, in_channels, out_channels):
        super(EdgeAttrGCNConv, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        # 初始化GCNConv实例
        self.conv = GCNConv(in_channels, out_channels)
        self.reset_parameters()

    def reset_parameters(self):
        self.conv.reset_parameters()

    def forward(self, x, edge_index):
      
        # 使用已初始化的GCNConv实例
        return self.conv(x, edge_index)

class EdgeAttrGCN(torch.nn.Module):
    def __init__(self, args, num_features, hidden_dims=[128, 128], output_dim=None):
        super(EdgeAttrGCN, self).__init__()
        self.output_dim = output_dim if output_dim is not None else num_features
        self.contrastive = args.contrastive if hasattr(args, 'contrastive') else False
        self.temperature = args.temperature if hasattr(args, 'temperature') else 0.5
        
        layers = []
        input_dim = num_features
        
        # 添加中间层
        for hidden_dim in hidden_dims:
            layers.append(EdgeAttrGCNConv(input_dim, hidden_dim))
            input_dim = hidden_dim
            
        # 添加输出层
        layers.append(EdgeAttrGCNConv(input_dim, self.output_dim))
        
        self.convs = torch.nn.ModuleList(layers)
        self.dropout = torch.nn.Dropout(args.dropout)
        
        # 对比学习损失
        if self.contrastive:
            self.infonce_loss = InfoNCELoss(temperature=self.temperature)
            
            # 投影头 - 用于对比学习
            self.projector = torch.nn.Sequential(
                torch.nn.Linear(self.output_dim, self.output_dim),
                torch.nn.ReLU(),
                torch.nn.Linear(self.output_dim, self.output_dim)
            )

    def encode(self, data, use_projector=False):
        """编码函数，获取节点嵌入"""
        x, edge_index = data.x, data.edge_index     
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i < len(self.convs) - 1:
                x = F.relu(x)
                x = self.dropout(x)
            x = F.normalize(x, p=2, dim=1)
        
        # 如果需要，通过投影头投影嵌入
        if use_projector and self.contrastive:
            x = self.projector(x)
            x = F.normalize(x, p=2, dim=1)
            
        return x
    
    def forward(self, data):
        return self.encode(data, use_projector=False)
    
    def contrastive_learning(self, data_view1, data_view2):
        """对比学习前向传播过程"""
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