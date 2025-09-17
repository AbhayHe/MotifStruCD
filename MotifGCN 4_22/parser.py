import argparse
import torch

def parse_args():
    parser = argparse.ArgumentParser(description='MotifGCN')
    
    # 数据相关参数
    parser.add_argument('--data_path', type=str, default='Data/has_label/cora/edges.txt', 
                        help='输入图数据的路径')
    parser.add_argument('--dataset', type=str, default='cora',
                        help='数据集名称')
    parser.add_argument('--labels_path', type=str, default='Data/has_label/cora/label.txt',
                        help='真实社区标签的路径（用于计算NMI和ARI）')
    
    # 模型相关参数
    parser.add_argument('--embedding_path', type=str, default='Data/has_label/cora/node_embeddings_motif.txt',
                        help='预训练节点嵌入的路径')
    parser.add_argument('--motif_type', type=str, default='M4',
                        help='模体类型 (可选: M3, M4, M5, M6)')
    parser.add_argument('--dropout', type=float, default=0.2,
                        help='Dropout率')
    parser.add_argument('--num_clusters', type=int, default=None,
                        help='社区数量，None表示自动确定')
    
    parser.add_argument('--node_cl_weight', type=float, default=0.5, help='节点级对比学习损失权重')
    parser.add_argument('--graph_cl_weight', type=float, default=0.5, help='图级对比学习损失权重')
    parser.add_argument('--node_samples', type=int, default=10000, help='节点级对比学习采样的边数量')
    parser.add_argument('--sample_edges', type=bool, default=True, help='是否对边进行采样')
    
    # 训练相关参数
    parser.add_argument('--lr', type=float, default=5e-3,
                        help='学习率')
    parser.add_argument('--weight_decay', type=float, default=1e-2,
                        help='权重衰减')
    parser.add_argument('--epochs', type=int, default=200,
                        help='训练轮数')
    parser.add_argument('--eval_interval', type=int, default=2, help='评估间隔 (epochs)')
    parser.add_argument('--save_model', action='store_true', help='是否保存最佳模型')
    parser.add_argument('--patience', type=int, default=10, help='早停策略的耐心值 (epochs)')
    
    # 对比学习相关参数
    parser.add_argument('--cl_weight', type=float, default=1,
                        help='对比损失权重')
    parser.add_argument('--topo_weight', type=float, default=1,
                        help='拓扑损失权重')
    
    # 设备相关参数
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                        help='运行设备')
    
    # 添加GAT模型的相关参数
    parser.add_argument('--model_type', type=str, default='gat', choices=['gcn', 'gat'], 
                      help='选择模型类型: gcn或gat')
    parser.add_argument('--hidden_dim', type=int, default=64, help='隐藏层维度')
    parser.add_argument('--output_dim', type=int, default=128, help='输出层维度')
    parser.add_argument('--num_layers', type=int, default=2, help='GNN层数')
    parser.add_argument('--gat_heads', type=int, default=16, help='GAT注意力头数')
    parser.add_argument('--gat_dropout', type=float, default=0.2, help='GAT专用dropout率')
    
    args = parser.parse_args()
    
    # 默认启用对比学习
    args.use_contrastive = True
    args.contrastive = True
    args.temperature = 0.5
    args.num_neg_samples = 5
    
    # 视图生成默认参数
    args.add_prob = 0.05
    args.remove_prob = 0.1
    args.noise_std = 0.1
    args.mask_rate = 0.1
    
    return args
