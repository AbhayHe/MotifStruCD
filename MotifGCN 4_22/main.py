import torch
import random
import numpy as np
from parser import parse_args
from data_utils import load_real_labels, get_newMatrix
from model import SimpleGCN
from model_gat import GATModel  # 导入GAT模型
from train import unsupervised_community_detection
import matplotlib.pyplot as plt
import networkx as nx
from torch_geometric.utils import from_networkx
from torch_geometric.utils import to_networkx
import os
from sklearn.manifold import TSNE
import seaborn as sns
import pandas as pd
from gensim.models import KeyedVectors
import csv

# 设置环境变量
os.environ["OMP_NUM_THREADS"] = "11"

def set_seed(seed=42):
    """设置随机种子以确保可重复性"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

def visualize_communities(data, labels, title="Community Detection Results", save_path=None):
    """可视化检测到的社区"""
    # 确保数据在CPU上
    data_cpu = data.clone()
    if data_cpu.edge_index.is_cuda:
        data_cpu.edge_index = data_cpu.edge_index.cpu()
    if hasattr(data_cpu, 'x') and data_cpu.x.is_cuda:
        data_cpu.x = data_cpu.x.cpu()
    
    # 确保标签在CPU上
    labels_cpu = torch.tensor(labels)
    
    G = to_networkx(data_cpu, to_undirected=True)
    
    # 将节点标签转换为颜色列表
    unique_labels = torch.unique(labels_cpu)
    num_communities = len(unique_labels)
    colors = plt.cm.rainbow(np.linspace(0, 1, num_communities))
    node_colors = [colors[label] for label in labels_cpu]
    
    # 使用spring布局绘制网络图
    plt.figure(figsize=(10, 10))
    pos = nx.spring_layout(G, seed=42)
    nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=50)
    nx.draw_networkx_edges(G, pos, alpha=0.2)
    plt.title(title)
    
    # 添加社区图例
    legend_elements = [plt.Line2D([0], [0], marker='o', color='w', 
                                  markerfacecolor=colors[i], markersize=10, label=f'Community {i}')
                       for i in range(num_communities)]
    plt.legend(handles=legend_elements, loc='upper right')
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

def visualize_embeddings(embeddings, labels, title="Node Embeddings", save_path=None):
    """使用t-SNE将节点嵌入可视化"""
    # 确保嵌入和标签在CPU上
    embeddings_cpu = embeddings.detach().cpu() if embeddings.is_cuda else embeddings.detach()
    labels_cpu = torch.tensor(labels)
    
    # 使用TSNE降维到2D
    tsne = TSNE(n_components=2, random_state=42)
    embeddings_2d = tsne.fit_transform(embeddings_cpu.numpy())
    
    # 创建DataFrame用于绘图
    df = pd.DataFrame({
        'x': embeddings_2d[:, 0],
        'y': embeddings_2d[:, 1],
        'community': labels_cpu.numpy()
    })
    
    # 绘制散点图
    plt.figure(figsize=(10, 8))
    sns.scatterplot(data=df, x='x', y='y', hue='community', palette='rainbow', s=50)
    plt.title(title)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

def main():
    # 解析命令行参数
    args = parse_args()
        
    # 设置随机种子
    set_seed()
    
    # 创建输出目录
    os.makedirs('outputs', exist_ok=True)
    
    #datasets = ['Books about US politics','doph', 'cora', 'email_Eu_core','football','polblogs']
    #datasets = ['mu_0.1','mu_0.2','mu_0.3','mu_0.4','mu_0.5','mu_0.6','mu_0.7','mu_0.8']
    #datasets = ['jazz','power','GrQc','lesmis', 'PGP']
    # datasets = ['jazz']
    #datasets = ['CiteSeer']
    datasets = ['football']
    with open(f'Data/has_label/football_outputs.csv', 'a+', newline='') as csvfile:
        print("开始训练：",datasets)
        writer = csv.writer(csvfile)
        for remove_prob in [0.05,0.1,0.15,0.2]:
            writer.writerow(['dataset','node_num', 'method','embedding_dim', 'NMI', 'ARI', 'Modularity','remove_prob'])
            for dataset in datasets:
                # --- 执行流程 ---
                # 1. 加载图, 获取映射, 获取邻接矩阵和 Motif 矩阵 (get_newMatrix 来自 data_utils)
                print("--- 步骤 1: 加载图和计算矩阵 ---")
                args.data_path = f'./Data/has_label/{dataset}/edges.txt'
                args.labels_path = f'./Data/has_label/{dataset}/label.txt'
                args.embedding_path = f'./Data/has_label/{dataset}/node_embeddings_adj.txt'   
                args.dataset = dataset
                args.save_model = True
                args.save_path = f'./Data/has_label/{dataset}/MotifGCN_best_model_{dataset}.pt'
                args.remove_prob = remove_prob
                G, node_mapping, matrix, motif_matrix = get_newMatrix(args.data_path)

                if G is None or node_mapping is None: # matrix 和 motif_matrix 可能不再直接需要
                    print("错误：未能成功加载图或节点映射，程序退出。")
                    exit()

                num_nodes = G.number_of_nodes()
                if num_nodes > 3000:
                    args.num_layers = 2
                    args.hidden_dim = 256
                    args.output_dim = 256
                
                    
                elif num_nodes >= 1000:
                    args.num_layers = 2
                    args.hidden_dim = 128
                    args.output_dim = 128
                    
                else:
                    args.num_layers = 2
                    args.hidden_dim = 64
                    args.output_dim = 64
                print(f"图加载完成: {num_nodes} 个节点, {G.number_of_edges()} 条边。")

                # 1.5 加载真实标签 (只需加载一次)
                print("\n--- 步骤 1.5: 加载真实标签 ---")
                if os.path.exists(args.labels_path):
                    real_labels_np = load_real_labels(args.labels_path, node_mapping) # 返回 numpy 数组
                    valid_mask = real_labels_np != -1
                    args.num_clusters = len(np.unique(real_labels_np[valid_mask]))
                    real_labels = torch.tensor(real_labels_np, dtype=torch.long) # 转换为 Tensor
                else:
                    real_labels = None

                # 2. 加载预训练的节点嵌入
                print(f"\n--- 步骤 2: 加载预训练节点嵌入: {args.embedding_path} ---")
                embeddings_kv = KeyedVectors.load_word2vec_format(args.embedding_path, binary=False)
                embedding_dim = embeddings_kv.vector_size
                print(f"嵌入加载成功，维度: {embedding_dim}")

                # 3. 创建特征矩阵
                print("\n--- 步骤 3: 创建节点特征矩阵 ---")
                embedding_matrix = np.zeros((num_nodes, embedding_dim), dtype=np.float32)
                nodes_found_in_embeddings = 0
                for node_idx in range(num_nodes):
                    node_str = str(node_idx) # 假设 G 中的节点是 0-based 索引，嵌入文件用字符串索引
                    if node_str in embeddings_kv:
                        embedding_matrix[node_idx] = embeddings_kv[node_str]
                        nodes_found_in_embeddings += 1
                    else:
                        print(f"警告: 节点 {node_str} 在加载的嵌入中未找到。使用零向量。")
                print(f"为 {nodes_found_in_embeddings}/{num_nodes} 个节点分配了预训练嵌入特征。")
                
                if nodes_found_in_embeddings == 0:
                    print("错误：没有节点在嵌入文件中找到！请检查节点索引和嵌入文件是否匹配。")
                    exit()

                # 4. 将 NetworkX 图 G 转换为 PyG Data 对象并添加特征
                print("\n--- 步骤 4: 将 NetworkX 图转换为 PyG 数据对象 ---")
                data = from_networkx(G) # 转换图结构
                
                data.x = torch.tensor(embedding_matrix, dtype=torch.float) # 分配特征
                print(f"PyG 数据对象创建完成: Nodes={data.num_nodes}, Edges={data.num_edges}, Features={data.x.shape}")
            #     visualize_communities(
            #     data, # data 可能在 GPU 上，函数内部会处理
            #     real_labels, # 传递 CPU 上的标签
            #     title=f"{args.dataset} - Communities real",
            #     save_path=f"outputs/{args.dataset}_communities.png"
            # )
        
        
                # 将数据和标签移至设备
                device = torch.device(args.device)
                data = data.to(device)
                if real_labels is not None:
                    real_labels = real_labels.to(device) # real_labels 已经是 Tensor
                
                # 创建模型
                print("\n--- 步骤 5: 创建模型 ---")
                
                # 根据模型类型选择模型
                if getattr(args, 'model_type', 'gcn') == 'gat':
                    print("使用GAT模型")
                    model = GATModel(
                        args=args,
                        num_features=embedding_dim,  # 使用加载的嵌入维度
                        hidden_dim=args.hidden_dim,  # 从args获取隐藏层维度
                        output_dim=args.output_dim,  # 从args获取输出维度
                        heads=args.gat_heads,        # 注意力头数量
                        dropout=args.dropout         # Dropout率
                    ).to(device)
                else:
                    print("使用GCN模型")
                    model = SimpleGCN(
                        args=args,
                        num_features=embedding_dim,
                        hidden_dim=args.hidden_dim,
                        output_dim=args.output_dim,
                        num_layers=args.num_layers
                    ).to(device)
                
                print(f"模型创建完成: {model}")
                
                print("\n--- 步骤 6: 开始训练 ---")
                
                # 进行对比学习社区检测
                best_metrics = unsupervised_community_detection(model, data, G, args, real_labels)
                
                print(f"\n训练完成！")
                # 确保 best_labels 在 CPU 上以便处理
                print(f"最佳评估结果:")
                print(f" - 模块度 Q: {np.round(best_metrics['modularity'],4)}")
      
                if 'nmi' in best_metrics and 'ari' in best_metrics:
                    print(f" - NMI: {np.round(best_metrics['nmi'],4)}")
                    print(f" - ARI: {np.round(best_metrics['ari'],4)}")
                    writer.writerow([args.dataset, num_nodes, 'motif', embedding_dim,  np.round(best_metrics['nmi'],4), np.round(best_metrics['ari'],4), np.round(best_metrics['modularity'],4)])
                else:
                    print(" - NMI/ARI: 未计算 (无真实标签)")
                    writer.writerow([args.dataset, num_nodes, 'motif', embedding_dim,  np.round(best_metrics['modularity'],4),best_metrics['K'], 'aa'])

    
            # # 获取最终节点嵌入 (模型输出的嵌入)
            # print("\n--- (可选) 获取最终模型输出嵌入 ---")
            # model.eval()
            # with torch.no_grad():
            #     # data 已经在 device 上
            #     final_embeddings = model(data) # final_embeddings 将在 device 上
            
            # #可视化结果
            # print("\n--- (可选) 可视化结果 ---")
            # if best_metrics['labels'] is not None and final_embeddings is not None:
            #     title_suffix_parts = [f"Q={best_metrics['modularity']:.4f}"]
            #     if 'nmi' in best_metrics: title_suffix_parts.append(f"NMI={best_metrics['nmi']:.4f}")
            #     if 'ari' in best_metrics: title_suffix_parts.append(f"ARI={best_metrics['ari']:.4f}")
            #     title_suffix = ", ".join(title_suffix_parts)

            #     visualize_communities(
            #         data, # data 可能在 GPU 上，函数内部会处理
            #         best_metrics['labels'], # 传递 CPU 上的标签
            #         title=f"{args.dataset} - Communities ({title_suffix})",
            #         save_path=f"outputs/{args.dataset}_communities.png"
            #     )
            
            #     visualize_embeddings(
            #         final_embeddings, # 传递模型输出的嵌入 (可能在 GPU 上)
            #         best_metrics['labels'], # 传递 CPU 上的标签
            #         title=f"{args.dataset} - Node Embeddings (t-SNE of Model Output)",
            #         save_path=f"outputs/{args.dataset}_embeddings_tsne.png"
            #     )
            
            #     print(f"结果可视化已保存到 outputs 目录")
            # else:
            #     print("跳过可视化，因为缺少必要的数据（标签或嵌入）。")


    #
     

    #trick
    # args.hidden_dim = 128  args.output_dim = 64 这样效果会好
if __name__ == "__main__":
    main()