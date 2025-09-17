import torch
import random
import numpy as np
import torch.nn.functional as F
from data_augmentation import generate_structural_view, generate_attribute_view
import networkx as nx
from torch_geometric.utils import to_networkx
import networkx.algorithms.community as nx_comm # For modularity
from tqdm import tqdm
from sklearn.cluster import KMeans
from sklearn import metrics
import os


def generate_node_neg_samples(data, pos_pairs, num_neg_per_pos=2):
    """为节点级对比学习生成负样本对
    
    Args:
        data: 图数据
        pos_pairs: 正样本对 [2, num_pairs]
        num_neg_per_pos: 每个正样本对应的负样本数量
        
    Returns:
        neg_pairs: 负样本对 [num_pairs, num_neg_per_pos, 2]
    """
    num_nodes = data.num_nodes
    num_pos = pos_pairs.size(1)
    device = pos_pairs.device
    
    # 创建边集合用于快速查找
    edge_set = set(map(tuple, pos_pairs.t().cpu().numpy()))
    edge_set.update([(v, u) for u, v in edge_set])  # 添加反向边
    
    # 为每个正样本对生成负样本
    neg_pairs = torch.zeros(num_pos, num_neg_per_pos, 2, dtype=torch.long, device=device)
    
    for i in range(num_pos):
        src_node = pos_pairs[0, i].item()
        j = 0
        while j < num_neg_per_pos:
            # 随机选择一个目标节点
            tgt_node = random.randint(0, num_nodes-1)
            if (src_node, tgt_node) not in edge_set and src_node != tgt_node:
                neg_pairs[i, j, 0] = src_node
                neg_pairs[i, j, 1] = tgt_node
                j += 1
    
    return neg_pairs

def train_step(model, data, optimizer, args):
    optimizer.zero_grad()
    
    # 创建两个视图用于对比学习
    view1 = generate_structural_view(data, add_prob=0.1, remove_prob=0.1)
    view1 = view1.to(args.device)

    view2 = generate_attribute_view(data, noise_std=0.1, mask_rate=0.0)
    view2 = view2.to(args.device)
    
    # 图级对比学习损失
    graph_cl_loss = model.contrastive_learning(view1, view2)
    
    # 节点级对比学习损失
    # 从边索引中获取正样本对 - 直接使用所有边
    pos_pairs = data.edge_index  # [2, num_edges]
    
    # 不再对边进行采样，使用所有边作为正样本
    if args.sample_edges:
        num_samples = min(args.node_samples, pos_pairs.size(1))
        idx = torch.randperm(pos_pairs.size(1))[:num_samples]
        pos_pairs = pos_pairs[:, idx]
    
    # 生成负样本对
    neg_pairs = generate_node_neg_samples(data, pos_pairs, num_neg_per_pos=args.num_neg_samples)

    # 计算节点级对比损失
    node_cl_loss = model.node_contrastive_learning(view1, view2, pos_pairs, neg_pairs)
    
    # 拓扑相似性损失
    embeddings = model(data)
    topo_loss = calculate_similarity_loss(embeddings, data.edge_index, num_neg_samples=args.num_neg_samples)
    
    # 总损失 - 添加节点级对比学习的权重
    total_loss = (graph_cl_loss + 
                  node_cl_loss +
                topo_loss)
    
    
    total_loss.backward()
    optimizer.step()
    
    return total_loss.item(), graph_cl_loss.item(), node_cl_loss.item(), topo_loss.item()

def calculate_similarity_loss(embeddings, edge_index, num_neg_samples=2):
    """计算基于图拓扑的相似性损失"""
    # 正样本：相连节点对
    pos_pairs = edge_index.t()
    pos_sim = F.cosine_similarity(embeddings[pos_pairs[:, 0]], embeddings[pos_pairs[:, 1]], dim=1)
    pos_sim = (pos_sim + 1) / 2
    pos_loss = torch.mean((1 - pos_sim) ** 2)

    # 负样本：随机采样不相连的节点对
    num_nodes = embeddings.size(0)
    neg_loss = 0
    edge_set = set(map(tuple, edge_index.t().cpu().numpy().tolist()))
    device = embeddings.device
    
    for _ in range(num_neg_samples):
        neg_pairs = []
        for _ in range(pos_pairs.size(0)):
            while True:
                i = random.randint(0, num_nodes-1)
                j = random.randint(0, num_nodes-1)
                if i != j and (i, j) not in edge_set and (j, i) not in edge_set:
                    neg_pairs.append([i, j])
                    break
        
        neg_pairs = torch.tensor(neg_pairs, device=device)
        neg_sim = F.cosine_similarity(embeddings[neg_pairs[:, 0]], embeddings[neg_pairs[:, 1]], dim=1)
        neg_sim = (neg_sim + 1) / 2
        neg_loss += torch.mean(neg_sim ** 2)

    total_loss = pos_loss + neg_loss/num_neg_samples
    return total_loss

def evaluate(model, data, G,reference_labels, num_clusters=None):
    """评估模型"""
    model.eval()
    
    with torch.no_grad():
        # 获取节点嵌入

        embeddings = model(data)
        
        # 确保所有数据都在CPU上计算评估指标
        embeddings_np = embeddings.detach().cpu().numpy()
        
        # 将参考标签转为CPU numpy数组
        if reference_labels is not None:
            reference_labels_np = reference_labels.cpu().numpy() if torch.is_tensor(reference_labels) else np.array(reference_labels)
            
            # K-means聚类
            kmeans = KMeans(n_clusters=num_clusters, random_state=42, n_init=10)
            predicted_labels = kmeans.fit_predict(embeddings_np)
            # 计算评估指标
            nmi = metrics.normalized_mutual_info_score(reference_labels_np, predicted_labels)
            ari = metrics.adjusted_rand_score(reference_labels_np, predicted_labels)
            # 计算模块度Q
            Q = calculate_modularity(G, predicted_labels)
            # 转换为torch张量，确保在正确的设备上
            device = embeddings.device
            labels = torch.tensor(predicted_labels, device=device)
            # 评估结果
            metrics_dict = {
                'NMI': nmi,
                'ARI': ari,
                'Q': Q,
                'labels':predicted_labels
            }
            return metrics_dict
        else:
            Q_list = []
            for i in range(1,70):
                kmeans = KMeans(n_clusters=i, random_state=42, n_init=10)
                predicted_labels = kmeans.fit_predict(embeddings_np)
                # 计算评估指标
    
                # 计算模块度Q
                Q = calculate_modularity(G, predicted_labels)
                # 转换为torch张量，确保在正确的设备上
                device = embeddings.device
                # 评估结果
                Q_list.append(round(Q,4))
            Q = max(Q_list)
            K = Q_list.index(Q)
            metrics_dict = {
                'Q_list': Q_list,
                'K': K,
                'Q': Q,
                'labels':predicted_labels
            }
            
            return metrics_dict
    



def calculate_modularity(graph, partition):
    """
    计算给定图和划分的模块度 Q 值。

    参数:
    - graph: networkx Graph 对象。
    - partition: 描述社区划分的列表或字典。
                 这里期望是一个列表，索引对应节点，值是社区ID。
                 需要确保 partition 与 graph 中的节点顺序一致。

    返回:
    - Modularity Q value (float).
    """
    # NetworkX 的 modularity 函数需要特定格式的划分
    # 我们需要将列表转换为 [ {node1, node2}, {node3, node4}, ... ] 的格式
    print("计算模块度 Q...")
    if len(partition) != graph.number_of_nodes():
        print("错误: 划分长度与图中节点数不匹配!")
        return -1.0 # Error value

    # 确保节点顺序一致 - 使用 graph.nodes() 作为基准
    node_list = list(graph.nodes()) # 获取图的节点顺序 (字符串)
    community_map = {}
    for node_idx, community_id in enumerate(partition):
        node_id_str = node_list[node_idx] # 获取对应的字符串节点ID
        if community_id not in community_map:
            community_map[community_id] = set()
        community_map[community_id].add(node_id_str)

    communities = list(community_map.values())

    if not communities: # 如果没有社区
        return 0.0

    try:
        modularity_q = nx_comm.modularity(graph, communities)
        print(f"模块度 Q 计算完成: {modularity_q:.4f}")
        return modularity_q
    except Exception as e:
        print(f"计算模块度时出错: {e}")
        return -1.0 # Error value

def unsupervised_community_detection(model, data, G,args, reference_labels):
    """社区检测的完整流程，包含早停策略"""
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best_Q = -float('inf') # 初始化为负无穷，因为我们要最大化Q
    best_nmi = -float('inf')
    best_metrics = {
        'nmi_list':[],
        'ari_list':[],
        'modularity_list':[]
    }
    best_epoch = 0
    epochs_without_improvement = 0
    device = args.device # 获取模型所在的设备
    # 确保模型启用对比学习
    model.contrastive = True
    # 训练模型
    for epoch in tqdm(range(1, args.epochs + 1)):
        # 训练一个epoch
        model.train()
        data = data.to(device)
        loss, cl_loss, node_cl_loss,topo_loss = train_step(model, data, optimizer, args)
        # 可以取消注释这行来观察训练损失
        print(f'Epoch: {epoch}, Total Loss: {loss:.4f}, Graph CL: {cl_loss:.4f}, '
              f'Node CL: {node_cl_loss:.4f}, Topo: {topo_loss:.4f}')
        # 定期评估
        if epoch % args.eval_interval == 0:     
            if reference_labels is not None:
                metrics_dict = evaluate(model, data, G,reference_labels, args.num_clusters)
                nmi = metrics_dict["NMI"]
                ari = metrics_dict["ARI"]
                modularity = metrics_dict["Q"]
                print(f'Epoch: {epoch}, Modularity: {modularity:.4f}, NMI: {metrics_dict["NMI"]:.4f}, ARI: {metrics_dict["ARI"]:.4f}')
                if nmi > best_nmi:
                    print(f"Epoch {epoch}: 新的最佳NMI值 {nmi:.4f} (优于 {best_nmi:.4f})")
                    best_nmi = nmi
                    best_metrics = {
                        'nmi':nmi,
                        'ari':ari,
                        'modularity':modularity,
                        'labels':metrics_dict['labels']
                    }
                    best_epoch = epoch
                    epochs_without_improvement = 0 # 重置未改善周期计数器
                    # 保存最佳模型
                    if args.save_model:
                        print(f"保存最佳模型到 best_model_{args.dataset}.pt")
                        torch.save(model.state_dict(), args.save_path)
                else:
                    epochs_without_improvement += 1 # 增加未改善的评估周期计数
                    print(f"Epoch {epoch}: NMI值 {nmi:.4f} 未超过最佳值 {best_nmi:.4f}。连续未改善评估周期: {epochs_without_improvement}")
            else:
                metrics_dict = evaluate(model, data, G,None, None)
                modularity = metrics_dict["Q"]
                print(f'Epoch: {epoch}, Modularity: {modularity:.4f}, K: {metrics_dict["K"]:.4f}')
        
                if modularity > best_Q:
                    print(f"Epoch {epoch}: 新的最佳Q值 {modularity:.4f} (优于 {best_Q:.4f})")
                    best_Q = modularity
                    best_metrics = {
                        'modularity':modularity,
                        'K':metrics_dict["K"],
                        'Q_list':metrics_dict['Q_list'],
                        'labels':metrics_dict['labels']
                    }
                    best_epoch = epoch
                    epochs_without_improvement = 0 # 重置未改善周期计数器
                    # 保存最佳模型taa
                    if args.save_model:
                        print(f"保存最佳模型到 best_model_{args.dataset}.pt")
                        torch.save(model.state_dict(), args.save_path)
                else:
                    epochs_without_improvement += 1 # 增加未改善的评估周期计数
                    print(f"Epoch {epoch}: Q值 {modularity:.4f} 未超过最佳值 {best_Q:.4f}。连续未改善评估周期: {epochs_without_improvement}")

           

            # 检查是否触发早停 (基于评估周期的耐心值)
            # 注意：args.patience 代表连续多少个 *评估周期* 没有改善
            if epochs_without_improvement >= args.patience:
                break # 停止训练

    print(f"\n训练结束。最佳结果出现在第 {best_epoch} 轮。")
    # # 如果从未保存过模型（例如，在第一个评估周期就触发早停或训练结束），确保我们有最佳结果
    # if best_labels is None and 'labels' in locals(): # 确保至少评估过一次
    #      best_Q = Q
    #      best_labels = labels
    #      best_metrics = metrics_dict

    # # 加载最佳模型权重进行最终评估或使用（如果保存了模型）
    # if args.save_model and os.path.exists(f'best_model_{args.dataset}.pt'):
    #     print("加载最佳模型权重...")
    #     model.load_state_dict(torch.load(f'best_model_{args.dataset}.pt', map_location=device))


    return best_metrics
