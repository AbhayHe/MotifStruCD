import torch
import numpy as np
from torch_geometric.utils import to_dense_adj, to_undirected
from torch_geometric.data import Data
import torch.nn.functional as F
import motifcluster.motifadjacency as motif
from gensim.models import KeyedVectors
from torch_geometric.utils import coalesce
from parser import parse_args
import random
from torch_geometric.utils import from_networkx
from data_utils import load_real_labels, get_newMatrix

def generate_structural_view(data, add_prob=0.1, remove_prob=0.1):
    """
    随机添加和删除边，生成结构视图
    
    参数:
    - data: PyTorch Geometric Data对象 (应包含 x 和 edge_index)
    - add_prob: 添加新边的概率
    - remove_prob: 删除现有边的概率
    
    返回:
    - 带有扰动边的新Data对象
    """
    edge_index = data.edge_index.clone()
    num_nodes = data.num_nodes
    num_edges = edge_index.size(1)
    device = edge_index.device  # 获取原始数据的设备

    # 随机删除边
    mask = torch.rand(num_edges, device=device) > remove_prob
    edge_index = edge_index[:, mask]

    # 随机添加边 - 修改计算方式
    num_new_edges = int(add_prob * num_edges) # 新计算方式：基于现有边数
    new_edges = set()
    # 获取现有边集合，用于检查重复添加
    existing_edges = set(tuple(edge) for edge in edge_index.t().tolist())
    while len(new_edges) < num_new_edges:
        i, j = random.randint(0, num_nodes - 1), random.randint(0, num_nodes - 1)
        # 确保边不指向自身，并且不是已存在的边（无向考虑）
        if i != j and tuple(sorted((i, j))) not in existing_edges and tuple(sorted((i, j))) not in {(x, y) for x, y in new_edges}:
            new_edges.add((i, j)) # 添加一个方向即可，后面会合并

    if new_edges:  # 检查是否有新边要添加
        new_edge_index_single_direction = torch.tensor(list(new_edges), dtype=torch.long, device=device).t().contiguous()
        # 添加反向边并合并
        new_edge_index_both_directions = torch.cat([new_edge_index_single_direction, new_edge_index_single_direction.flip(0)], dim=1)
        edge_index = torch.cat([edge_index, new_edge_index_both_directions], dim=1)
        # 合并重复边（如果需要，取决于图是否允许平行边）
        edge_index = coalesce(edge_index, num_nodes=num_nodes)


    # 创建新的Data对象
    new_data = Data(x=data.x.clone(), edge_index=edge_index)


    return new_data

def generate_attribute_view(data, noise_std=0.1, mask_rate=0.0):
    """
    通过添加噪声和特征掩码生成特征视图
    
    参数:
    - data: PyTorch Geometric Data对象
    - noise_std: 噪声的标准差
    - mask_rate: 特征掩码率（设置为0的特征的比例）
    
    返回:
    - 带有扰动特征的新Data对象
    """
    x = data.x.clone()
    device = x.device  # 获取原始数据的设备
    
    # 添加高斯噪声
    if noise_std > 0:
        noise = torch.randn_like(x, device=device) * noise_std
        x = x + noise
    
    # 应用特征掩码
    if mask_rate > 0:
        mask = (torch.FloatTensor(x.size()).uniform_() > mask_rate).to(device)
        x = x * mask
    
    # 对特征矩阵进行L2归一化
    x = F.normalize(x, p=2, dim=1)
    
    # 创建新的Data对象
    new_data = Data(x=x, edge_index=data.edge_index.clone())
     
    return new_data


    """
    生成模体感知的视图：优先保留模体（如三角形）中的边
    
    参数:
    - data: PyTorch Geometric Data对象
    - motif_type: 模体类型，例如"M3"（三角形）
    - preserve_rate: 总体边保留率
    
    返回:
    - 模体感知视图的新Data对象
    """
    edge_index = data.edge_index.clone()
    edge_attr = data.edge_attr.clone() if hasattr(data, 'edge_attr') and data.edge_attr is not None else None
    device = edge_index.device  # 获取原始数据的设备
    
    # 计算模体矩阵 (先转到CPU，因为motif库工作在numpy上)
    edge_index_cpu = edge_index.cpu()
    adj_matrix = to_dense_adj(edge_index_cpu)[0].numpy()
    motif_matrix = motif.build_motif_adjacency_matrix(adj_matrix, motif_type, "func", "mean")
    
    # 将模体矩阵转换为权重向量
    motif_weights = []
    for i in range(edge_index.size(1)):
        src, dst = edge_index[0, i].item(), edge_index[1, i].item()
        motif_weights.append(motif_matrix[src, dst])
    
    # 将权重转回设备
    motif_weights = torch.tensor(motif_weights, device=device)
    
    # 根据模体权重排序边
    sorted_indices = torch.argsort(motif_weights, descending=True)
    
    # 保留一定比例的边，优先保留模体权重高的边
    preserve_num = int(edge_index.size(1) * preserve_rate)
    preserved_indices = sorted_indices[:preserve_num]
    
    # 创建新的边索引和属性
    preserved_edge_index = edge_index[:, preserved_indices]
    preserved_edge_attr = edge_attr[preserved_indices] if edge_attr is not None else None
    
    # 创建新的Data对象
    new_data = Data(x=data.x.clone(), edge_index=preserved_edge_index)
    if preserved_edge_attr is not None:
        new_data.edge_attr = preserved_edge_attr
    if hasattr(data, 'y') and data.y is not None:
        new_data.y = data.y.clone()
        
    return new_data


def aug():
    """用于测试的函数"""
    print("加载数据...")
    data_path = 'Data/cora/graph.txt'
    embedding_path = 'Data/cora/node_embeddings_motif.bin'
    G, node_mapping, matrix, motif_matrix = get_newMatrix(data_path)
    num_nodes = G.number_of_nodes()

    embeddings_kv = KeyedVectors.load_word2vec_format(embedding_path, binary=True)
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
    
    # 4. 将 NetworkX 图 G 转换为 PyG Data 对象并添加特征
    print("\n--- 步骤 4: 将 NetworkX 图转换为 PyG 数据对象 ---")
    data = from_networkx(G) # 转换图结构
    data.x = torch.tensor(embedding_matrix, dtype=torch.float) # 分配特征
    print(f"PyG 数据对象创建完成: Nodes={data.num_nodes}, Edges={data.num_edges}, Features={data.x.shape}")
    
    
    # 创建对比学习视图
    view1 = generate_structural_view(data)
    view2 = generate_attribute_view(data)


    print(f"视图1: {view1.edge_index.size(1)}条边, 视图2: {view2.edge_index.size(1)}条边")
    
    return view1, view2, node_mapping
    
if __name__ == "__main__":
    # 测试代码
    view1, view2, node_mapping = aug()
    print(f"视图1和视图2的相似度: {(view1.edge_index.size(1) + view2.edge_index.size(1)) / (2 * view1.num_edges):.4f}")
    


    