import torch
import numpy as np
from torch_geometric.utils import to_dense_adj, to_undirected
from torch_geometric.data import Data
import torch.nn.functional as F
import motifcluster.motifadjacency as motif
import networkx as nx



def get_G(filename):
    G_edge1 = []
    G_edge2 = []
    original_nodes = set()

    with open(filename) as f:
        G = nx.Graph()
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            try:
                # u, v = map(int, line.split(','))
                #parts = line.split('\t') # 假设是 tab 分隔
                parts = line.split() # 或者空格分隔
                if len(parts) != 2:
                    print(f"警告: 无法解析行: '{line}'，跳过。")
                    continue

                u_orig_str, v_orig_str = parts[0], parts[1]
                original_nodes.add(u_orig_str)
                original_nodes.add(v_orig_str)
                G_edge1.append(u_orig_str)
                G_edge2.append(v_orig_str)

            except ValueError:
                print(f"警告: 无法将 '{line}' 中的节点转换为期望类型，跳过。")
                continue


    # 对原始节点ID进行排序并创建映射
    sorted_original_nodes = sorted(list(original_nodes), key=lambda x: int(x) if x.isdigit() else x)
    node_mapping = {orig_id: i for i, orig_id in enumerate(sorted_original_nodes)}
    # G_node_indices = np.array(range(len(sorted_original_nodes)))

    # 添加节点 (0 to N-1)
    for i in range(len(sorted_original_nodes)):
        G.add_node(i) # 添加 0-based 索引作为节点

    # 添加边，使用映射后的 0-based 索引
    for i in range(len(G_edge1)):
        u_orig, v_orig = G_edge1[i], G_edge2[i]
        if u_orig in node_mapping and v_orig in node_mapping:
            index1 = node_mapping[u_orig]
            index2 = node_mapping[v_orig]
            G.add_edge(index1, index2)
        else:
            print(f"警告: 边 ({u_orig}, {v_orig}) 包含未映射的节点，跳过。")

    print(f"get_G 完成: {G.number_of_nodes()} 个节点, {G.number_of_edges()} 条边。")
    print(f"生成了从原始 ID 到 0-based 索引的映射，包含 {len(node_mapping)} 个节点。")
    return G, node_mapping # 返回图和原始ID到0-based索引的映射

def get_newMatrix(filename):#t:超参数，用于调和低阶与高阶矩阵的融合
    G, node_mapping = get_G(filename)
    if G is None:
        print("错误：无法从 get_G 获取图对象。")
        return None, None, None, None # 返回四个 None

    print("邻接矩阵构造完毕")
    matrix = nx.adjacency_matrix(G) # 得到的已经是稀疏矩阵
    # 将稀疏矩阵转换为密集矩阵（numpy 数组）以便查看 (可选，可能非常耗内存)
    # dense_adj_matrix = matrix.todense()
    # print("图的邻接矩阵：")
    # print(np.array(dense_adj_matrix))

    print("计算motif矩阵开始！")
    # 确保 motif.build_motif_adjacency_matrix 返回的是稀疏矩阵
    motif_matrix = motif.build_motif_adjacency_matrix(matrix, "M4", "func", "mean")
    # motif_matrix = np.log1p(motif_matrix)  # Apply log(x+1) transformation to all elements
    motif_matrix = matrix + motif_matrix
    # dense_adj_matrix2 = motif_matrix.todense()
    print("Motif 矩阵计算完毕。")
    return G, node_mapping, matrix, motif_matrix # 返回四个值

def load_real_labels(file_path, node_mapping):
    """
    加载真实社区标签并根据 node_mapping 对齐。

    参数:
    - file_path: 标签文件路径。假设格式为 "node_id label" 每行。
    - node_mapping: 从原始节点ID (int/str) 到 0-based 整数索引的映射。

    返回:
    - numpy array of labels, aligned with node_mapping's indices, or None if fails.
    """
    print(f"加载真实标签: {file_path}")
    labels_dict = {}
    try:
        with open(file_path, 'r') as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#'):
                    parts = line.split()
                    if len(parts) == 2:
                        node_id_str = str(parts[0]) # 假设标签文件用原始ID
                        label = int(parts[1])
                        labels_dict[node_id_str] = label
                    else:
                        print(f"警告: 标签文件格式错误，跳过行: '{line}'")
    except FileNotFoundError:
        print(f"错误: 标签文件 {file_path} 未找到。")
        return None
    except Exception as e:
        print(f"读取标签文件时出错: {e}")
        return None

    # 根据 node_mapping 创建对齐的标签数组
    num_nodes = len(node_mapping)
    aligned_labels = np.full(num_nodes, -1, dtype=int) # Default label -1 if not found
    nodes_found_in_labels = 0
    for node_orig, node_idx in node_mapping.items():
        node_orig_str = str(node_orig) # Ensure string key
        if node_orig_str in labels_dict:
            aligned_labels[node_idx] = labels_dict[node_orig_str]
            nodes_found_in_labels += 1
        # else: print(f"Node {node_orig_str} not found in labels file.") # Debugging

    if nodes_found_in_labels == 0 and num_nodes > 0:
         print("错误：标签文件中的节点ID与图中节点完全不匹配！")
         return None
    if nodes_found_in_labels < num_nodes:
         print(f"警告：只找到了 {nodes_found_in_labels}/{num_nodes} 个节点的标签。未找到的节点标签为-1。")


    print(f"标签加载完成。")
    return aligned_labels
