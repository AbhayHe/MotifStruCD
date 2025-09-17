import networkx as nx
import os
import numpy as np


for mu in np.arange(0.1, 0.9, 0.1):
    # 定义参数
    n = 500  # 节点数量
    tau1 = 1.5  # 节点度分布的幂律指数
    tau2 = 2 # 社区大小分布的幂律指数
    average_degree = 10
    min_degree = 10  # 节点的最大度
    max_degree = 30  # 节点的最大度
    min_community=10

    max_community = 50  # 社区的最大大小

    # 生成 LFR 基准图
    G = nx.LFR_benchmark_graph(n, tau1, tau2, mu, min_degree = min_degree,max_degree=max_degree, min_community=min_community,max_community=max_community)

    # # 输出图的基本信息
    # print("图的基本信息：")
    # nx.info(G)

    # 查看节点的社区信息
    print("\n节点的社区信息：")
    for node in G.nodes():
        community = G.nodes[node]['community']
        print(f"节点 {node} 所属社区: {community}")

    num_communities = len({tuple(G.nodes[node]['community']) for node in G.nodes()})
    print(f"图中社区的数量为: {num_communities}")

    # 创建输出目录
    output_dir = f"Data/LFR/mu_{mu}"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # 保存边列表到文件
    with open(os.path.join(output_dir, f"edges.txt"), "w") as f:
        for edge in G.edges():
            f.write(f"{edge[0]} {edge[1]}\n")

    # 保存社区标签到文件
    with open(os.path.join(output_dir, "label.txt"), "w") as f:
        # 获取所有唯一的社区
        all_communities = sorted({tuple(G.nodes[node]['community']) for node in G.nodes()})
        community_to_index = {comm: idx for idx, comm in enumerate(all_communities)}
        
        # 为每个节点写入数字形式的社区标签
        for node in sorted(G.nodes()):
            community = tuple(G.nodes[node]['community'])
            f.write(str(node) + ' ' + str(community_to_index[community]) + '\n')

    print(f"数据已保存到 {output_dir} 目录")

