import networkx as nx 

file_path = r"E:\博士idea\community_dection\GEMFP-main\Data\no_label\lesmis\lesmis.gml"
graph = nx.read_gml(file_path)
print(f"成功读取GML文件，节点数: {graph.number_of_nodes()}, 边数: {graph.number_of_edges()}")

#提取里面的边 然后生成edges.txt文件
node_id_mapping = {node: i for i, node in enumerate(graph.nodes())}
edges = list(graph.edges())
with open(r"E:\博士idea\community_dection\GEMFP-main\Data\no_label\lesmis\edges.txt", "w") as f:
    for edge in edges:
        #我需要他的id而不是lebel
        node1 = node_id_mapping[edge[0]]
        node2 = node_id_mapping[edge[1]]
        f.write(f"{node1} {node2}\n")   







