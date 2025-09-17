# import networkx as nx

# # 读取GML文件内容
# with open(r'E:\博士idea\community_dection\GEMFP-main\Data\polblogs\polblogs.gml', 'r') as file:
#     lines = file.readlines()

# # 存储节点标签和已处理的边
# node_labels = {}
# processed_edges = set()
# nodes_data = []
# edges_data = []

# in_node_section = False
# in_edge_section = False
# current_node_id = None
# current_node_label = None
# current_edge_source = None
# current_edge_target = None

# for line in lines:
#     line_strip = line.strip()

#     # 处理节点部分
#     if line_strip.startswith('node ['):
#         in_node_section = True
#         current_node_id = None
#         current_node_label = None
#     elif line_strip == ']' and in_node_section:
#         in_node_section = False
#         if current_node_id is not None and current_node_label is not None:
#             node_labels[current_node_id] = current_node_label
#             nodes_data.append((current_node_id, current_node_label)) # 保留原始顺序（如果需要）
#     elif in_node_section:
#         if line_strip.startswith('id '):
#             current_node_id = line_strip.split(' ')[1]
#         elif line_strip.startswith('value '): # 假设 'value' 是标签属性
#              current_node_label = line_strip.split(' ')[1]
#         elif line_strip.startswith('label '): # 也检查 'label' 属性
#              # 如果同时有 value 和 label，这里会覆盖，根据需要调整
#              current_node_label = line_strip.split(' ', 1)[1].strip('"')


#     # 处理边部分
#     elif line_strip.startswith('edge ['):
#         in_edge_section = True
#         current_edge_source = None
#         current_edge_target = None
#     elif line_strip == ']' and in_edge_section:
#         in_edge_section = False
#         if current_edge_source is not None and current_edge_target is not None:
#              # 确保边的方向性不影响唯一性（例如，(1, 2) 和 (2, 1) 视为相同，如果图是无向的）
#              # 如果图是有向的，直接使用 (source, target)
#              edge = tuple(sorted((current_edge_source, current_edge_target))) # 对无向图，排序以确保唯一性
#              # edge = (current_edge_source, current_edge_target) # 对有向图
#              if edge not in processed_edges:
#                  processed_edges.add(edge)
#                  edges_data.append((current_edge_source, current_edge_target)) # 保留原始添加顺序
#     elif in_edge_section:
#         if line_strip.startswith('source '):
#             current_edge_source = line_strip.split(' ')[1]
#         elif line_strip.startswith('target '):
#             current_edge_target = line_strip.split(' ')[1]

# # 将处理后的边写入 edge 文件
# edge_file = 'polblogs_edges.txt'
# with open(edge_file, 'w') as file:
#     for source, target in edges_data: # 使用 edges_data 保留顺序
#         file.write(f"{source} {target}\n")

# # 将节点标签写入 label 文件
# label_file = 'polblogs_labels.txt'
# with open(label_file, 'w') as file:
#     # 按节点ID排序写入（可选，或按原始顺序 nodes_data）
#     # for node_id in sorted(node_labels.keys(), key=int): # GML ID 可能是字符串，排序前确保类型正确
#     #     file.write(f"{node_id} {node_labels[node_id]}\n")
#     # 或者按解析顺序写入
#     for node_id, label in nodes_data:
#          file.write(f"{node_id} {label}\n")


# print(f"边数据已保存到 {edge_file}")
# print(f"标签数据已保存到 {label_file}")

# # # 读取处理后的GML文件 (这部分不再需要)
# # G = nx.read_gml(new_gml_file)

# 读取edges.txt文件 然后对里面的ID进行去重 查看有多少个节点
with open('Data/polblogs/edges.txt', 'r') as file:
    lines = file.readlines()

# 提取所有节点ID
node_ids = set()
for line in lines:
    parts = line.strip().split()
    if len(parts) == 2:
        node_ids.add(parts[0])
        node_ids.add(parts[1])

# 打印去重后的节点ID数量
print(f"去重后的节点ID数量: {len(node_ids)}")


