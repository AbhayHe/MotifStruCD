import networkx as nx
import os

# 定义 GML 文件和输出文件的路径
# GML 文件相对于当前脚本的位置
gml_file_path = r'E:\博士idea\community_dection\GEMFP-main\Data\Books about US politics\polbooks.gml'
# 输出文件将在当前脚本所在的目录中创建
edge_list_file_path = 'edges.txt'
label_file_path = 'labels.txt'

print(f"正在读取 GML 文件: {os.path.abspath(gml_file_path)}")

# 检查 GML 文件是否存在
if not os.path.exists(gml_file_path):
    print(f"错误：GML 文件未找到于 {gml_file_path}")
    exit()

# 读取 GML 文件
# read_gml 会尝试将节点标签（如果它们不是整数）映射为从 0 开始的整数 ID。
# 它还会保留原始标签作为 'label' 属性。
# 我们将使用 networkx 分配的整数 ID。
# GML 文件中的 'value' 属性通常表示政治倾向（0 或 1）。
try:
    G = nx.read_gml(gml_file_path, label='id') # 使用 'id' 作为节点标识符如果存在的话，否则默认为 node index
    print("GML 文件读取成功。")
    print(f"图中包含 {G.number_of_nodes()} 个节点和 {G.number_of_edges()} 条边。")

    # NetworkX 可能已经将节点标识符转换为从 0 开始的整数。
    # 如果原始 GML 中的节点有其他标识符（如字符串标签），
    # read_gml(label='id') 会尝试使用 GML 中的 'id' 字段（如果存在）
    # 否则它将创建从 0 开始的整数 ID。
    # 我们需要确认节点标识符是什么类型。
    # G.nodes() 返回的是 read_gml 使用的节点标识符。

    # 生成 edge.txt
    print(f"正在写入边列表到: {os.path.abspath(edge_list_file_path)}")
    with open(edge_list_file_path, 'w') as f_edge:
        for u, v in G.edges():
            # 假设 u 和 v 是 NetworkX 使用的节点标识符 (可能是整数)
            f_edge.write(f"{u} {v}\n")
    print("edge.txt 文件生成完毕。")

    # 生成 label.txt
    print(f"正在写入节点标签到: {os.path.abspath(label_file_path)}")
    with open(label_file_path, 'w') as f_label:
        label_attribute_name = 'value' # 假设标签存储在 'value' 属性中
        nodes_written = 0
        for node, data in G.nodes(data=True):
            if label_attribute_name in data:
                label = data[label_attribute_name]
                # 假设 node 是 NetworkX 使用的节点标识符
                f_label.write(f"{node} {label}\n")
                nodes_written += 1
            else:
                # 尝试备用属性名称 'politicalLean' 或 'group'
                found_alternative = False
                for alt_attr in ['politicalLean', 'group', 'label']:
                     if alt_attr in data:
                         label = data[alt_attr]
                         f_label.write(f"{node} {label}\n")
                         nodes_written += 1
                         found_alternative = True
                         if label_attribute_name == 'value': # 第一次发现替代方案时更新名称
                            label_attribute_name = alt_attr
                            print(f"注意：节点标签属性似乎是 '{label_attribute_name}' 而不是 'value'")
                         break
                if not found_alternative:
                    print(f"警告：节点 {node} 缺少标签属性 (尝试了 'value', 'politicalLean', 'group', 'label')。")

    print(f"label.txt 文件生成完毕，共写入 {nodes_written} 个节点的标签。")

except FileNotFoundError:
    print(f"错误: GML 文件 '{gml_file_path}' 未找到。请确保路径正确。")
except Exception as e:
    print(f"处理 GML 文件时发生错误: {e}")
    print("请检查 GML 文件格式是否正确以及 networkx 库是否已安装。")

# label_file_path = r'E:\博士idea\community_dection\GEMFP-main\Data\Books about US politics\label.txt'
# new_label_file_path = r'E:\博士idea\community_dection\GEMFP-main\Data\Books about US politics\new_label.txt'
# # 添加转换标签并保存到新文件的代码
# print("正在转换标签格式并保存到新文件...")
# temp_label_file_path = 'labels_temp.txt'

# try:
#     with open(label_file_path, 'r') as f_in, open(temp_label_file_path, 'w') as f_out:
#         for line in f_in:
#             parts = line.strip().split()
#             if len(parts) == 2:
#                 node, label = parts
#                 if label == 'n':
#                     label = 1
#                 elif label == 'c':
#                     label = 2
#                 elif label == 'l':
#                     label = 3
#                 f_out.write(f"{node} {label}\n")
#             else:
#                 print(f"警告: 无法解析行: '{line}'，跳过。")
    
#     # 重命名临时文件为目标文件
#     import os
#     if os.path.exists(new_label_file_path):
#         os.remove(new_label_file_path)
#     os.rename(temp_label_file_path, new_label_file_path)
#     print(f"标签转换完成，已保存到新文件: {os.path.abspath(new_label_file_path)}")
# except Exception as e:
#     print(f"转换标签时发生错误: {e}")
