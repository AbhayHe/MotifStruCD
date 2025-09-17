#对label和edges进行修改 要求label文件中ID从0开始 label值从1开始 并且edges中的ID从0开始
import os

def modify_label_file(label_path):
    with open(label_path, 'r') as f:
        lines = f.readlines()
    
    # 创建原始ID到新ID的映射
    id_mapping = {}
    modified_lines = []
    
    for i, line in enumerate(lines):
        parts = line.strip().split()
        if len(parts) >= 2:
            original_id = parts[0]  # 原始ID
            node_id = i  # 新ID从0开始
            label = int(parts[1])
            if label <= 0:  # 确保label值从1开始
                label = 1
            modified_lines.append(f"{node_id} {label}\n")
            id_mapping[original_id] = node_id
    
    # 写入修改后的文件
    output_path = label_path.replace('.txt', '_modified.txt')
    with open(output_path, 'w') as f:
        f.writelines(modified_lines)
    
    print(f"修改后的标签文件已保存到: {output_path}")
    return output_path, id_mapping

def modify_edges_file(edges_path, id_mapping=None):
    with open(edges_path, 'r') as f:
        lines = f.readlines()
    
    # 如果没有提供ID映射，则创建一个新的ID映射
    if id_mapping is None:
        node_ids = set()
        for line in lines:
            parts = line.strip().split()
            if len(parts) >= 2:
                node_ids.add(parts[0])
                node_ids.add(parts[1])
        
        # 创建原始ID到新ID的映射（从0开始）
        id_mapping = {old_id: i for i, old_id in enumerate(sorted(node_ids))}
    
    # 修改边文件，确保两列ID都转换
    modified_lines = []
    for line in lines:
        parts = line.strip().split()
        if len(parts) >= 2:
            src = parts[0]
            dst = parts[1]
            
            # 确保两个ID都在映射中
            if src in id_mapping and dst in id_mapping:
                new_src = id_mapping[src]
                new_dst = id_mapping[dst]
                modified_lines.append(f"{new_src} {new_dst}\n")
            else:
                print(f"警告: 边 {src}-{dst} 中的某个ID不在映射中，已跳过")
    
    # 写入修改后的文件
    output_path = edges_path.replace('.txt', '_modified.txt')
    with open(output_path, 'w') as f:
        f.writelines(modified_lines)
    
    print(f"修改后的边文件已保存到: {output_path}")
    return output_path

def process_files(label_path, edges_path):
    """处理标签文件和边文件"""
    print(f"正在处理标签文件: {label_path}")
    
    # 首先处理标签文件，获取ID映射
    modified_label_path, id_mapping = modify_label_file(label_path)
    
    print(f"正在处理边文件: {edges_path}")
    # 然后使用相同的ID映射处理边文件
    modify_edges_file(edges_path, id_mapping)
    
    print("文件处理完成！")

if __name__ == "__main__":
    # 文件路径
    label_path = 'Data/football/label.txt'
    edges_path = 'Data/football/edges.txt'
    
    if os.path.exists(label_path) and os.path.exists(edges_path):
        process_files(label_path, edges_path)
    else:
        print("文件路径无效，请检查文件是否存在。")

