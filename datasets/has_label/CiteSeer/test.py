# import csv
# import os

# # 定义输入文件路径
# cites_file_path = r'C:\Users\kengkeng\Downloads\citeseer-doc-classification\citeseer.cites'
# content_file_path = r'C:\Users\kengkeng\Downloads\citeseer-doc-classification\citeseer.content'

# # 定义输出文件路径
# edges_output_path = r'E:\博士idea\community_dection\GEMFP-main\Data\CiteSeer\edges.txt'
# labels_output_path = r'E:\博士idea\community_dection\GEMFP-main\Data\CiteSeer\label.txt'
# node_mapping_output_path = r'E:\博士idea\community_dection\GEMFP-main\Data\CiteSeer\node_mapping.txt' # 新增映射文件路径

# print("Step 1: Gathering all unique node IDs and processing content...")

# # --- Gather nodes and labels from content file ---
# node_label_pairs = []
# all_original_node_ids = set()
# all_labels_set = set()
# processed_content_ids = set() # Track IDs processed from content to avoid duplicate warnings later if also in cites
# nodes_with_labels = set()  # 记录有标签的节点

# with open(content_file_path, 'r') as f:
#     for line in f:
#         parts = line.strip().split('\t')
#         if not parts or len(parts) < 2: continue
#         paper_id = parts[0].strip()
#         class_label = parts[-1].strip()

#         # Skip duplicates within the content file itself
#         if paper_id in processed_content_ids:
#             continue

#         processed_content_ids.add(paper_id)
#         all_original_node_ids.add(paper_id)
#         nodes_with_labels.add(paper_id)  # 添加到有标签的节点集合
#         all_labels_set.add(class_label)
#         node_label_pairs.append((paper_id, class_label))

# print(f"Found {len(all_original_node_ids)} unique nodes and {len(all_labels_set)} unique labels from content file.")

# # --- Gather nodes and edges from cites file ---
# original_edges = []
# num_edges_processed = 0
# with open(cites_file_path, 'r') as f:
#     for line in f:
#         parts = line.strip().split('\t')
#         if len(parts) == 2:
#             cited_paper, citing_paper = map(str.strip, parts)
#             original_edges.append((citing_paper, cited_paper)) # Store original string IDs
#             # Add nodes from edges to the set, if not already present
#             all_original_node_ids.add(cited_paper)
#             all_original_node_ids.add(citing_paper)
#             num_edges_processed += 1

# print(f"Processed {num_edges_processed} edges from cites file.")
# print(f"Total unique node IDs found across both files: {len(all_original_node_ids)}")
# print("-" * 20)

# print("Step 2: Creating node ID mapping...")
# # --- Create Node ID Mapping (Original String ID -> New Integer ID starting from 0) ---
# sorted_original_ids = sorted(list(all_original_node_ids))
# node_to_int_id = {original_id: i for i, original_id in enumerate(sorted_original_ids)}

# # --- 为有标签的节点创建连续的ID映射 ---
# sorted_labeled_nodes = sorted(list(nodes_with_labels))
# labeled_node_to_id = {original_id: i for i, original_id in enumerate(sorted_labeled_nodes)}

# # --- Write Node Mapping File ---
# print(f"Writing node mapping to {node_mapping_output_path}...")
# with open(node_mapping_output_path, 'w') as f:
#     for original_id, new_id in node_to_int_id.items():
#         f.write(f"{original_id} {new_id}\n")
# print(f"Successfully created {node_mapping_output_path}.")
# print("-" * 20)

# print(f"Step 3: Rewriting edges file with new IDs to {edges_output_path}...")
# # --- Write Edges File with New Integer IDs (excluding self-loops) ---
# num_edges_written = 0
# num_self_loops_skipped = 0
# with open(edges_output_path, 'w') as f:
#     for citing_paper, cited_paper in original_edges:
#         # Check if both nodes exist in the mapping
#         if citing_paper in node_to_int_id and cited_paper in node_to_int_id:
#             new_citing_id = node_to_int_id[citing_paper]
#             new_cited_id = node_to_int_id[cited_paper]
#             # Skip self-loops
#             if new_citing_id == new_cited_id:
#                 num_self_loops_skipped += 1
#                 continue
#             f.write(f"{new_citing_id} {new_cited_id}\n")
#             num_edges_written += 1
#         else:
#             print(f"Warning: Skipping edge ({citing_paper}, {cited_paper}) as one or both nodes not found in mapping.")
# print(f"Successfully rewrote {edges_output_path} with {num_edges_written} edges using new integer IDs.")
# if num_self_loops_skipped > 0:
#     print(f"Skipped {num_self_loops_skipped} self-loops.")
# print("-" * 20)

# print(f"Step 4: Processing labels and writing to {labels_output_path} with new node IDs...")
# # --- Create Label to Integer Mapping (starting from 0 instead of 1) ---
# sorted_labels = sorted(list(all_labels_set))
# label_to_int = {label: i for i, label in enumerate(sorted_labels)}

# print(f"Found {len(label_to_int)} unique labels: {sorted_labels}")
# print(f"Mapping labels to integers starting from 0.")

# # --- Write Labels File with New Node Integer IDs (使用连续的ID) ---
# num_labels_written = 0
# with open(labels_output_path, 'w') as f:
#     for paper_id, class_label in node_label_pairs:
#         # 使用连续的标签节点ID
#         if paper_id in labeled_node_to_id:
#             # 注意这里使用的是连续的ID映射
#             new_node_id = labeled_node_to_id[paper_id]
#             numerical_label = label_to_int[class_label]
#             f.write(f"{new_node_id} {numerical_label}\n")
#             num_labels_written += 1
#         else:
#             # 这种情况不应该发生，因为我们只处理有标签的节点
#             print(f"Warning: Unexpected - label node {paper_id} not found in labeled nodes mapping.")

# print(f"Successfully created {labels_output_path} with consecutive node IDs and numerical labels for {num_labels_written} nodes.")
# print("Processing complete.")


#将label.txt中的label+1
with open('./Data/has_label/CiteSeer/label.txt', 'r') as f:
    for line in f:
        parts = line.strip().split(' ')
        node_id = int(parts[0])
        label = int(parts[1])   
        new_label = label + 1
        with open('./Data/has_label/CiteSeer/labels.txt', 'a') as f:
            f.write(f"{node_id} {new_label}\n")



