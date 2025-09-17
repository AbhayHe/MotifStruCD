#将label值从1开始
import os

def modify_label_file(label_path):
    modified_lines = []
    with open(label_path, 'r') as f:
        lines = f.readlines()
    for line in lines:
        parts = line.strip().split()
        if len(parts) == 2:
            original_id = parts[0]
            label = int(parts[1])
            label += 1
            modified_lines.append(f"{original_id} {label}\n")
    with open(label_path, 'w') as f:
        f.writelines(modified_lines)

if __name__ == "__main__":
    label_path = 'Data/email_Eu_core/label.txt'
    modify_label_file(label_path)

