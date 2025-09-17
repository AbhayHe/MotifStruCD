import os
import sys
import argparse

def parse_command_args():
    parser = argparse.ArgumentParser(description='运行GAT模型进行社区发现')
    parser.add_argument('--dataset', type=str, default='cora', 
                        help='数据集名称 (cora, polblogs, football等)')
    parser.add_argument('--hidden_dim', type=int, default=64, 
                        help='隐藏层维度')
    parser.add_argument('--output_dim', type=int, default=128, 
                        help='输出层维度')
    parser.add_argument('--gat_heads', type=int, default=8, 
                        help='GAT注意力头数')
    parser.add_argument('--dropout', type=float, default=0.5, 
                        help='Dropout概率')
    parser.add_argument('--epochs', type=int, default=300, 
                        help='训练轮数')
    parser.add_argument('--device', type=str, default='cuda:0', 
                        help='运行设备 (cuda:0, cpu等)')
    return parser.parse_args()

def main():
    # 解析命令行参数
    args = parse_command_args()
    
    # 设置数据集路径
    dataset = args.dataset
    data_path = f'Data/{dataset}/edges.txt'
    labels_path = f'Data/{dataset}/label.txt'
    embedding_path = f'Data/{dataset}/node_embeddings_motif.bin'
    
    # 检查文件是否存在
    if not os.path.exists(data_path):
        print(f"错误: 数据文件 {data_path} 不存在!")
        return
    
    if not os.path.exists(labels_path):
        print(f"警告: 标签文件 {labels_path} 不存在，将使用无监督模式。")
    
    if not os.path.exists(embedding_path):
        print(f"错误: 嵌入文件 {embedding_path} 不存在!")
        return
    
    # 构建命令行参数
    cmd_args = [
        f'--dataset={dataset}',
        f'--data_path={data_path}',
        f'--labels_path={labels_path}',
        f'--embedding_path={embedding_path}',
        f'--device={args.device}',
        f'--model_type=gat',
        f'--hidden_dim={args.hidden_dim}',
        f'--output_dim={args.output_dim}',
        f'--gat_heads={args.gat_heads}',
        f'--dropout={args.dropout}',
        f'--epochs={args.epochs}'
    ]
    
    # 创建命令
    cmd = f'python main.py {" ".join(cmd_args)}'
    
    # 打印并执行命令
    print(f"执行命令: {cmd}")
    os.system(cmd)

if __name__ == '__main__':
    main() 