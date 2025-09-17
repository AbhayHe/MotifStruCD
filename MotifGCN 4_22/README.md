# Motif增强社区检测模型

这个项目实现了一个利用motif信息增强的社区检测模型，通过将motif信息转换为边属性(edge_attr)，在图神经网络中进行学习。

## 主要特点

- 使用motif特征增强图的边表示
- 支持对比学习方法优化节点表示
- 提供灵活的视图生成策略
- 使用PyTorch Geometric实现高效的图学习

## 模型架构

项目包括两种主要的模型架构：

1. **MotifGCN**: 原始的Motif增强GCN模型，在每一层计算motif增强的邻接矩阵
2. **EdgeAttrGCN**: 新增的模型，将motif信息直接编码为边属性(edge_attr)，使用标准GCN处理

## 使用方法

### EdgeAttrGCN模型使用

EdgeAttrGCN模型将motif信息直接编码为边属性，而不是在每一层重新计算：

```python
from model import EdgeAttrGCN

# 创建模型实例
model = EdgeAttrGCN(
    args=args,
    num_features=data.x.size(1),
    hidden_dims=[128, 128],
    output_dim=64
)

# 使用模型
# data已包含edge_attr作为边权重
output = model(data)
```

### 数据处理

数据预处理阶段会自动将motif信息转换为边属性：

```python
from data_augmentation import create_graph_data

# 加载边列表
edges = load_edge_list(data_path)

# 创建图数据对象，自动计算motif信息并转换为edge_attr
data, node_mapping = create_graph_data(edges, feature_dim=64, motif_type="M3")
```

### 对比学习

支持通过对比学习优化节点表示：

```python
from data_augmentation import create_views_for_contrastive_learning

# 创建两个视图用于对比学习
view1, view2 = create_views_for_contrastive_learning(
    data, 
    view_type='mixed',  # 可选: 'structure', 'attribute', 'motif', 'mixed'
    add_prob=0.05,
    remove_prob=0.1,
    noise_std=0.1,
    mask_rate=0.1
)

# 计算对比学习损失
contrastive_loss = model.contrastive_learning(view1, view2)
```

## 主要参数

- `view_type`: 对比学习视图类型，可选`'structure'`, `'attribute'`, `'motif'`, `'mixed'`
- `motif_type`: motif类型，默认为`'M3'`(三角形)
- `hidden_dims`: 隐藏层维度，例如`[128, 128]`
- `output_dim`: 输出特征维度
- `cl_weight`: 对比损失权重
- `topo_weight`: 拓扑损失权重

## 文件说明

- `model.py`: 模型定义，包括MotifGCN和EdgeAttrGCN
- `data_augmentation.py`: 数据增强和视图生成
- `train.py`: 训练过程实现
- `main.py`: 主程序入口
- `parser.py`: 参数解析

## 运行示例

```bash
python main.py --data_path data/network.txt --labels_path data/labels.txt --dataset example
```

## 对比学习视图类型

- `structure`: 通过添加/删除边生成结构视图
- `attribute`: 通过添加噪声和特征掩码生成特征视图
- `motif`: 优先保留motif中边的模体感知视图
- `mixed`: 一个结构视图和一个特征视图的组合 