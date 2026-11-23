"""
load_data.py —— 读取助教预处理好的 .pt 数据文件（无需安装 torch_geometric / dgl）

每个 .pt 文件是一个普通的 Python 字典，包含以下键：
    x           FloatTensor [N, F]   节点特征（0/1 词袋，未归一化）
    edge_index  LongTensor  [2, E]   边索引；已对称化（无向图的每条边存两个方向）、已去重、不含自环
    y           LongTensor  [N]      节点标签 0..C-1
    train_mask  BoolTensor  [N]      （Texas 为 [N, 10]，对应 Geom-GCN 官方 10 个划分）
    val_mask    BoolTensor  [N]      同上
    test_mask   BoolTensor  [N]      同上
    num_classes int                  类别数 C
    name        str                  数据集名

用法：
    from load_data import load_dataset
    data = load_dataset("cora")              # 默认对特征做行归一化
    data = load_dataset("texas", split=3)    # Texas 选择第 3 个官方划分（0~9）

直接运行本文件可打印所有数据集的统计信息，用于检查环境是否正常：
    python load_data.py
"""
import os
import torch

DEFAULT_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
DATASETS = ("cora", "citeseer", "texas")


def row_normalize(x: torch.Tensor) -> torch.Tensor:
    """特征行归一化：每个节点的特征除以其特征之和（全零行保持为零）。"""
    rowsum = x.sum(dim=1, keepdim=True).clamp(min=1.0)
    return x / rowsum


def load_dataset(name: str, root: str = DEFAULT_ROOT, normalize_features: bool = True,
                 split: int = 0, device: str = "cpu") -> dict:
    """
    读取数据集并返回字典。返回的 mask 一律为一维 BoolTensor [N]。

    参数
    ----
    name               : "cora" | "citeseer" | "texas"
    root               : data/ 目录路径，默认是 starter_code 的上一级 data/
    normalize_features : 是否对特征做行归一化（GCN 原论文的做法，推荐开启）
    split              : 仅对 Texas 有效，选择第几个官方划分（0~9）
    """
    name = name.lower()
    if name not in DATASETS:
        raise ValueError(f"未知数据集 {name}，可选：{DATASETS}")
    path = os.path.join(root, f"{name}.pt")
    if not os.path.exists(path):
        raise FileNotFoundError(f"找不到 {path}，请确认 data/ 目录与 starter_code/ 位于同一级。")

    raw = torch.load(path)
    data = dict(raw)
    data["x"] = row_normalize(raw["x"]) if normalize_features else raw["x"].clone()

    for k in ("train_mask", "val_mask", "test_mask"):
        m = raw[k]
        if m.dim() == 2:                      # Texas: [N, 10]
            if not 0 <= split < m.shape[1]:
                raise ValueError(f"split 应在 0~{m.shape[1] - 1} 之间")
            m = m[:, split]
        data[k] = m.clone()

    data["num_nodes"] = data["x"].shape[0]
    data["num_features"] = data["x"].shape[1]

    for k, v in data.items():
        if torch.is_tensor(v):
            data[k] = v.to(device)
    return data


def describe(data: dict) -> str:
    N, F = data["x"].shape
    E = data["edge_index"].shape[1]
    return (f"[{data['name']}] 节点 N={N}, 特征 F={F}, 类别 C={data['num_classes']}, "
            f"有向边 E={E}（即 {E // 2} 条无向边）, "
            f"train/val/test = {int(data['train_mask'].sum())}/"
            f"{int(data['val_mask'].sum())}/{int(data['test_mask'].sum())}")


if __name__ == "__main__":
    for ds in DATASETS:
        try:
            d = load_dataset(ds)
            print(describe(d))
            print(f"    x: {tuple(d['x'].shape)} {d['x'].dtype} | edge_index: "
                  f"{tuple(d['edge_index'].shape)} {d['edge_index'].dtype} | y: {tuple(d['y'].shape)}")
        except FileNotFoundError as e:
            print(f"[{ds}] 跳过：{e}")
