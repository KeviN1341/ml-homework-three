"""
models.py —— 模型定义

【统一接口约定（请勿修改函数签名，助教批改脚本依赖这些接口）】
    model = build_model(name, in_dim, hid_dim, out_dim, **kwargs)
    logits = model(x, graph)                         # [N, C]，未经过 softmax
    logits, h = model(x, graph, return_hidden=True)  # h 为最后一层隐藏表征 [N, H]，用于 t-SNE / 过平滑度量

    其中 graph 是 train.py 中 prepare_graph() 的返回值：
        MLP  -> None（不使用图结构）
        GCN  -> 稠密对称归一化邻接矩阵  A_hat  [N, N]
        GAT  -> edge_index [2, E]（或你自己选择的稠密掩码，需在 prepare_graph 中同步修改）
        SAGE -> edge_index [2, E]

【严格禁止】import torch_geometric / dgl 或任何第三方已封装的图卷积、图注意力层。
允许使用：torch 基础张量运算（mm / matmul / index_select / index_add_ / scatter_reduce 等）、
         torch.nn.Linear、torch.nn.Parameter、torch.nn.functional 中的通用函数（relu / dropout / leaky_relu 等）。

请将所有标记为 TODO 的位置补全，并在报告中写出每一步张量的 shape 变化。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# 0. MLP Baseline（已给出完整示例，可作为其余模型的写法参考）
# =============================================================================
class MLP(nn.Module):
    """两层（或多层）感知机：仅使用节点特征 X，完全忽略图结构。"""

    def __init__(self, in_dim, hid_dim, out_dim, num_layers=2, dropout=0.5, **kwargs):
        super().__init__()
        dims = [in_dim] + [hid_dim] * (num_layers - 1) + [out_dim]
        self.layers = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(num_layers)])
        self.dropout = dropout

    def forward(self, x, graph=None, return_hidden=False):
        h = x                                                   # [N, F]
        for layer in self.layers[:-1]:
            h = F.dropout(h, p=self.dropout, training=self.training)
            h = F.relu(layer(h))                                # [N, H]
        hidden = h                                              # 最后一层隐藏表征 [N, H]
        h = F.dropout(h, p=self.dropout, training=self.training)
        logits = self.layers[-1](h)                             # [N, C]
        return (logits, hidden) if return_hidden else logits


# =============================================================================
# 1. GCN
# =============================================================================
def build_normalized_adj(edge_index: torch.Tensor, num_nodes: int, add_self_loops: bool = True) -> torch.Tensor:
    """
    TODO: 由 edge_index 构建稠密的对称归一化邻接矩阵
            A_tilde = A + I
            D_tilde = diag(sum_j A_tilde[i, j])
            A_hat   = D_tilde^{-1/2} A_tilde D_tilde^{-1/2}

    输入  edge_index: LongTensor [2, E]（已对称化、无自环）
    返回  A_hat:      FloatTensor [N, N]

    提示：注意度为 0 的节点（如 CiteSeer 中的孤立点，但加自环后度至少为 1）避免除零；
         可以用 torch.sparse 实现以降低内存（加分项），但不是硬性要求。
    """
    raise NotImplementedError("TODO: 实现 build_normalized_adj")


class GCNLayer(nn.Module):
    """
    TODO: 单层图卷积  H' = A_hat · H · W  (+ b)
    输入  x: [N, in_dim]，adj_hat: [N, N]
    输出     [N, out_dim]
    """

    def __init__(self, in_dim, out_dim, bias=True):
        super().__init__()
        # TODO: 定义可学习参数 W（以及偏置 b），并做合理的初始化（如 Glorot / Xavier）
        raise NotImplementedError("TODO: 实现 GCNLayer.__init__")

    def forward(self, x, adj_hat):
        # TODO
        raise NotImplementedError("TODO: 实现 GCNLayer.forward")


class GCN(nn.Module):
    """
    TODO: 堆叠 num_layers 个 GCNLayer。
    num_layers=2 时：Z = A_hat · ReLU(A_hat · X · W0) · W1
    任务二需要 num_layers ∈ {2, 4, 8, 16}，请保证本类对任意层数都能工作。
    任务二的缓解策略（残差 / JK-Net / DropEdge / PairNorm）可以通过额外参数开关，
    例如 GCN(..., residual=True) 或 GCN(..., norm="pairnorm")。
    """

    def __init__(self, in_dim, hid_dim, out_dim, num_layers=2, dropout=0.5, **kwargs):
        super().__init__()
        raise NotImplementedError("TODO: 实现 GCN.__init__")

    def forward(self, x, adj_hat, return_hidden=False):
        raise NotImplementedError("TODO: 实现 GCN.forward")


# =============================================================================
# 2. GAT（与 GraphSAGE 二选一）
# =============================================================================
class GATLayer(nn.Module):
    """
    TODO: 多头图注意力层
        z_i      = W h_i                                       （每个头一个 W，或一次线性变换后 reshape 成 [N, heads, out_dim]）
        e_ij     = LeakyReLU( a^T [z_i || z_j] )               （只在 j ∈ N(i) ∪ {i} 上计算）
        alpha_ij = softmax_j(e_ij)                             （在 i 的邻居内部归一化）
        h_i'     = sum_j alpha_ij z_j
        多头输出：中间层拼接（concat=True，输出维度 heads*out_dim），输出层取平均（concat=False）

    推荐基于 edge_index 实现（内存 O(E·heads)）：
        - 先给 edge_index 加上自环；
        - 邻居内 softmax 可用 scatter_reduce(reduce="amax") 求每个目标节点的最大值做数值稳定，
          再用 index_add_ 求分母；
        - 也可以用稠密掩码实现（把非边位置填 -inf 后对行做 softmax），但多头时内存为 O(N^2·heads)：
          Cora 8 头仅一个注意力张量就约 235 MB，加上反向传播的中间结果可能超过 1 GB，CiteSeer 更多，请自行权衡。
    """

    def __init__(self, in_dim, out_dim, heads=8, concat=True, dropout=0.6, negative_slope=0.2):
        super().__init__()
        raise NotImplementedError("TODO: 实现 GATLayer.__init__")

    def forward(self, x, edge_index):
        raise NotImplementedError("TODO: 实现 GATLayer.forward")


class GAT(nn.Module):
    """TODO: 两层 GAT（经典配置：第一层 8 头 × 8 维 concat + ELU，第二层 1 头输出 C 维）。"""

    def __init__(self, in_dim, hid_dim, out_dim, heads=8, dropout=0.6, **kwargs):
        super().__init__()
        raise NotImplementedError("TODO: 实现 GAT.__init__")

    def forward(self, x, edge_index, return_hidden=False):
        raise NotImplementedError("TODO: 实现 GAT.forward")


# =============================================================================
# 3. GraphSAGE（与 GAT 二选一）
# =============================================================================
class SAGELayer(nn.Module):
    """
    TODO: GraphSAGE 层（全邻居聚合或邻居采样均可）
        h_N(i) = AGG({h_j : j ∈ N(i)})          AGG ∈ {mean, max}
        h_i'   = W · [h_i || h_N(i)]             （拼接自身与邻居表征后线性变换）
        h_i'   = h_i' / ||h_i'||_2               （L2 归一化，可选开关）
    提示：mean 聚合可用 index_add_ + 度数相除；max 聚合可用 scatter_reduce(reduce="amax")。
         注意孤立节点（没有邻居）的处理。
    """

    def __init__(self, in_dim, out_dim, aggr="mean", normalize=True):
        super().__init__()
        raise NotImplementedError("TODO: 实现 SAGELayer.__init__")

    def forward(self, x, edge_index):
        raise NotImplementedError("TODO: 实现 SAGELayer.forward")


class GraphSAGE(nn.Module):
    def __init__(self, in_dim, hid_dim, out_dim, num_layers=2, dropout=0.5, aggr="mean", **kwargs):
        super().__init__()
        raise NotImplementedError("TODO: 实现 GraphSAGE.__init__")

    def forward(self, x, edge_index, return_hidden=False):
        raise NotImplementedError("TODO: 实现 GraphSAGE.forward")


# =============================================================================
# 4. 任务二：过平滑定量指标（至少实现其中一个）
# =============================================================================
def mean_pairwise_cosine_similarity(h: torch.Tensor) -> float:
    """
    TODO: 所有节点对 (i ≠ j) 的余弦相似度均值
        sim = 1/(N(N-1)) * sum_{i≠j} <h_i, h_j> / (||h_i|| ||h_j||)
    输入 h: [N, d]；返回 Python float。注意排除对角线、处理零向量。
    """
    raise NotImplementedError("TODO: 实现 mean_pairwise_cosine_similarity")


def dirichlet_energy(h: torch.Tensor, edge_index: torch.Tensor) -> float:
    """
    TODO: Dirichlet Energy（使用度归一化版本，需在报告中写明所用公式）
        E(H) = 1/N * sum_{(i,j)∈E} || h_i/sqrt(1+d_i) - h_j/sqrt(1+d_j) ||^2
    输入 h: [N, d]，edge_index: [2, E]；返回 Python float。
    """
    raise NotImplementedError("TODO: 实现 dirichlet_energy")


# =============================================================================
# 模型注册表（新增模型时请在此登记）
# =============================================================================
MODELS = {
    "mlp": MLP,
    "gcn": GCN,
    "gat": GAT,
    "sage": GraphSAGE,
}


def build_model(name: str, in_dim: int, hid_dim: int, out_dim: int, **kwargs) -> nn.Module:
    name = name.lower()
    if name not in MODELS:
        raise ValueError(f"未知模型 {name}，可选：{list(MODELS)}")
    return MODELS[name](in_dim, hid_dim, out_dim, **kwargs)
