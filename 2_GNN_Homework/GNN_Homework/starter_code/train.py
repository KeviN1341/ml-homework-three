"""
train.py —— 统一训练 / 验证 / 测试脚本

示例：
    python train.py --model mlp --dataset cora                       # 5 个种子，汇报均值 ± 标准差
    python train.py --model gcn --dataset citeseer --hidden 16
    python train.py --model gat --dataset cora --lr 0.005 --hidden 8 --heads 8 --dropout 0.6
    python train.py --model gcn --dataset cora --num_layers 8 --hidden 64
    python train.py --model mlp --dataset cora --tsne                # 额外保存 t-SNE 图（种子 0 的最优模型）
    python train.py --model mlp --dataset texas                      # Texas：第 k 个种子使用第 k 个官方划分

模型选择规则（请勿修改）：在每个种子下，取 **验证集准确率最高** 的 epoch 对应的测试集准确率；
验证准确率相同时取较早的 epoch。最终汇报 5 个种子的测试准确率 均值 ± 标准差。
结果会保存为 results/<model>_<dataset>_L<num_layers>.json，便于汇总作表。

你可以在本文件基础上自由扩展（新增参数、DropEdge、过平滑度量、画图等），
但请保留上述命令行接口与结果保存格式，方便助教一键复现。
"""
import argparse
import copy
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from load_data import load_dataset, describe
from models import build_model, build_normalized_adj


# -----------------------------------------------------------------------------
# 可复现性
# -----------------------------------------------------------------------------
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


# -----------------------------------------------------------------------------
# 根据模型类型准备图结构输入
# -----------------------------------------------------------------------------
def prepare_graph(model_name: str, data: dict):
    """
    返回传给 model(x, graph) 的 graph 参数。
    如果你的 GAT 采用稠密掩码实现，或想在 GCN 中使用稀疏矩阵，请在这里相应修改。
    注意：若实现 DropEdge，需要在 **每个训练 epoch** 重新采样边并重新归一化，
         而不是只在这里做一次；评估时使用完整的图。
    """
    if model_name == "mlp":
        return None
    if model_name == "gcn":
        return build_normalized_adj(data["edge_index"], data["num_nodes"])
    if model_name in ("gat", "sage"):
        return data["edge_index"]
    raise ValueError(model_name)


# -----------------------------------------------------------------------------
# 训练与评估
# -----------------------------------------------------------------------------
def accuracy(logits, y, mask):
    return (logits[mask].argmax(dim=1) == y[mask]).float().mean().item()


@torch.no_grad()
def evaluate(model, x, graph, data):
    model.eval()
    logits = model(x, graph)
    return {split: accuracy(logits, data["y"], data[f"{split}_mask"]) for split in ("train", "val", "test")}


def run_one_seed(args, data, seed):
    set_seed(seed)
    graph = prepare_graph(args.model, data)
    model = build_model(args.model, data["num_features"], args.hidden, data["num_classes"],
                        num_layers=args.num_layers, dropout=args.dropout, heads=args.heads)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    x, y, train_mask = data["x"], data["y"], data["train_mask"]
    best = {"val": -1.0}
    best_state, bad_epochs, history = None, 0, []

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(x, graph)
        loss = F.cross_entropy(logits[train_mask], y[train_mask])
        loss.backward()
        optimizer.step()

        accs = evaluate(model, x, graph, data)
        history.append({"epoch": epoch, "loss": loss.item(), **accs})
        if accs["val"] > best["val"]:
            best = {"epoch": epoch, **accs}
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1
        if args.verbose and (epoch % 20 == 0 or epoch == 1):
            print(f"  [seed {seed}] epoch {epoch:3d} | loss {loss.item():.4f} | "
                  f"train {accs['train']:.4f} | val {accs['val']:.4f} | test {accs['test']:.4f}")
        if args.patience > 0 and bad_epochs >= args.patience:
            break

    model.load_state_dict(best_state)
    return best, model, graph, history


def save_tsne(model, x, graph, y, path, title):
    """提取最后一层隐藏表征做 t-SNE 二维可视化。"""
    from sklearn.manifold import TSNE
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    model.eval()
    with torch.no_grad():
        _, h = model(x, graph, return_hidden=True)
    emb = TSNE(n_components=2, init="pca", random_state=0, perplexity=30).fit_transform(h.cpu().numpy())
    plt.figure(figsize=(6, 6))
    plt.scatter(emb[:, 0], emb[:, 1], c=y.cpu().numpy(), cmap="tab10", s=6)
    plt.title(title)
    plt.xticks([]); plt.yticks([])
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="mlp", choices=["mlp", "gcn", "gat", "sage"])
    p.add_argument("--dataset", default="cora", choices=["cora", "citeseer", "texas"])
    p.add_argument("--data_root", default=None, help="data/ 目录，默认为 ../data")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--patience", type=int, default=0, help="早停耐心值，0 表示不早停")
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--weight_decay", type=float, default=5e-4)
    p.add_argument("--hidden", type=int, default=16)
    p.add_argument("--num_layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--heads", type=int, default=8, help="GAT 注意力头数")
    p.add_argument("--no_feat_norm", action="store_true", help="关闭特征行归一化")
    p.add_argument("--tsne", action="store_true", help="保存第一个种子最优模型的 t-SNE 图")
    p.add_argument("--out_dir", default="results")
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    load_kwargs = {"normalize_features": not args.no_feat_norm}
    if args.data_root:
        load_kwargs["root"] = args.data_root

    results = []
    t0 = time.time()
    try:
        for i, seed in enumerate(args.seeds):
            # Texas 提供 10 个官方划分：第 i 个种子使用第 i 个划分；Cora / CiteSeer 使用固定的 Planetoid 划分
            split = seed % 10 if args.dataset == "texas" else 0
            data = load_dataset(args.dataset, split=split, **load_kwargs)
            if i == 0:
                print(describe(data))
            best, model, graph, history = run_one_seed(args, data, seed)
            results.append({"seed": seed, "split": split, **best})
            print(f"seed {seed}: best epoch {best['epoch']:3d} | train {best['train']:.4f} | "
                  f"val {best['val']:.4f} | test {best['test']:.4f}")
            if args.tsne and i == 0:
                path = os.path.join(args.out_dir, f"tsne_{args.model}_{args.dataset}.png")
                save_tsne(model, data["x"], graph, data["y"], path,
                          f"{args.model.upper()} on {args.dataset} (seed {seed})")
                print(f"t-SNE 图已保存至 {path}")
    except NotImplementedError as e:
        print(f"\n[未实现] {e}\n请先在 models.py 中补全对应的 TODO。")
        return

    test = np.array([r["test"] for r in results]) * 100
    print(f"\n{args.model.upper()} on {args.dataset}: test acc = {test.mean():.2f} ± {test.std():.2f} "
          f"(n={len(test)}, {time.time() - t0:.1f}s)")

    out = os.path.join(args.out_dir, f"{args.model}_{args.dataset}_L{args.num_layers}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "runs": results,
                   "test_mean": float(test.mean()), "test_std": float(test.std())}, f, indent=2, ensure_ascii=False)
    print(f"结果已保存至 {out}")


if __name__ == "__main__":
    main()
