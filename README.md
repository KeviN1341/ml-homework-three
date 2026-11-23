# 机器学习大作业（三选一）

本仓库包含课程「机器学习」期末大作业的三个选题材料与起始代码。

## 选题

| 编号 | 题目 | 内容 |
| --- | --- | --- |
| 1 | CNN 摩托车图片检索实验 | VGG-M 128 维特征（`data/*.mat`）、类别列表、作业说明 |
| 2 | GNN Homework | 图神经网络作业说明、`starter_code/`、Citeseer 数据 |
| 3 | 中医选择题智能备考模型训练与微调 | 完整运行代码 `src/`、LoRA 微调脚本、方法说明 |

## 关于大体积数据文件

GitHub 对单个文件有 **100 MB** 的硬限制，超出会被服务器直接拒绝。因此下面这个文件没有进入 git 历史：

```
1_CNN摩托车图片检索实验/category-recognition-cnn-2017a-data-only/
  practical-category-recognition-cnn-2017a/data/cnn/imagenet-vgg-m-128.mat   (316.7 MB)
```

请到本仓库的 **Releases** 页面下载 `imagenet-vgg-m-128.mat`，放回上面这个路径即可正常运行作业一。
同一次 Release 里也附带了完整的原始压缩包 `机器学习大作业三选一.zip`（789 MB），可用于一次性获取全部材料。

## 快速开始

```bash
git clone git@github.com:KeviN1341/<repo>.git
cd <repo>
```

- 作业二：`pip install -r 2_GNN_Homework/GNN_Homework/requirements.txt`
- 作业三：`pip install -r 3_中医选择题智能备考模型训练与微调/requirements.txt`
