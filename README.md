# 机器学习大作业（三选一）

本仓库包含课程「机器学习」期末大作业的三个选题材料与起始代码。

## 选题

| 编号 | 题目 | 内容 |
| --- | --- | --- |
| 1 | CNN 摩托车图片检索实验 | VGG-M 128 维特征（`data/*.mat`）、类别列表、作业说明 |
| 2 | GNN Homework | 图神经网络作业说明、`starter_code/`、Citeseer 数据 |
| 3 | 中医选择题智能备考模型训练与微调 | 完整运行代码 `src/`、LoRA 微调脚本、方法说明 |

## 关于大体积数据文件

GitHub 对单个文件有 **100 MB** 的硬限制，超出会被服务器直接拒绝。因此下面这个文件不在 git 历史里：

```
1_CNN摩托车图片检索实验/category-recognition-cnn-2017a-data-only/
  practical-category-recognition-cnn-2017a/data/cnn/imagenet-vgg-m-128.mat   (316.7 MB)
```

它和原始压缩包一起放在 Release 里，并且**按 40 MB 切成了分片**（上传链路撑不住单个大文件的长连接）：

| 内容 | 分片 |
| --- | --- |
| `imagenet-vgg-m-128.mat`（316.7 MB） | `imagenet-vgg-m-128.mat.part01` … `part08` |
| 原始完整压缩包 `ml-homework-three-full-package.zip`（789 MB） | `ml-homework-three-full-package.zip.part01` … `part20` |

全部在 **[Releases → v1.0-assets](https://github.com/KeviN1341/ml-homework-three/releases/tag/v1.0-assets)**。

### 还原方法

Windows（PowerShell），把同一组 `partNN` 下载到同一个目录后：

```powershell
.\tools\reassemble.ps1 -Stem imagenet-vgg-m-128.mat -PartDir . -OutDir .
```

Linux / macOS：

```bash
cat imagenet-vgg-m-128.mat.part* > imagenet-vgg-m-128.mat
```

还原出的 `imagenet-vgg-m-128.mat` 放回上面那个 `data/cnn/` 路径，作业一即可正常运行。

## 快速开始

```bash
git clone git@github.com:KeviN1341/<repo>.git
cd <repo>
```

- 作业二：`pip install -r 2_GNN_Homework/GNN_Homework/requirements.txt`
- 作业三：`pip install -r 3_中医选择题智能备考模型训练与微调/requirements.txt`
