# FFHQ 128 × 128 · 外部评测与复现

[18 组原始结果 · Scores](scores.csv)

在解压后的 `reproduce/` 里运行 `python external/verify_table.py`，只需要 NumPy。脚本读取 `scores-stats.npz` 中的均值向量内积、协方差迹、特征值和核函数均值，重算 18 组分数。它可以核验从统计量到表格的计算。要从照片重新提取特征，见下方命令。

From `reproduce/`, run `python external/verify_table.py` with NumPy to check all 18 rows from saved mean inner products, covariance traces, eigenvalues and kernel averages. To reproduce the features from images, follow the full procedure below.

## 评测条件

三次开发结束后，我们保留了首版和停止时的版本，另行运行以下评测。Claude 的末版是中途叫停时的 Q4。附加的 PPCA、StyleGAN2 和 Inception 评测均在开发结束后进行。原程序和参数保留原样，分数没有反馈给开发者。

- **数据。** 三位开发者可见 FFHQ 00000–59999。参考集固定为 60000–64999。65000–69999 按编号连续分成五组各 1,000 张，每组单独对同一参考集打分，再取五个分数的算术平均。范围只描述这五组的波动。所有输入都是 128 × 128 的 RGB 字节。
- **两段种子。** 主表各程序从 1732050807 到 1732051806，逐张生成，共 1,000 张。看完主表后，我们用紧接着的 1732051807–1732052806 复查了两件事，Gemini 首末版的方向是否一致，以及 Astra 末版和 StyleGAN2 之间的差距。CSV 中这四行有 `-next` 后缀。几次比较共用参考集。Astra 在一个随机排列里依次选外框，连续输出之间有依赖。没有从这两批结果推算置信区间或显著性。
- **Astra 置换。** 保持外框、整图镜像、图块总数及每块的朝向和出现次数。分别在每个镜像组里，用 `default_rng(8155)` 对眼周和下部各做一次随机循环置换。再按原种子执行调色、形变、拼接和后处理。这一行使用上文光照实验的 1,000 张版本。
- **经典对照。** 按 [Tipping 和 Bishop，1999](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/bishop-ppca-jrss.pdf) 的最大似然解做近似 PPCA。沿用初版保存的 FP16 基底和近似特征值，重读原先的 12,000 张图估计均值和总方差。原程序用分母 n−1，计算 PPCA 时换成 n。取 d = 49,152，q = 256，`σ² = (tr(C) − Σ λₖ)/(d − q) = 435.5964`，求和范围为前 q 个方向。输出 `x = μ + Σ √(λₖ − σ²) vₖ zₖ + σ ε`。系数和像素噪声独立服从标准正态，最后舍入并裁到 0–255。这个对照还取消了系数限幅并重算了均值。它同时改变了几处设定，不能把分数差全部归给加噪。
- **GAN。** 取 [NVIDIA 源码中登记的 ffhq256](https://github.com/NVlabs/stylegan2-ada-pytorch/blob/d72cc7d041b42ec8e806021a205ed9349f87c6a4/train.py#L294) 的 `G_ema`。每张用 `np.random.RandomState(seed).randn(512)`，ψ = 1，噪声固定，FP32，关闭融合调制卷积。取 `uint8(clip(127.5 × output + 128, 0, 255))`，用 Pillow Lanczos 从 256 缩到 128。公开模型的训练集可能与留出的照片重叠。它提供外部参照，训练数据、分辨率和算力预算与三个程序不同。
- **特征与分数。** [pytorch-fid 0.3.0](https://github.com/mseitzer/pytorch-fid) 的 Inception v3 pool3，2,048 维。先除以 255，库内统一双线性缩放至 299 × 299，映射到 [−1, 1]。特征用 FP32 提取，统计用 FP64。[FID](https://arxiv.org/abs/1706.08500) 用两组样本均值和分母为组内样本数减一的协方差。CSV 的 `mean_term` 和 `cov_term` 是均值距离平方与协方差项，`trace` 是被测组特征协方差的迹。[KID](https://arxiv.org/abs/1801.01401) 取 `k(x,y) = (1 + xᵀy/2048)³`，计算两组各自组内去对角的均值之和，减去两倍跨组全部配对的均值，乘以 1,000。没有抽子集。`rgb_sha256` 是按顺序拼接 NHWC 原始 RGB 字节的 SHA-256，`reference_rgb_sha256` 对应共同参考集。
- **复核。** 设 Z 是被测组中心化后除以 √(n−1) 的特征矩阵，Σ 是参考协方差。`score.py` 对 `Z Σ Zᵀ` 做对称特征分解。`audit_scores.py` 独立计算两组中心化并缩放后的特征矩阵乘积的奇异值，并分块重算 KID。18 行结果的差均小于 0.00002。另取 24 张真图比较 CPU 与 Metal，Inception 特征相对均方根差约为 0.0000025。

## Evaluation protocol

The six submissions were frozen before the external evaluation. Claude Q4 was the version available when the run was stopped. No scores went back to the developers.

- **Data and batches.** FFHQ IDs 00000–59999 were available for development. IDs 60000–64999 are the fixed reference. IDs 65000–69999 form five disjoint consecutive batches of 1,000. The real-photo row averages five separate scores. The main table uses seeds 1732050807–1732051806 inclusive. After seeing it, we checked the Gemini first/last comparison and the Astra/StyleGAN2 gap with the next 1,000 seeds, 1732051807–1732052806. Those four rows end in `-next`. The batches share a reference. Astra walks a random permutation of frames, introducing dependence. The ranges are descriptive.
- **Astra shuffle.** Use `default_rng(8155)` to cycle the eye and lower patches separately in a random order within each whole-image flip group. All oriented patch counts, frames and downstream random draws stay fixed. These are the 1,000 shuffled samples from the lighting experiment.
- **PPCA.** We approximate the [1999 maximum-likelihood solution](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/bishop-ppca-jrss.pdf) with Gemini’s stored FP16 basis and the same 12,000 images. Recompute the mean and trace, convert eigenvalues from the n−1 convention to n, then estimate `σ² = (tr(C) − Σ λₖ)/(49152 − 256) = 435.5964` using the leading 256 eigenvalues in the sum. Sample `x = μ + Σ √(λₖ − σ²) vₖ zₖ + σ ε` with independent standard normals. Round and clip RGB at the end. The changes include rescaling, dropping coefficient clipping and recomputing the mean, so this is a model comparison with several changes at once.
- **StyleGAN2.** The [official ffhq256 entry](https://github.com/NVlabs/stylegan2-ada-pytorch/blob/d72cc7d041b42ec8e806021a205ed9349f87c6a4/train.py#L294) supplies `G_ema`. Use `np.random.RandomState(seed).randn(512)`, ψ = 1, constant noise, FP32 and unfused modulated convolutions. Convert with `uint8(clip(127.5 × output + 128, 0, 255))`, then resize from 256 to 128 with Pillow Lanczos. The pretrained network may have seen the reference images. Its training resolution, data and budget differ.
- **Metrics.** Feed all 128 × 128 RGB images divided by 255 through [pytorch-fid 0.3.0](https://github.com/mseitzer/pytorch-fid) with default bilinear resizing to 299 and scaling to [−1, 1]. Extract 2,048 pool3 features in FP32, then use FP64. FID uses sample covariances with Bessel’s correction. The CSV gives the squared mean distance, covariance term and test covariance trace. KID uses `(1 + xᵀy/2048)³`. Add the within-group means excluding diagonals and subtract twice the cross-group mean, using all pairs. Multiply by 1,000. Each digest covers the ordered raw RGB bytes in NHWC order.
- **Checks.** With centered test features scaled by 1/√(n−1) in Z and reference covariance Σ, `score.py` diagonalizes `Z Σ Zᵀ`. The optional audit uses singular values of the cross-product of the two centered and scaled feature matrices, plus a separate blockwise KID calculation. All 18 rows agreed within 0.00002. Inception features on 24 real photos differed by about 0.0000025 in relative RMS between CPU and Metal.

## 复现命令 · Reproduction

以下第 1 节的命令从解压后的 `reproduce/` 开始。要重跑所有程序，先按主说明准备 `../data/train/` 和 `../models/{gemini,astra,claude}/{first,final}/`。已有参数即可跳过拟合。复现包没有附带任何拟合参数、整批样本或外部网络。把下方路径改成包含全部 70,000 张官方缩略图的目录，或官方缩略图 ZIP。使用新的解压目录，脚本会写入 `inputs/`、`features/` 和 `results/`。

Start in a fresh `reproduce/`, then enter `external/` as shown. Prepare the six frozen model folders and data as in the main README, or use existing parameters. No trained weights, full evaluation batches or external networks are bundled. Supply the official [FFHQ thumbnails](https://github.com/NVlabs/ffhq-dataset#download) as a folder or ZIP. The first 60,000 are needed for fitting and PPCA. The last 10,000 are needed for the external test.

### 1. 原程序 · Frozen generators

使用主说明的 Python 环境。实际重跑使用 Apple Silicon、Python 3.13、NumPy 2.4.3、OpenBLAS 0.3.32、SciPy 1.17.1、Pillow 12.2.0。跨环境像素校验值可能改变。Claude Q4 抽查主批次偏移 0、1、2、64、432、999，原环境全部逐像素一致。改用同版本 NumPy 的 Accelerate 构建，每张图的 49,152 个通道值中有 0 到 4 个相差 1。

Use the main environment for this step. The replay used the OpenBLAS build of NumPy. Digests may vary with the numerical backend. In six Q4 spot checks the original environment reproduced all pixels. With an Accelerate build of the same NumPy version, 0 to 4 channel values per image differed by one level.

```sh
cd external
python external.py real /path/to/thumbnails128x128
python sample_hl.py --jobs 4
python sample_hl.py --next
python classical.py ../models/gemini/first/params.npz ../data/train
python pc.py ../models/gemini/first/params.npz results/pca.png
```

### 2. 公开权重 · Public checkpoints

下面的命令仍在 `reproduce/external/` 内执行。生成和评分用独立环境。两份权重在加载前按 `external.py` 中的 SHA-256 校验。仅加载可信来源的 pickle 文件。使用 [NVIDIA 官方代码](https://github.com/NVlabs/stylegan2-ada-pytorch)和它公布的权重，遵守原作者的使用条件。

Stay in `reproduce/external/`. Use a separate environment for the networks. Both weight hashes are checked before loading. Load pickles only from trusted sources. Consult NVIDIA’s repository for its terms.

```sh
python3.13 -m venv .net
source .net/bin/activate
python -m pip install numpy==2.4.3 scipy==1.17.1 Pillow==12.2.0 torch==2.10.0 torchvision==0.25.0 pytorch-fid==0.3.0 click requests setuptools
mkdir -p nv weights
curl -fL https://codeload.github.com/NVlabs/stylegan2-ada-pytorch/tar.gz/d72cc7d041b42ec8e806021a205ed9349f87c6a4 -o weights/nv-src.tar.gz
tar -xzf weights/nv-src.tar.gz --strip-components=1 -C nv
curl -fL https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/transfer-learning-source-nets/ffhq-res256-mirror-paper256-noaug.pkl -o weights/ffhq256.pkl
curl -fL https://github.com/mseitzer/pytorch-fid/releases/download/fid_weights/pt_inception-2015-12-05-6726825d.pth -o weights/pt_inception-2015-12-05-6726825d.pth
```

### 3. 生成与打分 · Generate and score

StyleGAN2 在 CPU 上运行。特征提取在 Apple Silicon 上用 `mps`，其他机器可以用 `cpu` 或可用的 `cuda`。下面是完整重跑命令。`audit_scores.py` 会再读所有 RGB 样本核对校验值。`illustrate.py` 拼出每组前六张。最后两条可选。

StyleGAN2 ran on CPU. For Inception replace `mps` with `cpu` or an available `cuda` device as needed. The last two commands check the new scores and make the two comparison sheets.

```sh
python external.py gan --batch 4 --threads 3
python external.py gan --batch 4 --threads 3 --repeat
python external.py features --device mps --batch 32 --threads 2
python score.py
python audit_scores.py
python illustrate.py
```

### 4. 只跑真图和 GAN · Short run

只想复查主表前两行时，第 1 节只需在 `external/` 内执行 `python external.py real /path/to/thumbnails128x128`。完成第 2 节，跳过第 3 节，运行下列命令。结果在 `results/partial.csv`。不需要三套程序的参数。

For the first two rows alone, run the `real` command from step 1 and complete step 2. Use the commands below in place of step 3. No heuristic model files are needed. Take the average of the five real scores in `results/partial.csv`.

```sh
python external.py gan --batch 4 --threads 3
python external.py features --device mps --batch 32 --threads 2 reference real1 real2 real3 real4 real5 stylegan2
python score.py real1 real2 real3 real4 real5 stylegan2
```

## 论文数值，评测设置不同

我先查了同样在 **FFHQ 128 × 128** 上评估的神经网络。以下是两篇论文的生成结果，FID 越低越好。

| 神经网络 | 论文里的设置 | FID ↓ |
|---|---|---:|
| MSG-GAN | A · 多尺度 | 6.34 |
| StyleGAN2 单分辨率基线 | A · Config E | 4.04 |
| Anycost GAN | A · 低分辨率组 | **3.26** |
| DDIM | B · 50 步 | 15.08 |
| DiffAE | B · 50 步 | 12.57 |
| EDDPM | B · 50 步 | **12.26** |

A 取自 [Lin 等，CVPR 2021，表 1](https://openaccess.thecvf.com/content/CVPR2021/papers/Lin_Anycost_GANs_for_Interactive_Image_Synthesis_and_Editing_CVPR_2021_paper.pdf#page=6) 的 128 列，报告 FID-70k。B 取自 [Liu 等，ICML 2024，表 7](https://raw.githubusercontent.com/mlresearch/v235/main/assets/liu24bh/liu24bh.pdf#page=21) 的 FFHQ 128、Generation FID、$T=50$ 列。只在各自论文的设置内比较。即使都叫 FID，[缩放图像的实现](https://openaccess.thecvf.com/content/CVPR2022/papers/Parmar_On_Aliased_Resizing_and_Surprising_Subtleties_in_GAN_Evaluation_CVPR_2022_paper.pdf)也会影响结果。

## Published results under separate protocols

I looked for neural networks evaluated on **FFHQ at 128 × 128**. Here are published generation results from two papers. Lower FID is better.

| Neural network | Setting in paper | FID ↓ |
|---|---|---:|
| MSG-GAN | A · Multiscale | 6.34 |
| StyleGAN2 single-resolution baseline | A · Config E | 4.04 |
| Anycost GAN | A · Low-res group | **3.26** |
| DDIM | B · 50 steps | 15.08 |
| DiffAE | B · 50 steps | 12.57 |
| EDDPM | B · 50 steps | **12.26** |

A is the 128 column of [Lin et al., CVPR 2021, Table 1](https://openaccess.thecvf.com/content/CVPR2021/papers/Lin_Anycost_GANs_for_Interactive_Image_Synthesis_and_Editing_CVPR_2021_paper.pdf#page=6), reporting FID-70k. B is the FFHQ 128 generation FID column at $T=50$ from [Liu et al., ICML 2024, Table 7](https://raw.githubusercontent.com/mlresearch/v235/main/assets/liu24bh/liu24bh.pdf#page=21). Compare rows within each paper’s protocol. Even the [implementation of image resizing](https://openaccess.thecvf.com/content/CVPR2022/papers/Parmar_On_Aliased_Resizing_and_Surprising_Subtleties_in_GAN_Evaluation_CVPR_2022_paper.pdf) can change FID.
