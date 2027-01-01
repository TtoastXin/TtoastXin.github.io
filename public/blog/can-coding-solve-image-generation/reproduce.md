# Can Coding Solve Image Generation? · 实验复现

下面的命令从解压后的 `reproduce/` 目录执行。先选要复现的部分。核对已存拼图和开发记录无需下载训练集和参数。另做的外部评测见第 7 节。重跑 HL 时请把解法留在开发者的工作目录之外。

Run the commands below from the extracted `reproduce/` directory. The first check needs no fitted parameters or training images. Section 7 covers the separate external evaluation. Keep this archive outside the developer’s workspace for an independent HL run.

## 1. 核对文章数字 · Check the article

Python 3.11+。复核环境为 Apple Silicon、macOS 27.0.1、Python 3.13.12、NumPy 2.4.3、Pillow 12.2.0、SciPy 1.17.1、scikit-image 0.26.0。`requirements.txt` 记录了这台机器的版本。轻量核对只需 NumPy 和 Pillow。

The version pins describe the review machine. You can run the short check with just NumPy and Pillow. Use a fresh virtual environment if needed.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy Pillow
python verify.py
python verify_history.py
python external/verify_table.py
```

| 核对项目 / Check | 应复现的结果 / Expected result |
|---|---|
| 首版与末版拼图 / Raw RGB digests | 384 / 384 |
| 中间版本图格 / Archive RGB digests | 184 / 184 |
| Astra 存档图与来源表 / Archived results and source records | 36 / 36 |
| 同一 Flickr 账号至少两块、三块 / Shared Flickr account, at least two patches and all three | 7 of 64, 1 of 64 |
| Gemini 接合处 RMSE / Shared, mean, permuted | 11.68 / 40.22 / 58.69 |
| Astra 局部第一名 / Top, eyes, mouth, all three | 204 / 170 / 157 / 94 of 256 |
| 整图最近邻 / Median RGB RMSE, Gemini, Astra, real | 44.07 / 43.95 / 47.85 |
| Claude 每图调用次数 / Denoiser calls | 1,310 |
| Claude 网格检验 / AUC, original and shifted | 0.999579 / 0.000503 |

`verify.py` 对六张无损拼图中的 RGB 数组做 SHA-256 校验并重算对比度、相邻亮度差与网格比值。交界误差从逐图 MSE 重算。检索命中数由 `records/nearest.csv` 的排名和 `records/astra-draws.csv` 的来源重新比对。Claude 的 AUC 使用原实验另存的 64 张图，种子 100000–100063，对照 FFHQ 55064–59999 的 4,936 个统计值。打乱或挪动的是测量起点，原图像素不变。`grid_check.py` 对每条跨格差分，用两侧格内差分均值作参照。

The verifier measures the generated images in the lossless grids and uses per-image records for the overlap and retrieval tests. The AUC uses the archived Claude batch, seeds 100000–100063, and the 4,936 reference scores for FFHQ 55064–59999. The shifted test changes the origin of the measurement without editing pixels. The two flanking within-cell differences serve as the reference for each cross-cell step. The quick check verifies recorded results. The following sections let you regenerate evidence.

`verify_history.py` 用 [history.csv](history.csv) 逐格核对 10 张图中来自 28 份开发存档的 184 格。清单的 `resolution` 是原始生成边长。Claude 的 8 和 16 像素预览在原存档中已按 96 像素显示，校验的是存档实际像素。首末版六批新样本另算。脚本还交叉核对 [Astra 中间版本](history-astra.csv)、[四种搭配](choices.csv)和[补充来源](credits-extra.csv)。紫帽子例子用 [credits.html](credits.html) 的原始 Flickr 照片链接提取账号字段，无需联网。这个计数只涉及账号。

The archive check compares decoded RGB bytes with [history.csv](history.csv). The 8 and 16 pixel Claude previews were already shown at 96 pixels per tile in the saved sheets. The check uses those displayed pixels. The three IDs for each of Astra’s 36 historical examples are checked against the saved source records. The purple hat example counts shared Flickr accounts from the local credits, without making any claims about identity. These checks use the saved evidence. They do not refit intermediate versions or repeat the source search.

如果另有三份原始实验目录，可以再核对 28 张完整拼图的 SHA-256 和逐格裁切。可选命令如下。完整存档不随包分发。

With the three original experiment directories you can optionally verify all 28 full PNG hashes and the corresponding crops. The full sheets are separate from this kit.

```sh
python verify_history.py /path/to/Gemini /path/to/Astra /path/to/Claude
```

## 2. 数据 · Prepare FFHQ

从 [NVIDIA FFHQ 官方说明](https://github.com/NVlabs/ffhq-dataset#download) 获取 `thumbnails128x128`。官方仓库中可用 `python download_ffhq.py --thumbs`。只需编号 00000–59999，允许官方按千张分目录的结构，也可用已有的平铺目录。请使用原始 PNG，别从高分辨率版本自行缩放。准备脚本只建立符号链接，原始数据保持不动。换数据时用新的解压目录。

Use NVIDIA’s official PNG thumbnails, not locally resized versions of the high-resolution images. Both nested and flat folders work. The script creates symlinks for IDs 00000 through 59999, never writing to the source. It checks SHA-256 of the concatenation of the 60,000 binary file digests in numeric order. Use a fresh extraction for a different dataset. Replace the example path below.

```sh
python run.py prepare /path/to/thumbnails128x128 --verify
python verify.py data/train
```

第二条还会重算 FFHQ 55000–59999 的全部网格统计和首批真图的对比度。  
The second command additionally checks the real-photo measurements against the actual PNGs.

## 3. 从原图拟合 · Refit from the photographs

先完成第 2 节。以下三条 `fit` 命令相互独立，只运行需要的那一条。用包内原始代码的独立副本在 `scratch/` 中拟合。交付目录写入 `models/`，不会覆盖已有运行。不要同时启动三组拟合。

Run only the fit commands you need, one at a time. Fitting works on private copies of the supplied source in `scratch/`. The wrapper refuses to overwrite an existing workspace or model directory. Leave space for caches and a second copy of the fitted files.

```sh
python -m pip install scipy scikit-image
python run.py fit gemini
python run.py fit astra
python run.py fit claude
```

| 程序 / Program | 实际入口 / Entrypoint | 环境和开销 / Notes |
|---|---|---|
| Gemini | `src/cache_data.py` → `src/fit_v1_pca.py` → `src/fit_final.py` | NumPy, SciPy, Pillow, scikit-image. Final fit including registration estimated at 395 s on the original Mac. |
| Astra | `lab/fit.py first`, `lab/fit.py final` | C++17 compiler and WebP support in Pillow. Original developer reported a 152 s refit of the final model. |
| Claude | `zsh fit/reproduce.sh` | Apple Silicon macOS, Accelerate, Clang and zsh. Original stages took about 75 min combined. Around 20 GB temporary storage, plus outputs. Large matrix factorizations at 16 px. |

时间是原始开发记录，不是运行承诺。本文没有重新拟合三个末版。拟合代码已做编译和导入检查。原始实验日志在 `records/*-log.md`，其中本机目录已去除，部分不在包内的历史附件链接已改成文字。原日志包含开发者当时的判断，例如 Gemini 日志记载的是聚类初值，最终原型数以 `gemini_arrays.csv` 为准。

These timings come from the original developers. We tested the fit entrypoints for compilation and imports without a fresh end-to-end refit. The original logs in `records/*-log.md` have local paths removed and unavailable attachment links converted to text. They record the developers’ own interpretations and can disagree with the actual parameters.

## 4. 已有参数时直接生成 · Sample with fitted files

第 3 节完成后，或已有单独的本地参数包时，可以跳过拟合直接运行。若有 `gemini-models-local.zip`，在 `reproduce/` 内解压到空的 `models/gemini/` 路径。压缩包本身包含 `models/` 层级。其余两份同理。原始参数包未包含在主复现包里。

After fitting, or if you already have a separate local bundle, expect `models/gemini/final/generate.py` and its parameters side by side. For an original local bundle use e.g. `unzip -n /path/to/gemini-models-local.zip` inside `reproduce/`, with no existing `models/gemini/`. The main kit omits all fitted model files. Astra stores recoverable pieces of original photographs.

```sh
python -m pip install scipy
python run.py check gemini
python run.py sample gemini --version first --count 64
python run.py sample gemini --version final --count 64
```

把 `gemini` 换成 `astra` 或 `claude`。默认起点 `1732050807`。`check` 比较原始交付物的文件摘要。跨平台重拟合有差异时可以跳过这条，`sample` 仍然会报告匹配的图像数。再次生成请指定新的 `--out` 目录。运行时 Gemini 和 Astra 使用 NumPy、SciPy 和 Pillow，Claude 只需 NumPy 和标准库。直接调用任一独立提交物的接口如下。

Substitute `astra` or `claude` as appropriate. `check` compares original file digests. A different BLAS or a refit may change bytes. In that case run `sample` independently to report the number of matching RGB images. Use `--out` for a fresh output directory when repeating. Only the standalone generation programs have the original single-seed interface. For example, from `models/gemini/final/` run

```sh
python generate.py --seed 1732050807 --count 64 --out output
```

## 5. 重做消融和来源追踪 · Repeat the probes

需要相应的末版参数。前三类诊断都能脱离训练集运行。准备好 FFHQ 后，Claude 还会自动以真实的 64 像素缩略图为输入复核末级校正。`--out` 仅写入新目录。

These probes need the corresponding fitted final models. The first three work without FFHQ. With FFHQ present, the Claude probe also repeats the last-stage test with real 64-pixel parent images. Use a new directory for each `--out`.

```sh
python review.py gemini --out probe-gemini
python review.py astra --out probe-astra64
python review.py astra --count 1000
python review.py claude --out probe-claude
```

- **Gemini** 用连续 256 个种子，循环借用下一张图的场景向量。输出接合处误差、融合恒等式的误差和眼部反光触发次数。The hook observes the original final sampler. Only the counterfactual scene uses the next draw’s vector.
- **Astra** 复查概率表与两段连续种子。置换在整体镜像方向相同的样本内进行。使用 NumPy `default_rng(8155)`，先打乱眼周、再打乱下部。量亮度时分别取行 46–65、82–101，列 34–93。图示用 64 张，表格用 1,000 张。Slots in `records/permutation.csv` refer to the 64-image diagram. The 1,000-image correlations use a separate permutation. The real-photo control uses 1,000 FFHQ IDs after excluding the Astra donors.
- **Claude** 逐次统计去噪器调用，在最后一次能量校正前后截取八对图。The probe reports Haar amplitude percentiles and grid ratios before and after the final correction. `timings.csv` holds original timings. The runtime depends on processor and libraries.

有第 2 节数据和 Astra 参数后，`audit.py` 会把每个 WebP 局部逐像素对回原图。要重跑全文最近邻检索还需 Gemini 参数。下面两条按需选一个，后一条会重复前一条的检查。完整检索计算量大，第一次可把 `256` 改成 `3`。

With FFHQ and Astra, the first command verifies all 50,263 stored patches against the originals. The second includes that check, needs Gemini as well, and searches all 60,000 photographs in both orientations. Try `--queries 3` before the more expensive full search.

```sh
python audit.py
python audit.py --queries 256
```

`records/` 包含原始排名、逐种子记录、源图编号、数组清单和参数摘要。其中 `records/feature-distances.json` 的 `Astra_2` 行给出同一批 1,000 张图的两种特征距离。The `Astra_2` row in `records/feature-distances.json` contains both evaluators’ distances for the same 1,000 images.

FFHQ 及照片各自许可见 [NVIDIA](https://github.com/NVlabs/ffhq-dataset#licenses) 和包内 [credits.html](credits.html)。

## 6. 重新运行 HL · Run a fresh developer

给每次独立会话准备一份新的 `TASK.md` 和 `data/train/`，发送 `prompt.txt` 的内容。只提供这三样。`task-en.md` 是翻译。文章、日志和其他程序可以留到实验完成后再看。

Provide only the original `TASK.md` and `data/train/` in a clean folder and send the contents of `prompt.txt`. This reproduces the setup and prompt used in all three runs. The algorithm that emerges from a fresh HL run can differ.

## 7. 另做的外部评测 · External evaluation

三位开发者结束实验后，另外用公开的 Inception 权重计算 FID 和 KID。详见[分组、权重与重跑命令](external.html)和[逐批结果](scores.csv)。快速核对中的 `external/verify_table.py` 从包里保存的均值内积、协方差迹、特征值和核均值重算 18 行 FID、KID。它核验分数的计算，提取 Inception 特征需要另跑。重跑全部评测需要六套生成程序及参数、官方 FFHQ 缩略图和两份公开权重。只跑真图与 StyleGAN2 的简短命令也在说明里。

The separate evaluation ran after development. The [full procedure and shorter GAN-only comparison](external.html) and [per-batch CSV](scores.csv) are included. The quick check `external/verify_table.py` reconstructs 18 rows from saved mean inner products, covariance traces, spectra and kernel averages. It does not run Inception. A full rerun requires the six frozen generators with parameters, official FFHQ thumbnails and the two public checkpoints.
