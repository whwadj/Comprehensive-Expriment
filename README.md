# 复杂观测条件下的视觉信息获取、表征与关联

单人一周，5 个场景，500 张手机 RGB 图像，5 种方法，3 个任务。默认 37 小时，附 30 小时压缩版。先看 [15 页实施方案](output/pdf/综合实验实施方案.pdf)，现场用 [单页采集卡](output/pdf/单人采集卡.pdf)。[可编辑方案](综合实验实施方案.md) 含具体动作、公式、超参数、止损线和 12 页答辩大纲。

## 在这台电脑上开始

当前工作目录已建立试拍和正式照片目录。Windows PowerShell 在此处直接调用 `python run.py` 即可。入口会为子进程选择本机 E6 用过的 `D:\miniconda\envs\e1\python.exe`，并从项目内 `.runtime` 加载独立安装的 OpenCV 4.13 和 psutil 7.2.2。没有向 e1 环境安装或升级包。三套权重均已经在本机缓存，默认离线运行。请保持电脑插电。

1. **试拍**。选两处不同公共区域，每处拍 7 张，按 **两张不同站位的参考、正常、轻视角、重视角、暗光、左侧轻度遮挡** 顺序拍。原片放到 `datasets/pilot/inbox/S01` 和 `S02`，每个目录 7 张。不要混入正式照片。
2. **建清单**。执行下方第一条，查看 `datasets/pilot/qc/` 的分组缩略图、`qc_pairs.csv` 和终端的灰度比。核对类别边界和站位，再跑第二条。两景各只有两张参考，R@5、R@10 留空。试拍只排查流程。
3. **正式采集**。每景 G30 → N20 → V20 → L10 → A20，放到 `datasets/main/inbox/S01` 至 `S05`。每个类别都按 01 到 05 走完五个目标后再换类别。[原片目录说明](datasets/README.md)。
4. **正式评估**。先运行第三条，按方案第 4 节核查原片和近重复，确认清单后运行第四条。不要在导入照片之前一次粘贴四条命令。

```powershell
python run.py pilot index
python run.py pilot run
python run.py main index
python run.py main run
```

**A 类按目标拍摄**。每个目标按 N 的左胸、左眼、右胸、右眼依次拍 **轻、重、重、轻**，遮挡物从画面左、右、左、右侧伸入。A1 轻度约占整幅画面的 10%–15%，A2 重度约占 25%–35%，每景各 10 张。先对背景锁焦锁曝光，再伸入笔记本或文件夹。程序按顺序赋标签，导入后对照缩略图检查面积和方向。

主线完成后打开 `results/main/report_draft.md`，它会从 [18 页报告底稿](report.md) 自动填入四张主表并链接七幅图。**先在同目录另存为 report_final.md 再编辑**。重跑会覆盖自动草稿、同名图和表，保留追加式命令日志。正文中【】是需要结合实拍证据完成的判断。模板只是写作框架，未采集前没有正式结果。

## 命令选择

| 目的 | 运行方式 |
|---|---|
| 新建空目录，重复执行保留现有文件 | `python run.py pilot init` 和 `python run.py main init` |
| 每景已按五种条件分目录 | `python run.py main init --raw` 后放图，再运行 `python run.py main index --raw` |
| 缺 EXIF 且确认原文件名连续可靠 | `python run.py main index --allow-filename`，受影响目录整体按自然文件名排序 |
| 改统计或图表后重算 B/C，复用 A 与特征 | `python run.py main refresh`。重新评估本身约秒级，另有导出高分辨率图的时间 |
| 第 5 天可选，增加 DINOv2 patch 均值和两张辅助图 | `python run.py main extra`，读取正式缓存，另写 `results/main_extra` |
| 复现实拍遮挡对照 | 主线和 extra 完成后运行 `python run.py main occlusion`，结果见 [遮挡实验说明](results/main_occlusion/README.md) |
| 照片较大，需把数据和缓存放 D 盘 | 从 init 开始每条命令加相同的 `--root D:\IndoorStudy\main`，试拍另用 `--root D:\IndoorStudy\pilot` |
| 换机后确实缺预训练权重 | 在 run 步骤加 `--online`，只用于获取公开权重，图片仍在本地推理 |

重拍、换图、改协议或改提取代码后重新执行 index 和 run。若做第二套方案，请用不同的 `--root` 和 `--out` 隔离原图、缓存和结果。主线 run 和 refresh 使用同一结果目录。extra 应另用目录。所有命令默认从项目根目录解析相对路径。

## 文件结构

```text
configs/capture.json       正式与试拍配额、每组张数和遮挡顺序
datasets/{pilot,main}/
  inbox/S01/…              默认每景一目录，保留原始 JPEG
  metadata.csv             EXIF、位置组、条件、SHA-256、划分
  qc_pairs.csv, qc/        跨集疑似近重复对和分景缩略图
  cache/                   五份特征 NPZ、JSON、两份局部分数矩阵
models/README.md           权重版本、调用与缓存说明
scripts/metadata.py        切批、标签、质量检查
scripts/extract.py         统一缩放、五法特征与资源计时
scripts/geometry.py        A 实拍一致性和合成真值，出两图
scripts/evaluate.py        B/C 局部匹配或深度相似度，导出逐图表
scripts/plots.py           主线五张 B/C 图，附加两张 DINOv2 图
utils/contact.py           生成质检缩略图和 L/N 灰度比
utils/summary.py           配对差值、场景统计、自动填报告主表
results/{pilot,main}/      表、图、运行命令和环境
output/pdf/                实施手册与采集卡
run.py                     统一入口
README.md, requirements.txt, report.md
```

## 如何复核结果

- A 看 `A_pairs.csv` 与 `A_summary.csv`。正常主线 1,350 条种子记录，包含每方法 150 个实拍对和 75 个合成对。实拍不报告真值角点误差。无解不得删除，成功率分母包含全部图像对。
- B 看 `B_queries.csv` 和 `B_summary.csv`。每方法 350 个查询，每次 30 个同景正例。每张查询保存 AP、Top-10 ID、是否全分并列。比较跨方法的任务指标，不比较异构距离。
- C 看 `C_queries.csv` 和 `C_summary.csv`。同景参考 30 张，校准只用 G，同场景跨组留出。每方法 100 张 N、50 张 A1、50 张 A2。两档合并为阳性，按场景算 AUROC 和 F1，再等权平均。报告第 12 页另列同一阈值下两档的检出率和正常误报率。
- `scene_stats.csv` 将条件差值按同景同组同序号配对，列出五景分数、分景样本标准差与下降景数。原始值均为 0–1 小数，配对差值乘 100 后单位是百分点。两档遮挡对应 `C_occlusion_light` 和 `C_occlusion_heavy` 的 TPR，正常误报对应 `C_normal` 的 FPR。不同种子波动单列于 A 表。
- `BC_timing.csv` 记录单次真实打分时间。bench_reused=1 表示沿用首轮局部测速。需要重新测速时，使用下方的单脚本调用例。每个方法提取用时、显存和权重摘要见 `datasets/main/cache/*.json`。环境和命令见 `environment.txt`、`commands.jsonl`。实测范围见 [本机工程验证](results/工程验证.md)。

### 单脚本调试

```powershell
$env:PYTHONPATH = (Resolve-Path .runtime).Path
$py = 'D:\miniconda\envs\e1\python.exe'
& $py scripts/evaluate.py --root datasets/main --out results/benchcheck --benchmark
& $py scripts/plots.py --root datasets/main --out results/benchcheck
```

调试时可向 extract.py 或 evaluate.py 传 `--methods orb sift` 只跑局部。evaluate.py 每次会重写其目录内的 B/C 表，正式汇总请同时传全五法，或直接用 run.py。只在局部测速时让 OpenCV 单线程，首轮并行 6 个查询。提点时 OpenCV 采用 4 线程。

## 换电脑或解压轻量包后

压缩包不分发大模型、照片、临时测试数据或平台专用依赖。优先复用原 e1 环境，在项目根目录执行以下两行即可恢复本机的独立依赖目录。

```powershell
& 'D:\miniconda\envs\e1\python.exe' -m pip install --target .runtime --no-deps opencv-python==4.13.0.92 psutil==7.2.2
python run.py pilot init
```

全新机器建议单独建 Python 3.12 环境，先按 [PyTorch 安装页](https://pytorch.org/get-started/locally/) 安装与显卡驱动兼容的 torch 和 torchvision，再参考 requirements.txt 安装同版本依赖。本机实测版本为 torch 2.14.1+cu126 和 torchvision 0.29.1+cu126。若选用其他构建，保留实际环境快照，先做试拍测试。`$env:EXPERIMENT_PYTHON = '完整的 Python 解释器路径'` 可显式覆盖本机选择。权重缺失的机器需要预先下载或在首次 run 时加 --online。

**数据管理**　勿将原片、完整 EXIF、模型缓存或含个人信息的环境路径上传公共仓库。仅发布授权且脱敏的结果图。手机、电脑双份保留至验收。
