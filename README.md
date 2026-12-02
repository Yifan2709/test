# 态分辨成像与不规则扫描离线分析

本仓库保留原有三张图像的识别流程，并增加适用于约 400 组、8 个非等步长参数的离线描述工具。新的分析直接读取已有汇总，不需要重新处理 TIFF。默认只汇总实测分布、重复性和采样结构，不训练预测模型；自动生成简短、仅含聚合统计的文字，便于与 Monte Carlo 的同类统计比较。

**数据、模型和报告全部留在运行机器上。没有上传、联网 API、遥测或自动安装依赖。** 从 GitHub 下载代码即可，服务器不需要向 GitHub 上传任何内容。

## 快速使用

已有仓库的服务器：

```bash
git pull --ff-only origin main
bash run_analysis.sh --check-deps
bash run_analysis.sh \
  --summary /path/to/scan_summary.csv \
  --output-dir /path/to/new_analysis_result
```

第一次下载：`git clone https://github.com/Yifan2709/test.git`，然后进入 `test`。

完成后本地打开 `new_analysis_result/report.html`，或直接阅读 `new_analysis_result/data_description.txt`。文字简述只包含有效组数、评分分布、重复实验波动和采样相关等聚合统计，不含数据路径、逐组参数组合或逐组评分。图已内嵌，可直接离线查看；详细数表与独立 PNG 在同一结果目录。输出目录必须为空，避免覆盖旧结果。不指定 `--output-dir` 时自动建立 `offline_results/时间戳`。

如确需旧版预测模型、参数重要性和模型响应，显式加入 `--enable-models`。默认模式不会调用模型训练，也不会生成预测、重要性和模型切片文件。

小规模 TIFF 扫描验证：先在 `run.sh` 顶部填写真实数据根目录和 Python 路径，再运行 `bash run_small_scan.sh`。它只取发现的前 2 组数据，使用 2 个并行任务，结果写入独立的 `output_smoke_test`，不影响正式 `output`。可通过 `SMALL_SCAN_COUNT=3 bash run_small_scan.sh` 临时改为 3 组。首次处理后在每组结果目录保存 `analysis_data.npz`，相同配置的后续运行自动读取缓存；`bash run_small_scan.sh --analysis-only` 可强制只读缓存。完整扫描仍使用 `bash run.sh`，不带数量限制时行为不变。每组数据的参考图目录默认与数据目录相同。

独立六参数扫描：`analysis_config_6.json` 默认保留原配置的前六个参数，即不包含两个补偿场。若实际省略的是其他参数，按目录数值顺序修改该文件的 `parameters`。在新克隆目录中配置 `run.sh` 的数据根目录后，运行 `bash run_6param.sh`，结果写入 `output_6param`；先验证两组可运行 `bash run_6param.sh --max-datasets 2 --workers 2 --output-dir output_6param_smoke`。默认 `analysis_config.json` 和 `bash run.sh` 的八参数流程不变。六参数结果的离线分析需同时传入 `--config analysis_config_6.json`。

多个批次可以一起输入：

```bash
bash run_analysis.sh \
  --summary /data/day1/scan_summary.csv /data/day2/scan_summary.csv \
  --metadata /data/metadata.local.csv \
  --config analysis_config.local.json \
  --output-dir /data/reports/analysis_01
```

也可使用 `--results-root /data/existing_results`，递归读取各组 `scores.json`。汇总与 JSON 同时输入时，同一个采集来源只计一次；同一设置的不同采集保留。如果汇总记录了可访问的 `scores_path`，会读取并核对 JSON。不要将真实数据或本地报告加入 git。

## 输入与评分含义

参数列沿用现有扫描脚本：

| 列名 | 含义 |
| --- | --- |
| `frequency` | 探测频率控制量 |
| `power` | 探测功率控制量 |
| `strobe_frequency` | 频闪频率 |
| `probe_duty_cycle` | 探测光占空比 |
| `pulse_count` | 脉冲数 |
| `trap_strength` | 光阱强度控制量 |
| `horizontal_compensation_field` | 水平补偿场控制量 |
| `vertical_compensation_field` | 垂直补偿场控制量 |

不要求固定步长或矩形网格。脚本不会把控制电压自动解释成磁场，也不会从目录数字猜测 MHz、百分数或实际失谐。请统一单位，并在配置中记录含义。所有分析参数集中在 `analysis_config.json`；没有代入历史物理算例的常数。

| 评分 | 现有识别流程中的定义 |
| --- | --- |
| `S_total` | 第三张仍有原子 / 第一张筛选原子，即 `1-loss_rate` |
| `S_good` | 第二张判亮且第三张仍有原子 / 第一张筛选原子 |
| `S_purity` | 幸存者中第二张判亮的比例 |
| `S_fisher` | 双高斯拟合分离度，**不是判别保真度** |

`S_good = S_total × S_purity`；三者不能当作独立物理证据。现有 `depump_rate` 是暗样且留阱事件除以初始计数，**不是**除以幸存者计数。亮暗分类也不直接测量最后时刻的 F=1/F=2；不要把 `S_good` 直接标成末态 F=2 幸存率。

脚本检查缺失、重复来源、失败记录、非法计数、评分范围和计数/比率一致性。缺失评分不填零，零幸存者的条件比例保持缺失。排除原因写入 `data_audit.json`。

## 批次、重复和时序变化

新的 `scan_state_resolved.py` 默认保留所有独立采集目录，包括同参数的 `__1`、`__2` 等重复。结果按父目录标识和完整采集目录名分别保存，避免相同设置互相覆盖。原有图像阈值和分类算法不改动。

```bash
python scan_state_resolved.py \
  --scan-root /data/one_experimental_batch \
  --output-dir /data/image_results/batch_A \
  --batch-id batch_A \
  --timing-version timing_v1 \
  --calibration-version calibration_v1
```

这些标签应记录真实实验条件，不能把“今天执行分析”当成“今天采集”。一次扫描调用的标签适用于该调用全部记录；不同批次请分别调用。显式 `--legacy-deduplicate` 可恢复旧的同设置去重行为，但规律诊断不推荐使用。旧程序已经覆盖的重复结果无法由汇总自动恢复，需要从仍保存的采集目录重新提取。

旧汇总可用本地元数据补充：

```csv
dataset_dir,batch_id,timing_version,calibration_version
/data/acquisition_A,batch_A,timing_v1,calibration_v1
/data/acquisition_B,batch_B,timing_v2,calibration_v1
```

`dataset_dir` 对应汇总中的采集路径；相对路径以 CSV 所在目录为基准。当前验证与局部匹配按 `batch_id` 分组，时序和标定版本保留供追溯，不会自动成为模型输入。请让 `batch_id` 区分采集批次及其中的时序/标定变化；同一独立采集批次内的子标签也不能当成彼此独立的重复验证。信息缺失会明确提示，不能据此声称已排除漂移。

## 分析会做什么

默认纯描述模式：

1. **生成简短文字**：以均值、标准差、中位数、四分位区间和偏态描述各评分分布；这些统计量用于与 Monte Carlo 输出进行同类比较。
2. **描述重复性**：汇总同参数设置的组内标准差，只报告中位数和最大值，不列出具体实验组。
3. **检查采样设计**：参数分布、固定参数、共同变化、重复与批次覆盖。文字只写最强参数采样相关，详细覆盖表保留在本地报告中。
4. **寻找局部实测对照**：其他参数足够接近、且批次兼容时，比较某个参数变化与评分变化。没有可比记录就报告证据不足。

观测关联不能单独证明进动、加热或 depump 的因果机制。重复实验不是额外几何覆盖。匹配对的 bootstrap 区间仅表示重采样敏感性，不是排除混杂后的物理置信区间。

使用 `--enable-models` 时才会额外训练均值基准、带二次项的 Ridge 和随机森林，执行分组留出验证，并生成参数重要性、一维模型响应、二维模型切片和复测候选。这些是可选探索功能，不是默认分析目的。

## 本地输出

| 文件 | 用途 |
| --- | --- |
| `data_description.txt` | 简短、仅含聚合统计的实测分布文字，不含逐组原始记录 |
| `report.html`、`figures/` | 离线阅读与独立结果图，开头包含同一份文字简述 |
| `data_audit.json`、`analysis_rows.csv` | 输入审计与保留记录，含详细数据，仅供本地使用 |
| `matched_pairs.csv`、`repeats.csv`、`batches.csv` | 实际局部对照、重复与批次统计 |
| `config_used.json`、`run_manifest.json` | 本次配置、软件版本、分析模式和输入指纹 |
| `validation.csv`、`predictions.csv`、`importance.csv` | 可选模型的验证、预测与重要性；仅 `--enable-models` 输出 |
| `effects.csv`、`pair_slices.csv`、`suggestions.csv` | 可选模型响应、切片与复测候选；仅 `--enable-models` 输出 |
| `fitted_models.joblib` | 可选的本机拟合模型；仅 `--enable-models` 且存在有效模型时输出 |

报告为中文；图内使用英文列名，避免离线服务器缺少中文字体时丢字。

## 配置、依赖与软件自检

```bash
cp analysis_config.json analysis_config.local.json
```

在本地副本里改验证折数、模型复杂度、距离限制、支持阈值和单位，运行时传 `--config`。本地配置已在 `.gitignore` 中。原始图像识别阈值沿用已有实现，新的统计配置不会改变它们。

分析需要 Python 3.10+。默认描述模式需要 `numpy`、`scipy` 和 `matplotlib`；`--enable-models` 另外需要 `scikit-learn` 和 `joblib`，完整列表见 `requirements-offline.txt`。`--check-deps` 只检查当前模式所需的本机环境；缺包时请使用实验室已有环境或准备离线安装包，程序不会运行 pip 或访问网络。

以下仅生成**完全人工、无量纲的软件测试数据**，不代表实验或 Monte Carlo 物理仿真：

```bash
python examples/generate_synthetic_scan.py \
  --output-dir synthetic_validation/signal --rows 400 --scenario signal
bash run_analysis.sh \
  --summary synthetic_validation/signal/scan_summary.csv \
  --output-dir synthetic_validation/signal_report
python -m unittest discover -s tests -v
```

生成器还支持 `--scenario noise` 和 `--scenario confounded`，检查纯噪声以及参数完全联动时的行为。人工数据和测试报告目录已排除在 git 之外。
