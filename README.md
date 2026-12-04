# 态分辨成像与不规则扫描离线分析

本仓库保留原有三张图像的识别流程，并增加适用于约 400 组、8 个非等步长参数的离线分析工具。新的分析直接读取已有汇总，不需要重新处理 TIFF。默认将完整报告自动压缩成自包含的中文摘要，说明实验与评分定义、模型可靠性、主要参数关联、响应幅度和耦合候选，便于辅助比较实验与 Monte Carlo。另可通过 `--descriptive-only` 只汇总实测分布而不训练模型。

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

完成后优先阅读 `new_analysis_result/analysis_summary.txt`，或本地打开 `new_analysis_result/report.html`。摘要先解释三张图像和各评分，再概括验证表现、主要参数关系、响应幅度与耦合候选；不含数据路径、逐组参数组合或逐组评分。`experiment_scores.html` 提供完整参数组合的存活率与 F=1/F=2 分离度排序表，点击任意列表头可切换升序和降序，并有单参数取值汇总。`data_description.txt` 另存仅含均值、标准差、中位数、四分位区间和重复波动的分布摘要。图已内嵌，可直接离线查看；详细数表与独立 PNG 在同一结果目录。输出目录必须为空，避免覆盖旧结果。不指定 `--output-dir` 时自动建立 `offline_results/时间戳`。

如只需要实测分布、不需要模型分析，加入 `--descriptive-only`。该模式不会调用模型训练，也不会生成预测、重要性、模型切片或 `analysis_summary.txt`。

## Filelist 多目录、多参数扫描与纯表格报告

复制 `Filelist.example.list` 为 `Filelist.list`，每行填写一个扫描根目录、目录名中的参数数量及顺序：

```text
/path/to/scan -param=5 -params='frequency,power,strobe_frequency,probe_duty_cycle,pulse_count'
```

支持不同行分别使用 5、6、8 或其他数量的参数，路径含空格时给路径加引号。存在 `Filelist.list` 时，`bash run.sh` 自动使用清单；每条记录的结果写入 `output/entry_001`、`entry_002` 等独立目录，最后只生成动态参数的可排序表格 `output/experiment_scores.html`，不运行机器学习。报告中的参数显示名以空格替代下划线。

在 `run.sh` 顶部的 `FIXED_PARAMS` 中设置全局固定条件，例如：

```bash
FIXED_PARAMS=("frequency=8.1")
```

若固定参数已列在该行的 `params` 中，只处理目录值相等的实验；若未列出，则作为固定元数据加入结果和表格。也可命令行重复传入 `--fixed-param frequency=8.1`。网页可输入存活率阈值，折叠低于阈值的记录并随时展开；CSV 不删除这些记录。已有清单输出可用 `python scan_filelist.py --output-dir output --report-only` 只重建表格。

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

默认完整分析：

1. **生成自包含摘要**：解释三张图像、各评分和参数单位，使文字可以独立阅读，不需要猜测 `S_total` 等指标含义。
2. **概括预测可靠性**：列出每个评分所选模型的 MSE、MAE 和相对均值基准的误差降低；没有可靠增益时不解释参数关系。
3. **概括参数关系**：每个评分最多列出三个主要参数，以 ΔMSE、归一化相对重要性和有支持区段的累计模型响应表示关系大小。
4. **概括耦合候选与限制**：列出主要非加性响应和参数采样相关，明确这些关联不是独立物理效应或因果证明。
5. **保留详细证据**：报告仍包含验证、局部实测对照、重复性、参数覆盖、响应和切片，供回查文字摘要。

`data_description.txt` 另以均值、标准差、中位数、四分位区间和偏态描述各评分分布，并汇总同参数设置的组内标准差。观测关联不能单独证明进动、加热或 depump 的因果机制。匹配对的 bootstrap 区间仅表示重采样敏感性，不是排除混杂后的物理置信区间。

使用 `--descriptive-only` 时只执行实测分布、重复性、采样结构和局部实测对照，不训练模型。

## 本地输出

| 文件 | 用途 |
| --- | --- |
| `analysis_summary.txt` | 默认完整分析的自包含中文摘要：指标定义、验证、主要参数关系、响应幅度和耦合候选 |
| `experiment_scores.html` | 动态参数数量的可排序表格；默认按存活率降序，所有列支持升降序，支持按存活率折叠记录 |
| `experiment_scores.csv`、`parameter_score_summary.csv` | 排序表和单参数汇总对应的本地数表，不含数据路径 |
| `data_description.txt` | 简短、仅含聚合统计的实测分布文字，不含逐组原始记录 |
| `report.html`、`figures/` | 离线阅读与独立结果图，开头包含完整分析摘要 |
| `data_audit.json`、`analysis_rows.csv` | 输入审计与保留记录，含详细数据，仅供本地使用 |
| `matched_pairs.csv`、`repeats.csv`、`batches.csv` | 实际局部对照、重复与批次统计 |
| `config_used.json`、`run_manifest.json` | 本次配置、软件版本、分析模式和输入指纹 |
| `validation.csv`、`predictions.csv`、`importance.csv` | 默认完整分析的验证、预测与重要性；`--descriptive-only` 不输出 |
| `effects.csv`、`pair_slices.csv`、`suggestions.csv` | 默认完整分析的模型响应、切片与复测候选；`--descriptive-only` 不输出 |
| `fitted_models.joblib` | 本机拟合模型；默认模式存在有效模型时输出 |

报告为中文；图内使用英文列名，避免离线服务器缺少中文字体时丢字。

## 配置、依赖与软件自检

```bash
cp analysis_config.json analysis_config.local.json
```

在本地副本里改验证折数、模型复杂度、距离限制、支持阈值和单位，运行时传 `--config`。本地配置已在 `.gitignore` 中。原始图像识别阈值沿用已有实现，新的统计配置不会改变它们。

分析需要 Python 3.10+，完整列表见 `requirements-offline.txt`。默认完整分析需要 `numpy`、`scipy`、`matplotlib`、`scikit-learn` 和 `joblib`；`--descriptive-only` 只需要前三个。`--check-deps` 只检查当前模式所需的本机环境；缺包时请使用实验室已有环境或准备离线安装包，程序不会运行 pip 或访问网络。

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
