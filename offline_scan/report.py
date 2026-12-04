"""Offline figures and a self-contained report; no external assets or services."""
import base64
import html
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _heat_cell_style(value, minimum, maximum):
    fraction = 0.5 if maximum == minimum else (value - minimum) / (maximum - minimum)
    lightness = 96 - 58 * fraction
    text_color = '#ffffff' if fraction > 0.55 else '#243247'
    return (f'background-color:hsl(8,75%,{lightness:.1f}%);color:{text_color};'
            'font-weight:600;font-variant-numeric:tabular-nums;')


def _table(records, columns=None, limit=None, heat_columns=(), heat_group_columns=()):
    if not records:
        return '<p class="muted">没有满足条件的结果。</p>'
    columns = columns or list(records[0])
    selected = records if limit is None else records[:limit]
    heat_values = {}
    for record in records:
        group = tuple(record.get(column) for column in heat_group_columns)
        for column in heat_columns:
            value = record.get(column)
            if isinstance(value, (int, float)) and np.isfinite(value):
                heat_values.setdefault((group, column), []).append(value)
    heat_ranges = {key: (min(values), max(values)) for key, values in heat_values.items()}
    def fmt(value):
        if isinstance(value, float):
            return f'{value:.5g}' if np.isfinite(value) else '—'
        return str(value) if value is not None else '—'
    def cell(record, column):
        value = record.get(column)
        style = ''
        group = tuple(record.get(name) for name in heat_group_columns)
        key = (group, column)
        if key in heat_ranges and isinstance(value, (int, float)) and np.isfinite(value):
            style = f' style="{_heat_cell_style(value, *heat_ranges[key])}"'
        return f'<td{style}>{html.escape(fmt(value))}</td>'
    head = ''.join(f'<th>{html.escape(str(c))}</th>' for c in columns)
    body = ''.join('<tr>' + ''.join(cell(r, c) for c in columns) + '</tr>' for r in selected)
    note = f'<p>显示 {len(selected)} / {len(records)} 行；完整记录见 CSV。</p>' if len(selected) < len(records) else ''
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>{note}'


def _figure(fig, path, dpi):
    fig.savefig(path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)
    encoded = base64.b64encode(path.read_bytes()).decode('ascii')
    return f'<img alt="{html.escape(path.stem)}" src="data:image/png;base64,{encoded}">'


def make_report(rows, audit, models, diagnostics, config, output_dir, manifest,
                description='', include_models=True):
    out = Path(output_dir)
    figures = out / 'figures'
    figures.mkdir(exist_ok=True)
    dpi = config['plots']['dpi']
    params = [p['name'] for p in config['parameters']]
    X = np.array([[r[p] for p in params] for r in rows], dtype=float)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False})
    sections = []
    warnings = list(audit.get('warnings', [])) + models.get('warnings', []) + diagnostics.get('warnings', [])
    sections.append('<h2>本次分析概况</h2>' + _table([
        {'项目': '有效实验记录', '结果': len(rows)},
        {'项目': '不同参数设置', '结果': len({r['setting_id'] for r in rows})},
        {'项目': '有批次标记的记录', '结果': sum(bool(r.get('batch_id')) for r in rows)},
        {'项目': '软件版本', '结果': manifest['version']},
        {'项目': '生成时间', '结果': manifest['created_at']},
    ]))
    scope = '观测关联和可选模型预测' if include_models else '实测数据分布、重复性与采样结构'
    sections.append(f'<p>本报告描述{scope}，不自动认定因果关系。输入是每组实验的汇总结果，不是独立原子事件。参数单位未标定时保持原始控制量。</p>')
    if description:
        heading = '完整分析文字摘要' if include_models else '数据分布简述'
        sections.append(f'<h2>{heading}</h2><p>仅含聚合结果和指标定义，不含数据路径、逐组参数组合或逐组评分，可用于辅助与 Monte Carlo 比较。</p>')
        sections.extend(f'<p class="description">{html.escape(line)}</p>' for line in description.splitlines())
    sections.append('<h2>实验评分排序表</h2><p><a href="experiment_scores.html">打开可排序的存活率与 F=1/F=2 分离度表格</a>。完整参数组合默认按存活率降序；各列可切换升序和降序，另有单参数取值汇总。</p>')
    sections.append('<h2>评分含义</h2>' + _table([
        {'变量': 'S_total', '含义': '第三张判断仍有原子的比例，等于 1 − loss_rate'},
        {'变量': 'S_good', '含义': '第二张判亮且第三张留阱 / 初始筛选原子；不直接等于末态 F=2 幸存率'},
        {'变量': 'S_purity', '含义': '幸存者中第二张判亮的比例；不是独立末态 F=2 测量'},
        {'变量': 'S_fisher', '含义': '双高斯拟合分离度；不是已标定的判别保真度'},
    ]))
    sections.append('<p>S_good、S_total、S_purity 存在代数关联，不应视作三个独立的物理证据。明确未收敛或缺失的双高斯评分不纳入 S_fisher 分析；旧汇总缺少收敛状态时标记为 unknown，仅作探索使用。旧扫描汇总若已覆盖重复数据，本脚本无法凭空恢复它们。</p>')
    if warnings:
        sections.append('<h2>需要注意</h2><ul>' + ''.join(f'<li>{html.escape(str(w))}</li>' for w in dict.fromkeys(warnings)) + '</ul>')
    sections.append('<h2>数据审计</h2><p>完整读取、排除和重复来源记录见 data_audit.json；未用零值填补缺失参数或评分。</p>')
    sections.append('<details><summary>审计摘要</summary><pre>' + html.escape(str({k:v for k,v in audit.items() if not isinstance(v, list)})) + '</pre></details>')

    ncols = 4
    fig, axes = plt.subplots(int(np.ceil(len(params)/ncols)), ncols, figsize=(14, 5.5), squeeze=False)
    for i, ax in enumerate(axes.flat):
        if i >= len(params): ax.set_visible(False); continue
        ax.hist(X[:, i], bins=config['effects']['bins'], color='#2677a7', edgecolor='white')
        ax.set_title(params[i].replace('_', '\n'), fontsize=9)
        ax.set_ylabel('experiment rows')
    fig.tight_layout()
    sections.append('<h2>参数覆盖与共同变化</h2><p>直方图统计实验组数，重复设置保留。相关矩阵仅描述扫描设计：两个参数共同变化时，单独影响可能不可辨识。</p>')
    sections.append(_figure(fig, figures/'parameter_coverage.png', dpi))
    correlation = np.full((len(params), len(params)), np.nan)
    for i in range(len(params)):
        for j in range(len(params)):
            if np.std(X[:,i]) > 0 and np.std(X[:,j]) > 0:
                correlation[i,j] = np.corrcoef(X[:,i], X[:,j])[0,1]
    fig, ax = plt.subplots(figsize=(9,7))
    im = ax.imshow(np.ma.masked_invalid(correlation), vmin=-1, vmax=1, cmap='coolwarm')
    ax.set_xticks(range(len(params)), params, rotation=55, ha='right', fontsize=8)
    ax.set_yticks(range(len(params)), params, fontsize=8)
    for i in range(len(params)):
        for j in range(len(params)):
            if np.isfinite(correlation[i,j]): ax.text(j,i,f'{correlation[i,j]:.2f}',ha='center',va='center',fontsize=8)
    fig.colorbar(im, ax=ax, label='Pearson correlation of parameter settings')
    sections.append(_figure(fig, figures/'parameter_correlations.png', dpi))
    sections.append(_table(diagnostics.get('coverage', [])))

    if include_models:
        sections.append('<h2>留出数据验证</h2><p>每个预测都来自没有使用该组测试记录训练的模型。优先按完整批次分组；没有可用批次时按相同参数设置分组。baseline_skill > 0 表示优于训练组均值基准；模型从这些结果中择优仍属探索性选择，需要未来独立批次验证。</p>')
        sections.append(_table(models.get('validation', [])))
        for target in [t['name'] for t in config['targets']]:
            pred = [r for r in models.get('predictions', []) if r['target']==target and r['model']!='mean_baseline']
            if not pred: continue
            fig, axes = plt.subplots(1,2,figsize=(11,4))
            for name in sorted({r['model'] for r in pred}):
                rr = [r for r in pred if r['model']==name]
                y = np.array([r['observed'] for r in rr]); yp = np.array([r['predicted'] for r in rr])
                axes[0].scatter(y,yp,s=13,alpha=.55,label=name)
                axes[1].scatter(yp,y-yp,s=13,alpha=.55,label=name)
            lims = axes[0].get_xlim(); axes[0].plot(lims,lims,'k--',lw=1)
            axes[1].axhline(0,color='black',lw=1)
            axes[0].set(xlabel='Observed score',ylabel='Outer-heldout prediction',title=target)
            axes[1].set(xlabel='Outer-heldout prediction',ylabel='Observed - predicted',title='Heldout residuals')
            axes[0].legend(fontsize=8)
            fig.tight_layout()
            sections.append(_figure(fig, figures/f'validation_{target}.png', dpi))

        sections.append('<h2>参数重要性：预测信息，不等于因果作用</h2><p>只在留出数据上打乱某一参数，观察误差增加量。高度相关的参数会相互替代，也可能生成不符合实际扫描设计的组合；应结合下方近邻对照和数据覆盖解读。permutation_sd 是打乱操作的波动，不是物理效应置信区间。</p>')
        sections.append('<p>每个 target 和 model 分组内按 delta_mse 从高到低排列。delta_mse 与 permutation_sd 也分别在各自 target 和 model 分组内由浅到深着色：delta_mse 越深表示模型预测越依赖该参数，permutation_sd 越深表示随机打乱结果越不稳定。颜色不表示统计显著性或物理效应大小，也不能跨评分直接比较颜色。</p>')
        importance = list(models.get('importance', []))
        target_order = {t['name']: i for i, t in enumerate(config['targets'])}
        def importance_order(record):
            value = record.get('delta_mse')
            descending = -value if isinstance(value, (int, float)) and np.isfinite(value) else np.inf
            return target_order.get(record.get('target'), len(target_order)), record.get('model', ''), descending
        importance.sort(key=importance_order)
        sections.append(_table(importance, ['target','model','parameter','delta_mse','permutation_sd'], limit=64,
                               heat_columns=('delta_mse', 'permutation_sd'), heat_group_columns=('target', 'model')))

    sections.append('<h2>其他参数相近时的局部对照</h2><p>只有其他坐标均满足配置中的距离限制才建立比较；已知批次之间不混配。bootstrap_low/high 表示匹配对的重采样稳定范围，不排除残余混杂，也不是因果结论。</p>')
    sections.append(_table(diagnostics.get('matched_summary', []), limit=40))
    if include_models:
        sections.append('<h2>有支持的一维模型响应</h2><p>曲线由观测附近的局部模型变化累计得到，纵轴是相对效应，不是绝对幸存率。缺数据支持的区间留空，断开的区段不能跨段比较高低。低预测能力时不生成规律曲线。</p>')
        effects = diagnostics.get('effects', [])
        for target in [t['name'] for t in config['targets']]:
            ee = [r for r in effects if r['target']==target]
            if not ee: continue
            fig, axes = plt.subplots(int(np.ceil(len(params)/4)),4,figsize=(14,6),squeeze=False)
            for i, ax in enumerate(axes.flat):
                if i>=len(params): ax.set_visible(False); continue
                rr=[r for r in ee if r['parameter']==params[i]]
                for seg in sorted({r.get('segment',0) for r in rr if r.get('supported')}, key=str):
                    part=sorted([r for r in rr if r.get('supported') and r.get('segment',0)==seg],key=lambda r:r['x'])
                    ax.plot([r['x'] for r in part],[r['value'] for r in part],'-o',ms=3,color='#2677a7')
                ax.set_title(params[i].replace('_','\n'),fontsize=9);ax.axhline(0,color='gray',lw=.5)
                if not any(r.get('supported') for r in rr): ax.text(.5,.5,'Insufficient support',transform=ax.transAxes,ha='center',fontsize=9)
            fig.suptitle(target+' — supported local model effects');fig.tight_layout()
            sections.append(_figure(fig, figures/f'effects_{target}.png', dpi))
        sections.append(_table(diagnostics.get('effect_status', []), limit=32))

        sections.append('<h2>双参数切片与耦合候选</h2><p>这是固定其他参数在某个实际参考设置附近的模型切片，按完整参数空间的邻域支持遮罩；二维投影里有点，不代表其余六个参数一致。耦合分数用于选择后续对照，不证明物理机制。</p>')
        sections.append(_table(diagnostics.get('interaction_summary', [])))
        slices = diagnostics.get('pair_slices', [])
        combinations = sorted({(r['target'],r['parameter_a'],r['parameter_b']) for r in slices})
        for target, pa, pb in combinations:
            rr=[r for r in slices if (r['target'],r['parameter_a'],r['parameter_b'])==(target,pa,pb)]
            supported=[r for r in rr if r.get('supported') and r.get('prediction') is not None]
            if not supported: continue
            fig, ax=plt.subplots(figsize=(7,5))
            unsupported=[r for r in rr if not r.get('supported')]
            if unsupported: ax.scatter([r['x'] for r in unsupported],[r['y'] for r in unsupported],marker='s',c='#eeeeee',s=100)
            sc=ax.scatter([r['x'] for r in supported],[r['y'] for r in supported],c=[r['prediction'] for r in supported],marker='s',s=100,cmap='viridis')
            nearby=[r for r in diagnostics.get('pair_observed',[]) if (r['target'],r['parameter_a'],r['parameter_b'])==(target,pa,pb)]
            if nearby:
                ax.scatter([r['x'] for r in nearby],[r['y'] for r in nearby],s=12,facecolors='none',edgecolors='#505050',alpha=.65,label='Observed nearby projections')
            ax.set(xlabel=pa,ylabel=pb,title=target+' — supported conditional slice')
            ax.legend(fontsize=8);fig.colorbar(sc,ax=ax,label='Model score')
            sections.append(_figure(fig,figures/f'pair_{target}_{pa}_{pb}.png',dpi))

    repeat_heading = '重复实验、批次差异与异常候选' if include_models else '重复实验与批次差异'
    repeat_note = '同参数的实际重复有助于区分漂移与参数响应。批次均值可能因扫描范围不同而变化，不单独归因于漂移。'
    if include_models:
        repeat_note += '异常候选来自留出预测残差，应回查原始记录，不能自动删除。'
    sections.append(f'<h2>{repeat_heading}</h2><p>{repeat_note}</p>')
    sections.append(_table(diagnostics.get('repeats', []), limit=30))
    sections.append(_table(diagnostics.get('batches', []), limit=20))
    if include_models:
        selected_by_target={r['target']:r['model'] for r in models.get('validation',[]) if r.get('selected_exploratory')}
        residuals=[r for r in models.get('predictions',[]) if selected_by_target.get(r['target'])==r['model']]
        for target in [t['name'] for t in config['targets']]:
            rr=sorted([r for r in residuals if r['target']==target],key=lambda r:abs(r['residual']),reverse=True)
            if rr:
                sections.append(f'<h3>{html.escape(target)}：残差较大的记录</h3>'+_table(rr,['row_id','batch_id','observed','predicted','residual'],limit=config['suggestions']['count']))

        sections.append('<h2>值得复测的设置</h2><p>从已测设置中选出模型认为有希望的候选，建议复查其跨批次稳定性。候选不是全局最优，也不自动改变实验；同时检查其他评分是否下降。</p>')
        sections.append(_table(diagnostics.get('suggestions', [])))
    exports=sorted(p.name for p in out.iterdir() if p.suffix in ('.csv','.json','.joblib','.txt'))
    sections.append('<h2>本地文件</h2><ul>'+''.join(f'<li><a href="{html.escape(n)}">{html.escape(n)}</a></li>' for n in exports)+'</ul>')
    document='''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>不规则扫描离线分析</title><style>
body{font:16px/1.65 system-ui,sans-serif;color:#243247;background:#f3f6fa;margin:0}main{max-width:1200px;margin:auto;padding:30px}h1{font-size:30px}h2{margin-top:38px;border-left:5px solid #2677a7;padding-left:12px}h3{font-size:17px}p,li{max-width:1080px}.muted{color:#617085}.description{background:white;border-left:3px solid #2677a7;margin:8px 0;padding:8px 14px}.scroll{overflow-x:auto;background:white;border-radius:8px;margin:15px 0}table{border-collapse:collapse;width:100%;font-size:13px}th,td{text-align:left;padding:9px 12px;border-bottom:1px solid #dfe6ef;vertical-align:top}th{background:#e8eff7;white-space:nowrap}img{width:100%;height:auto;background:white;border-radius:8px;margin:14px 0}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px}.tag{display:inline-block;background:#e3edf8;padding:4px 10px;border-radius:20px;color:#205d87}a{color:#216da2}</style></head><body><main><span class="tag">完全离线 · 不规则扫描 · 观测规律</span><h1>态分辨成像：实验规律分析</h1><p class="muted">图表与资源已内嵌。报告和数据结果保存在本地，无外部字体、脚本或网络请求。</p>'''+''.join(sections)+'</main></body></html>'
    (out/'report.html').write_text(document,encoding='utf-8')
    return out/'report.html'
