#!/usr/bin/env python3
"""Analyze existing irregular scan summaries entirely on the local machine."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib
import json
from pathlib import Path
import sys

VERSION = '1.3.0'
DEPENDENCIES = {'numpy':'numpy', 'scipy':'scipy', 'matplotlib':'matplotlib'}
MODEL_DEPENDENCIES = {'sklearn':'scikit-learn', 'joblib':'joblib'}


def check_dependencies(include_models=False):
    versions, missing = {}, []
    dependencies = dict(DEPENDENCIES, **MODEL_DEPENDENCIES) if include_models else DEPENDENCIES
    for module, distribution in dependencies.items():
        try:
            value=importlib.import_module(module)
            versions[distribution]=getattr(value,'__version__','unknown')
        except ImportError:
            missing.append(distribution)
    if missing:
        raise RuntimeError('缺少本地依赖：'+', '.join(missing)+'。请使用已装好这些包的 Python 环境，或由实验室准备离线安装包；程序不会联网安装。')
    return versions


def parse_args():
    parser=argparse.ArgumentParser(description='离线分析实验扫描，自动生成简短中文结论；可用 --descriptive-only 关闭模型。')
    parser.add_argument('--summary',nargs='+',default=[],help='一个或多个 scan_summary.csv')
    parser.add_argument('--results-root',nargs='+',default=[],help='递归读取 scores.json 的本地结果目录')
    parser.add_argument('--metadata',nargs='+',default=[],help='可选的本地实验批次/时序元数据 CSV')
    parser.add_argument('--config',default=str(Path(__file__).with_name('analysis_config.json')))
    parser.add_argument('--output-dir',help='全新结果目录；默认 offline_results/当前时间')
    parser.add_argument('--enable-models',action='store_true',help='兼容旧命令；完整模型分析默认启用')
    parser.add_argument('--descriptive-only',action='store_true',help='仅描述实测分布，不训练模型或总结预测关联')
    parser.add_argument('--check-deps',action='store_true',help='只检查本地依赖，不读取数据')
    return parser.parse_args()


def main():
    args=parse_args()
    include_models=not args.descriptive_only
    versions=check_dependencies(include_models)
    if args.check_deps:
        print(json.dumps(versions,ensure_ascii=False,indent=2));return 0
    if not args.summary and not args.results_root:
        raise ValueError('至少提供 --summary 或 --results-root；不需要上传任何实验数据。')
    from offline_scan.io import load_config, load_data, write_csv, write_json
    from offline_scan.description import describe_data
    from offline_scan.diagnostics import analyze_diagnostics
    from offline_scan.report import make_report
    from offline_scan.score_table import write_score_tables

    config_path=Path(args.config).expanduser().resolve()
    config=load_config(config_path)
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out=Path(args.output_dir or f'offline_results/{stamp}').expanduser().resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError(f'输出目录非空，请指定新的目录，避免覆盖既有结果：{out}')
    out.mkdir(parents=True,exist_ok=True)
    print('[1/5] 读取并校验本地 CSV / JSON，保留重复实验...',flush=True)
    rows,audit=load_data(args.summary,args.results_root,config,args.metadata)
    write_json(out/'data_audit.json',audit)
    write_json(out/'config_used.json',config)
    if not rows:
        raise ValueError(f'没有可分析的有效记录，详细原因见 {out / "data_audit.json"}')
    write_csv(out/'analysis_rows.csv',rows)
    score_table=write_score_tables(rows,config,out)
    input_paths={Path(p).expanduser().resolve() for p in args.summary+args.metadata+[str(config_path)]}
    for row in rows:
        if row.get('scores_path'):
            path=Path(row['scores_path']).expanduser().resolve()
            if path.is_file():
                input_paths.add(path)
                if path.with_name('provenance.json').is_file():
                    input_paths.add(path.with_name('provenance.json'))
    for root in args.results_root:
        for path in Path(root).expanduser().resolve().rglob('scores.json'):
            input_paths.add(path)
            if path.with_name('provenance.json').is_file():
                input_paths.add(path.with_name('provenance.json'))
    input_records=[]
    for path in sorted(input_paths):
        input_records.append({'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
    manifest={'version':VERSION,'created_at':datetime.now(timezone.utc).isoformat(),
              'python':sys.version,'software_versions':versions,'input_files':input_records,
              'results_roots':[str(Path(p).expanduser().resolve()) for p in args.results_root],
              'rows':len(rows),'seed':config['seed'],'network_used':False,
              'analysis_mode':'exploratory_models' if include_models else 'descriptive_only',
              'interpretation':'Aggregate observational description; not a causal or final-state F2 measurement.'}
    write_json(out/'run_manifest.json',manifest)
    models=None
    if include_models:
        from offline_scan.models import analyze_models
        import joblib
        print(f'[2/5] 对 {len(rows)} 条实验记录执行分组留出验证...',flush=True)
        models=analyze_models(rows,config)
        write_json(out/'model_results.json',{k:v for k,v in models.items() if not k.startswith('_')})
        for key in ('validation','predictions','importance'):
            write_csv(out/f'{key}.csv',models.get(key,[]))
        fits=models.get('_fits',{})
        if fits:
            joblib.dump({target:{'model':f['model'],'parameter_names':f['parameter_names'],
                                'model_name':f['model_name'],'target_range':f.get('target_range'),
                                'cv_skill':f['cv_skill']} for target,f in fits.items()},out/'fitted_models.joblib')
    else:
        print('[2/5] 仅汇总实测分布，不训练预测模型...',flush=True)
    print('[3/5] 检查重复实验、局部对照和采样结构...',flush=True)
    diagnostics=analyze_diagnostics(rows,config,models)
    write_json(out/'diagnostics.json',diagnostics)
    for key,value in diagnostics.items():
        if isinstance(value,list) and (not value or isinstance(value[0],dict)):
            write_csv(out/f'{key}.csv',value)
    print('[4/5] 生成简短中文摘要和内嵌图表的离线 HTML 报告...',flush=True)
    description=describe_data(rows,audit,config)
    (out/'data_description.txt').write_text(description+'\n',encoding='utf-8')
    summary=description
    if include_models:
        from offline_scan.summary import summarize_analysis
        summary=summarize_analysis(rows,audit,config,models,diagnostics)
        (out/'analysis_summary.txt').write_text(summary+'\n',encoding='utf-8')
    report=make_report(rows,audit,models or {},diagnostics,config,out,manifest,
                       description=summary,include_models=include_models)
    print(f'[5/5] 完成：{report}',flush=True)
    print(f'可排序实验评分表：{score_table}')
    print(f'简短分布描述：{out / "data_description.txt"}')
    if include_models:
        print(f'完整分析文字摘要：{out / "analysis_summary.txt"}')
    print('所有数据和结果仅写入本地目录；文字简述不含逐组原始记录。')
    return 0


if __name__=='__main__':
    try:
        raise SystemExit(main())
    except (ValueError,RuntimeError,OSError) as error:
        print(f'分析未完成：{error}',file=sys.stderr)
        raise SystemExit(2)
