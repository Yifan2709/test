#!/usr/bin/env python3
"""Analyze existing irregular scan summaries entirely on the local machine."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib
import json
from pathlib import Path
import sys

VERSION = '1.0.0'
DEPENDENCIES = {'numpy':'numpy', 'scipy':'scipy', 'matplotlib':'matplotlib', 'sklearn':'scikit-learn', 'joblib':'joblib'}


def check_dependencies():
    versions, missing = {}, []
    for module, distribution in DEPENDENCIES.items():
        try:
            value=importlib.import_module(module)
            versions[distribution]=getattr(value,'__version__','unknown')
        except ImportError:
            missing.append(distribution)
    if missing:
        raise RuntimeError('缺少本地依赖：'+', '.join(missing)+'。请使用已装好这些包的 Python 环境，或由实验室准备离线安装包；程序不会联网安装。')
    return versions


def parse_args():
    parser=argparse.ArgumentParser(description='离线分析约400组、8参数不等步长扫描，保留重复实验并验证预测能力。')
    parser.add_argument('--summary',nargs='+',default=[],help='一个或多个 scan_summary.csv')
    parser.add_argument('--results-root',nargs='+',default=[],help='递归读取 scores.json 的本地结果目录')
    parser.add_argument('--metadata',nargs='+',default=[],help='可选的本地实验批次/时序元数据 CSV')
    parser.add_argument('--config',default=str(Path(__file__).with_name('analysis_config.json')))
    parser.add_argument('--output-dir',help='全新结果目录；默认 offline_results/当前时间')
    parser.add_argument('--check-deps',action='store_true',help='只检查本地依赖，不读取数据')
    return parser.parse_args()


def main():
    args=parse_args()
    versions=check_dependencies()
    if args.check_deps:
        print(json.dumps(versions,ensure_ascii=False,indent=2));return 0
    if not args.summary and not args.results_root:
        raise ValueError('至少提供 --summary 或 --results-root；不需要上传任何实验数据。')
    from offline_scan.io import load_config, load_data, write_csv, write_json
    from offline_scan.models import analyze_models
    from offline_scan.diagnostics import analyze_diagnostics
    from offline_scan.report import make_report
    import joblib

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
              'interpretation':'Exploratory observational analysis; not a causal or final-state F2 measurement.'}
    write_json(out/'run_manifest.json',manifest)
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
    print('[3/5] 检查近邻对照、局部响应、数据支持与耦合候选...',flush=True)
    diagnostics=analyze_diagnostics(rows,config,models)
    write_json(out/'diagnostics.json',diagnostics)
    for key,value in diagnostics.items():
        if isinstance(value,list) and (not value or isinstance(value[0],dict)):
            write_csv(out/f'{key}.csv',value)
    print('[4/5] 生成内嵌图表的离线 HTML 报告...',flush=True)
    report=make_report(rows,audit,models,diagnostics,config,out,manifest)
    print(f'[5/5] 完成：{report}',flush=True)
    print('所有数据、模型和结果仅写入本地目录。')
    return 0


if __name__=='__main__':
    try:
        raise SystemExit(main())
    except (ValueError,RuntimeError,OSError) as error:
        print(f'分析未完成：{error}',file=sys.stderr)
        raise SystemExit(2)
