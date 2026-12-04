"""Self-contained, sortable tables of measured survival and F=1/F=2 separation."""
import csv
import html
from pathlib import Path

import numpy as np


def _finite(value):
    return isinstance(value, (int, float)) and np.isfinite(value)


def _format(value):
    if not _finite(value):
        return "—"
    return f"{value:.10g}"


def _mean_std(values):
    values = [float(value) for value in values if _finite(value)]
    if not values:
        return None, None, 0
    deviation = float(np.std(values)) if len(values) >= 2 else None
    return float(np.mean(values)), deviation, len(values)


def _descending(rows, key, secondary=None):
    def sort_key(row):
        value = row.get(key)
        primary = -value if _finite(value) else np.inf
        other = row.get(secondary) if secondary else None
        return primary, -other if _finite(other) else np.inf
    return sorted(rows, key=sort_key)


def _sortable_table(table_id, columns, records, default_column, default_direction=-1, labels=None, filterable=False):
    labels = labels or columns
    head = "".join(
        f'<th><button type="button" class="column-sort" data-column="{index}">'
        f'<span>{html.escape(label)}</span><span class="direction"></span></button></th>'
        for index, label in enumerate(labels)
    )
    def body_row(record):
        survival = record.get("S_total")
        attribute = f' data-survival="{_format(survival)}"' if filterable else ""
        cells = "".join(f"<td>{html.escape(_format(record.get(column)))}</td>" for column in columns)
        return f"<tr{attribute}>{cells}</tr>"
    body = "".join(body_row(record) for record in records)
    return (f'<div class="table-wrap"><table id="{table_id}" class="sortable" '
            f'data-column="{default_column}" data-direction="{default_direction}">'
            f'<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>')


def _summary_records(rows, parameters):
    records = []
    for parameter in parameters:
        values = sorted({row[parameter] for row in rows if _finite(row.get(parameter))})
        for value in values:
            selected = [row for row in rows if row.get(parameter) == value]
            survival_mean, survival_std, _ = _mean_std([row.get("S_total") for row in selected])
            fisher_mean, fisher_std, fisher_n = _mean_std([row.get("S_fisher") for row in selected])
            records.append({
                "parameter": parameter, "value": value, "n": len(selected),
                "survival_mean": survival_mean, "survival_std": survival_std,
                "fisher_n": fisher_n, "fisher_mean": fisher_mean, "fisher_std": fisher_std,
            })
    return records


def _write_csv(path, columns, records):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows([{column: record.get(column) for column in columns} for record in records])


SCRIPT = r"""
function sortTable(table, column, forcedDirection = null) {
  const direction = forcedDirection === null
    ? (Number(table.dataset.column) === column && Number(table.dataset.direction) === 1 ? -1 : 1)
    : forcedDirection;
  const body = table.tBodies[0];
  const rows = Array.from(body.rows);
  function value(row) {
    const text = row.cells[column].textContent.trim();
    if (text === "—" || text === "") return {empty: true};
    const number = Number(text);
    return Number.isFinite(number) ? {number} : {text};
  }
  rows.sort((a, b) => {
    const left = value(a), right = value(b);
    if (left.empty || right.empty) return left.empty === right.empty ? 0 : (left.empty ? 1 : -1);
    const result = left.number !== undefined && right.number !== undefined
      ? left.number - right.number : String(left.text).localeCompare(String(right.text));
    return direction * result;
  });
  rows.forEach(row => body.appendChild(row));
  table.dataset.column = column;
  table.dataset.direction = direction;
  table.querySelectorAll(".direction").forEach(span => span.textContent = "");
  const active = table.querySelector(`button[data-column="${column}"] .direction`);
  active.textContent = direction === 1 ? " ▲" : " ▼";
}
const reportMain = document.getElementById("report-main");
const survivalThreshold = document.getElementById("survival-threshold");
const showFiltered = document.getElementById("show-filtered");
function applySurvivalFilter() {
  const raw = survivalThreshold.value.trim();
  const threshold = Number(raw);
  const table = document.getElementById("experiment-scores");
  let folded = 0;
  Array.from(table.tBodies[0].rows).forEach(row => {
    const value = Number(row.dataset.survival);
    const hide = raw !== "" && Number.isFinite(threshold) && Number.isFinite(value) && value < threshold;
    row.classList.toggle("filtered", hide);
    if (hide) folded += 1;
  });
  document.getElementById("filter-status").textContent = raw === ""
    ? "未筛选" : `已折叠 ${folded} 组存活率低于 ${threshold} 的记录；缺失值不参与筛选。`;
}
document.getElementById("apply-filter").addEventListener("click", applySurvivalFilter);
document.getElementById("clear-filter").addEventListener("click", () => {
  survivalThreshold.value = "";
  showFiltered.checked = false;
  reportMain.classList.remove("show-filtered");
  applySurvivalFilter();
});
showFiltered.addEventListener("change", () => {
  reportMain.classList.toggle("show-filtered", showFiltered.checked);
});
document.querySelectorAll("table.sortable").forEach(table => {
  table.querySelectorAll(".column-sort").forEach(button => {
    button.addEventListener("click", () => sortTable(table, Number(button.dataset.column)));
  });
});
document.querySelectorAll(".quick-sort").forEach(button => {
  button.addEventListener("click", () => {
    const table = document.getElementById(button.dataset.table);
    sortTable(table, Number(button.dataset.column), Number(button.dataset.direction));
  });
});
"""


def write_score_tables(rows, config, output_dir):
    out = Path(output_dir)
    parameters = [p["name"] for p in config["parameters"]]
    full_columns = parameters + ["S_total", "S_fisher"]
    full_rows = _descending(rows, "S_total", "S_fisher")
    _write_csv(out / "experiment_scores.csv", full_columns, full_rows)
    summaries = _summary_records(rows, parameters)
    summary_columns = ["parameter", "value", "n", "survival_mean", "survival_std",
                       "fisher_n", "fisher_mean", "fisher_std"]
    _write_csv(out / "parameter_score_summary.csv", summary_columns, summaries)

    survival_column = len(parameters)
    fisher_column = len(parameters) + 1
    sections = [
        "<h1>实验存活率与 F=1/F=2 分离度</h1>",
        f"<p>共 {len(rows)} 组有效实验。完整表默认按存活率从高到低排列；点击任意列表头切换升序和降序，缺失值始终置后。</p>",
        "<p><b>存活率 S total</b> = 第三张仍留阱原子数 / 第一张初始筛选原子数。"
        "<b>F=1/F=2 分离度 S fisher</b> = 双高斯峰中心距离 / 峰宽合成标准差；越大表示拟合峰越分离，但不是分类保真度。</p>",
        "<h2>完整参数组合</h2>",
        f'<button class="quick-sort" data-table="experiment-scores" data-column="{survival_column}" data-direction="-1">按存活率降序</button> ',
        f'<button class="quick-sort" data-table="experiment-scores" data-column="{fisher_column}" data-direction="-1">按 F=1/F=2 分离度降序</button>',
        '<div class="filter"><label>折叠存活率低于 <input id="survival-threshold" type="number" step="any" placeholder="例如 0.5"> 的记录</label> '
        '<button id="apply-filter" type="button">应用筛选</button> <button id="clear-filter" type="button">清除筛选</button> '
        '<label><input id="show-filtered" type="checkbox"> 展开被折叠的记录</label> <span id="filter-status">未筛选</span></div>',
        _sortable_table("experiment-scores", full_columns, full_rows, survival_column,
                        labels=[name.replace("_", " ") for name in full_columns], filterable=True),
        "<h2>按单个参数取值汇总</h2>",
        "<p>每组实验等权；标准差仅在至少两组记录时显示。单参数汇总是边际统计，没有控制其他参数共同变化。</p>",
    ]
    for index, parameter in enumerate(parameters):
        selected = _descending([r for r in summaries if r["parameter"] == parameter], "survival_mean")
        columns = ["value", "n", "survival_mean", "survival_std", "fisher_n", "fisher_mean", "fisher_std"]
        labels = [parameter.replace("_", " "), "N", "survival mean", "survival std", "Fisher N", "Fisher mean", "Fisher std"]
        sections.append(f"<details><summary>{html.escape(parameter.replace('_', ' '))}（{len(selected)} 个取值）</summary>")
        sections.append(_sortable_table(f"parameter-{index}", columns, selected, 2, labels=labels))
        sections.append("</details>")
    document = """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>实验评分排序表</title><style>
body{font:15px/1.6 system-ui,sans-serif;color:#243247;background:#f3f6fa;margin:0}main{max-width:1400px;margin:auto;padding:26px}h1{font-size:26px}h2{margin-top:30px}p{max-width:1100px}.filtered{display:none}.show-filtered .filtered{display:table-row}.filter{background:white;padding:12px;margin:12px 0;border-radius:8px}.filter input{width:110px}.filter button{padding:5px 10px}.table-wrap{overflow:auto;max-height:72vh;background:white;margin:14px 0;border-radius:8px}table{border-collapse:collapse;width:100%;font-size:13px}th,td{text-align:right;padding:8px 11px;border-bottom:1px solid #dfe6ef;white-space:nowrap}th{position:sticky;top:0;background:#e8eff7;z-index:1}td:first-child,th:first-child{text-align:left}.column-sort{border:0;background:transparent;font:inherit;color:inherit;cursor:pointer;padding:0;width:100%;text-align:inherit}.quick-sort{padding:7px 12px;cursor:pointer}details{background:white;padding:10px 14px;margin:10px 0;border-radius:8px}summary{cursor:pointer;font-weight:600}.description{background:white;padding:12px}</style></head><body><main id="report-main">""" + "".join(sections) + "</main><script>" + SCRIPT + "</script></body></html>"
    path = out / "experiment_scores.html"
    path.write_text(document, encoding="utf-8")
    return path
