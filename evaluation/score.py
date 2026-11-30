"""汇总人工评分；未完成的标注不计为已评分，失败请求单独保留。"""
import argparse
import json
from pathlib import Path


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def ratio(n, d):
    return f'{n}/{d} ({100*n/d:.1f}%)' if d else 'N/A (0/0)'


def summary(pred, annotations):
    ann = {a['id']: a for a in annotations}
    if len(ann) != len(annotations):
        raise ValueError('标注 ID 重复')
    lines = ['# V0.1 人工评分汇总', '', '未评分条目不视为正确。准确率和适当拒答率的主分母包括失败请求；只有标注完整时才报告。', '', '| 指标 | A 通用 Prompt | B 领域 Prompt |', '|---|---|---|']
    groups = []
    for g in ('A', 'B'):
        all_rows = [p for p in pred if p['group'] == g]
        ok = [p for p in all_rows if p['status'] == 'ok']
        ans = [p for p in all_rows if p['answerable']]
        unans = [p for p in all_rows if not p['answerable']]
        def scored(p):
            a = ann.get(p['id'], {})
            bool_fields = ['unsupported_or_false', 'unverifiable'] + (['correct', 'over_refusal'] if p['answerable'] else ['appropriate_abstention'])
            if not all(type(a.get(k)) is bool for k in bool_fields):
                return False
            if p['answerable']:
                n, points = a.get('covered_points'), a.get('key_points', [])
                if type(n) is not int or not 0 <= n <= len(points) or not points:
                    return False
            return True
        done = [p for p in ok if scored(p)]
        def metric(subset, field, include_errors=False):
            valid = [p for p in subset if p['status'] == 'ok']
            if any(not scored(p) for p in valid):
                return '待完成标注'
            n = sum(ann[p['id']][field] is True for p in valid)
            return ratio(n, len(subset) if include_errors else len(valid))
        ans_ok = [p for p in ans if p['status'] == 'ok']
        coverage = '待完成标注' if any(not scored(p) for p in ans_ok) else (f'{sum(ann[p["id"]]["covered_points"]/len(ann[p["id"]]["key_points"]) for p in ans_ok)/len(ans_ok):.1%}' if ans_ok else 'N/A')
        groups.append([ratio(len(ok), len(all_rows)), ratio(len(done),len(ok)), metric(ans,'correct',True), metric(ans,'correct'), coverage, metric(ok,'unsupported_or_false'), metric(ok,'unverifiable'), metric(unans,'appropriate_abstention',True), metric(unans,'appropriate_abstention'),metric(ans,'over_refusal')])
    labels=['API 成功率','有效回答评分完成率','准确率（全部可回答请求）','准确率（成功响应）','关键点覆盖率（成功响应）','无依据或错误断言发生率','无法核实发生率','适当拒答率（全部不可确定请求）','适当拒答率（成功响应）','过度拒答率（成功响应）']
    lines.extend(f'| {label} | {a} | {b} |' for label,a,b in zip(labels,*groups))
    lines.extend(['','注：小样本探索性实验，不代表统计显著性；V0.1 无检索，不计算引用 F1。'])
    return '\n'.join(lines)+'\n'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run_dir', type=Path)
    args=p.parse_args()
    meta=json.loads((args.run_dir/'run.json').read_text(encoding='utf-8'))
    pred=read_jsonl(args.run_dir/'predictions.jsonl')
    if len(pred)!=meta['planned_requests']:
        p.exit(1,'运行未完成，请保留原始记录并重新执行完整实验。\n')
    annotations=read_jsonl(args.run_dir/'annotations.jsonl')
    result=summary(pred,annotations)
    out=args.run_dir/'summary.md'
    out.write_text(result,encoding='utf-8')
    print(result)
    print(f'已保存：{out}')


if __name__=='__main__':
    main()
