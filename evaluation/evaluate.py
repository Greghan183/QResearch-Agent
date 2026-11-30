"""运行固定测试集的两组独立无检索问答，保存原始输出。"""
import argparse
import hashlib
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_questions(path, formal=True):
    rows = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(rows, list) or not rows:
        raise ValueError('测试集必须是非空 JSON 列表')
    ids = set()
    for row in rows:
        if not row.get('id') or row['id'] in ids or not row.get('question', '').strip():
            raise ValueError('问题 ID 重复或缺少问题')
        ids.add(row['id'])
        if not isinstance(row.get('answerable'), bool) or not row.get('reference_answer') or not row.get('key_points'):
            raise ValueError(f'{row["id"]} 缺少评分依据')
        if formal and (row.get('review_status') != 'verified' or not row.get('source', '').strip()):
            raise ValueError(f'{row["id"]} 尚未人工核验或缺少来源；请先完善数据集')
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--smoke', action='store_true', help='仅运行独立调试题，两次 API 请求')
    p.add_argument('--data', type=Path, help='自定义已核验的正式测试集')
    p.add_argument('--check-only', action='store_true', help='只校验数据，不调用 API')
    args = p.parse_args()
    if args.smoke and args.data:
        p.error('--smoke 和 --data 不能同时使用')
    path = args.data or ROOT / 'data' / ('smoke_qa.json' if args.smoke else 'baseline_qa.json')
    try:
        rows = load_questions(path, formal=not args.smoke)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        p.exit(1, f'数据检查失败：{exc}\n')
    if args.check_only:
        print(f'数据检查通过：{len(rows)} 条题目，不发起请求。')
        return
    from langchain_core.messages import HumanMessage, SystemMessage
    from llm_client import LLMClient, ModelError
    from prompts import PROMPTS, PROMPT_VERSION
    try:
        client = LLMClient()
    except (ValueError, ModelError):
        p.exit(1, '模型初始化失败，请检查配置。\n')
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    out = ROOT / 'results' / ('smoke' if args.smoke else 'v0.1') / run_id
    out.mkdir(parents=True, exist_ok=False)
    meta = {'run_id': run_id, 'smoke': args.smoke, 'dataset': path.name,
            'dataset_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'prompt_version': PROMPT_VERSION, 'prompts': PROMPTS,
            'model_requested': client.config.model_name, 'temperature': client.config.temperature,
            'timeout': client.config.timeout, 'max_retries': 0, 'planned_requests': 2 * len(rows),
            'order_seed': 42, 'retrieval': False}
    (out / 'run.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
    tasks = [(r, g) for r in rows for g in ('A', 'B')]
    random.Random(42).shuffle(tasks)
    success = 0
    with (out / 'predictions.jsonl').open('w', encoding='utf-8') as f, (out / 'annotations.jsonl').open('w', encoding='utf-8') as a:
        for i, (row, group) in enumerate(tasks, 1):
            item = {'id': f'R{i:03}', 'question_id': row['id'], 'group': group, 'question': row['question'],
                    'answerable': row['answerable'], 'status': 'error', 'answer': '', 'model_returned': None, 'usage': {}}
            start = time.perf_counter()
            try:
                result = client.invoke([SystemMessage(content=PROMPTS[group]), HumanMessage(content=row['question'])])
                item.update(status='ok', answer=result.text, model_returned=result.model, usage=result.usage)
                success += 1
            except ModelError as exc:
                item['error'] = str(exc)
            item['seconds'] = round(time.perf_counter() - start, 3)
            f.write(json.dumps(item, ensure_ascii=False, default=str) + '\n'); f.flush()
            if item['status'] == 'ok':
                annotation = {'id': item['id'], 'question_id': row['id'], 'question': row['question'],
                              'answer': item['answer'], 'reference_answer': row['reference_answer'], 'source': row['source'],
                              'key_points': row['key_points'], 'correct': None, 'covered_points': None,
                              'unsupported_or_false': None, 'unverifiable': None, 'appropriate_abstention': None,
                              'over_refusal': None, 'notes': ''}
                a.write(json.dumps(annotation, ensure_ascii=False) + '\n'); a.flush()
            print(f'[{i}/{len(tasks)}] {row["id"]} {group}: {item["status"]}')
    print(f'完成：{success}/{len(tasks)} 个有效回答。结果目录：{out}')
    print('人工填写 annotations.jsonl，再使用 score.py 汇总。')


if __name__ == '__main__':
    main()
