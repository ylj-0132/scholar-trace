"""Compare DSH Workflow and direct DSH Spawn on the same LightMem fixture."""
import json
from collections import Counter

from offline import ROOT, main as run_audit


def without_session_ids(row):
    return {key: value for key, value in row.items()
            if key not in {'session_id', 'locator_session_id'}}


def main():
    workflow_dir = run_audit('workflow')
    spawn_dir = run_audit('spawn', interruption=False)
    workflow, spawn = (json.loads((run / 'result.json').read_text('utf8'))
                       for run in (workflow_dir, spawn_dir))
    shared_fields = ('paper_sha256', 'sdk', 'status', 'round', 'model_requests',
                     'requests_before_restart', 'reflection_context_comparison', 'direct_child_cold_resume')
    for key in shared_fields:
        assert workflow[key] == spawn[key], key
    for key in ('findings', 'reflections'):
        assert [without_session_ids(row) for row in workflow[key]] == [
            without_session_ids(row) for row in spawn[key]], key
    assert without_session_ids(workflow['report']) == without_session_ids(spawn['report'])
    assert len(workflow['sessions']) == len(spawn['sessions']) == 10
    assert len(workflow['locator_workflows']) == 1 and not spawn['locator_workflows']

    historical_path = ROOT / 'data/audits/lightmem-20260922-reading-01/result.json'
    historical = json.loads(historical_path.read_text('utf8'))['trace']
    historical_calls = historical['model_calls']
    result = {
        'comparison': 'workflow-vs-direct-dsh-spawn-on-identical-scripted-locator-tasks',
        'paper_sha256': workflow['paper_sha256'],
        'workflow_run': workflow_dir.name,
        'spawn_run': spawn_dir.name,
        'both': {**{key: workflow[key] for key in shared_fields}, 'session_count': 10,
                 'parallel_locator_pages': [row['pages'] for row in workflow['findings'] if row['id'].startswith('r2-')],
                 'reported_details': len(workflow['report']['detail_dispositions'])},
        'workflow_run_id': workflow['locator_workflows'][0]['run_id'],
        'historical_python_run_reference_only': {
            'path': historical_path.relative_to(ROOT).as_posix(),
            'outcome': historical['outcome'],
            'recorded_calls_by_role': Counter(call['role'] for call in historical_calls),
            'total_tokens_where_reported': sum(call['total_tokens'] or 0 for call in historical_calls),
            'records_with_total_tokens': sum(call['total_tokens'] is not None for call in historical_calls),
        },
    }
    target = workflow_dir / 'locator-comparison.json'
    target.write_text(json.dumps(result, indent=2), encoding='utf8')
    print(f'Locator comparison verified: {target}')


if __name__ == '__main__':
    main()
