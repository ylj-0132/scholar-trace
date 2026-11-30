"""Apply ScholarTrace's production contracts to DSH results."""
import json
import sys
from dataclasses import asdict, replace
from itertools import groupby

from deep_research.paper_agent import (
    AgentState, EvidenceTask, FinalJudgment, FinalJudgmentFinding, FindingEvidence, MasterAction, ResearchContext,
    TraceStep, WorkerFinding, WorkerResult,
)
from deep_research.paper_agent_runtime import (
    DECISION_CHECKLIST, _attach_finding_provenance, _parse_evidence_result, _valid_task_rubric_ids, parse_reflection_report, select_reflection_findings,
)
from deep_research.rubric_content import build_rubric_content, parse_entries, parse_links
from deep_research.rubric_details import KeyDetail, check_detail_retention, parse_detail_updates
from deep_research.paper_understanding import parse_method_understanding, parse_method_review, validate_method_review


def parse_evidence(request):
    payload = request['payload']
    prior = tuple(ResearchContext(
        finding_id=item['id'], question='', finding=item['text'], evidence='',
        caveat=item['caveat'], evidence_type='', evidence_locator='', decision_relevance='',
    ) for item in request['prior'])
    result = _parse_evidence_result(
        task=EvidenceTask(question=request['question'], rubric_ids=tuple(request['task_rubric_ids'])), payload=payload,
        selected_pages=tuple(request['pages']), selected_text={}, location_rationale='',
        research_context=prior,
    )
    if result.error:
        raise ValueError(result.error)
    findings = []
    for original, accepted in zip(payload['findings'], result.structured_findings, strict=True):
        finding = asdict(accepted)
        finding['text'] = finding.pop('finding')
        finding['pages'] = original['pages']
        finding['task_rubric_ids'] = result.task.rubric_ids
        findings.append(finding)
    return {'findings': findings, 'suggested_questions': result.suggested_questions}


def conclusion_caveat(conclusion):
    value = conclusion.get('caveat', '')
    if not isinstance(value, str):
        raise ValueError('invalid_conclusion_caveat')
    return value.strip()


def normalize_report_sources(payload, findings, ledger):
    """Expand a current Master judgment only through its recorded Worker sources."""
    known = {finding['id'] for finding in findings}
    declared = payload['source_ids']
    if not isinstance(declared, list) or any(key not in known for key in declared):
        raise ValueError('unknown_report_source')
    sources = dict.fromkeys(declared)
    current = {key for dimension in ledger['dimensions'].values() for key in dimension['current_entry_ids']}
    entries = {entry['id']: entry['source_finding_ids'] for entry in ledger['entries'] if entry['id'] in current}
    conclusions = []
    for item in payload['conclusions']:
        ids = item['source_finding_ids']
        if not isinstance(ids, list) or not ids:
            raise ValueError('unknown_conclusion_source')
        resolved = {}
        indirect = {}
        for key in ids:
            if key in known:
                resolved[key] = None
            elif key in entries and entries[key] and all(source in known for source in entries[key]):
                indirect[key] = entries[key]
                resolved.update(dict.fromkeys(entries[key]))
            else:
                raise ValueError('unknown_conclusion_source')
        sources.update(resolved)
        conclusion = {**item, 'source_finding_ids': list(resolved)}
        conclusion.pop('source_entry_finding_ids', None)
        if indirect:
            conclusion['source_entry_finding_ids'] = indirect
        conclusions.append(conclusion)
    return {**payload, 'source_ids': list(sources), 'conclusions': conclusions}


def audit_state(request):
    tasks_by_id = {}
    actions = {}
    for entry in request['actions']:
        number, action = entry['round'], entry['action']
        questions = action.get('questions') or []
        related = action.get('related_finding_ids') or [[] for _ in questions]
        rubrics = action.get('taskRubrics') or [[] for _ in questions]
        tasks = tuple(EvidenceTask(question, related_finding_ids=tuple(ids), rubric_ids=tuple(keys),
                                   independent_read=not ids)
                      for question, ids, keys in zip(questions, related, rubrics, strict=True))
        for index, task in enumerate(tasks, 1):
            tasks_by_id[f'r{number}-t{index}'] = task
        entries, entry_warnings = parse_entries(action['rubric_updates'], DECISION_CHECKLIST)
        links, link_warnings = parse_links(action['rubric_links'], DECISION_CHECKLIST)
        details, detail_warnings = parse_detail_updates(action['detail_updates'], DECISION_CHECKLIST)
        actions[number] = MasterAction(action['kind'], tasks=tasks, assessment=action['assessment'],
            rationale=action.get('rationale', ''), stop_reason_code=action.get('stop_reason_code'),
            unresolved_questions=tuple(action.get('unresolved_questions', ())),
            reflection_focus=action.get('focus'),
            reflection_finding_ids=tuple(action.get('reflection_finding_ids', ())),
            reflection_rubric_ids=tuple(action.get('reflection_rubric_ids', ())),
            rubric_updates=entries, rubric_links=links, detail_updates=details,
            method_review=parse_method_review(action['method_review']) if action.get('method_review') else None,
            content_warnings=entry_warnings + link_warnings + detail_warnings)
    workers_by_round = {}
    for task_id, items in groupby(request['findings'], lambda item: item['id'].rsplit('-', 1)[0]):
        findings = list(items)
        def worker_finding(item):
            evidence = item['evidence']
            if isinstance(evidence, str):
                evidence = [{'content': evidence, 'evidence_type': 'text', 'locator': str(item['pages'])}]
            return WorkerFinding(
                item['text'], tuple(FindingEvidence(**entry) for entry in evidence), item['caveat'],
                content_rubric_ids=tuple(item.get('content_rubric_ids', ())),
                content_warnings=tuple(item.get('content_warnings', ())),
                key_details=tuple(KeyDetail(**detail) for detail in item.get('key_details', ())),
                prior_finding_ids=tuple(item.get('prior_finding_ids', ())),
            )
        structured = tuple(map(worker_finding, findings))
        evidence = [asdict(item) for finding in structured for item in finding.evidence]
        task = tasks_by_id.get(task_id) or EvidenceTask(
            findings[0].get('question', ''), rubric_ids=tuple(findings[0].get('task_rubric_ids', ())))
        worker = WorkerResult(
            task=task, finding=json.dumps([item.finding for item in structured], ensure_ascii=False),
            evidence=json.dumps(evidence, ensure_ascii=False, sort_keys=True),
            caveat=json.dumps([item.caveat for item in structured], ensure_ascii=False),
            evidence_type=evidence[0]['evidence_type'], evidence_locator=evidence[0]['locator'],
            pages_read=tuple(dict.fromkeys(page for item in findings for page in item.get("read_pages", item["pages"]))),
            structured_findings=structured,
        )
        workers_by_round.setdefault(int(task_id.split('-')[0][1:]), []).append(worker)
    steps = tuple(TraceStep(number, actions.get(number, MasterAction('READ_PAPER')),
                            tuple(workers_by_round.get(number, ())))
                  for number in sorted(actions.keys() | workers_by_round.keys()))
    reports = tuple(replace(parse_reflection_report(
        item, trigger=item['trigger'],
        reflected_finding_ids=tuple(item.get('reflected_finding_ids', item['context_finding_ids'])),
        context_finding_ids=tuple(item['context_finding_ids']),
    ), available_after_round=item['available_after_round'], context_mode=item.get('context_mode', 'full-history'),
       context_rubric_ids=tuple(item.get('context_rubric_ids', ())),
       context_diagnostics=tuple(item.get('context_diagnostics', ())))
        for item in request['reflections'] if 'reflection_memo' in item)
    return AgentState(steps=steps, reflection_reports=reports)


def reflection_context(request):
    findings = request['findings']
    selected, diagnostics = select_reflection_findings(
        [{**item, 'finding_id': item['id']} for item in findings], request['rubric_ids'], request['anchor_ids'],
    ) if request['mode'] == 'rubric-union' else ((), ())
    return {'findings': [item for item in findings if not selected or item['id'] in selected],
            'context_mode': 'rubric-union' if selected else 'full-history', 'context_diagnostics': diagnostics}


def validate_task_rubrics(groups):
    for index, keys in enumerate(groups, start=1):
        if not _valid_task_rubric_ids(keys):
            raise ValueError(
                f'invalid_task_rubric_ids: question {index} needs a list of at most two distinct '
                'rubric IDs from the tool schema. Use [] for an unlabelled question.'
            )
    return {'rubric_ids': groups}


if __name__ == '__main__':
    request = json.load(sys.stdin)
    if sys.argv[1] == 'reflection':
        output = reflection_context(request)
    elif sys.argv[1] == 'method-review':
        raw = request.get('method_review')
        validate_method_review(parse_method_review(raw) if raw is not None else None,
                               request['known_ids'], stopping=request['kind'] == 'DECIDE')
        output = {}
    elif sys.argv[1] == 'tasks':
        try:
            output = validate_task_rubrics(request['rubric_ids'])
        except ValueError as exc:
            output = {'error': str(exc)}
    elif sys.argv[1] == 'rubric-ledger':
        output = build_rubric_content(audit_state(request), DECISION_CHECKLIST)
    elif sys.argv[1] == 'report':
        payload = normalize_report_sources(request['payload'], request['findings'], request['ledger'])
        sources = set(payload['source_ids'])
        method, method_warnings = parse_method_understanding(payload.get('method_understanding'), sources)
        judgment = FinalJudgment(payload['report'], tuple(
            FinalJudgmentFinding(item['text'], (), conclusion_caveat(item), tuple(item['source_finding_ids']))
            for item in payload.get('conclusions', [])
        ), method_understanding=method)
        judgment = _attach_finding_provenance(
            {**payload, 'key_findings': payload.get('conclusions', [])}, judgment,
            [item['id'] for item in request['findings']], require_method_understanding=True,
        )
        checked = check_detail_retention(judgment, payload.get('detail_dispositions', []),
                                         request['ledger'], audit_state(request))
        output = {'source_ids': payload['source_ids'], 'conclusions': payload['conclusions'],
                  'finding_dispositions': [asdict(item) for item in checked.finding_dispositions],
                  'provenance_status': checked.provenance_status, 'provenance_warnings': checked.provenance_warnings,
                  'method_understanding': asdict(method) if method else None,
                  'detail_dispositions': checked.detail_dispositions,
                  'detail_retention_status': checked.detail_retention_status,
                  'detail_retention_warnings': checked.detail_retention_warnings,
                  'method_understanding_warnings': method_warnings,
                  'human_review_warnings': checked.human_review_warnings}
    else:
        output = parse_evidence(request)
    print(json.dumps(output))
