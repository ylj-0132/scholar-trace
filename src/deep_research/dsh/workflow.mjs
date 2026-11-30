export const MAX_ROUNDS = 5
const DEFAULT_WORKERS = 2

export function createAudit(runRole, pageCount, overview = '', pageIndex = '', locateBatch, restoredState, maxWorkers = DEFAULT_WORKERS, checkReview, onRoundFailure) {
  let state = restoredState ?? { status: 'running', round: 0, findings: [], reflections: [],
    report: null, locator_workflows: [] }
  let busy = false

  async function synthesize(findings, reflections, actions) {
    const report = await runRole('synthesis', { findings, reflections, actions })
    if (typeof report.report !== 'string' || !report.report.trim() ||
        !Array.isArray(report.source_ids) || !report.source_ids.length ||
        report.source_ids.some(id => !findings.some(f => f.id === id)))
      throw new Error('invalid_report_sources')
    return report
  }

  async function read(question, round, task, snapshot, location, taskRubrics) {
    const located = location ? await location : await runRole('locator', { question, pageIndex, pageCount })
    const pages = located.pages
    if (!Array.isArray(pages) || pages.length < 1 || pages.length > 10 ||
        new Set(pages).size !== pages.length ||
        pages.some(p => !Number.isSafeInteger(p) || p < 1 || p > pageCount))
      throw new Error('invalid_locator_pages')
    const evidence = await runRole('evidence', { question, pages, prior: snapshot, task_rubric_ids: taskRubrics })
    if (!Array.isArray(evidence.findings) || evidence.findings.length === 0)
      throw new Error('missing_findings')
    return evidence.findings.map((finding, i) => {
      if (typeof finding.text !== 'string' || !finding.text.trim() ||
          !Array.isArray(finding.pages) || !finding.pages.length ||
          finding.pages.some(p => !pages.includes(p))) throw new Error('invalid_finding')
      return { ...finding, question, id: `r${round}-t${task}-f${i + 1}`,
        read_pages: evidence.read_pages, session_id: evidence.session_id, locator_session_id: located.session_id }
    })
  }

  return async function action({ kind, questions, focus, reflectionMode, taskRubrics = [], related_finding_ids: relatedIds, assessment,
    method_review, rubric_updates, detail_updates, rubric_links,
    reflection_rubric_ids: rubricIds = [], reflection_finding_ids: anchorIds = [] }) {
    let { status, findings, reflections, report, locator_workflows: locatorWorkflows } = state
    if (busy || status !== 'running') throw new Error(busy ? 'round_in_progress' : status)
    const reading = kind === 'READ_PAPER' || kind === 'READ_PAPER_AND_REFLECT'
    const review = kind === 'REFLECT' || kind === 'READ_PAPER_AND_REFLECT'
    if (!reading && !review && !['DECIDE', 'NEEDS_HUMAN'].includes(kind))
      throw new Error('invalid_action')
    if (reading && (!Array.isArray(questions) || questions.length < 1 ||
        questions.length > maxWorkers || questions.some(q => typeof q !== 'string' || !q.trim())))
      throw new Error('invalid_task_batch')
    if (relatedIds !== undefined && (!reading || !Array.isArray(relatedIds) ||
        relatedIds.length !== questions.length || relatedIds.some(ids => !Array.isArray(ids) ||
          ids.some(id => !findings.some(f => f.id === id)))))
      throw new Error('invalid_related_finding_ids')
    if (!reading && questions?.length) throw new Error('unexpected_tasks')
    if (review && (reflections.length !== 1 || !findings.length))
      throw new Error('reflection_not_available')
    if (kind === 'DECIDE' && !reflections.length) throw new Error('first_reflection_required')
    busy = true
    try {
      if (checkReview && (method_review || kind === 'DECIDE'))
        await checkReview({ method_review, kind, known_ids: findings.map(f => f.id) })
    } catch (error) {
      busy = false
      throw error
    }
    const round = state.round + 1
    const actions = [...(state.actions ?? []), { round, action: { kind, method_review, questions, related_finding_ids: relatedIds, taskRubrics, focus, reflection_rubric_ids: rubricIds,
      reflection_finding_ids: anchorIds, assessment: assessment ?? null,
      rubric_updates: rubric_updates ?? [], detail_updates: detail_updates ?? [], rubric_links: rubric_links ?? [] } }]
    try {
      if (kind === 'NEEDS_HUMAN') status = 'needs_human'
      else if (kind === 'DECIDE') {
        report = await synthesize(findings, reflections, actions)
        status = 'decided'
      } else {
        const snapshot = findings
        const batch = reading && questions.length > 1 && locateBatch
          ? locateBatch(questions) : undefined
        const tasks = reading ? questions.map((q, i) => read(q, round, i + 1,
          snapshot.filter(f => relatedIds?.[i]?.includes(f.id)),
          batch?.then(result => result.locations[i]), taskRubrics[i] ?? [])) : []
        if (review) tasks.push(runRole('reflection', { findings: snapshot, focus,
          selection: { mode: reflectionMode, rubric_ids: rubricIds, anchor_ids: anchorIds } }))
        const settled = await Promise.allSettled(tasks)
        const failure = settled.find(item => item.status === 'rejected')
        if (failure) throw failure.reason
        const results = settled.map(item => item.value)
        if (review) reflections = [...reflections, { ...results.pop(), available_after_round: round }]
        const updated = [...findings, ...results.flat()]
        if (reading && !reflections.length)
          reflections = [{ ...await runRole('reflection', { findings: updated, overview }), available_after_round: round }]
        findings = updated
        const runId = (await batch)?.run_id
        if (runId) locatorWorkflows = [...locatorWorkflows, { round, run_id: runId }]
      }
      if (round === MAX_ROUNDS && status === 'running') {
        report = await synthesize(findings, reflections, actions)
        status = 'budget_exhausted'
      }
      state = { status, round, findings, reflections, report, locator_workflows: locatorWorkflows, actions }
      return state
    } catch (error) {
      state = { ...state, round, status: 'failed' }
      onRoundFailure?.(round)
      throw error
    } finally {
      busy = false
    }
  }
}
