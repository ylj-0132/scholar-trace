import { execFile } from 'node:child_process'
import { randomUUID } from 'node:crypto'
import { writeFile } from 'node:fs/promises'
import { promisify } from 'node:util'
import { createAudit, MAX_ROUNDS } from './workflow.mjs'

const executeFile = promisify(execFile)
export const inject = ['tools', 'subagents', 'attachments', 'sessionQuery']

export const locatorSchema = {
  type: 'object', properties: { pages: { type: 'array', items: { type: 'integer' } } }, required: ['pages'],
}
const evidenceSchema = {
  type: 'object', properties: { findings: { type: 'array', items: {
    type: 'object', properties: {
      finding: { type: 'string' }, pages: { type: 'array', items: { type: 'integer' } },
      evidence: { type: 'array', items: { type: 'object', properties: {
        content: { type: 'string' }, evidence_type: { type: 'string' }, locator: { type: 'string' },
      }, required: ['content', 'evidence_type', 'locator'] } },
      caveat: { type: 'string' },
      content_rubric_ids: { type: 'array', items: { type: 'string' } },
      prior_finding_ids: { type: 'array', items: { type: 'string' } },
      key_details: { type: 'array', items: { type: 'object', properties: {
        text: { type: 'string' }, rubric_id: { type: 'string' }, destination: { type: 'string' },
      }, required: ['text', 'rubric_id', 'destination'] } },
    }, required: ['finding', 'pages', 'evidence', 'caveat'],
  } }, suggested_questions: { type: 'array', items: { type: 'string' } } }, required: ['findings'],
}
const instructions = {
  locator: 'Choose 1–10 relevant PDF pages from the index. Submit them through structured_output.',
  evidence: 'Call read_evidence_pages with the supplied page numbers before answering. Submit findings through structured_output, with PDF pages and evidence locators. Include applicable content rubric IDs, grounded key details and links to supplied prior findings.',
  reflection: 'Analyze only the supplied findings. Identify gaps or relationships and cite finding IDs. Return a JSON object.',
  synthesis: 'Use the supplied history to write a report. Return report, source_ids, conclusions with text and source_finding_ids, method_understanding sections, finding_dispositions with a status and reason for every finding, and detail_dispositions tracing active details to their report destinations.',
}

export function rolePrompt(config, role, input) {
  return JSON.stringify({ role, instruction: instructions[role], role_guidance: config.roleGuidance?.[role], ...input })
}

export function apply(ctx, config) {
  registerAudit(ctx, config)
}

export function registerAudit(ctx, config, workflowLocators) {
  let audit
  let root
  let activeSignal
  let traceExport
  let decidedCall
  let rootHalted = false
  let currentActionId
  function haltRoot(session, code, round = null) {
    rootHalted = true
    session.append('scholartrace/audit-failed', { code, callId: currentActionId, round })
  }
  ctx.on('agent/pre-step', ({ agent }, next) =>
    rootHalted && agent.session.id === config.rootId ? { kind: 'reject' } : next())
  const grants = new Map()
  ctx.tools.guard(exec => {
    const grant = grants.get(exec.agent?.session.id)
    if (exec.name !== 'structured_output' || !grant) return
    if (!grant.read.size) return 'Call read_evidence_pages successfully before submitting findings.'
    const findings = exec.arguments?.findings
    if (Array.isArray(findings) && findings.some(finding =>
      Array.isArray(finding?.pages) && finding.pages.some(page =>
        Number.isSafeInteger(page) && !grant.read.has(page)))) {
      return 'Findings may cite only pages successfully read with read_evidence_pages.'
    }
  })
  ctx.on('tools/result', (exec, result) => {
    if (exec.name !== 'read_evidence_pages' || result.isError) return
    const grant = grants.get(exec.agent?.session.id)
    if (grant) for (const page of exec.arguments.pages) grant.read.add(page)
  })
  async function applyContract(kind, input, signal) {
    const pending = executeFile(config.python, ['-B', config.contractBridge, kind], {
      encoding: 'utf8', signal, maxBuffer: 16 * 1024 * 1024,
      env: { ...process.env, PYTHONPATH: config.source, PYTHONIOENCODING: 'utf-8' },
    })
    pending.child.stdin.on('error', error => {
      if (error.code !== 'EPIPE') pending.child.kill()
    })
    pending.child.stdin.end(JSON.stringify(input))
    return JSON.parse((await pending).stdout)
  }

  const isAuditCall = event => event.type === 'tool/call' && event.data.name === 'audit_action'
  function resultForCall(events, call) {
    return events.find(event => event.type === 'tool/result' &&
      event.sourceEventSeqs?.includes(call.seq) && event.data.message.toolCallId === call.data.callId)
  }

  function decodeCheckpoint(result) {
    const [block] = result.data.message.content
    if (block?.type !== 'text') throw new Error('invalid_audit_checkpoint')
    const { checkpoint_version: version, paper_sha256: paper, ...state } = JSON.parse(block.text)
    if (version !== 1 || paper !== config.paperSha256)
      throw new Error('incompatible_audit_checkpoint')
    if (!Number.isSafeInteger(state.round) || state.round < 1 || state.round > MAX_ROUNDS ||
        !['running', 'decided', 'needs_human', 'budget_exhausted'].includes(state.status) ||
        !Array.isArray(state.findings) || !Array.isArray(state.reflections) ||
        !Array.isArray(state.locator_workflows)) throw new Error('invalid_audit_checkpoint')
    return state
  }

  async function restoreAudit(session, currentCallId) {
    const { events, inheritedEventCount } = await ctx.sessionQuery.readSession(session.id)
    const ownEvents = events.slice(inheritedEventCount)
    const boundary = ownEvents.findLastIndex(event => isAuditCall(event) && event.data.callId === currentCallId)
    if (boundary < 0) throw new Error('audit_call_missing')
    const previous = ownEvents.slice(0, boundary).findLast(isAuditCall)
    if (!previous) return undefined
    const result = resultForCall(ownEvents, previous)
    if (result?.data.message.isError !== false) throw new Error('audit_round_without_checkpoint')
    return decodeCheckpoint(result)
  }

  async function traceAudit(sessionId, checkpointSeq, state) {
    const checkpoint = await ctx.sessionQuery.traceEvent({ sessionId, seq: checkpointSeq })
    const findings = new Map(state.findings.map(finding => [finding.id, finding]))
    const lineage = await ctx.sessionQuery.traceSession(sessionId)
    if (!lineage.complete || lineage.root.header.id !== sessionId) throw new Error('audit_lineage_incomplete')
    const children = new Set(lineage.descendants.map(child => child.session.header.id))
    const sourceFindings = state.report.source_ids.map(id => {
      const finding = findings.get(id)
      if (!finding) throw new Error('unknown_finding')
      if (!children.has(finding.session_id) || !children.has(finding.locator_session_id))
        throw new Error('finding_session_missing')
      return finding
    })
    const byEvidence = new Map()
    for (const { session_id: evidenceId } of sourceFindings) {
      if (byEvidence.has(evidenceId)) continue
      const { events: evidenceEvents } = await ctx.sessionQuery.readSession(evidenceId)
      const reads = []
      for (const call of evidenceEvents.filter(event =>
        event.type === 'tool/call' && event.data.name === 'read_evidence_pages')) {
        const result = resultForCall(evidenceEvents, call)
        if (result?.data.message.isError !== false) continue
        const link = await ctx.sessionQuery.traceEvent({ sessionId: evidenceId, seq: result.seq })
        if (!link.sourceEventSeqs.includes(call.seq)) throw new Error('read_trace_source_missing')
        reads.push({ call_seq: call.seq, result_seq: result.seq, pages: JSON.parse(call.data.arguments).pages })
      }
      byEvidence.set(evidenceId, reads)
    }
    const sources = sourceFindings.map(finding => {
      const reads = byEvidence.get(finding.session_id).filter(read =>
        read.pages.some(page => finding.pages.includes(page)))
      if (!finding.pages.every(page => reads.some(read => read.pages.includes(page))))
        throw new Error('finding_read_missing')
      return { finding_id: finding.id, pages: finding.pages, session_id: finding.session_id,
        locator_session_id: finding.locator_session_id, reads }
    })
    return { root_session_id: sessionId, round: state.round, status: state.status,
      checkpoint_seq: checkpointSeq, checkpoint_source_seqs: checkpoint.sourceEventSeqs, sources }
  }

  if (config.tracePath) {
    ctx.on('session/event', (session, event) => {
      if (session.id !== config.rootId || !decidedCall || event.type !== 'tool/result' ||
          event.data.message.toolCallId !== decidedCall || event.data.message.isError) return
      decidedCall = undefined
      const state = decodeCheckpoint(event)
      if (!['decided', 'budget_exhausted'].includes(state.status)) return
      traceExport = traceAudit(session.id, event.seq, state)
        .then(value => writeFile(config.tracePath, JSON.stringify(value, null, 2), 'utf8'))
        .catch(error => ctx.logger.warn(`scholartrace evidence trace: ${error.message}`))
    })
    ctx.on('session/flush', session => session.id === config.rootId ? traceExport : undefined)
  }

  ctx.tools.register({
    name: 'read_evidence_pages',
    description: 'Read authorized PDF pages as text and images.',
    parameters: { type: 'object', properties: { pages: { type: 'array', items: { type: 'integer' } } }, required: ['pages'] },
    output: {
      schema: { type: 'object', properties: { blocks: { type: 'array', items: {} } }, required: ['blocks'] },
      render: (_, value) => value.blocks,
    },
    async execute({ pages }, exec) {
      const grant = grants.get(exec.agent?.session.id)
      if (!grant || !Array.isArray(pages) || !pages.length ||
          new Set(pages).size !== pages.length || pages.some(page => !grant.allowed.has(page))) {
        throw new Error('page_not_authorized')
      }
      const { stdout } = await executeFile(config.python, ['-B', config.bridge, config.pdf, ...pages.map(String)],
        { encoding: 'utf8', maxBuffer: 32 * 1024 * 1024, signal: exec.signal,
          env: { ...process.env, PYTHONPATH: config.source } })
      const blocks = JSON.parse(stdout)
      const images = await ctx.attachments.saveImages(blocks.filter(b => b.type === 'image')
        .map(b => ({ data: Buffer.from(b.data, 'base64'), mediaType: b.mimeType })))
      let next = 0
      return { blocks: blocks.map(block => block.type === 'text' ? block :
        { type: 'image', attachment: images[next++] }) }
    },
  }, { when: ({ agent }) => grants.has(agent.session.id) })

  async function spawn(parent, signal, role, input) {
    const originalInput = input
    if (role === 'reflection' && input.selection) {
      const { selection, findings, focus } = input
      const context = await applyContract('reflection', { ...selection, findings }, signal)
      input = { ...context, focus }
    }
    const ledger = role === 'synthesis' ? await applyContract('rubric-ledger', input, signal) : undefined
    if (ledger) input = { ...input, rubric_content: ledger }
    const prompt = [{ type: 'text', text: rolePrompt(config, role, input) }]
    const outputSchema = role === 'locator' ? locatorSchema : role === 'evidence' ? evidenceSchema : undefined
    const childId = randomUUID()
    const grant = role === 'evidence' ? { allowed: new Set(input.pages), read: new Set() } : undefined
    if (grant) grants.set(childId, grant)
    try {
      const child = await ctx.subagents.startActivation({
        provider: 'spawn', label: role, parent, prompt, signal, delivery: 'caller', maxDepth: 1,
        agentPreset: role, childId,
        agentOptions: config.roleModels ? { model: config.roleModels[role] } : undefined,
        ...(outputSchema ? { outputSchema } : {}),
      })
      const cancel = () => child.dispose().catch(() => {})
      signal.addEventListener('abort', cancel, { once: true })
      try {
        if (signal.aborted) await child.dispose()
        const result = await child.result
        if (result.stopReason !== 'completed') throw new Error(`${role}:${result.stopReason}`)
        const value = outputSchema ? result.structured
          : JSON.parse(result.output.filter(b => b.type === 'text').map(b => b.text).join(''))
        if (!value || Array.isArray(value) || typeof value !== 'object') throw new Error('invalid_role_output')
        if (grant && Array.isArray(value.findings) && value.findings.some(finding =>
          Array.isArray(finding.pages) && finding.pages.some(page => !grant.read.has(page)))) {
          throw new Error('finding_cites_unread_page')
        }
        let accepted = value
        if (grant) accepted = await applyContract('evidence', { payload: value, ...input }, signal)
        if (role === 'reflection') {
          if (typeof value.reflection_memo !== 'string' || !value.reflection_memo.trim())
            throw new Error('missing_reflection_memo')
          const findingIds = input.findings.map(finding => finding.id)
          accepted = { ...value, trigger: input.overview ? 'post_method_model' : 'master_requested',
            reflected_finding_ids: originalInput.findings.map(f => f.id),
            context_rubric_ids: originalInput.selection?.rubric_ids ?? [],
            context_diagnostics: input.context_diagnostics ?? [],
            context_mode: input.context_mode ?? 'full-history', context_finding_ids: findingIds }
        }
        if (ledger) {
          const retention = await applyContract('report', { ...originalInput, payload: value, ledger }, signal)
          accepted = { ...value, ...retention, rubric_content: ledger }
        }
        return { ...accepted, ...(grant ? { read_pages: [...grant.read] } : {}), session_id: child.childId }
      } finally {
        signal.removeEventListener('abort', cancel)
      }
    } finally {
      grants.delete(childId)
    }
  }
  ctx.tools.register({
    name: 'audit_action',
    description: 'Master only. Execute one bounded ScholarTrace action and return committed state.',
    parameters: { type: 'object', required: ['kind'], properties: {
      kind: { type: 'string' },
      questions: { type: 'array', items: { type: 'string' } },
      related_finding_ids: { type: 'array', items: { type: 'array', items: { type: 'string' } } },
      task_rubric_ids: {
        type: 'array',
        description: 'Optional. Supply one list per question, in order. Choose zero, one or two distinct rubric IDs per list.',
        items: { type: 'array', maxItems: 2, uniqueItems: true,
          items: { type: 'string', enum: config.roleGuidance?.evidence?.rubric_ids } },
      },
      focus: { type: 'string' },
    reflection_rubric_ids: { type: 'array', items: { type: 'string' } },
    reflection_finding_ids: { type: 'array', items: { type: 'string' } },
    assessment: { type: 'string' },
    method_review: { type: 'object', additionalProperties: true },
    rubric_updates: { type: 'array', items: { type: 'object', additionalProperties: true } },
    rubric_links: { type: 'array', items: { type: 'object', additionalProperties: true } },
    detail_updates: { type: 'array', items: { type: 'object', additionalProperties: true } },
    } },
    output: { schema: { type: 'string' }, render: (_, text) => [{ type: 'text', text }] },
    async execute(args, exec) {
      if (!exec.agent || exec.agent.session.id !== config.rootId) throw new Error('master_only')
      if ((root && exec.agent !== root) || activeSignal) throw new Error('master_action_in_progress')
      activeSignal = exec.signal
      currentActionId = exec.callId
      try {
        if (!audit) {
          let restoredState
          try {
            restoredState = await restoreAudit(exec.agent.session, exec.callId)
          } catch (error) {
            haltRoot(exec.agent.session, 'restore_failed')
            throw error
          }
          root = exec.agent
          audit = createAudit((role, input) => spawn(root, activeSignal, role, input),
            config.pageCount, config.overview, config.pageIndex,
            workflowLocators && (questions => workflowLocators(questions, root, activeSignal)),
            restoredState, config.workerParallelism,
            config.requireMethodReview ? data => applyContract('method-review', data, activeSignal) : undefined,
            round => haltRoot(root.session, 'round_failed', round))
        }
        let taskRubrics
        if (args.task_rubric_ids) {
          if (!args.questions || args.questions.length !== args.task_rubric_ids.length)
            throw new Error('invalid_task_rubric_ids: supply one list per question in the same order, or omit the field.')
          const validated = await applyContract('tasks', { rubric_ids: args.task_rubric_ids }, activeSignal)
          if (validated.error) throw new Error(validated.error)
          taskRubrics = validated.rubric_ids
        }
        const state = await audit({ ...args, taskRubrics, reflectionMode: config.reflectionContextMode ?? 'rubric-union' })
        if (config.tracePath && ['decided', 'budget_exhausted'].includes(state.status)) decidedCall = exec.callId
        return JSON.stringify({ ...state, checkpoint_version: 1, paper_sha256: config.paperSha256 })
      } finally {
        activeSignal = undefined
        currentActionId = undefined
      }
    },
  }, { when: ({ agent }) => agent.session.id === config.rootId })
}
