import test from 'node:test'
import assert from 'node:assert/strict'
import { createAudit } from '../../src/deep_research/dsh/workflow.mjs'
import { apply, inject } from '../../src/deep_research/dsh/plugin.mjs'

test('default locator spawns submit the same schema and hand each result straight to Evidence', async () => {
  const tools = new Map()
  const started = []
  let releaseSlow
  const slow = new Promise(resolve => { releaseSlow = resolve })
  const session = { id: 'root', append() {} }
  const ctx = {
    on() {},
    tools: { guard() {}, register(tool) { tools.set(tool.name, tool) } },
    sessionQuery: { async readSession() {
      return { inheritedEventCount: 0, events: [
        { type: 'tool/call', data: { name: 'audit_action', callId: 'read' } },
      ] }
    } },
    subagents: { async startActivation(options) {
      const task = JSON.parse(options.prompt[0].text)
      started.push({ task, schema: options.outputSchema })
      const pages = task.question === 'slow' ? [2] : [1]
      const result = task.role === 'locator'
        ? Promise.resolve(task.question === 'slow' ? slow : undefined).then(() => ({
          stopReason: 'completed', structured: { pages },
        }))
        : { stopReason: 'failed' }
      return { childId: options.childId, result, async dispose() {} }
    } },
  }
  assert.ok(!inject.includes('workflowEngine'))
  for (const questions of [['only'], ['slow', 'fast']]) {
    started.length = 0
    apply(ctx, { rootId: session.id, pageCount: 2 })
    const exec = { agent: { session }, callId: 'read', signal: new AbortController().signal }
    const attempt = assert.rejects(tools.get('audit_action').execute({ kind: 'READ_PAPER', questions }, exec),
      /evidence:failed/)
    await new Promise(resolve => setImmediate(resolve))
    try {
      const locators = started.filter(({ task }) => task.role === 'locator')
      assert.deepEqual(locators.map(({ task }) => task.question), questions)
      assert.ok(locators.every(({ schema }) => schema.properties.pages.items.type === 'integer'))
      const evidence = started.filter(({ task }) => task.role === 'evidence')
      assert.deepEqual(evidence.map(({ task }) => [task.question, task.pages]), [[questions.at(-1), [1]]])
    } finally {
      if (questions.length === 2) releaseSlow()
      await attempt
    }
  }
})

test('workflow locator results keep their question and session through the evidence step', async () => {
  const audit = createAudit(async (role, input) => {
    if (role === 'reflection') return {}
    assert.equal(role, 'evidence')
    assert.equal(input.pages[0], input.question === 'first' ? 2 : 1)
    return { findings: [{ pages: input.pages, text: input.question }] }
  }, 2, '', 'index', async questions => {
    assert.deepEqual(questions, ['first', 'second'])
    return { run_id: 'workflow', locations: [
      { pages: [2], session_id: 'locator-2' }, { pages: [1], session_id: 'locator-1' },
    ] }
  })
  const result = await audit({ kind: 'READ_PAPER', questions: ['first', 'second'] })
  assert.deepEqual(result.findings.map(f => f.locator_session_id), ['locator-2', 'locator-1'])
  assert.deepEqual(result.locator_workflows, [{ round: 1, run_id: 'workflow' }])
})

test('automatic review, snapshot isolation and terminal state', async () => {
  const audit = createAudit(async (role, input) => {
    if (role === 'locator') return { pages: [1] }
    if (role === 'evidence') return { findings: [{ pages: [1], text: input.question }] }
    if (role === 'reflection') return { observed: input.findings.map(f => f.text) }
    return { report: 'done', source_ids: input.findings.map(f => f.id) }
  }, 2)
  await assert.rejects(audit({ kind: 'DECIDE' }))
  const first = await audit({ kind: 'READ_PAPER', questions: ['first'] })
  assert.deepEqual(first.reflections[0].observed, ['first'])
  const joined = await audit({ kind: 'READ_PAPER_AND_REFLECT', questions: ['second'] })
  assert.deepEqual(joined.reflections[1].observed, ['first'])
  assert.equal(joined.findings.length, 2)
  assert.equal((await audit({ kind: 'DECIDE' })).status, 'decided')
  await assert.rejects(audit({ kind: 'READ_PAPER', questions: ['late'] }))
})

test('rejects parallel reentry and produces a report on exhaustion', async () => {
  const audit = createAudit(async (role, input) => role === 'locator' ? { pages: [1] }
    : role === 'evidence' ? { findings: [{ pages: [1], text: 'fact' }] }
    : role === 'synthesis' ? { report: 'done', source_ids: input.findings.map(f => f.id) } : {}, 1)
  const running = audit({ kind: 'READ_PAPER', questions: ['bounded'] })
  await assert.rejects(audit({ kind: 'NEEDS_HUMAN' }))
  await running
  let last
  for (let i = 0; i < 4; i++) last = await audit({ kind: 'READ_PAPER', questions: ['next'] })
  assert.equal(last.status, 'budget_exhausted')
  assert.equal(last.report.report, 'done')
  assert.equal(last.report.source_ids.length, 5)
  await assert.rejects(audit({ kind: 'DECIDE' }), /budget_exhausted/)
})

test('a child failure settles the whole batch and stops the audit', async () => {
  let completedSibling = false
  const audit = createAudit(async (role, task) => {
    if (role === 'locator') return { pages: task.question === 'invalid' ? [3] : [1] }
    await new Promise(resolve => setImmediate(resolve))
    completedSibling = true
    return { findings: [{ pages: [1], text: 'fact' }] }
  }, 2)
  await assert.rejects(audit({ kind: 'READ_PAPER', questions: ['invalid', 'valid'] }), /invalid_locator_pages/)
  assert.equal(completedSibling, true)
  await assert.rejects(audit({ kind: 'NEEDS_HUMAN' }), /failed/)
})
