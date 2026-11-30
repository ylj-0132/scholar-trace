// Experimental batch locator used by the Workflow/Spawn comparison.
import { inject as auditServices, locatorSchema, registerAudit, rolePrompt } from '../../src/deep_research/dsh/plugin.mjs'

export const inject = [...auditServices, 'workflowEngine']

const locatorScript = `return await parallel(args.tasks.map(({ prompt, label }) =>
  () => agent(prompt, { label, schema: args.schema })))`

export function apply(ctx, config) {
  const workflowChildren = new Map()
  ctx.on('workflow/agent-start', (run, child) => {
    workflowChildren.get(run.id)?.set(child.label, child.childId)
  })

  async function locateBatch(questions, parent, signal) {
    const tasks = questions.map((question, index) => ({
      label: `locator-${index + 1}`,
      prompt: rolePrompt(config, 'locator', { question, pageIndex: config.pageIndex, pageCount: config.pageCount }),
    }))
    const run = ctx.workflowEngine.start({
      meta: { name: 'scholartrace-locators', description: 'Locate pages for independent reading questions.' },
      script: locatorScript, args: { tasks, schema: locatorSchema }, parent,
      signal, maxTotalAgents: tasks.length,
    })
    const children = new Map()
    workflowChildren.set(run.id, children)
    try {
      const result = await run.result
      if (result.stopReason !== 'completed') throw new Error(`locator_workflow:${result.stopReason}:${result.error}`)
      if (result.agentsStarted !== tasks.length || !Array.isArray(result.value) || result.value.length !== tasks.length)
        throw new Error('invalid_locator_workflow_batch')
      const locations = result.value.map((output, index) => {
        const sessionId = children.get(tasks[index].label)
        if (!output || !sessionId) throw new Error('locator_workflow_child_failed')
        return { pages: output.pages, session_id: sessionId }
      })
      return { run_id: run.id, locations }
    } finally {
      workflowChildren.delete(run.id)
      await run.dispose()
    }
  }

  registerAudit(ctx, config, locateBatch)
}
