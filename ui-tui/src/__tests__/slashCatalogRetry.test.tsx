import { PassThrough } from 'node:stream'

import { renderSync, Text } from '@hermes/ink'
import type { CommandsCatalogResponse } from '@hermes/shared/gateway-types'
import React from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { GatewayRpc } from '../app/interfaces.js'
import { $slashCatalog, refreshSlashCatalogOnSkillsChange, setSlashCatalog, useSlashCatalog } from '../app/slashCatalog.js'
import { getTurnState } from '../app/turnStore.js'
import { patchUiState, resetUiState } from '../app/uiStore.js'
import { useComposerState } from '../app/useComposerState.js'


/** The gateway's own shape: skills are appended to `pairs` and named in `skills`, never in `canon`. */
const reply = (skills: string[], incomplete?: true, quick: string[] = []): CommandsCatalogResponse => ({
  canon: Object.fromEntries(quick.map(name => [name, name])),
  categories: [{ name: 'User commands', pairs: quick.map(name => [name, 'quick']) }],
  pairs: [...quick.map((name): [string, string] => [name, 'quick']), ...skills.map((name): [string, string] => [name, 'skill'])],
  skill_count: skills.length,
  skills: Object.fromEntries(skills.map(skill => [skill, { origin: 'local', usage: 0 }])),
  ...(incomplete === undefined ? {} : { skills_incomplete: incomplete })
})

/** The real composer, completion and catalog hooks in one Ink app, over a gateway whose
 *  `commands.catalog` answers are released by hand. */
function mountTui() {
  const pending: { release: (r: null | CommandsCatalogResponse) => void; sid: unknown }[] = []
  let requests = 0
  let clock = 0
  const realNow = performance.now.bind(performance)
  vi.spyOn(performance, 'now').mockImplementation(() => realNow() + clock)

  const request = vi.fn((method: string, params: { session_id?: string } = {}) => {
    if (method !== 'commands.catalog') {
      return Promise.resolve({ items: [] })
    }

    requests += 1

    return new Promise(resolve => pending.push({ release: resolve, sid: params.session_id }))
  })

  // SAFETY: the hooks under test only ever call `request`; its answers are shaped by the test.
  const rpc = request as unknown as GatewayRpc
  let composer!: ReturnType<typeof useComposerState>

  function Harness() {
    // SAFETY: a composer that never submits or pastes reads nothing else from its options.
    composer = useComposerState({ gw: { request }, submitRef: { current: vi.fn() }, sys: vi.fn() } as any)
    const catalog = useSlashCatalog(rpc)

    return <Text>{catalog?.skillCount ?? 'none'}</Text>
  }

  // SAFETY: Ink reads only the stream methods PassThrough has, plus the size given here.
  const streams = {
    stderr: new PassThrough() as any,
    stdin: new PassThrough() as any,
    stdout: Object.assign(new PassThrough(), { columns: 80, isTTY: false, rows: 20 }) as any
  }

  const app = renderSync(<Harness />, { ...streams, patchConsole: false })
  const settle = () => new Promise(resolve => setTimeout(resolve, 25))

  return {
    advance: (ms: number) => { clock += ms },
    notice: () => refreshSlashCatalogOnSkillsChange({ type: 'skills.changed' }, rpc, setSlashCatalog),
    pending,
    release: async (r: null | CommandsCatalogResponse) => { pending.shift()!.release(r); await settle() },
    requests: () => requests,
    settle,
    type: async (...inputs: string[]) => {
      for (const input of inputs) {
        composer.actions.setInput(input)
        await settle()
      }
    },
    unmount: () => app.unmount()
  }
}

const rows = () => ($slashCatalog.get()?.pairs ?? []).map(([name, kind]) => `${kind} ${name}`)
const shown = () => ($slashCatalog.get()?.pairs ?? []).map(([name]) => name)

describe('slash catalog in a mounted composer', () => {
  let tui: ReturnType<typeof mountTui>

  beforeEach(async () => {
    resetUiState()
    setSlashCatalog(null)
    patchUiState({ sid: 'a' })
    tui = mountTui()
    await vi.waitFor(() => expect(tui.pending).toHaveLength(1))
  })

  afterEach(() => {
    tui.unmount()
    vi.restoreAllMocks()
    resetUiState()
  })

  it('reloads an incomplete catalog only when the menu is opened again after the pause', async () => {
    await tui.release(reply(['/kept']))
    tui.notice()
    await tui.release(reply([], true))
    expect(shown()).toEqual(['/kept']) // an unreadable profile does not blank the menu

    await tui.type('/', '/k', '')
    expect(tui.requests()).toBe(2) // inside the pause

    await tui.type('/')
    tui.advance(31_000)
    await tui.type('/k', '/model', '/mode', '/m', '/')
    expect(tui.requests()).toBe(2) // typing in an open menu, and the clock alone, ask nothing

    await tui.type('', '/')
    expect(tui.requests()).toBe(3)
    await tui.type('', '/')
    expect(tui.requests()).toBe(3) // joins the load already running
    await tui.release(null)

    tui.advance(31_000)
    await tui.type('', '/')
    expect(tui.requests()).toBe(3) // the pause doubled
    tui.advance(30_000)
    await tui.type('', '/')
    expect(tui.requests()).toBe(4)
    await tui.release(reply(['/kept', '/back']))
    expect(shown()).toEqual(['/kept', '/back'])

    tui.advance(600_000)
    await tui.type('', '/')
    expect(tui.requests()).toBe(4)
  })

  it('keeps the skills but takes every other command from an incomplete answer without skills', async () => {
    await tui.release(reply(['/kept', '/same'], undefined, ['/removed', '/same']))

    // Two in a row: the second must still know the skills the first one kept.
    for (const quick of ['/added', '/newer']) {
      tui.notice()
      await tui.release({ ...reply([], true, [quick]), warning: `cannot read skills (${quick})` })
      expect(rows()).toEqual([`quick ${quick}`, 'skill /kept', 'skill /same'])
      expect($slashCatalog.get()).toMatchObject({
        canon: { [quick]: quick },
        categories: [{ name: 'User commands', pairs: [[quick, 'quick']] }],
        skillCount: 2
      })
      expect(getTurnState().activity.at(-1)?.text).toBe(`cannot read skills (${quick})`)
    }

    tui.notice()
    await tui.release(reply(['/part'], true, ['/newer']))
    expect(rows()).toEqual(['quick /newer', 'skill /part']) // a list that came with skills is shown as sent
    tui.notice()
    await tui.release(reply([], true))
    expect(rows()).toEqual(['skill /part'])

    tui.notice()
    await tui.release(reply(['/restored'], undefined, ['/newer']))
    expect(rows()).toEqual(['quick /newer', 'skill /restored'])
    tui.notice()
    await tui.release(reply([], undefined, ['/newer']))
    expect(rows()).toEqual(['quick /newer']) // a complete answer may really have none
    tui.notice()
    await tui.release(reply([], true, ['/newer']))
    expect(rows()).toEqual(['quick /newer'])
  })

  it("never shows one session's kept skills in another", async () => {
    await tui.release(reply(['/a-skill'], undefined, ['/a-quick']))
    patchUiState({ sid: 'b' })
    await vi.waitFor(() => expect(tui.pending).toHaveLength(1))
    await tui.release(reply([], true, ['/b-quick']))
    expect(rows()).toEqual(['quick /b-quick'])

    tui.notice()
    await tui.release(reply(['/b-skill'], undefined, ['/b-quick']))
    patchUiState({ sid: 'a' })
    await vi.waitFor(() => expect(tui.pending).toHaveLength(1))
    await tui.release(reply([], true, ['/a-new']))
    expect(rows()).toEqual(['quick /a-new'])
    tui.notice()
    await tui.release(reply(['/a-skill'], undefined, ['/a-new']))
    expect(rows()).toEqual(['quick /a-new', 'skill /a-skill'])
  })

  it('never retries for a gateway that does not send skills_incomplete', async () => {
    await tui.release({ ...reply([]), warning: 'skill discovery unavailable' })
    tui.advance(600_000)
    await tui.type('/', '', '/')
    expect(tui.requests()).toBe(1)
  })

  it('answers a burst of notices with one more load, which wins over the reply it interrupted', async () => {
    tui.notice()
    tui.notice()
    tui.notice()
    expect(tui.requests()).toBe(1)
    await tui.release(reply(['/old']))
    expect(tui.requests()).toBe(2)

    tui.notice() // newer than the second request too
    await tui.release(reply(['/older']))
    expect(tui.requests()).toBe(3)
    await tui.release(reply(['/new']))
    expect(shown()).toEqual(['/new'])
    expect(tui.requests()).toBe(3)
  })

  it('keeps loads, replies and the retry with their own session and connection', async () => {
    const first = tui.pending.shift()!
    tui.notice()
    patchUiState({ sid: 'b' })
    await vi.waitFor(() => expect(tui.pending).toHaveLength(1))
    patchUiState({ sid: 'a' })
    await vi.waitFor(() => expect(tui.pending).toHaveLength(2))
    expect(tui.pending.map(p => p.sid)).toEqual(['b', 'a'])

    tui.pending[1]!.release(reply(['/a-new'], true))
    await tui.settle()
    first.release(reply(['/a-old']))
    await tui.release(reply(['/b']))
    expect(shown()).toEqual(['/a-new'])
    expect(tui.requests()).toBe(3) // the first load's queued refresh was covered by the newer one

    tui.pending.length = 0
    patchUiState({ gatewayConnected: false })
    tui.advance(600_000)
    await tui.type('/')
    expect(tui.requests()).toBe(3) // nothing to ask while disconnected
    patchUiState({ gatewayConnected: true })
    await vi.waitFor(() => expect(tui.requests()).toBe(4)) // the reconnect load, not a retry
    await tui.release(reply(['/a-new'], true))

    patchUiState({ sid: 'b' })
    await vi.waitFor(() => expect(tui.requests()).toBe(5))
    await tui.release(reply(['/b']))
    tui.advance(600_000)
    await tui.type('', '/')
    expect(tui.requests()).toBe(5) // a's retry does not follow the user to b
  })
})