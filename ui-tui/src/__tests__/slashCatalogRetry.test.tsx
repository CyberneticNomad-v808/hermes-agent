import { PassThrough } from 'node:stream'

import { renderSync, Text } from '@hermes/ink'
import type { CommandsCatalogResponse } from '@hermes/shared/gateway-types'
import React from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { GatewayRpc } from '../app/interfaces.js'
import { $slashCatalog, refreshSlashCatalogOnSkillsChange, setSlashCatalog, useSlashCatalog } from '../app/slashCatalog.js'
import { patchUiState, resetUiState } from '../app/uiStore.js'
import { useComposerState } from '../app/useComposerState.js'

type Reply = CommandsCatalogResponse & { skills_incomplete?: boolean }

const reply = (skills: string[], incomplete?: boolean): Reply => ({
  canon: Object.fromEntries(skills.map(skill => [skill, skill])),
  pairs: skills.map(skill => [skill, 'skill']),
  skill_count: skills.length,
  ...(incomplete === undefined ? {} : { skills_incomplete: incomplete })
})

/** The real composer, completion and catalog hooks in one Ink app, over a gateway whose
 *  `commands.catalog` answers are released by hand. */
function mountTui() {
  const pending: { release: (r: null | Reply) => void; sid: unknown }[] = []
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
    release: async (r: null | Reply) => { pending.shift()!.release(r); await settle() },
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

const shown = () => Object.keys($slashCatalog.get()?.canon ?? {})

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
    await tui.release(reply(['/kept', '/back'], false))
    expect(shown()).toEqual(['/kept', '/back'])

    tui.advance(600_000)
    await tui.type('', '/')
    expect(tui.requests()).toBe(4)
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
