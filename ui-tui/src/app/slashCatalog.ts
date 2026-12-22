import type { CommandsCatalogResponse } from '@hermes/shared/gateway-types'
import { useStore } from '@nanostores/react'
import { atom } from 'nanostores'
import { useEffect } from 'react'

import { t } from '../i18n/runtime.js'
import { rpcErrorMessage } from '../lib/rpc.js'
import type { SlashCatalog } from '../types.js'

import type { GatewayRpc } from './interfaces.js'
import { turnController } from './turnController.js'
import { $uiState } from './uiStore.js'

type SetCatalog = (catalog: null | SlashCatalog) => void

/** The one catalog load whose reply may be shown. `again`: `skills.changed` arrived after its request
 *  went out, so the reply may predate that change and one more request follows. */
interface CatalogFlight {
  again: boolean
  /** Started by opening the menu on an incomplete catalog. */
  retrying: boolean
  rpc: GatewayRpc
  sid: null | string
}

const RETRY_FIRST_MS = 30_000
const RETRY_MAX_MS = 300_000

let flight: CatalogFlight | null = null

/** Set while the live session's catalog is incomplete: opening the menu after `at` loads it again. */
let retry: { at: number; delayMs: number; rpc: GatewayRpc; setCatalog: SetCatalog; sid: null | string } | null = null

/** The skill rows on screen and their session; an incomplete answer with no skills must not blank them. */
let skillsShown: { rows: [string, string][]; sid: null | string } | null = null

/** The skill rows of `r.pairs`. They come last, so a quick command of the same name does not win. */
function skillRows(r: CommandsCatalogResponse): [string, string][] {
  const last = new Map(r.pairs)

  return Object.keys(r.skills ?? {}).map(name => [name, last.get(name) ?? ''])
}

function applyReply(r: CommandsCatalogResponse | null, own: CatalogFlight, setCatalog: SetCatalog) {
  const { rpc, sid } = own
  const incomplete = r?.skills_incomplete === true

  if (r?.pairs) {
    // `skills_incomplete` is about skills alone: every other command in the answer is current.
    const kept = incomplete && !r.skill_count && skillsShown?.sid === sid ? skillsShown.rows : []

    skillsShown = { rows: kept.length ? kept : skillRows(r), sid }
    setCatalog({
      canon: r.canon ?? {},
      categories: r.categories ?? [],
      commands: r.commands ?? {},
      pairs: [...r.pairs, ...kept],
      retired: r.retired ?? {},
      skillCount: r.skill_count || kept.length,
      sub: r.sub ?? {}
    })
  }

  if (r?.pairs && !incomplete) {
    retry = null
  } else if (incomplete && !retry) {
    retry = { at: performance.now() + RETRY_FIRST_MS, delayMs: RETRY_FIRST_MS, rpc, setCatalog, sid }
  } else if (retry && own.retrying) {
    retry.at = performance.now() + retry.delayMs // the pause runs from the failed answer, not the request
  }

  if (r?.pairs && r.warning) {
    turnController.pushActivity(r.warning, 'warn')
  }
}

async function fetchCatalog(rpc: GatewayRpc, sid: null | string, setCatalog: SetCatalog, retrying: boolean) {
  const own: CatalogFlight = { again: false, retrying, rpc, sid }
  const current = () => flight === own && $uiState.get().sid === sid

  flight = own

  if (retry?.sid !== sid) {
    retry = null
  }

  do {
    own.again = false

    try {
      const r = await rpc<CommandsCatalogResponse>('commands.catalog', sid ? { session_id: sid } : {})

      if (current()) {
        applyReply(r, own, setCatalog)
      }
    } catch (e) {
      if (current()) {
        applyReply(null, own, setCatalog)
        turnController.pushActivity(t('gatewayMsg.startup.commandCatalogUnavailable', rpcErrorMessage(e)), 'info')
      }
    }
  } while (own.again && current())

  if (flight === own) {
    flight = null
  }
}

/** `commands.catalog` bound to `sid` when there is one: project-local skills follow the session's repo,
 *  so the catalog is reloaded whenever the live session or connection changes. This load replaces any
 *  other still running (its connection may be gone); a reply that is no longer the newest load's, or is
 *  for a session that is no longer the live one, is dropped. */
export function loadSlashCatalog(rpc: GatewayRpc, sid: null | string, setCatalog: SetCatalog): Promise<void> {
  if (retry) {
    retry = { at: performance.now() + RETRY_FIRST_MS, delayMs: RETRY_FIRST_MS, rpc, setCatalog, sid: retry.sid }
  }

  return fetchCatalog(rpc, sid, setCatalog, false)
}

/** `skills.changed`: a skill was installed or removed from another terminal. Refetch the palette
 *  from the gateway, which rescans; this client never reads the skills dir itself. Notices that arrive
 *  during a load share one more request after it. True when handled. */
export function refreshSlashCatalogOnSkillsChange(ev: { type: string }, rpc: GatewayRpc, setCatalog: SetCatalog): boolean {
  if (ev.type !== 'skills.changed') {
    return false
  }

  const { sid } = $uiState.get()

  if (flight?.sid === sid && flight.rpc === rpc) {
    flight.again = true
  } else {
    void fetchCatalog(rpc, sid, setCatalog, false)
  }

  return true
}

/** The user opened the slash menu. When the catalog on screen is incomplete and its pause is over, load it
 *  once more; each further failure doubles the pause. Nothing retries on a timer or per keystroke. */
export function retryIncompleteSlashCatalog(): void {
  const { gatewayConnected, sid } = $uiState.get()

  if (!retry || retry.sid !== sid || gatewayConnected === false || performance.now() < retry.at) {
    return
  }

  if (flight?.sid === sid) {
    return // the load already running answers this one
  }

  retry.delayMs = Math.min(retry.delayMs * 2, RETRY_MAX_MS)
  void fetchCatalog(retry.rpc, sid, retry.setCatalog, true)
}

/** The slash catalog for the live session (or the launch workspace before one exists). */
export const $slashCatalog = atom<null | SlashCatalog>(null)

export const setSlashCatalog = (next: null | SlashCatalog) => $slashCatalog.set(next)

/** The slash catalog, reloaded for each live session while connected; the gateway-ready load covers the
 *  pre-session one. */
export function useSlashCatalog(rpc: GatewayRpc) {
  const catalog = useStore($slashCatalog)
  const { gatewayConnected, sid } = useStore($uiState)

  useEffect(() => {
    if (sid && gatewayConnected !== false) {
      void loadSlashCatalog(rpc, sid, setSlashCatalog)
    }
  }, [rpc, sid, gatewayConnected])

  return catalog
}
