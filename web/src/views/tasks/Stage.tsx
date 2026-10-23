import { useEffect, useMemo, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { api } from '../../api/client'
import type { FunctionRef, Node, Tallies, Task } from '../../api/client'
import { computeById, freshest, useLibrary, useStore, useTasks } from '../../state/store'
import type { TaskFilters } from '../../state/store'
import { whereOf } from '../../state/functions'
import { usePolled } from '../../state/polled'
import { DAY, ago, dur, execsOf, ms, runOf } from '../../state/model'
import { Pill, TableScroll, useMeasure } from '../../ui/primitives'
import { PageHead, Actions, Facts } from '../../ui/head'
import { Icon } from '../../ui/icons'
import { openFunction, openRun, openWrite } from '../../sheets'

const NONE: never[] = []

const UNCOUNTED: Tallies = { tasks: { running: 0, queued: 0, failed: 0 }, functions: {}, finished_last_hour: 0, first_finished_at: null }

/** The width the card needs to hold the function list beside the tasks. */
const ROOM = 760

const attemptOf = (t: Task): number => t.executions.reduce((n, e) => Math.max(n, e.ordinal), 1)

/**
 * How many ranks a task reached: the executions it is drawn with, which for a broadcast are filled in
 * for the ranks the daemon has not recorded one on yet.
 */
export const ranksOf = (t: Task, nodes: readonly Node[] = []): number => new Set(execsOf(t, nodes).map((e) => e.rank)).size

/** Where a task went. A broadcast says how many ranks, unless nothing is left to count them on. */
export const dispatchLine = (t: Task, nodes: readonly Node[] = []): string => {
  if (t.dispatch === 'one') return 'one node'
  const ranks = ranksOf(t, nodes)
  const what = t.dispatch === 'all' ? 'every node' : 'stream'
  return ranks ? `${what}, ${ranks}` : what
}

/** The states worth a chip of their own; the rest are in the menu the last one opens. */
const SHOWN: readonly (readonly [TaskFilters['state'], string])[] = [
  ['all', 'All'],
  ['running', 'Running'],
  ['failed', 'Failed'],
  ['succeeded', 'Succeeded'],
]

const REST: readonly (readonly [TaskFilters['state'], string])[] = [
  ['queued', 'Queued'],
  ['cancelled', 'Cancelled'],
  ['timed_out', 'Timed out'],
  ['indeterminate', 'Indeterminate'],
]

const stateOf = (value: string): TaskFilters['state'] => [...SHOWN, ...REST].find(([state]) => state === value)?.[0] ?? 'all'

/**
 * What the queue is doing, counted by the daemon: in all and for each function, with the failures of the last day.
 *
 * The pace is how many tasks finished in the last hour over the time since the first of them. It runs up to now
 * rather than to the latest finish, so a fleet that stops finishing slows down here too; fewer than three is no
 * pace at all.
 */
function useQueue() {
  const counted = usePolled(async () => ({ at: Date.now(), tally: await api.tally(new Date(Date.now() - DAY).toISOString()) }), 'queue', {
    at: Date.now(),
    tally: UNCOUNTED,
  })
  return useMemo(() => {
    const { at, tally } = counted
    const pace = tally.finished_last_hour < 3 ? null : tally.finished_last_hour / (at - ms(tally.first_finished_at))
    return { tally, eta: pace === null ? null : (tally.tasks.running + tally.tasks.queued) / pace }
  }, [counted])
}

/** One task of the feed: the freshest copy the store has of it. */
function Row({ task }: { task: Task }) {
  const navigate = useNavigate()
  const t = useStore((s) => freshest(s, task))
  const c = useStore((s) => computeById(s, task.compute.id))
  const nodes = useStore((s) => s.nodes[task.compute.id]) ?? NONE
  const live = useStore((s) => s.computes.some((x) => x.id === task.compute.id))
  const attempt = attemptOf(t)
  const ran = runOf(t)
  return (
    <tr data-open="" onClick={() => navigate(`/tasks/${t.id}`)}>
      <td data-cell="fn" style={{ maxWidth: 300 }}>
        <Pill state={t.state} />
      </td>
      <td data-cell="where" className="nowrap">
        <b style={{ fontWeight: 600 }}>{c?.name ?? task.compute.name ?? task.compute.id}</b>
        {c && !live ? <span className="faint"> ended</span> : null}
      </td>
      <td data-cell="hide" className="sub nowrap">
        {dispatchLine(t, nodes)}
        {attempt > 1 ? `, attempt ${attempt}` : ''}
      </td>
      <td data-cell="hide" className="sub nowrap">
        {ago(ms(t.submitted_at))}
      </td>
      <td data-cell="took" className="right nowrap">
        {ran === null ? <span className="faint">—</span> : dur(ran)}
      </td>
    </tr>
  )
}

/** The functions the daemon holds, with what each of them is doing right now. */
function Library({ tally }: { tally: Tallies }) {
  const library = useLibrary()
  const f = useStore((s) => s.task)
  const setUi = useStore((s) => s.setUi)
  const pageLibrary = useStore((s) => s.pageLibrary)
  const rows = library?.items ?? NONE

  return (
    <div className="fnlist">
      {rows.map((fn) => {
        const up = tally.functions[fn.lineage]?.running ?? 0
        const bad = tally.functions[fn.lineage]?.failed ?? 0
        return (
          <button key={fn.lineage} className="fn" aria-selected={f.lineage === fn.lineage} onClick={() => setUi({ task: { ...f, lineage: fn.lineage } })}>
            <b>{fn.name ?? fn.sha256.slice(0, 8)}</b>
            <span className="cnts">
              {up ? (
                <span className="cnt running" data-tip={`${up} running`}>
                  <i />
                  {up}
                </span>
              ) : null}
              {bad ? (
                <span className="cnt failed" data-tip={`${bad} failed in the last day`}>
                  <i />
                  {bad}
                </span>
              ) : null}
            </span>
          </button>
        )
      })}
      {library?.cursor ? (
        <button className="fn" disabled={library.loading} onClick={() => void pageLibrary()}>
          <span className="sub">More functions</span>
        </button>
      ) : null}
      <button className="fnnew" onClick={() => openWrite()}>
        <Icon name="plus" />
        New function
      </button>
    </div>
  )
}

/** The function a name was picked from, where the list has to be a control instead of a column. */
function Picker() {
  const library = useLibrary()
  const f = useStore((s) => s.task)
  const setUi = useStore((s) => s.setUi)
  const pageLibrary = useStore((s) => s.pageLibrary)
  const rows = library?.items ?? NONE
  return (
    <span className="picker">
      <select
        className="search"
        aria-label="function"
        style={{ background: 'none', minWidth: 0, flex: 1, height: 28, padding: 0, fontWeight: 600 }}
        value={f.lineage ?? ''}
        onChange={(e) => setUi({ task: { ...f, lineage: e.target.value } })}
      >
        {rows.map((fn) => (
          <option key={fn.lineage} value={fn.lineage}>
            {fn.name ?? fn.sha256.slice(0, 8)}
          </option>
        ))}
      </select>
      {library?.cursor ? (
        <button className="btn sm ghost" disabled={library.loading} onClick={() => void pageLibrary()}>
          More
        </button>
      ) : null}
    </span>
  )
}

/** The newest upload of one function: the row the function list holds for it, else read on its own. */
function useNewest(lineage: string): FunctionRef | undefined {
  const listed = useStore((s) => s.library?.items.find((fn) => fn.lineage === lineage))
  const [read, setRead] = useState<FunctionRef>()
  useEffect(() => {
    if (listed) return
    let gone = false
    api.functions({ lineage, latest: true, limit: 1 }).then(
      (page) => {
        if (!gone) setRead(page.items[0])
      },
      () => undefined,
    )
    return () => {
      gone = true
    }
  }, [lineage, listed])
  return listed ?? (read?.lineage === lineage ? read : undefined)
}

/**
 * What one function is, above the tasks of it: its newest version, where it was written, and how to run it.
 *
 * A version only ever moves forward by one, so the newest upload's number is how many versions there are.
 */
function Chosen({ lineage }: { lineage: string }) {
  const newest = useNewest(lineage)
  const feed = useTasks()
  const total = feed?.total ?? null
  const last = feed?.items[0]
  if (!newest) return null
  return (
    <>
      <div className="row wrap">
        <span className="num">
          {newest.name ?? newest.sha256.slice(0, 8)}
          <span className="v">v{newest.version}</span>
        </span>
        <span className="sub">{whereOf(newest)}</span>
        <Actions
          primary={{ label: 'Run', icon: 'run', onClick: () => openRun({ lineage }) }}
          rest={[
            { label: 'Code', onClick: () => openFunction(lineage) },
            newest.source ? { label: 'Edit', onClick: () => openWrite(newest) } : null,
          ]}
        />
      </div>
      <Facts
        items={[
          total === null ? null : (
            <>
              <b>{total}</b> task{total === 1 ? '' : 's'}
            </>
          ),
          last ? `last run ${ago(ms(last.submitted_at))}` : null,
          `${newest.version} version${newest.version === 1 ? '' : 's'}`,
          newest.source ? 'written here' : 'sent by the SDK',
        ]}
      />
    </>
  )
}

/**
 * Tasks and functions in one page.
 *
 * The functions come first, and the table holds the tasks of the one picked, the newest when nobody has picked
 * one: what is running, then what is waiting, then the latest to finish, a page at a time. What the whole queue is
 * doing is counted by the daemon, so the head and the function list say it without a page of every function's tasks.
 */
export function Stage() {
  const feed = useTasks()
  const library = useLibrary()
  const computes = useStore((s) => s.computes)
  const history = useStore((s) => s.history)
  const f = useStore((s) => s.task)
  const setUi = useStore((s) => s.setUi)
  const pageTasks = useStore((s) => s.pageTasks)
  const [card, { w }] = useMeasure<HTMLElement>()
  const beside = w === 0 || w >= ROOM
  const queue = useQueue()
  const set = (patch: Partial<TaskFilters>) => setUi({ task: { ...f, ...patch } })
  const rows = feed?.items ?? NONE
  const listed = [...computes, ...history].some((c) => c.id === f.compute)
  const newest = library?.items[0]?.lineage
  const unwritten = library !== null && !library.loading && !library.items.length

  useEffect(() => {
    if (f.lineage === null && newest) setUi({ task: { ...f, lineage: newest } })
  }, [f, newest, setUi])

  return (
    <>
      <PageHead
        primary={beside ? undefined : { label: 'Run', icon: 'run', onClick: () => openRun(f.lineage === null ? {} : { lineage: f.lineage }) }}
        rest={beside ? undefined : [{ label: 'New function', icon: 'plus', onClick: () => openWrite() }]}
      >
        <div className="sum">
          <span>
            <b>{queue.tally.tasks.running}</b> running
          </span>
          <span>
            <b>{queue.tally.tasks.queued}</b> queued
          </span>
          <span>
            <b>{queue.tally.tasks.failed}</b> failed in 24h
          </span>
          <span>
            <b>{queue.eta === null ? '—' : dur(queue.eta)}</b> to finish
            {queue.eta === null ? ', fewer than 3 tasks ended in the last hour' : ''}
          </span>
        </div>
      </PageHead>

      <section className={beside ? 'card flush tasks' : 'card flush tasks alone'} ref={card}>
        {beside ? <Library tally={queue.tally} /> : null}
        <div className="feed">
          {f.lineage === null ? null : <Chosen lineage={f.lineage} />}
          <div className="row wrap">
            {beside ? null : <Picker />}
            <div className="pick">
              {SHOWN.map(([state, label]) => (
                <button key={state} aria-selected={f.state === state} onClick={() => set({ state })}>
                  {label}
                </button>
              ))}
            </div>
            <select
              className="search"
              aria-label="more states"
              style={{ minWidth: 104 }}
              value={REST.some(([state]) => state === f.state) ? f.state : ''}
              onChange={(e) => set({ state: stateOf(e.target.value) })}
            >
              <option value="">More…</option>
              {REST.map(([state, label]) => (
                <option key={state} value={state}>
                  {label}
                </option>
              ))}
            </select>
            <select className="search" aria-label="compute" style={{ minWidth: 140, marginLeft: 'auto' }} value={f.compute} onChange={(e) => set({ compute: e.target.value })}>
              <option value="all">Every compute</option>
              {computes.map((c) => (
                <option key={c.id} value={c.id}>
                  {c.name ?? c.id}
                </option>
              ))}
              {history.map((c) => (
                <option key={c.id} value={c.id}>
                  {c.name ?? c.id} · ended
                </option>
              ))}
              {f.compute !== 'all' && !listed ? <option value={f.compute}>{f.compute}</option> : null}
            </select>
          </div>
          <TableScroll label="Tasks">
            <table className="cards tasklist">
              <thead>
                <tr>
                  <th>State</th>
                  <th>Compute</th>
                  <th>Dispatch</th>
                  <th>Submitted</th>
                  <th className="right">Took</th>
                </tr>
              </thead>
              <tbody>
                {rows.length ? (
                  rows.map((t) => <Row key={t.id} task={t} />)
                ) : (
                  <tr>
                    <td colSpan={5} className="sub" style={{ padding: '22px 0', textAlign: 'center' }}>
                      {unwritten ? 'No function has been sent yet.' : (feed?.loading ?? true) ? 'Reading tasks…' : 'No task matches these filters.'}
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </TableScroll>
          {feed?.cursor ? (
            <button className="btn sm ghost" style={{ justifySelf: 'start' }} disabled={feed.loading} onClick={() => void pageTasks()}>
              Show older
            </button>
          ) : null}
        </div>
      </section>
    </>
  )
}
