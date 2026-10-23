import { expect, test, type Page } from '@playwright/test'

const COMPUTE = '/computes/cmp_7f31ab'

const ROUTES = ['/', '/tasks', '/tasks/tk_9d21c4', '/activity', '/market', '/market/accounts', COMPUTE, `${COMPUTE}/nodes/0`] as const

/** A phone, an iPad standing and lying down, desktops, and a pixel either side of every width the layout turns at. */
const SCREENS = [
  { width: 320, height: 640, touch: true },
  { width: 390, height: 844, touch: true },
  { width: 600, height: 900, touch: true },
  { width: 601, height: 900, touch: true },
  { width: 820, height: 1180, touch: true },
  { width: 1080, height: 820, touch: true },
  { width: 1081, height: 820, touch: true },
  { width: 1180, height: 820, touch: true },
  { width: 1280, height: 900, touch: false },
  { width: 1281, height: 900, touch: false },
  { width: 1440, height: 900, touch: false },
  { width: 1920, height: 1080, touch: false },
] as const

const PHONE = { viewport: { width: 390, height: 844 }, hasTouch: true }
const IPAD = { viewport: { width: 820, height: 1180 }, hasTouch: true }
const IPAD_LANDSCAPE = { viewport: { width: 1180, height: 820 }, hasTouch: true }
const DESKTOP = { viewport: { width: 1440, height: 900 }, hasTouch: false }

/** Every sheet, and what opens it now that a destructive action lives in the page's menu. */
const SHEETS: readonly (readonly [string, string, (page: Page) => Promise<void>])[] = [
  ['wizard', '/', (page) => page.getByRole('button', { name: 'New compute' }).first().click()],
  ['run', COMPUTE, (page) => page.getByRole('button', { name: 'Run', exact: true }).first().click()],
  [
    'confirm',
    COMPUTE,
    async (page) => {
      await page.getByRole('button', { name: 'More actions' }).first().click()
      await page.getByRole('menuitem', { name: 'Delete compute' }).click()
    },
  ],
  [
    'write',
    '/tasks',
    async (page) => {
      /* the function list is a phone's page head instead of a column, so New function is in its menu there */
      const listed = page.getByRole('button', { name: 'New function' }).first()
      if (await listed.isVisible()) return listed.click()
      await page.getByRole('button', { name: 'More actions' }).first().click()
      await page.getByRole('menuitem', { name: 'New function' }).click()
    },
  ],
  ['palette', '/', (page) => page.getByRole('button', { name: 'Search', exact: true }).click()],
]

async function open(page: Page, path: string): Promise<void> {
  await page.goto(path)
  await expect(page.locator('#stage .card').first()).toBeVisible()
  await page.waitForLoadState('networkidle')
  await page.evaluate(() => document.fonts.ready)
}

const sideways = (page: Page): Promise<number> => page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth)

for (const screen of SCREENS) {
  test.describe(`${screen.width}×${screen.height}`, () => {
    test.use({ viewport: { width: screen.width, height: screen.height }, hasTouch: screen.touch })

    test('no page scrolls sideways', async ({ page }) => {
      for (const path of ROUTES) {
        await open(page, path)
        expect.soft(await sideways(page), path).toBe(0)
      }
    })

    test('no sheet scrolls sideways', async ({ page }) => {
      for (const [name, path, show] of SHEETS) {
        await open(page, path)
        await show(page)
        await expect(page.locator('dialog.scrim[open]')).toBeVisible()
        const dialog = page.locator('dialog.scrim[open]')
        expect.soft(await dialog.evaluate((d) => d.scrollWidth - d.clientWidth), name).toBe(0)
        expect.soft(await sideways(page), name).toBe(0)
      }
    })

    test('the notifications open inside the screen', async ({ page }) => {
      await open(page, '/')
      await page.getByRole('button', { name: /^Notifications/ }).click()
      const box = await page.locator('#notices').boundingBox()
      expect(box).not.toBeNull()
      expect(box?.x ?? -1).toBeGreaterThanOrEqual(0)
      expect((box?.x ?? 0) + (box?.width ?? 0)).toBeLessThanOrEqual(screen.width)
      expect(await sideways(page)).toBe(0)
    })

    test("the daemon's log scrolls sideways in neither of its views", async ({ page }) => {
      await open(page, '/activity')
      await page.getByRole('tab', { name: 'Daemon' }).click()
      await expect(page.locator('.dgroup').first()).toBeVisible()
      expect.soft(await sideways(page), 'grouped').toBe(0)
      await page.getByRole('button', { name: 'Lines', exact: true }).click()
      await expect(page.locator('.dline').first()).toBeVisible()
      expect.soft(await sideways(page), 'lines').toBe(0)
    })
  })
}

test.describe('every width', () => {
  test.use(DESKTOP)

  test('a page opens on its head: where it is, what it is called, and what can be done to it', async ({ page }) => {
    await open(page, COMPUTE)
    await expect(page.locator('#stage .head .title')).toHaveText(/llama-3-sft/)
    await expect(page.locator('#stage .head .facts')).toContainText('64 nodes')
    await expect(page.getByRole('button', { name: 'Run', exact: true })).toBeVisible()

    await open(page, `${COMPUTE}/nodes/0`)
    await expect(page.locator('#stage .head .crumb')).toHaveText(/llama-3-sft/)
    await expect(page.locator('#stage .head .title')).toHaveText('rank 0')
  })

  test('the pages under a bar item carry no title of their own', async ({ page }) => {
    for (const path of ['/', '/tasks', '/activity', '/market']) {
      await open(page, path)
      await expect(page.locator('#stage .head .title'), path).toHaveCount(0)
    }
  })

  test("a compute's logs and events read in the order they happened", async ({ page }) => {
    await open(page, COMPUTE)
    const card = page.locator('#stage section.card').last()
    /* the example fleet prints a line or so a second, and the order is only a question once there are a few */
    await expect(card.locator('.logline').nth(2)).toBeVisible({ timeout: 15_000 })
    /* read rather than rendered: a window this long skips what is off screen, and skipped text comes back empty */
    const stamps = await card.locator('.logline > span:first-child').evaluateAll((all) => all.map((at) => at.textContent ?? ''))
    expect(stamps.length).toBeGreaterThan(1)
    expect([...stamps].sort()).toEqual(stamps)

    await page.getByRole('tab', { name: /^Events/ }).click()
    const said = await card.locator('.evline > span:first-child').evaluateAll((all) => all.map((at) => at.textContent ?? ''))
    expect(said.length).toBeGreaterThan(1)
    expect([...said].sort()).toEqual(said)
  })

  test("the daemon's log puts what failed first, and a group opens on its own lines", async ({ page }) => {
    await open(page, '/activity')
    await page.getByRole('tab', { name: 'Daemon' }).click()
    const first = page.locator('.dgroup').first()
    await expect(first).toHaveClass(/\berr\b/)
    const site = (await first.locator('.dg-top .mono').textContent()) ?? ''

    await first.locator('.dg-main').click()
    await expect(page.getByRole('button', { name: 'Lines', exact: true })).toHaveAttribute('aria-selected', 'true')
    await expect(page.locator('.chip.narrowed', { hasText: 'group' })).toBeVisible()
    const shown = await page.locator('.dline .cmp').evaluateAll((all) => all.map((cmp) => cmp.getAttribute('title')))
    expect(shown.length).toBeGreaterThan(0)
    expect(new Set(shown)).toEqual(new Set([site]))
  })

  test("a compute's page opens the daemon's log on that compute", async ({ page }) => {
    await open(page, COMPUTE)
    await page.getByRole('button', { name: 'More actions' }).first().click()
    await page.getByRole('menuitem', { name: 'Daemon log' }).click()
    await expect(page).toHaveURL(/\/activity$/)
    await expect(page.getByRole('tab', { name: 'Daemon' })).toHaveAttribute('aria-selected', 'true')
    await expect(page.getByLabel('compute', { exact: true })).toHaveValue('cmp_7f31ab')
    await expect(page.locator('.dgroup').first()).toBeVisible()
  })

  test('tasks are listed one function at a time, the newest until another is picked', async ({ page }) => {
    await open(page, '/tasks')
    await expect(page.locator('.fnlist .fn').first()).toHaveAttribute('aria-selected', 'true')
    await expect(page.locator('table.tasklist thead th').first()).toHaveText('State')
    await expect(page.locator('.feed .facts')).toContainText('tasks')

    await page.locator('.fnlist .fn', { hasText: 'evaluate' }).click()
    await expect(page.locator('.fnlist .fn[aria-selected="true"]')).toHaveText(/evaluate/)
    await expect(page.locator('.feed .facts')).toContainText('tasks')
  })

  test('the market holds the provider accounts, and an old link to them still lands', async ({ page }) => {
    await open(page, '/market')
    await page.getByRole('tab', { name: /^Accounts/ }).click()
    await expect(page).toHaveURL(/\/market\/accounts$/)
    await expect(page.getByRole('button', { name: 'Add account' })).toBeVisible()

    await page.goto('/providers')
    await expect(page).toHaveURL(/\/market\/accounts$/)
    await page.goto('/functions')
    await expect(page).toHaveURL(/\/tasks$/)
  })

  test('every metric the nodes measure is drawn against a scale the page owns', async ({ page }) => {
    await open(page, COMPUTE)
    const metrics = page.locator('#stage section.card', { has: page.getByText('Metrics') })
    await expect(metrics.locator('.mrow')).toHaveCount(3)
    await expect(metrics.locator('.chart')).toHaveCount(10)
    await expect(metrics.locator('.chart', { hasText: 'Memory' }).first()).toContainText('of 640 GB')
    await metrics.getByRole('button', { name: '15m' }).click()
    await expect(metrics.locator('.plot svg').first()).toBeVisible()
  })
})

test.describe('phone', () => {
  test.use(PHONE)

  test('the nav is a bar at the bottom with four items', async ({ page }) => {
    await open(page, '/market')
    const nav = await page.locator('#nav').boundingBox()
    expect(nav).not.toBeNull()
    expect(Math.round((nav?.y ?? 0) + (nav?.height ?? 0))).toBe(844)
    await expect(page.locator('#nav').getByRole('tab')).toHaveCount(4)
    await expect(page.locator('#nav').getByRole('tab', { name: 'Market' })).toHaveAttribute('aria-selected', 'true')
  })

  test('the nav steps aside while a field is being typed in', async ({ page }) => {
    await open(page, '/activity')
    await page.getByPlaceholder('filter lines').focus()
    await expect(page.locator('#nav')).toBeHidden()
    await page.getByPlaceholder('filter lines').blur()
    await expect(page.locator('#nav')).toBeVisible()
  })

  test('the task list is a card per row, the function list a select, and the market scrolls in its card', async ({ page }) => {
    await open(page, '/tasks')
    await expect(page.locator('table.tasklist thead')).toBeHidden()
    expect(await page.locator('table.tasklist tbody tr').first().evaluate((tr) => getComputedStyle(tr).display)).toBe('grid')
    await expect(page.locator('.fnlist')).toHaveCount(0)
    await expect(page.locator('.picker select')).toBeVisible()

    await open(page, '/market')
    const offers = page.getByRole('region', { name: 'Offers' })
    expect(await offers.evaluate((box) => box.scrollWidth > box.clientWidth)).toBe(true)
    expect(await offers.locator('td').first().evaluate((td) => getComputedStyle(td).position)).toBe('sticky')
  })

  test('a page keeps one primary action, with the rest in a menu', async ({ page }) => {
    await open(page, COMPUTE)
    await expect(page.locator('.head .acts .btn')).toHaveCount(2)
    await page.getByRole('button', { name: 'More actions' }).click()
    await expect(page.getByRole('menuitem', { name: 'Scale' })).toBeVisible()
    await expect(page.getByRole('menuitem', { name: 'Delete compute' })).toBeVisible()
  })

  test('a form sheet takes the screen, and closes on Escape', async ({ page }) => {
    await open(page, '/')
    await page.getByRole('button', { name: 'New compute' }).first().click()
    const sheet = page.locator('dialog.scrim[open] .sheet')
    await expect(sheet).toBeVisible()
    expect(await sheet.boundingBox()).toEqual({ x: 0, y: 0, width: 390, height: 844 })
    await page.keyboard.press('Escape')
    await expect(page.locator('dialog.scrim')).toHaveCount(0)
  })

  test('a finger gets 44px targets and 16px fields', async ({ page }) => {
    await open(page, COMPUTE)
    const target = await page.locator('.btn:visible').first().evaluate((btn) => getComputedStyle(btn, '::after').height)
    expect(parseFloat(target)).toBeGreaterThanOrEqual(44)
    await open(page, '/activity')
    expect(await page.getByPlaceholder('filter lines').evaluate((input) => getComputedStyle(input).fontSize)).toBe('16px')
  })

  test('a tap shows a tooltip, and a tap elsewhere takes it away', async ({ page }) => {
    await open(page, `${COMPUTE}/nodes/0`)
    await page.locator('.slothive [data-tip]').first().tap()
    await expect(page.locator('#tip')).toBeVisible()
    await page.locator('.bar .brand').tap()
    await expect(page.locator('#tip')).toBeHidden()
  })
})

test.describe('ipad', () => {
  test.use(IPAD)

  test('the nav keeps its icons, named for a screen reader, and the page runs the width', async ({ page }) => {
    await open(page, '/tasks')
    await expect(page.locator('#nav span').first()).toBeHidden()
    await expect(page.getByRole('tab', { name: 'Activity' })).toBeVisible()
    const stage = await page.locator('#stage').boundingBox()
    expect(Math.round(stage?.width ?? 0)).toBe(820 - 32)
  })

  test('a form sheet stays open on a click outside it, and the palette does not', async ({ page }) => {
    await open(page, '/')
    await page.getByRole('button', { name: 'New compute' }).first().click()
    await expect(page.locator('dialog.scrim[open]')).toBeVisible()
    await page.mouse.click(6, 6)
    await expect(page.locator('dialog.scrim[open]')).toBeVisible()
    await page.keyboard.press('Escape')

    await page.getByRole('button', { name: 'Search', exact: true }).click()
    await expect(page.locator('dialog.scrim[open] .palette')).toBeVisible()
    await page.mouse.click(6, 6)
    await expect(page.locator('dialog.scrim')).toHaveCount(0)
  })

  test('opening a form does not put the caret in a field', async ({ page }) => {
    await open(page, '/')
    await page.getByRole('button', { name: 'New compute' }).first().click()
    await expect(page.locator('dialog.scrim[open]')).toBeVisible()
    expect(await page.evaluate(() => document.activeElement?.tagName)).not.toMatch(/^(INPUT|TEXTAREA|SELECT)$/)
  })
})

test.describe('ipad lying down', () => {
  test.use(IPAD_LANDSCAPE)

  test('the daemon and the theme fold into a menu', async ({ page }) => {
    await open(page, '/tasks')
    await expect(page.locator('#daemon-tag')).toBeHidden()
    await page.getByRole('button', { name: 'Daemon and theme' }).click()
    await expect(page.locator('#daemon-tag')).toBeVisible()
    await page.locator('#theme').getByTitle('dark').click()
    await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark')
    await page.keyboard.press('Escape')
    await expect(page.locator('#daemon-tag')).toBeHidden()
  })
})

test.describe('notifications', () => {
  test.use(DESKTOP)

  const bell = (page: Page) => page.getByRole('button', { name: /^Notifications/ })

  test('what failed is behind the bell, one line per kind of failure, and nothing of it on the pages', async ({ page }) => {
    await open(page, '/')
    await expect(page.getByText('Needs attention')).toHaveCount(0)
    await expect(bell(page)).toHaveAccessibleName(/^Notifications, \d+$/)
    await bell(page).click()
    await expect(page.locator('#notices .notice').first()).toBeVisible()
    await expect(page.locator('#notices .notice', { hasText: 'task failed' }).first()).toContainText('the node was lost mid-execution')
  })

  test('seen takes a line away, mark all seen takes the rest, and both outlast a reload', async ({ page }) => {
    await open(page, '/')
    await bell(page).click()
    const lines = page.locator('#notices .notice')
    const before = await lines.count()
    expect(before).toBeGreaterThan(1)

    await lines.first().getByRole('button', { name: 'Seen' }).click()
    await expect(lines).toHaveCount(before - 1)

    await page.getByRole('button', { name: 'Mark all seen' }).click()
    await expect(lines).toHaveCount(0)
    await expect(bell(page)).toHaveAccessibleName('Notifications')

    await open(page, '/')
    await expect(bell(page)).toHaveAccessibleName('Notifications')
  })
})

test.describe('desktop', () => {
  test.use(DESKTOP)

  test('the nav carries its labels', async ({ page }) => {
    await open(page, '/tasks')
    await expect(page.locator('#nav span').first()).toBeVisible()
  })

  test('on a wide screen the content keeps to its measure, centred', async ({ page }) => {
    await page.setViewportSize({ width: 1920, height: 1080 })
    await open(page, '/tasks')
    const stage = await page.locator('#stage').boundingBox()
    expect(Math.round(stage?.width ?? 0)).toBe(1280)
    expect(Math.round(stage?.x ?? 0)).toBe(Math.round(1920 - (stage?.x ?? 0) - (stage?.width ?? 0)))
  })

  test('a pointer resting on a hex shows its tooltip', async ({ page }) => {
    await open(page, '/')
    await page.locator('.hx[data-tip]').first().hover()
    await expect(page.locator('#tip')).toBeVisible()
    await expect(page.locator('#tip')).toHaveText(/rank/)
  })

  test('every compute on the home is drawn at the same cell size, so 284 nodes take more room than 64', async ({ page }) => {
    await open(page, '/')
    const boxes = await page.locator('.tile .comb svg').evaluateAll((all) => all.map((svg) => svg.getBoundingClientRect().width))
    expect(boxes.length).toBe(4)
    expect(boxes[0]).toBeLessThan(boxes[1])
    expect(boxes[3]).toBeLessThan(boxes[2])
  })

  test('a compute that holds no machine is a row beside the tiles, not a tile kept empty', async ({ page }) => {
    await open(page, '/')
    await expect(page.locator('.tile')).toHaveCount(4)
    const row = page.locator('.nomach tbody tr')
    await expect(row).toHaveCount(1)
    await expect(row).toContainText('nightly-eval')
    await row.click()
    await expect(page).toHaveURL(/\/computes\/cmp_c40a9e/)
  })
})

test.describe('metrics', () => {
  test.use(DESKTOP)

  test('a window can be typed, and the chips let go of it', async ({ page }) => {
    await open(page, COMPUTE)
    const metrics = page.locator('#stage section.card', { has: page.getByText('Metrics') })
    await expect(metrics.getByRole('button', { name: '1h', exact: true })).toHaveAttribute('aria-selected', 'true')
    await metrics.getByPlaceholder('30m').fill('30m')
    await expect(metrics.getByPlaceholder('30m')).toHaveValue('30m')
    await expect(metrics.getByRole('button', { name: '1h', exact: true })).toHaveAttribute('aria-selected', 'false')
  })

  test('a statistic is picked on the card, and it reads the charts', async ({ page }) => {
    await open(page, COMPUTE)
    const metrics = page.locator('#stage section.card', { has: page.getByText('Metrics') })
    await metrics.getByRole('button', { name: 'p90', exact: true }).click()
    await expect(metrics.getByRole('button', { name: 'p90', exact: true })).toHaveAttribute('aria-selected', 'true')
    await expect(metrics.locator('.sub').first()).toContainText('p90 across')
  })

  test('a moment is read by moving across a plot, and it goes back', async ({ page }) => {
    await open(page, COMPUTE)
    const metrics = page.locator('#stage section.card', { has: page.getByText('Metrics') })
    const memory = metrics.locator('.chart', { hasText: 'Memory' }).first()
    const note = memory.locator('.val .r')
    await expect(note).toHaveText('of 640 GB')
    await memory.locator('.plot svg').hover()
    await expect(note).toContainText(/\d{2}:\d{2}:\d{2}/)
    const showing = await metrics.locator('.chart').evaluateAll((charts) =>
      charts.filter((c) => /\d{2}:\d{2}:\d{2}/.test(c.querySelector('.val .r')?.textContent ?? '')).length,
    )
    expect(showing).toBe(1)
    await memory.locator('.l').hover()
    await expect(note).toHaveText('of 640 GB')
  })
})

/**
 * The hive is drawn at the size its rings need, which is rarely the width of the column holding it: a compute of
 * fifty in one phone column is a drawing narrower than the card. What is left over belongs on both sides of it.
 */
test.describe('the hive in its column', () => {
  for (const screen of [PHONE, IPAD, DESKTOP]) {
    test(`is centred at ${screen.viewport.width}px`, async ({ page }) => {
      await page.setViewportSize(screen.viewport)
      await open(page, COMPUTE)
      const column = await page.locator('#stage .ov .map').boundingBox()
      const drawing = await page.locator('#stage .ov .comb').boundingBox()
      expect(column).not.toBeNull()
      expect(drawing).not.toBeNull()
      const left = (drawing?.x ?? 0) - (column?.x ?? 0)
      const right = (column?.x ?? 0) + (column?.width ?? 0) - ((drawing?.x ?? 0) + (drawing?.width ?? 0))
      expect.soft(Math.abs(left - right), `left ${left}, right ${right}`).toBeLessThanOrEqual(1)
    })
  }
})
