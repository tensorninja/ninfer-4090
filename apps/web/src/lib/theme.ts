// Light, dark or system theme.
//
// index.html resolves the stored preference before first paint and sets <html data-theme>; this
// store takes over after that, keeps the attribute and the theme-color meta in step, and follows
// the OS setting live while the preference is `system`. The server snapshot is a fixed light
// theme, so rendering without a DOM (tests) is deterministic.

import { useSyncExternalStore } from 'react'

import { PALETTES, type Palette, type Theme } from './palette'

export type ThemePreference = 'system' | 'light' | 'dark'

export const THEME_PREFERENCES: readonly ThemePreference[] = ['system', 'light', 'dark']

/** localStorage key; index.html reads the same key. */
export const THEME_KEY = 'ninfer.theme'

export interface ThemeState {
  preference: ThemePreference
  resolved: Theme
}

const SERVER_STATE: ThemeState = { preference: 'system', resolved: 'light' }
const DARK_QUERY = '(prefers-color-scheme: dark)'

export function parsePreference(value: string | null | undefined): ThemePreference {
  return value === 'light' || value === 'dark' ? value : 'system'
}

export function resolveTheme(preference: ThemePreference, systemDark: boolean): Theme {
  if (preference === 'system') return systemDark ? 'dark' : 'light'
  return preference
}

const hasDom = () => typeof window !== 'undefined' && typeof document !== 'undefined'

function readStored(): ThemePreference {
  try {
    return parsePreference(window.localStorage.getItem(THEME_KEY))
  } catch {
    return 'system'
  }
}

function systemDark(): boolean {
  return typeof window.matchMedia === 'function' && window.matchMedia(DARK_QUERY).matches
}

let current: ThemeState | null = null
const listeners = new Set<() => void>()

function apply(state: ThemeState): void {
  const root = document.documentElement
  if (root.dataset.theme !== state.resolved) root.dataset.theme = state.resolved
  const meta = document.querySelector<HTMLMetaElement>('meta[name="theme-color"]')
  if (meta) meta.content = PALETTES[state.resolved].bg
}

/** Recomputes the state; returns the same object while nothing changed, as the store contract needs. */
function refresh(preference = current?.preference ?? readStored()): ThemeState {
  const resolved = resolveTheme(preference, systemDark())
  if (current === null || current.preference !== preference || current.resolved !== resolved) {
    current = { preference, resolved }
    apply(current)
  }
  return current
}

function changed(preference?: ThemePreference): void {
  const before = current
  refresh(preference)
  if (current !== before) for (const listener of listeners) listener()
}

const onSystemChange = () => changed()
const onStorage = (event: StorageEvent) => {
  if (event.key === THEME_KEY) changed(parsePreference(event.newValue))
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener)
  if (listeners.size === 1) {
    window.matchMedia?.(DARK_QUERY).addEventListener('change', onSystemChange)
    window.addEventListener('storage', onStorage)
  }
  return () => {
    listeners.delete(listener)
    if (listeners.size === 0) {
      window.matchMedia?.(DARK_QUERY).removeEventListener('change', onSystemChange)
      window.removeEventListener('storage', onStorage)
    }
  }
}

export function setThemePreference(preference: ThemePreference): void {
  if (!hasDom()) return
  try {
    if (preference === 'system') window.localStorage.removeItem(THEME_KEY)
    else window.localStorage.setItem(THEME_KEY, preference)
  } catch {
    // Storage may be disabled; the choice still holds for this page.
  }
  changed(preference)
}

const getSnapshot = () => refresh()
const getServerSnapshot = () => SERVER_STATE

export function useTheme(): ThemeState & { setPreference: (preference: ThemePreference) => void } {
  const state = useSyncExternalStore(subscribe, getSnapshot, getServerSnapshot)
  return { ...state, setPreference: setThemePreference }
}

/** The active palette, for canvas painting. Charts that build options from it repaint on change. */
export function usePalette(): Palette {
  return PALETTES[useSyncExternalStore(subscribe, getSnapshot, getServerSnapshot).resolved]
}
