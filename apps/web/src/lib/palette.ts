// Theme palettes.
//
// Mirror the custom properties of the two themes in styles/foundation.css. ECharts and the
// expert heat map paint to canvas, which cannot resolve var(), so they read these values; the DOM
// uses `cssVar` and follows the theme without a re-render. Keep both files in step.
//
// Deliberately free of React and ECharts imports: the derived analytics name palette keys, and
// those run under `bun test` with no DOM.

export type Theme = 'light' | 'dark'

const DARK = {
  bg: '#080a0b',
  panel: '#0d1012',
  raised: '#151a1d',
  line: '#252c31',
  lineSoft: '#1a2024',
  lineStrong: '#353e44',
  text: '#e9eef0',
  muted: '#859197',
  dim: '#5e686d',
  accent: '#61dbac',
  blue: '#619eff',
  violet: '#b17aff',
  warning: '#e9bd5b',
  danger: '#f35b64',
  /** System One, wherever the dashboard tells the two systems apart. */
  systemOne: '#f08bd0',
  /** Embeddings, likewise. */
  embedding: '#f2a06b',
  focus: '#ecdc76',
  accentLine: '#2f6a55',
  warningLine: '#6b5a2c',
  dangerLine: '#6c353a',
  dangerSurface: '#1c1214',
  overlay: 'rgba(8, 10, 11, 0.97)',
  shadow: 'rgba(0, 0, 0, 0.6)',
}

export type PaletteKey = keyof typeof DARK
export type Palette = Readonly<Record<PaletteKey, string>>

const LIGHT: Palette = {
  bg: '#f3f5f6',
  panel: '#ffffff',
  raised: '#ffffff',
  line: '#d3dade',
  lineSoft: '#e6eaec',
  lineStrong: '#b4bec4',
  text: '#13191c',
  muted: '#56626a',
  dim: '#667178',
  accent: '#08805a',
  blue: '#1d62d4',
  violet: '#7a44d6',
  warning: '#8c6100',
  danger: '#c42a35',
  systemOne: '#b03384',
  embedding: '#a9541a',
  focus: '#9a7b00',
  accentLine: '#93cdb7',
  warningLine: '#d8bf85',
  dangerLine: '#e9a7ac',
  dangerSurface: '#fcf0f1',
  overlay: 'rgba(255, 255, 255, 0.97)',
  shadow: 'rgba(19, 25, 28, 0.16)',
}

export const PALETTES: Readonly<Record<Theme, Palette>> = { dark: DARK, light: LIGHT }

/** A palette key as a custom property, for inline DOM styles: `lineSoft` is `var(--line-soft)`. */
export function cssVar(key: PaletteKey): string {
  return `var(--${key.replace(/[A-Z]/g, (letter) => `-${letter.toLowerCase()}`)})`
}
