export type Theme = 'light' | 'dark'

export const THEME_STORAGE_KEY = 'xdl-dashboard-theme'

/** Resolve the effective theme: an explicit stored choice wins over the OS preference. */
export function resolveTheme(stored: string | null, systemDark: boolean): Theme {
  return stored === 'light' || stored === 'dark' ? stored : systemDark ? 'dark' : 'light'
}

export function initialTheme(): Theme {
  let stored: string | null = null
  try {
    stored = window.localStorage.getItem(THEME_STORAGE_KEY)
  } catch {
    // Private modes may deny storage; fall back to the OS preference.
  }
  return resolveTheme(stored, window.matchMedia('(prefers-color-scheme: dark)').matches)
}

export function applyTheme(theme: Theme): void {
  document.documentElement.dataset.theme = theme
  document.querySelector('meta[name="theme-color"]')?.setAttribute('content', theme === 'dark' ? '#14171c' : '#f3f0e9')
  try {
    window.localStorage.setItem(THEME_STORAGE_KEY, theme)
  } catch {
    // Persistence is best-effort; the visible theme still applies.
  }
}
