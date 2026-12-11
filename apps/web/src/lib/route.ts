// Client-side routes.
//
// ninfer-serve answers every GET that is not an API path with the application shell when it runs
// with --web-dir, and the Vite dev server does the same, so a path route survives a reload and can
// be linked to. The URL hash stays free for the playground's share links.

import { useSyncExternalStore, type MouseEvent } from 'react'

export type Route = 'dashboard' | 'chat' | 'playground' | 'embeddings'

export const ROUTE_PATH: Record<Route, string> = {
  dashboard: '/',
  chat: '/playground/chat',
  playground: '/playground',
  embeddings: '/playground/embeddings',
}

const NAVIGATE = 'ninfer:navigate'

export function routeOf(pathname: string): Route {
  const path = pathname.replace(/\/+$/, '')
  const route = (Object.keys(ROUTE_PATH) as Route[]).find((r) => ROUTE_PATH[r] === path)
  return route ?? 'dashboard'
}

function subscribe(onChange: () => void): () => void {
  window.addEventListener('popstate', onChange)
  window.addEventListener(NAVIGATE, onChange)
  return () => {
    window.removeEventListener('popstate', onChange)
    window.removeEventListener(NAVIGATE, onChange)
  }
}

export function useRoute(): Route {
  return useSyncExternalStore(subscribe, () => routeOf(window.location.pathname))
}

/** `search` is a query string such as `?model=x`, read once by the view it opens. */
export function navigate(route: Route, search = ''): void {
  if (routeOf(window.location.pathname) === route && !search) return
  window.history.pushState(null, '', ROUTE_PATH[route] + search)
  window.dispatchEvent(new Event(NAVIGATE))
}

/** The embeddings playground with `model` selected. */
export const embeddingsWith = (model: string) => `?model=${encodeURIComponent(model)}`

/** The chat playground with `model` in its first column. */
export const chatWith = embeddingsWith

/** Click handler for an in-app link: a modified click keeps the browser's new-tab behaviour. */
export function followRoute(route: Route, search = '') {
  return (event: MouseEvent<HTMLAnchorElement>) => {
    if (event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) {
      return
    }
    event.preventDefault()
    navigate(route, search)
  }
}
