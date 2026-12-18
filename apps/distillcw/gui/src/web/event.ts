// Web build: stands in for @tauri-apps/api/event (vite.config.ts, mode "web"). The worker's
// messages become the events the Tauri back end emits.

type Handler = (e: { payload: any }) => void;
const handlers = new Map<string, Set<Handler>>();

export function listen<T>(name: string, cb: (e: { payload: T }) => void): Promise<() => void> {
  if (!handlers.has(name)) handlers.set(name, new Set());
  const set = handlers.get(name)!;
  set.add(cb as Handler);
  return Promise.resolve(() => set.delete(cb as Handler));
}

export function emit(name: string, payload?: unknown) {
  handlers.get(name)?.forEach((h) => h({ payload }));
}
