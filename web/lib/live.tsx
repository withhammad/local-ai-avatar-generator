"use client";

import { createContext, useCallback, useContext, useEffect, useRef, useState } from "react";
import { get, type State } from "./api";

type Live = { state: State | null; version: number; offline: boolean; refresh: () => Promise<void> };
const Context = createContext<Live>({ state: null, version: 0, offline: false, refresh: async () => {} });
export const useLive = () => useContext(Context);

/** One connection to the local service. It says "something changed" and the screens ask for what they show. */
export function LiveProvider({ children }: { children: React.ReactNode }) {
  const [state, setState] = useState<State | null>(null);
  const [version, setVersion] = useState(0);
  const [offline, setOffline] = useState(false);
  const asking = useRef(false), again = useRef(false);

  const refresh = useCallback(async () => {
    if (asking.current) { again.current = true; return; }
    asking.current = true;
    try {
      do {
        again.current = false;
        setState(await get<State>("state"));
        setVersion((v) => v + 1);
        setOffline(false);
      } while (again.current);
    } catch {
      setOffline(true);
    } finally {
      asking.current = false;
    }
  }, []);

  useEffect(() => {
    const events = new EventSource("/api/events");
    events.onmessage = () => void refresh();
    events.onerror = () => void refresh();
    return () => events.close();
  }, [refresh]);

  return <Context.Provider value={{ state, version, offline, refresh }}>{children}</Context.Provider>;
}

/** Ask for something again every time the service says that something changed. */
export function useAsk<T>(path: string | null): { data: T | null; error: string | null; reload: () => Promise<void> } {
  const { version } = useLive();
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  const current = useRef(path);
  current.current = path;
  const reload = useCallback(async () => {
    if (!path) return;
    try {
      const found = await get<T>(path);
      if (current.current === path) { setData(found); setError(null); }
    } catch (e) {
      if (current.current === path) setError((e as Error).message);
    }
  }, [path]);
  useEffect(() => { setData(null); setError(null); }, [path]);
  useEffect(() => { void reload(); }, [reload, version]);
  return { data, error, reload };
}
