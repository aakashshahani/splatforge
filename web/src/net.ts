// One helper for the JSON files the pages load. A failed response becomes a clear error
// instead of a JSON parse error, and a stalled request gives up instead of hanging.

export async function getJson<T>(
  url: string,
  opts: { signal?: AbortSignal; timeoutMs?: number } = {},
): Promise<T> {
  const timeout = AbortSignal.timeout(opts.timeoutMs ?? 20_000);
  const signal = opts.signal ? AbortSignal.any([opts.signal, timeout]) : timeout;
  const res = await fetch(url, { signal });
  if (!res.ok) throw new Error(`load-failed:${res.status}`);
  return (await res.json()) as T;
}
