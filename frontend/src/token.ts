/** Trade a `?t=` in the address for the backend's cookie, then hide it from the URL. */
export async function exchangeToken(): Promise<void> {
  const params = new URLSearchParams(window.location.search);
  const token = params.get("t");
  if (!token) return;
  try {
    await fetch(`/api/health?t=${encodeURIComponent(token)}`, { credentials: "same-origin" });
  } catch {
    /* the socket and later requests will show the connection state */
  }
  params.delete("t");
  const rest = params.toString();
  window.history.replaceState(null, "", `${window.location.pathname}${rest ? `?${rest}` : ""}${window.location.hash}`);
}
