import { applyMessage, useStore } from "./store";
import type { WsMessage } from "./types";

let socket: WebSocket | null = null;
let attempt = 0;
let timer: number | undefined;

export function wsUrl(): string {
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  return `${proto}//${location.host}/ws`;
}

export function connectWs(): void {
  if (socket && (socket.readyState === WebSocket.OPEN || socket.readyState === WebSocket.CONNECTING)) return;
  socket = new WebSocket(wsUrl());
  socket.onopen = () => {
    attempt = 0;
    useStore.getState().setWsOpen(true);
  };
  socket.onmessage = (ev) => {
    try {
      applyMessage(JSON.parse(ev.data) as WsMessage);
    } catch {
      /* ignore malformed frames */
    }
  };
  socket.onclose = () => {
    useStore.getState().setWsOpen(false);
    const delay = Math.min(10000, 500 * 2 ** attempt++);
    window.clearTimeout(timer);
    timer = window.setTimeout(connectWs, delay);
  };
  socket.onerror = () => socket?.close();
}

export function disconnectWs(): void {
  window.clearTimeout(timer);
  socket?.close();
  socket = null;
}
