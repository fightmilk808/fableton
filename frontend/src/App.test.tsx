import { render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App";
import { useStore } from "./store";

class FakeSocket {
  static instances: FakeSocket[] = [];
  readyState = 0;
  onopen: (() => void) | null = null;
  onmessage: ((e: { data: string }) => void) | null = null;
  onclose: (() => void) | null = null;
  onerror: (() => void) | null = null;
  url: string;
  constructor(url: string) {
    this.url = url;
    FakeSocket.instances.push(this);
  }
  close() {}
  static OPEN = 1;
  static CONNECTING = 0;
}

describe("App layouts", () => {
  beforeEach(() => {
    useStore.getState().reset();
    (globalThis as unknown as { WebSocket: unknown }).WebSocket = FakeSocket;
    globalThis.fetch = vi.fn(async () => new Response(JSON.stringify([]), { status: 200, headers: { "Content-Type": "application/json" } })) as typeof fetch;
  });
  afterEach(() => vi.restoreAllMocks());

  it("performance layout hides Library and Detail", () => {
    render(<App width={820} />);
    expect(screen.queryByLabelText("Search tracks")).not.toBeInTheDocument();
    expect(screen.queryByText(/Pick a track in the library/)).not.toBeInTheDocument();
    expect(screen.getByLabelText("Clip grid")).toBeInTheDocument();
    expect(screen.getByLabelText("Crossfader")).toBeInTheDocument();
  });

  it("desktop layout shows Library and Detail", () => {
    render(<App width={1440} />);
    expect(screen.getByLabelText("Search tracks")).toBeInTheDocument();
    expect(screen.getByText(/Pick a track in the library/)).toBeInTheDocument();
  });
});
