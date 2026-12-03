import { useEffect } from "react";
import { ConnectionBar } from "./components/ConnectionBar";
import { DeckStrip } from "./components/DeckStrip";
import { Detail } from "./components/Detail";
import { Grid } from "./components/Grid";
import { Library } from "./components/Library";
import { TransportBar } from "./components/TransportBar";
import { reloadSlots } from "./lib/actions";
import { layoutMode } from "./lib/layoutMode";
import { useKeyboard } from "./lib/useKeyboard";
import { useViewportWidth } from "./lib/useViewportWidth";
import { useStore } from "./store";
import { DECKS } from "./types";
import { exchangeToken } from "./token";
import { connectWs } from "./ws";

export default function App({ width }: { width?: number }) {
  const slotsStale = useStore((s) => s.slotsStale);
  const mode = layoutMode(useViewportWidth(width));
  const compact = mode === "performance";
  useEffect(() => {
    void exchangeToken().then(() => {
      connectWs();
      void reloadSlots();
    });
  }, []);
  useEffect(() => {
    if (slotsStale) void reloadSlots();
  }, [slotsStale]);
  useKeyboard(!compact);
  return (
    <div className="flex h-dvh flex-col overflow-hidden" data-layout={mode}>
      <div className="flex min-h-0 flex-1">
        {compact ? null : (
          <div className="h-full w-72 shrink-0 border-r border-black">
            <Library />
          </div>
        )}
        <main className="flex min-w-0 flex-1 flex-col overflow-auto">
          <Grid compact={compact} />
          <div className="grid gap-px bg-black p-px" style={{ gridTemplateColumns: `repeat(${DECKS}, minmax(0, 1fr)) ${compact ? "3.5rem" : "4.5rem"}` }}>
            {Array.from({ length: DECKS }, (_, d) => (
              <DeckStrip key={d} deck={d} compact={compact} />
            ))}
            <div className="bg-[#333]" />
          </div>
          <TransportBar compact={compact} />
        </main>
        {compact ? null : (
          <div className="h-full w-80 shrink-0 border-l border-black">
            <Detail />
          </div>
        )}
      </div>
      <ConnectionBar />
    </div>
  );
}
