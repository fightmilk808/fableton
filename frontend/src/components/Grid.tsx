import { camelotColor, camelotInk } from "../lib/camelot";
import { fireScene, slotAt, tapCell } from "../lib/actions";
import { useStore } from "../store";
import { DECKS, SCENES, type LiveState, type Slot } from "../types";

export function Grid({ compact = false }: { compact?: boolean }) {
  const slots = useStore((s) => s.slots);
  const live = useStore((s) => s.live);
  const picked = useStore((s) => s.pickedTrackId);
  const focusedDeck = useStore((s) => s.focusedDeck);
  const selectedScene = useStore((s) => s.selectedScene);
  const cell = compact ? "min-h-14" : "min-h-12";
  return (
    <div className="grid gap-px bg-black p-px" style={{ gridTemplateColumns: `repeat(${DECKS}, minmax(0, 1fr)) ${compact ? "3.5rem" : "4.5rem"}` }} aria-label="Clip grid">
      {Array.from({ length: SCENES }, (_, scene) => (
        <Row key={scene} scene={scene} slots={slots} live={live} picked={picked} focusedDeck={focusedDeck} selectedScene={selectedScene} cell={cell} />
      ))}
    </div>
  );
}

type RowProps = {
  scene: number;
  slots: Slot[];
  live: LiveState;
  picked: number | null;
  focusedDeck: number;
  selectedScene: number;
  cell: string;
};

// Module level on purpose: a component defined inside Grid is a new type on every render, so React remounts its buttons on every meters frame.
function Row({ scene, slots, live, picked, focusedDeck, selectedScene, cell }: RowProps) {
  return (
    <>
      {Array.from({ length: DECKS }, (_, deck) => {
        const slot = slotAt(slots, deck, scene);
        const playing = live.decks[deck]?.playing_scenes.includes(scene) ?? false;
        const fired = live.decks[deck]?.fired_scenes.includes(scene) ?? false;
        const focused = deck === focusedDeck && scene === selectedScene;
        const label = `Deck ${deck + 1} scene ${scene + 1}: ${slot ? slot.title : "empty"}`;
        const bg = slot ? camelotColor(slot.camelot) : "#2e2e2e";
        return (
          <button
            key={deck}
            type="button"
            aria-label={label}
            onClick={() => void tapCell(deck, scene)}
            className={`${cell} relative flex flex-col items-start justify-between overflow-hidden px-1.5 py-1 text-left ${slot ? "" : picked !== null ? "bg-[#3a3a3a] hover:bg-[#4a4a4a]" : "bg-[#2e2e2e]"} ${focused ? "ring-2 ring-inset ring-white/80" : ""} ${playing ? "animate-pulse" : ""} ${slot?.state === "failed" ? "outline outline-1 outline-[#e24b3b]" : ""}`}
            style={slot ? { backgroundColor: bg, color: camelotInk(slot.camelot) } : undefined}
          >
            <span className="flex w-full items-center gap-1 text-[10px] leading-none opacity-80">
              <span className={`inline-block size-0 border-y-4 border-l-[6px] border-y-transparent ${playing ? "border-l-current" : fired ? "border-l-current opacity-50" : "border-l-transparent"}`} aria-hidden />
              {slot?.camelot ?? ""}
              {slot && slot.pitch !== 0 ? <span className="ml-auto font-mono">{slot.pitch > 0 ? `+${slot.pitch}` : slot.pitch}</span> : null}
            </span>
            <span className={`line-clamp-2 w-full text-[11px] leading-tight ${slot ? "font-medium" : "text-[#666]"}`}>{slot ? slot.title : picked !== null ? "Load here" : ""}</span>
          </button>
        );
      })}
      <button type="button" aria-label={`Launch scene ${scene + 1}`} onClick={() => void fireScene(scene)} className={`${cell} bg-[#3a3a3a] text-[11px] text-[#ddd] hover:bg-[#4a4a4a] ${scene === selectedScene ? "ring-1 ring-inset ring-white/50" : ""}`}>
        ▶ {scene + 1}
      </button>
    </>
  );
}
