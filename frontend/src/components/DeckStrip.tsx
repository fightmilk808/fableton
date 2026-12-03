import { useEffect, useRef, useState } from "react";
import { nudgePitch, setDeckVolume, slotAt, toggleDeckMute, toggleDeckSolo, toggleStem } from "../lib/actions";
import { useStore } from "../store";
import { STEMS } from "../types";
import { Fader } from "./Fader";

export function DeckStrip({ deck, compact = false }: { deck: number; compact?: boolean }) {
  const d = useStore((s) => s.live.decks[deck]);
  const slots = useStore((s) => s.slots);
  const selectedScene = useStore((s) => s.selectedScene);
  const focused = useStore((s) => s.focusedDeck === deck);
  const scene = d?.playing_scenes[0] ?? selectedScene;
  const slot = slotAt(slots, deck, scene);
  const [local, setLocal] = useState<number | null>(null);
  const pending = useRef<number | undefined>(undefined);

  useEffect(() => setLocal(null), [d?.volume]);

  function onVolume(v: number) {
    setLocal(v);
    window.clearTimeout(pending.current);
    pending.current = window.setTimeout(() => void setDeckVolume(deck, v), 60);
  }

  const btn = compact ? "h-11" : "h-7";
  return (
    <div className={`flex flex-col gap-1 bg-[#333] p-1 ${focused ? "ring-1 ring-inset ring-white/40" : ""}`} aria-label={`Deck ${deck + 1} controls`}>
      {STEMS.map((name, stem) => {
        const muted = d?.stems_muted[stem] ?? false;
        return (
          <button key={name} type="button" aria-label={`Deck ${deck + 1} ${name}`} aria-pressed={!muted} onClick={() => void toggleStem(deck, stem)} className={`${btn} w-full text-[11px] ${muted ? "bg-[#2a2a2a] text-[#777]" : "bg-[#e2a12b] text-[#1a1203]"}`}>
            {compact ? name.slice(0, 3) : name}
          </button>
        );
      })}
      <div className="flex items-center justify-between font-mono text-[11px]">
        <button type="button" aria-label={`Deck ${deck + 1} pitch down`} onClick={() => void nudgePitch(deck, -1)} className={`${btn} w-7 bg-[#2a2a2a] text-[#ddd]`}>
          −
        </button>
        <span className={slot ? "" : "text-[#666]"}>{slot ? (slot.pitch > 0 ? `+${slot.pitch}` : `${slot.pitch}`) : "–"}</span>
        <button type="button" aria-label={`Deck ${deck + 1} pitch up`} onClick={() => void nudgePitch(deck, 1)} className={`${btn} w-7 bg-[#2a2a2a] text-[#ddd]`}>
          +
        </button>
      </div>
      <div className="flex justify-center py-1">
        <Fader label={`Deck ${deck + 1} volume`} value={local ?? d?.volume ?? 0.85} onChange={onVolume} height={compact ? 160 : 110} meter={d?.meter ?? 0} />
      </div>
      <div className="flex gap-px">
        <button type="button" aria-label={`Mute deck ${deck + 1}`} aria-pressed={d?.muted ?? false} onClick={() => void toggleDeckMute(deck)} className={`${btn} flex-1 text-[11px] ${d?.muted ? "bg-[#e2a12b] text-[#1a1203]" : "bg-[#2a2a2a] text-[#ddd]"}`}>
          M
        </button>
        <button type="button" aria-label={`Solo deck ${deck + 1}`} aria-pressed={d?.soloed ?? false} onClick={() => void toggleDeckSolo(deck)} className={`${btn} flex-1 text-[11px] ${d?.soloed ? "bg-[#3b8ed0] text-white" : "bg-[#2a2a2a] text-[#ddd]"}`}>
          S
        </button>
      </div>
    </div>
  );
}
