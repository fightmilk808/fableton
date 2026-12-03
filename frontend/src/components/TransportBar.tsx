import { useEffect, useState } from "react";
import { beatInBar } from "../lib/beat";
import { QUANTIZE } from "../lib/quantize";
import { setCrossfader, setQuantize, setTempo, stopAll, toggleRecord, toggleTransport } from "../lib/actions";
import { useStore } from "../store";


export function TransportBar({ compact = false }: { compact?: boolean }) {
  const live = useStore((s) => s.live);
  const receivedAt = useStore((s) => s.liveReceivedAt);
  const notice = useStore((s) => s.notice);
  const [beat, setBeat] = useState<number | null>(null);
  const [tempoDraft, setTempoDraft] = useState<string | null>(null);
  const stateMessages = useStore((s) => s.liveMessages);
  const [xf, setXf] = useState(0.5);
  // The user's own crossfader move, shown in place of the server's value while it is held. `endedAt` is how many state
  // messages had come when they let go; null while the hand (or the key) is still on it.
  const [xfMove, setXfMove] = useState<{ value: number; endedAt: number | null } | null>(null);
  const tempoPending = live.tempo_target !== undefined && Math.abs(live.tempo_target - live.tempo) > 0.01;
  const shownTempo = tempoPending ? live.tempo_target : live.tempo;
  const serverXf = live.crossfader;
  // The move is let go, for good, once the server reports it back, or once they have let go and a state message has come
  // since: whatever that says is the server's answer, also when the move was refused and the value never changed. A meters
  // frame is no answer, it says nothing of the crossfader. Cleared during render, not in an effect.
  const moveOver = xfMove !== null && serverXf !== undefined && (Math.abs(serverXf - xfMove.value) < 0.005 || (xfMove.endedAt !== null && stateMessages !== xfMove.endedAt));
  if (moveOver) setXfMove(null);
  const shownXf = serverXf === undefined ? xf : xfMove !== null && !moveOver ? xfMove.value : serverXf;
  const endMove = () => setXfMove((m) => (m && m.endedAt === null ? { ...m, endedAt: stateMessages } : m));

  useEffect(() => {
    const id = window.setInterval(() => setBeat(beatInBar(live, receivedAt, Date.now())), 50);
    return () => window.clearInterval(id);
  }, [live, receivedAt]);

  const h = compact ? "h-11" : "h-7";
  return (
    <div className="flex flex-col gap-1 border-t border-black bg-[#3d3d3d] px-1.5 py-1">
      <div className="flex flex-wrap items-center gap-1">
        <button type="button" aria-label={live.is_playing ? "Stop" : "Play"} onClick={() => void toggleTransport()} className={`${h} w-9 bg-[#2a2a2a] text-sm ${live.is_playing ? "text-[#e2a12b]" : "text-[#ddd]"}`}>
          {live.is_playing ? "■" : "▶"}
        </button>
        <button type="button" aria-label="Stop all clips" onClick={() => void stopAll()} className={`${h} px-2 bg-[#2a2a2a] text-[10px] text-[#ddd]`}>
          Stop all
        </button>
        <button type="button" aria-label={live.recording ? "Stop recording" : "Record mix"} aria-pressed={live.recording} onClick={() => void toggleRecord()} className={`${h} grid w-9 place-items-center rounded-full border border-[#e24b3b] ${live.recording ? "bg-[#e24b3b]" : "bg-transparent"}`}>
          <span className={`size-2.5 rounded-full ${live.recording ? "bg-white" : "bg-[#e24b3b]"}`} />
        </button>
        <div className="flex items-center gap-1 px-1" aria-label="Beat" role="img">
          {[0, 1, 2, 3].map((i) => (
            <span key={i} className={`size-2 rounded-full ${beat === i ? "bg-[#e2a12b]" : "bg-[#555]"}`} />
          ))}
        </div>
        <input
          className={`${h} w-16 bg-[#1c1c1c] ${tempoPending && tempoDraft === null ? "text-[#e2a12b]" : ""} text-center font-mono text-[12px] tabular-nums`}
          type="number"
          min={20}
          max={999}
          step={0.1}
          aria-label="Tempo"
          value={tempoDraft ?? (shownTempo ? shownTempo.toFixed(1) : "")}
          onChange={(e) => setTempoDraft(e.target.value)}
          onBlur={() => {
            if (tempoDraft !== null) {
              const v = Number(tempoDraft);
              if (v >= 20 && v <= 999) void setTempo(v);
              setTempoDraft(null);
            }
          }}
          onKeyDown={(e) => {
            if (e.key === "Enter") (e.target as HTMLInputElement).blur();
          }}
        />
        <div className="flex items-center gap-px" role="group" aria-label="Launch quantize">
          {QUANTIZE.map((q) => (
            <button key={q.value} type="button" aria-pressed={live.quantize === q.value} onClick={() => void setQuantize(q.value)} className={`${h} px-1.5 font-mono text-[10px] ${live.quantize === q.value ? "bg-[#e2a12b] text-[#1a1203]" : "bg-[#2a2a2a] text-[#aaa]"}`}>
              {q.label}
            </button>
          ))}
        </div>
        {notice ? (
          <p className="ml-auto truncate text-[11px] text-[#e2a12b]" role="status">
            {notice}
          </p>
        ) : null}
      </div>
      <div className="flex items-center gap-2 text-[10px] text-[#aaa]">
        <span>Decks 1–4</span>
        <input
          type="range"
          min={0}
          max={1}
          step={0.01}
          value={shownXf}
          aria-label="Crossfader"
          className="h-6 flex-1 accent-[#e2a12b]"
          onPointerUp={endMove}
          onPointerCancel={endMove}
          onKeyUp={endMove}
          onBlur={endMove}
          onChange={(e) => {
            const v = Number(e.target.value);
            setXf(v);
            if (serverXf !== undefined) setXfMove({ value: v, endedAt: null }); // with no crossfader from the server (Live) the slider shows `xf`, and there is nothing to hold
            void setCrossfader(v);
          }}
        />
        <span>Decks 5–8</span>
      </div>
    </div>
  );
}
