import { useEffect, useState } from "react";
import { connectionLabel, engineReason, runningJobCount, useStore } from "../store";

export function ConnectionBar() {
  const live = useStore((s) => s.live);
  const jobs = useStore((s) => s.jobs);
  const wsOpen = useStore((s) => s.wsOpen);
  const label = connectionLabel(live);
  const ok = live.connected && live.template_ok;
  const running = runningJobCount(jobs);
  const [saved, setSaved] = useState<string | null>(null);
  // Adjusted during render, not in an effect: what the last state message said about recording.
  const [seen, setSeen] = useState({ recording: live.recording, last: live.last_recording });
  // last_recording when the current recording started (first value seen if the page loaded mid-recording)
  const [startedWith, setStartedWith] = useState(live.last_recording);
  if (seen.recording !== live.recording || seen.last !== live.last_recording) {
    setSeen({ recording: live.recording, last: live.last_recording });
    if (!seen.recording && live.recording) setStartedWith(live.last_recording);
    if (live.recording) setSaved(null);
    // A failed recording leaves last_recording at its old value, so only a new path counts as saved.
    if (seen.recording && !live.recording && live.last_recording && live.last_recording !== startedWith) {
      setSaved(live.last_recording.split(/[\\/]/).pop() ?? null);
    }
  }
  useEffect(() => {
    if (!saved) return;
    const id = window.setTimeout(() => setSaved(null), 10_000);
    return () => window.clearTimeout(id);
  }, [saved]);
  // The engine drops its reason at the next command it takes, so one may be in a single state message, about 50 ms.
  // The last one seen is kept here and stays up for 10 s after the state stopped carrying it.
  const engineUp = live.backend === "engine" && live.connected;
  const reasonNow = engineReason(live);
  const [reason, setReason] = useState<string | null>(reasonNow);
  // Adjusted during render, as above: a newer reason replaces the one kept, and none is kept across a disconnect.
  if (reasonNow && reasonNow !== reason) setReason(reasonNow);
  else if (reason && !engineUp) setReason(null);
  useEffect(() => {
    if (!reason || reasonNow) return;
    const id = window.setTimeout(() => setReason(null), 10_000);
    return () => window.clearTimeout(id);
  }, [reason, reasonNow]);
  return (
    <div className="flex h-7 shrink-0 items-center gap-3 border-t border-black bg-[#1c1c1c] px-2 text-[11px] text-[#aaa]">
      <span className={`inline-block size-2 rounded-full ${ok ? "bg-[#7ed321]" : live.connected ? "bg-[#e2a12b]" : "bg-[#e24b3b]"}`} aria-hidden />
      <span className={ok ? "text-[#ddd]" : "text-[#e2a12b]"}>{label}</span>
      {engineUp && reason ? <span className="text-[#e2a12b]">{reason}</span> : null}
      {saved ? <span>Saved {saved}</span> : null}
      {running > 0 ? <span>{running} jobs running</span> : null}
      {!wsOpen ? <span className="ml-auto text-[#e24b3b]">Reconnecting…</span> : null}
    </div>
  );
}
