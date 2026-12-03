import { camelotColor, camelotInk, compatible } from "../lib/camelot";

type Props = { active: string | null; home: string | null; onPick: (key: string | null) => void; size?: number };

export function CamelotWheel({ active, home, onPick, size = 168 }: Props) {
  const near = new Set(compatible(active ?? home));
  const center = size / 2;
  return (
    <div className="relative mx-auto my-1" style={{ width: size, height: size }} role="group" aria-label="Camelot wheel">
      <button
        type="button"
        onClick={() => onPick(null)}
        className="absolute top-1/2 left-1/2 grid size-8 -translate-x-1/2 -translate-y-1/2 place-items-center rounded-full bg-[#1c1c1c] text-[10px] text-[#ddd]"
        aria-label="Clear key filter"
      >
        All
      </button>
      {Array.from({ length: 12 }, (_, i) => {
        const n = i + 1;
        const angle = (i / 12) * Math.PI * 2 - Math.PI / 2;
        return (["B", "A"] as const).map((letter) => {
          const key = `${n}${letter}`;
          const radius = letter === "B" ? size * 0.405 : size * 0.25;
          const on = active === key;
          return (
            <button
              key={key}
              type="button"
              onClick={() => onPick(on ? null : key)}
              aria-pressed={on}
              aria-label={key}
              className={`absolute grid size-5 -translate-x-1/2 -translate-y-1/2 place-items-center rounded-full text-[8px] font-medium ${on ? "ring-2 ring-white" : home === key ? "ring-1 ring-white" : ""}`}
              style={{
                left: Math.round(center + Math.cos(angle) * radius),
                top: Math.round(center + Math.sin(angle) * radius),
                backgroundColor: camelotColor(key),
                color: camelotInk(key),
                opacity: (active ?? home) && !on && !near.has(key) ? 0.35 : 1,
              }}
            >
              {key}
            </button>
          );
        });
      })}
    </div>
  );
}
