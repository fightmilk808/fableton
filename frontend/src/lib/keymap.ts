export type Action =
  | { kind: "deck"; deck: number }
  | { kind: "stem"; deck: number; stem: number }
  | { kind: "transport" }
  | { kind: "loop"; dir: -1 | 1 }
  | { kind: "tempo"; dir: -1 | 1 }
  | { kind: "focus"; deck: number };

const DECK_KEYS = "12345678";
const ROWS: Record<number, string> = { 0: "qwertyui", 1: "asdfghjk", 2: "zxcvbnm," };

/** Map a key (as in KeyboardEvent.key) to a grid action, or null when unmapped. */
export function keyToAction(key: string, shift: boolean): Action | null {
  const k = key.length === 1 ? key.toLowerCase() : key;
  const deck = DECK_KEYS.indexOf(k);
  if (deck >= 0) return shift ? { kind: "focus", deck } : { kind: "deck", deck };
  for (const stem of [0, 1, 2]) {
    const i = ROWS[stem].indexOf(k);
    if (i >= 0) return { kind: "stem", deck: i, stem };
  }
  switch (key) {
    case " ":
      return { kind: "transport" };
    case "ArrowLeft":
      return { kind: "loop", dir: -1 };
    case "ArrowRight":
      return { kind: "loop", dir: 1 };
    case "ArrowUp":
      return { kind: "tempo", dir: 1 };
    case "ArrowDown":
      return { kind: "tempo", dir: -1 };
    default:
      return null;
  }
}

/** True when the key event came from somewhere the user is typing. */
export function isTypingTarget(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  const tag = target.tagName;
  if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return true;
  const editable = target.getAttribute("contenteditable");
  return target.isContentEditable === true || target.contentEditable === "true" || editable === "" || editable === "true";
}
