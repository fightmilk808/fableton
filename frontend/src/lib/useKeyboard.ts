import { useEffect } from "react";
import { nudgeLoop, nudgeTempo, toggleDeck, toggleStem, toggleTransport } from "./actions";
import { isTypingTarget, keyToAction } from "./keymap";
import { useStore } from "../store";

/** Global key handling for the desktop layout. */
export function useKeyboard(enabled: boolean): void {
  useEffect(() => {
    if (!enabled) return;
    const onKey = (e: KeyboardEvent) => {
      if (isTypingTarget(e.target) || e.metaKey || e.ctrlKey || e.altKey) return;
      const action = keyToAction(e.key, e.shiftKey);
      if (!action) return;
      e.preventDefault();
      const focused = useStore.getState().focusedDeck;
      switch (action.kind) {
        case "deck":
          void toggleDeck(action.deck);
          break;
        case "stem":
          void toggleStem(action.deck, action.stem);
          break;
        case "focus":
          useStore.getState().focusDeck(action.deck);
          break;
        case "transport":
          void toggleTransport();
          break;
        case "loop":
          void nudgeLoop(focused, action.dir);
          break;
        case "tempo":
          void nudgeTempo(action.dir);
          break;
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [enabled]);
}
