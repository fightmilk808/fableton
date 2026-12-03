# Sets

A set is a Python file that `fableton set` compiles and plays through Live: which track is
on which deck, which phrases it plays, which stems are on, and where the tempo moves.
[`example.py`](example.py) is a short one written for the demo library.

```bash
cd backend
FABLETON_DATA_DIR=../demo-data uv run fableton set check ../sets/example.py
```

Things that make a set hold together:

- About one track in three carries a vocal from another track, and never more than three
  sources play at once.
- Tease a vocal over the previous track before its own track lands.
- Play the soft version of a track before the heavy one.
- Take bass, then drums, out for the last two bars before a cut (`thin=True`).
- Move the tempo inside moments with no drums.
- Bring an early vocal back at the close.

Your own sets and the phrase maps they are built from (`fableton set map`) name the music in
your library, so keep them out of a public repository unless you mean to share them.
