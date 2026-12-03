# Smoke checklist, audio engine (the default backend; no Ableton needed)

Run with Ableton Live closed, in order. Tick each box as it passes.

Date run: 2026-10-13 10:40 MDT  Device: MacBook Air Speakers  Tempo: 128
Recording: 44100 Hz, 660992 frames, peak 1.0
Result: steps 10 and 11 pass, driven through the API and checked by measurement; the loads of
step 2 and the fire of step 3 were made the same way but not from the grid and not heard; steps 1
to 9 await ears, eyes or a hand, step 12 awaits Live mode.

Evidence from the run (a data folder with two tracks and their stems, an empty cache, port 8771;
Ableton Live was open on the Mac throughout and the engine never spoke to it): the engine opened
the speakers, a 48 kHz device played at 44.1 kHz, 2.8 s after the app was started, and the state
named the device. Decks 1 and 5 loaded four stems each in 4.0 s and 3.3 s on a busy machine.
Scene 1 fired from stopped and both decks were playing 0.08 s later. The 8 bars recorded came to
660992 frames against 8 x 82688 = 661504, one 512-frame block short, with sound in every bar
(RMS 0.14 to 0.19). 0 underruns in 19 s of sound. Ctrl-C during a second recording: the app was
gone in 0.45 s with exit code 0 and that FLAC reads back (96256 frames). After a restart both
slots, the tempo and a fader moved to 0.7 were back, and nothing played. Open question: the peak
is full scale, 9 samples of it: two decks at the default fader clip the master, which has no
limiter. Not tried: another output, unplugging one, Bluetooth, closing the lid.

1. [ ] Start the app with no Ableton running (`./dev.sh`). The connection bar shows the
       name of the output device the engine opened (not "Connected") and the grid answers
       at once.
2. [ ] Add a folder with at least 4 tracks, pick one, tap deck 1 scene 1, pick another and
       tap deck 5 scene 1. Each deck loads its four stems.
3. [ ] Fire scene 1. Both decks are heard, in time with each other.
4. [ ] Stem mutes: each stem button mutes and unmutes its stem on that deck only.
5. [ ] Pitch plus and minus transposes all four stems of the deck together.
6. [ ] Tempo: change 128 to 124 and back. It lands on a bar line, a few seconds after the
       change, and the decks stay in time.
7. [ ] Crossfader: moving it across fades between decks 1 to 4 and 5 to 8.
8. [ ] iPad: open the iPad link. Fire a cell from the iPad and the Mac grid follows, and the
       reverse.
9. [ ] Switch the output device (`FABLETON_AUDIO_DEVICE`, see `uv run fableton devices`, or
       unplug the current one). The app shows the reason the sound is down, and recovers when
       the device is back.
10. [x] Record 8 bars and stop. A FLAC file is in `data/recordings/` and plays back.
11. [x] Restart the app. The faders, the tempo and the slots come back.
12. [ ] Set `FABLETON_BACKEND=live` in `.env` and restart, with Live open on the Fableton
        set. The grid shows Live's own decks, the ones loaded in Live mode; the decks
        loaded on the engine in the steps above are not there. It drives Live as before
        (the Live checklist below).

# Smoke checklist, Live backend (run with Live open, in order)

Date run: 2026-10-10 10:30 MDT  Live version: 12.4.6  Result: steps 1-5, 9 pass (driven through the API, verified by reading Live back); 6, 7, 8, 10 await a hand on the Mac and iPad.

Evidence from the run: two decks loaded in 3 round trips each (8 clips, 32 beats, warped,
looping, named, coloured); scene 1 fired both in sync (clip positions advanced together);
stem mute hit one track; deck volume set four tracks; Resample armed, recorded a clip, and
disarmed on stop; stop-all cleared every playing slot. Open question: during the 4 s record
the Resample clip read `is_recording: false` while a clip was still produced, so the
record indicator may not light; watch it by eye.

1. [ ] New empty Live set. `cd backend && uv run fableton live-setup` prints "Template built".
       The set shows D1 Vocals … D8 Other, Resample, 8 scenes, returns A and B.
2. [ ] Save as `Fableton`. `./dev.sh`, open the printed link. Connection bar reads "Connected".
3. [ ] Add a folder with at least 4 tracks. Rows appear; stem dots go amber then green as
       analysis and separation run. Detail shows BPM, key, waveform with phrase lines.
4. [ ] Pick a track, tap deck 1 scene 1. Live gets four clips named `<title> · Vocals` etc.,
       warped (Complex Pro), looped on 8 bars. Pick another, tap deck 2 scene 1.
5. [ ] Fire scene 1. Both decks play in time with each other in Live. Stem buttons mute and
       unmute their tracks. Pitch plus and minus transpose all four stems together.
6. [ ] Launch a clip from Live itself (or an APC40). The grid shows it within about a second.
7. [ ] Open the iPad link. Fire a cell from the iPad; the Mac grid follows, and the reverse.
       Two fingers on two faders move both.
8. [ ] Quit Live. The grid greys with "Live is not running"; the library still searches.
       Reopen the Fableton set. The bar returns to "Connected" without restarting anything.
9. [ ] Record: press the record button, play 8 bars, press again. A clip appears on the
       Resample track in Live.
10. [ ] Paste a Spotify link. A download job appears, the track lands under Downloads and
        analyzes.

Spike answers: see docs/measurements.md sections 3 and 4 (all formats import; Live
snaps short imports to a power of two beats, so decks load exact 8-bar slices).
