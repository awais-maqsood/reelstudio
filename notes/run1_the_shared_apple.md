# Run 1 notes: "The Shared Apple" (kids 3D story, MiniMax H3 + Flux + Qwen3-VL)

Observation only; nothing was changed during the run. Started 2026-12-07 about 10:43.

## Mistakes seen

### A. Video model (MiniMax H3)
1. **H3 cuts inside a clip.** All three tries of shot 1 start as the planned wide shot and then jump to a close-up of
   Zara about 2 seconds in (sampled frames: `.working_dir/the_shared_apple/observe_2.jpg`). Our prompt says
   "Static camera" but never says "one continuous take, no cuts". H3 edits like a director unless told not to.
2. **Zara leaves her place.** In the same clips she stands up from the bench and puts the lunch box down, which the
   shot does not ask for.
3. **The broken end frame is passed on.** Shot 2 is the same camera setup, so it starts from shot 1's last frame,
   which is now a close-up instead of the wide view.
4. **Speed.** One clip takes about 3 min 50 s (8 steps at 26.5 s per step, 1344x768, 141 frames). Qwen3-VL holds
   40 GB of the 96 GB GPU, so H3 runs in partial-load mode. Shot 1 used all 3 tries: about 12 minutes.

### B. Plan (Qwen3-VL as showrunner, director and inspector)
5. **A line is planned twice.** "Here, we can share." is the line of shot 4 and of shot 5. The code check for script
   lines did not catch a repeated line.
6. **Order of events.** Zara greets Ali in shot 1 ("Hi Ali!") before he walks up in shot 2.
7. **Dialogue in a wide shot.** Shots 1 and 2 put a spoken line in the widest setup, where faces are tiny. This
   probably also invites H3 to cut to a close-up of the speaker.

### C. Checks
8. **False rejection of a good keyframe.** Shot 1's start frame was rejected 4 times for "Zara's hands are empty"
   although she holds the lunch box, as planned. The check asked the wrong thing or read the plan state wrongly.
9. **People count.** The count check reports "1 women and 0 men" for a girl; it has no words for children.
10. **The clip checks were right here.** "sudden jumps", "same room and camera" and the end-state failures on shot 1
    are real (see 1 and 2). Keep them.
11. **Character sheet.** Ali is barefoot. The script gives no shoes, and nothing asks for complete clothing.

### D. Framing
12. The wide setup shows the whole tree, so the characters are very small (face well under 120 px, so the measured
    face check cannot judge).

### E. Shot 2 (frames: `.working_dir/the_shared_apple/observe_3.jpg`)
13. **Start frame is the wrong view.** It is the close-up of Zara left by shot 1's cut, not the wide setup A (see 3).
    A continuous shot should not start from a last frame that failed "same room and camera"; fall back to the
    setup's own keyframe instead.
14. **Flux as edit model mixes the two children.** In the end frame Zara has Ali's hair, face, glasses and green
    backpack while still wearing her yellow dress, and Ali already holds a sandwich two shots too early. All 4 edit
    tries were rejected (correctly), and the "best" one kept is still unusable. Flux 2 Klein given a start frame plus
    a portrait does not keep the two people apart; the Qwen edit model did this better in earlier runs.
15. **"Keep the best" let a broken frame through.** With 4 failed checks including a wrong identity, the run should
    not render a clip from it (that is 4 minutes of GPU for a clip that cannot be used).

## Where the run stood when stopped (by the user, about 11:15)
Plan, sheets and plate done; shot 1 clip kept as "best of 3" (has the cut); shot 2 frames made, clip not rendered.
Shots 3-7 not started. No final video.

## Good
- The 3D look: both character sheets and the park plate match the script on the first try.
- The interface started the run and shows progress.

## Ideas for run 2 (to decide together)
- Add to every video prompt: one continuous shot, no cuts, no zoom, camera locked, people stay where they are unless
  the action says otherwise.
- Director rule: spoken lines only in medium or close setups; code check for a line used twice.
- Lower the render size (for example 960x544) to roughly halve the time per clip.
- Fix the "hands are empty" check and the people count for children.
