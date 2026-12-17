# Run 2 notes: "The Shared Apple", directed by hand (Claude as planner, director and inspector)

2026-12-07. Same script and models as run 1 (Flux 2 Klein for pictures, MiniMax H3 for video), but every plan,
prompt and accept/reject decision was made by Claude through `director.py`. The local planner should be rebuilt to
work this way.

Result: `.working_dir/apple_directed/the_shared_apple_directed.mp4`, 39 s, 7 shots, 1344x768 with sound.
All prompts are in `.working_dir/apple_directed/p/` (k*.txt = keyframes, c*.txt = clips).

## Numbers
| | Run 1 (automatic) | Run 2 (directed) |
|---|---|---|
| Clips accepted on the first render | 0 of 1 (3 tries, all cut mid-clip) | 7 of 7 |
| Keyframes accepted on the first try | 0 of 2 | 5 of 8 (3 redone once, then right) |
| Spoken lines matching the script | not reached | 6 of 6 (speech-to-text; "Ali" heard as "Allie") |
| Final film | none | yes |

Time: one H3 clip is about 4 minutes; a Flux picture is 20-50 s when the GPU is free, up to 5 minutes when it waits
behind a clip. Whole film: roughly 50 minutes including my looking and redoing.

## What I did, as rules the planner can follow

### 1. Shot plan
- One event and at most one spoken line per shot. Never the same line in two shots.
- Order the shots so nobody is spoken to before they are in the scene: shot 1 is a silent wide shot in which Ali
  walks up; the greeting comes in shot 2.
- Spoken lines go in medium or close shots only. The wide shot is used once, silent, to show the place.
- A close-up of the speaker alone for short lines (shots 3, 4, 7): one person in frame cannot be mixed up with
  another, and the lips are large enough to read.
- 5 seconds for a line of up to about 7 words, 6 seconds when an action comes with it.
- Fixed camera for every shot. Movement comes from the cut, not from the camera.

Shots used: 1 wide, Ali walks up (silent) / 2 medium two-shot, Zara's greeting / 3 close-up Ali, "I forgot my lunch"
/ 4 close on Zara and the open lunch box, "I only have one apple" / 5 medium two-shot, she breaks the sandwich and he
takes half, "Here, we can share" / 6 both seated, "Thank you, Zara!" then they eat / 7 close-up Zara to camera,
"Sharing makes everyone happy."

### 2. Keyframes (Flux)
- **Every shot gets its own first frame.** No shot started from the previous clip's last frame "because it is the
  same camera". That one rule removes run 1's chain of errors.
- When a later shot must continue an earlier one (5 after 2, same camera), take the earlier clip's last frame as the
  ONLY reference and ask for one change ("keep everything; change only this: ..."). With one picture and no
  character sheets, Flux did not mix the children (k5 right first time).
- A new camera angle is composed from: Image 0 = empty location plate, Image 1 and 2 = character sheets.
- **Never give Flux a reference that already contains a character together with that character's sheet.** That
  produced two Zaras (k4, first try). A single-person shot gets that person's sheet only.
- When two characters are composed from sheets, describe each one separately by position ("On the left: Zara,
  exactly as in Image 1: ..., NO glasses, NOTHING on her back. On the right: Ali, exactly as in Image 2: ...") and
  end with whose the unique items are ("Only the boy has glasses and a backpack"). The first wide frame without this
  gave Zara the boy's backpack and glasses; with it, right first time (k1 second try, k6 second try).
- Editing a two-person frame to move someone (k6, first try: "the boy now sits beside her") broke the bench.
  Moving a person = a new composition from plate + sheets, not an edit.
- Fix the character sheet before anything else (Ali had no shoes): a one-change edit of the sheet itself.

### 3. Clips (MiniMax H3)
Every video prompt has the same four parts, in this order:
1. **Lock line, always first:** "3D animated children's film, one single continuous shot. The camera is locked off
   on a tripod: no cut, no zoom, no camera movement, no change of angle, the framing stays exactly as in the first
   frame for the whole clip." With this line 7 of 7 clips had no cut; without it, 3 of 3 cut (run 1).
2. **Who is in the frame and that they stay put:** short look descriptions, no names, plus "The girl stays seated,
   the boy stays standing in the same place" or "alone in the frame for the whole clip".
3. **The action in order, with the line in quotes and whose voice:** `says in a bright, cheerful little girl's
   voice: "..."`, then "Her lips move clearly with the words", then who does NOT speak.
4. **Audio line:** "only the girl's voice saying that one line once, soft park ambience with birdsong. No music, no
   other voices."
- Start frame only (no end frame) for every clip. H3 performed the actions from the text: walking up, breaking the
  sandwich, handing it over, taking a bite.
- A character who must arrive is already in the first frame, small and far away. Nobody enters from outside.

### 4. Checking
- I looked at 6 evenly spaced frames of every clip and at every keyframe at full size. What I checked: one
  continuous framing, the right number of people, each person's own hair, glasses, clothes and bag, the props
  (apple, sandwich, lunch box) in the right hands, and that people stay where the shot needs them.
- Speech-to-text on every clip against the script line.
- When a picture failed I changed the prompt or the references for a stated reason; I never re-ran the same request.

## Still not right (for run 3)
- **Voices.** H3 invents the voice for each clip. I cannot hear them, so whether Zara sounds like the same girl in
  shots 2, 4, 5 and 7 is unchecked. Likely needs one fixed voice per character.
- **Small look changes between shots:** the bench has metal arms in shots 4 and 7 but not in the others; Ali's eyes
  look green in the shot 3 close-up; the sandwich half in shot 7 looks like a single slice of bread.
- **Shot 1:** Zara looks down at the lunch box at the start instead of along the path.
- **The cut from shot 5 to shot 6** jumps from Ali standing to Ali seated; the sitting down is not shown.
- **No music and no title or end card.**
- **Speed:** 4 minutes per clip on the shared GPU.
- The speech-to-text "heard" the word "Intro" in the silent shot 1; the no-speech check must stay advisory.

## What to build into the local planner next
1. The four-part video prompt with the lock line (section 3).
2. Own first frame per shot; last-frame chaining only as a one-change edit with a single reference (section 2).
3. The reference rules for Flux: sheets only for a single person; per-position descriptions and "only X has ..."
   for two people; a move is a new composition.
4. Director rules: silent wide opener, lines in medium or close shots, one line per shot, arrivals already in frame.
5. Inspector that changes the prompt for a stated reason instead of retrying; needs a vision model that names what
   is wrong (extra person, borrowed item, broken furniture).
