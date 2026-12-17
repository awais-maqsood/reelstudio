"""The plan of a film made of short shots: story bible, scenes, camera setups and shots.

Three planning roles write it, each a separate model call:

* the showrunner reads the whole script and writes the story bible (characters, places, props) and
  splits the script into scenes;
* the director turns ONE scene at a time into camera setups and short shots, with the state of the
  scene (who is where, holding what) after every shot;
* the script inspector compares the shot list with the script.

Whatever can be checked without a model is checked in code (`scene_issues`): every dialogue line
of the script is spoken, word for word and in order; nothing is spoken that the script does not
contain; the speaker is in the shot; a shot that changes who holds what uses a setup that shows it.
"""
from __future__ import annotations

import math
import re
from typing import List, Optional, Tuple

from pydantic import BaseModel, Field

from pipelines.continuous_pipeline import Line, Moment, PlannedCharacter


# ----------------------------------------------------------------------------- bible (showrunner)

class BibleCharacter(PlannedCharacter):
    voice: str = Field(default="", description="How the person sounds: age, pitch, pace, accent. One short sentence.")


class Location(BaseModel):
    name: str = Field(description="Short name used to refer to this place, e.g. 'bakery'.")
    description: str = Field(description="The place in detail for an image model: walls, floor, furniture, light, time of day, weather.")
    layout: str = Field(default="", description=(
        "Where the fixed things are relative to each other, seen from the main camera position, "
        "e.g. 'the counter runs along the back wall, the entrance door is on the right, the oven is behind the counter on the left'."))


class Prop(BaseModel):
    name: str = Field(description="The object as the script calls it, e.g. 'the tray of croissants'.")
    description: str = Field(description="What it looks like, so an image model draws the right thing.")


class SceneBrief(BaseModel):
    location: str = Field(description="The name of one of the locations.")
    time: str = Field(default="", description="Time of day, and how long after the previous scene if the script says so.")
    first_words: str = Field(description="The first 8 words of this scene in the script, copied exactly.")
    summary: str = Field(description="What happens in the scene, in one or two sentences, only from the script.")
    people: List[str] = Field(description="Names of the characters who appear in this scene.")
    background_people: bool = Field(default=False, description="True if the script puts other people (a crowd, customers, players) in this scene.")


class Bible(BaseModel):
    style: str = ""
    characters: List[BibleCharacter]
    locations: List[Location]
    props: List[Prop] = Field(default_factory=list)
    scenes: List[SceneBrief]


SHOWRUNNER_SYSTEM = """You are the showrunner of a short film. Read the script and write the story bible that every other department will follow. Use only what the script says; where the script leaves something open (a face, a colour), decide it once and clearly.

- characters: every named person. Give appearance (age, build, face, hair), wardrobe (the exact clothes for the whole film, with colours), gender, look (how to recognise them in a picture WITHOUT mentioning clothes, starting with 'the', e.g. 'the young woman with shoulder-length black hair'), outfit_items (each garment with its colour) and voice. Give the characters clearly different looks and clearly different clothes colours.
- locations: every place where the script is set, with a detailed description and its layout.
- props: every object the story depends on, with a short visual description.
- scenes: split the script into scenes in script order. A new scene starts whenever the place or the time changes. For each scene give the location name, the time, the first 8 words of the scene copied exactly from the script, a summary, and who appears.

{format_instructions}
Return only the JSON object."""


# ----------------------------------------------------------------------------- shots (director)

class Setup(BaseModel):
    id: str = Field(description="A, B or C.")
    size: str = Field(description="wide, medium, close-up or over-the-shoulder.")
    framing: str = Field(description=(
        "The fixed camera position and framing in one sentence for an image model, e.g. 'Wide static shot from the shop floor, "
        "eye level, showing the whole counter and the entrance door on the right'."))
    full_view: bool = Field(description="True if the setup shows people at least from the knees up, with their hands, and the room around them.")


class Shot(BaseModel):
    setup: str = Field(description="The id of the camera setup this shot is filmed from.")
    visible: List[str] = Field(description="Names of the characters seen in this shot, including anyone only partly in frame.")
    first_frame: str = Field(description="What the first picture of the shot shows: who is in frame, where, their pose and where they look.")
    action: str = Field(description=(
        "What happens in these few seconds, written for a video model: ONE action, naming each person with a short visual tag, "
        "e.g. 'Tom (man in grey coat) pushes the glass door open and steps inside'. Start with 'Static camera.'"))
    last_frame: str = Field(description="What the picture shows when the shot ends: where each person is, their pose, what they hold.")
    state_after: Moment = Field(default_factory=Moment, description=(
        "The state of the WHOLE scene when the shot ends: every person who is in the place (also those not in this shot) with their "
        "position and what they hold, and where every key object is."))
    line: Optional[Line] = Field(default=None, description="The one dialogue line spoken in this shot, or null.")
    sound: str = Field(default="", description="Non-speech sound, e.g. 'door bell rings, rain outside'.")
    seconds: int = Field(default=4, description="Length of the shot in seconds.")


class SceneShots(BaseModel):
    setups: List[Setup]
    opening_state: Moment = Field(description="The state of the whole scene before the first shot: every person already in the place and every key object.")
    shots: List[Shot]


DIRECTOR_SYSTEM = """You are a film director. Turn ONE scene of a script into camera setups and short shots for an AI video model. The film is cut together from these shots, like a normal film.

Camera setups
- Define at most {max_setups} camera setups for the scene, like a real film crew: A is a wide master that shows every place where something happens and has room for everyone; the others are closer views (a medium shot of two people, a close-up of one person).
- All setups are filmed from the same side of the room, so a person who is on the left in setup A is on the left in every setup.
- Every setup is a fixed camera: it does not move, pan or zoom.

Shots
- Each shot lasts {min_seconds} to {max_seconds} seconds and contains ONE action. A shot with a dialogue line lasts long enough to say it (about 2.5 words per second, plus one second).
- Follow the script faithfully and in order. Do not invent events, props or dialogue, and leave nothing out.
- Dialogue is copied from the script word for word, one line per shot. A long line may be split over two shots at a sentence break. The speaker must be in the shot, in a setup where their face is clearly seen.
- A cut must change the setup: two shots in a row from the same setup are filmed as one continuous take, so use the same setup twice in a row only when the action really continues without a cut.
- Anything that changes where a person is or what someone holds (walking in, putting something down, handing something over) happens in a setup with full_view true, so it can be seen. Close-ups are for faces: speaking, listening, reacting.
- Every shot has visible movement from start to end; nobody just stands still unless someone is speaking.
- Plan only what a video model shows reliably: short movements in one part of the frame (a step or two, reaching, turning the head, handing something over). Faces are toward the camera; never place anyone with their back to the camera. Nobody walks toward the camera or across the whole frame in one shot.
- A person who arrives enters through an open doorway or from the edge of frame in their own shot, and that shot ends with them just inside and fully visible.
- Nobody handles their own clothes: never plan taking off, putting on, shaking or adjusting a garment. Everyone wears the same clothes for the whole film.
- Name people by name plus a short visual tag (hair, clothes) every time, because the image and video models do not know names.

State
- opening_state is the scene before the first shot. state_after of every shot is the WHOLE scene when that shot ends: every person who is in the place (also people not in this shot) with position and holding ("nothing" for empty hands), and every key object with where it is.
- Positions always say which side of furniture the person is on ("behind the counter", "in front of the counter on the customer side").
- When a person does not move, copy their position text exactly from the previous state. When someone puts an object down or hands it over, say where it is now and who has empty hands. Two people never swap places.
- Each shot starts exactly from the state the previous shot ended in: never repeat or contradict it.

{format_instructions}
Return only the JSON object."""


class Issue(BaseModel):
    shot: int = Field(description="The number of the shot the problem is in (1 for the first), or 0 if it is about the scene as a whole.")
    problem: str
    fix: str = Field(default="", description="What the director should change.")


class Inspection(BaseModel):
    issues: List[Issue] = Field(default_factory=list)


INSPECTOR_SYSTEM = """You are a script supervisor. Compare a director's shot list with the scene of the script it was made from. Report only real problems, each with the shot number and what to change:

- something that happens in the script is missing from the shots, or is in the wrong order;
- a shot shows an event, an object or a line that is not in the script;
- one shot contains more than one action, or an action too big for a few seconds;
- an action contradicts the state the previous shot ended in (someone takes a tray they are already holding).

If the shot list follows the script, return an empty list. Do not report matters of taste.

{format_instructions}
Return only the JSON object."""


class SceneTransition(BaseModel):
    scene: int = Field(description="The number of the scene the film arrives at (2 for the second scene).")
    transition: str = Field(description="cut, dissolve or fade")


class Transitions(BaseModel):
    transitions: List[SceneTransition] = Field(default_factory=list)


EDITOR_SYSTEM = """You are a film editor deciding how the film moves from one scene to the next. For every scene after the first, choose one:

- cut: the story continues straight away in another place (the usual choice);
- dissolve: time has passed between the two scenes (later that day, the next morning);
- fade: one part of the story ends and another begins (a long gap, or a new chapter).

{format_instructions}
Return only the JSON object."""


# ----------------------------------------------------------------------------- the finished plan

class FilmScene(BaseModel):
    location: str
    time: str = ""
    script_text: str = ""
    whole_script: bool = False  # script_text is the whole script because the scene could not be cut out of it
    summary: str = ""
    people: List[str] = Field(default_factory=list)
    background_people: bool = False
    transition_in: str = "cut"
    setups: List[Setup] = Field(default_factory=list)
    opening_state: Moment = Field(default_factory=Moment)
    shots: List[Shot] = Field(default_factory=list)


class Film(BaseModel):
    style: str = ""
    characters: List[BibleCharacter]
    locations: List[Location]
    props: List[Prop] = Field(default_factory=list)
    scenes: List[FilmScene]
    issues_left: List[str] = Field(default_factory=list)

    def location(self, name: str) -> Location:
        wanted = _norm(name)
        for loc in self.locations:
            if _norm(loc.name) == wanted:
                return loc
        for loc in self.locations:
            if wanted and (wanted in _norm(loc.name) or _norm(loc.name) in wanted):
                return loc
        return self.locations[0]

    def props_text(self) -> str:
        return "; ".join(f"{p.name}: {p.description}" for p in self.props)


# ----------------------------------------------------------------------------- checks made in code

def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", (text or "").lower())).strip()


def split_script(script: str, briefs: List[SceneBrief]) -> Tuple[List[str], bool]:
    """Cut the script into the scenes the showrunner named, at each scene's first words. Returns (parts, exact).
    If a scene's first words cannot be found, every scene gets the whole script (its summary still says which
    part) and exact is False."""
    text = script.strip()
    if len(briefs) <= 1:
        return [text] * len(briefs), True
    flat = re.sub(r"\s+", " ", text)
    starts, cursor = [], 0
    for brief in briefs:
        words = re.sub(r"\s+", " ", brief.first_words.strip())
        at = -1
        for n in (len(words.split()), 6, 4):  # the model may miscopy the tail: try fewer words
            probe = " ".join(words.split()[:n])
            at = flat.lower().find(probe.lower(), cursor) if probe else -1
            if at >= 0:
                break
        if at < 0:
            return [text] * len(briefs), False
        starts.append(at)
        cursor = at + 1
    starts[0] = 0
    return [flat[a:b].strip() for a, b in zip(starts, starts[1:] + [len(flat)])], True


def script_lines(script: str, names: List[str]) -> List[Tuple[str, str]]:
    """Dialogue lines written as 'Name: words' or 'NAME (manner): words', in script order."""
    if not names:
        return []
    who = "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True))
    pattern = re.compile(rf"(?:^|(?<=[.!?\n]))\s*({who})\s*(?:\([^)]*\))?\s*:\s*(?:\([^)]*\)\s*)?([^\n]+)", re.I)
    out = []
    for m in pattern.finditer(script):
        name = next(n for n in names if n.lower() == m.group(1).lower())
        words = m.group(2).strip()
        # when the scene text was flattened to one line, the line ends where the next speaker starts
        nxt = re.search(rf"\s({who})\s*(?:\([^)]*\))?\s*:", words, re.I)
        if nxt:
            words = words[:nxt.start()].strip()
        if words:
            out.append((name, words))
    return out


def line_seconds(text: str) -> int:
    """How long a shot must be for its line to be spoken."""
    return max(3, math.ceil(len(text.split()) / 2.5 + 1.5))


def visible_state(state: Moment, names: List[str], with_objects: bool = True) -> Moment:
    """The part of a scene's state that concerns the people in one shot."""
    return Moment(people=[p for p in state.people if p.name in names], objects=list(state.objects) if with_objects else [])


def state_key(state: Moment, names: Optional[List[str]] = None) -> Tuple:
    people = sorted((p.name, _norm(p.position), _holding(p.holding)) for p in state.people if names is None or p.name in names)
    return tuple(people)


def _holding(text: str) -> str:
    held = _norm(text)
    return "" if held in ("", "nothing", "none", "empty", "empty handed", "nothing in their hands") else held


def moving_objects(scene: FilmScene) -> set:
    """Objects that are somewhere else at some point of the scene; only these are worth checking in pictures."""
    seen, moving = {}, set()
    for state in [scene.opening_state] + [s.state_after for s in scene.shots]:
        for obj in state.objects:
            key = _norm(obj.name)
            if key in seen and seen[key] != _norm(obj.where):
                moving.add(key)
            seen.setdefault(key, _norm(obj.where))
    return moving


def tidy_scene(scene: FilmScene, known: List[str], min_seconds: int, max_seconds: int, max_line_seconds: int) -> None:
    """Repairs that need no judgement: unknown names, unknown setups, shot lengths."""
    ids = [s.id for s in scene.setups]
    for state in [scene.opening_state] + [s.state_after for s in scene.shots]:
        state.people = [p for p in state.people if p.name in known]
    for shot in scene.shots:
        shot.visible = [n for n in dict.fromkeys(shot.visible) if n in known]
        if ids and shot.setup not in ids:
            shot.setup = ids[0]
        if shot.line and not shot.line.text.strip():
            shot.line = None
        if shot.line:
            shot.seconds = min(max_line_seconds, max(int(shot.seconds or 0), line_seconds(shot.line.text)))
        else:
            shot.seconds = min(max_seconds, max(min_seconds, int(shot.seconds or min_seconds)))


def scene_issues(scene: FilmScene, known: List[str], max_setups: int) -> List[str]:
    """Problems that can be proven without a model. Each is a sentence the director can act on."""
    issues: List[str] = []
    ids = [s.id for s in scene.setups]
    if not scene.setups:
        return ["There are no camera setups."]
    if not scene.shots:
        return ["There are no shots."]
    if len(ids) != len(set(ids)):
        issues.append("Two camera setups have the same id.")
    if len(scene.setups) > max_setups:
        issues.append(f"There are {len(scene.setups)} camera setups; use at most {max_setups}.")
    if not scene.setups[0].full_view:
        issues.append("Setup A must be a wide master with full_view true.")
    full = {s.id: s.full_view for s in scene.setups}

    before = scene.opening_state
    for n, shot in enumerate(scene.shots, start=1):
        if shot.setup not in ids:
            issues.append(f"Shot {n} uses setup '{shot.setup}', which is not defined.")
        if not shot.action.strip():
            issues.append(f"Shot {n} has no action.")
        if not shot.visible and not scene.background_people:
            issues.append(f"Shot {n} shows nobody; say who is visible.")
        if shot.line:
            if shot.line.speaker not in known:
                issues.append(f"Shot {n}: the speaker '{shot.line.speaker}' is not a character of the film.")
            elif shot.line.speaker not in shot.visible:
                issues.append(f"Shot {n}: {shot.line.speaker} speaks but is not in the shot; the speaker must be visible.")
        people_now = [p.name for p in shot.state_after.people]
        changed = state_key(before) != state_key(shot.state_after)
        if changed and not full.get(shot.setup, True):
            issues.append(f"Shot {n} changes where someone is or what someone holds, but setup {shot.setup} is a close view. "
                          f"Film it from a setup with full_view true.")
        for name in shot.visible:
            if name not in people_now and name in [p.name for p in before.people] and not re.search(
                    r"\b(leaves?|exits?|walks? out|goes out|steps? out)\b", shot.action, re.I):
                issues.append(f"Shot {n}: {name} is in the shot but missing from state_after; list every person who is in the place.")
        before = shot.state_after

    # dialogue: everything in the script is spoken, in order, word for word, and nothing else is
    wanted = script_lines(scene.script_text, known)
    spoken = " ".join(_norm(s.line.text) for s in scene.shots if s.line)
    cursor = 0
    for speaker, text in ([] if scene.whole_script else wanted):
        at = spoken.find(_norm(text), cursor)
        if at < 0:
            issues.append(f"The script line of {speaker} is missing or not word for word: \"{text}\"")
        else:
            cursor = at + len(_norm(text))
    if wanted:
        script_words = " ".join(_norm(t) for _, t in wanted)
        for n, shot in enumerate(scene.shots, start=1):
            if shot.line and _norm(shot.line.text) not in script_words:
                issues.append(f"Shot {n}: the line \"{shot.line.text}\" is not in the script; use the script's words exactly.")
    return issues


def film_dialogue_issues(film: Film, script: str) -> List[str]:
    """Every dialogue line of the whole script is spoken somewhere in the film, in order."""
    known = [c.name for c in film.characters]
    spoken = " ".join(_norm(shot.line.text) for scene in film.scenes for shot in scene.shots if shot.line)
    issues, cursor = [], 0
    for speaker, text in script_lines(script, known):
        at = spoken.find(_norm(text), cursor)
        if at < 0:
            issues.append(f"The script line of {speaker} is not spoken in the film: \"{text}\"")
        else:
            cursor = at + len(_norm(text))
    return issues
