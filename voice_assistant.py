"""JARVIS: the radar co-pilot in the cab. Announces critical events and answers the operator.

Portable: needs numpy, plus ollama_client.py, radar_situation.py and
speech_input.py beside it. No other project imports.

Every sentence JARVIS speaks is written by the language model from the live
situation (radar_situation.py): the truck, its radars, the conditions, the
ground map, the tracked objects. This file decides WHEN to speak and checks
WHAT was written against the facts; it holds no reply texts. The one
exception is deliberate: if the model fails or is too slow at the moment the
truck must stop, a minimal alert is built from the event's own data, so a
STOP is never lost.

Flow (nothing here ever blocks the perception pipeline):

  pipeline  update_pose / update_terrain / update_tracks / update_mount
            store a reference, O(1)
  events    rules decide that something critical is happening and collect
            every hazard in the danger zone into ONE event
            -> the model words the announcement -> fact check -> message log
  operator  PCM chunks -> push_audio (sequence-checked) -> SpeechSegmenter
            -> segment FIFO -> Whisper -> question FIFO
            -> the model answers from the situation -> fact check -> message log
  cabin     messages(after=id) returns every message newer than the id it holds

Every queue is first-in-first-out and unbounded on the server; when Whisper
falls far behind, push_audio answers "busy" and the sender keeps the chunk
and retries, so operator audio is delayed rather than dropped.
"""

import collections
import difflib
import json
import logging
import math
import os
import re
import threading
import time

import numpy as np

from ollama_client import DEFAULT_MODEL, DEFAULT_URL, OllamaClient, pick_model
from radar_situation import (SECTOR_WORDS, TerrainIndex, Vehicle, ViewBuilder, distance_facts,
                             present_kinds, situation_text, vehicle_text)
from speech_input import SAMPLE_RATE, SpeechSegmenter, WhisperTranscriber

LOG = logging.getLogger("assistant")

# ---------------------------------------------------------------------------
# What the model is told. {vehicle} is the truck and its radars as measured;
# the situation of the moment is sent with each request.
# ---------------------------------------------------------------------------

BRIEFING = """You are {name}, the radar co-pilot riding in the cab of a mining haul truck. \
You talk with the operator (call them "{operator}"); everything you say is spoken aloud, so \
talk like a calm, alert colleague: short, direct and natural.

THE TRUCK
{vehicle}

WHAT YOU KNOW
- Only what the radars measure: a map of the ground around the truck (drivable ground, slopes, \
walls and berms, drop-off edges, pits, obstacles) and the people and machines they track.
- Radar is not affected by fog, dust or darkness. The operator's eyes are.
- The danger zone is the strip the truck would drive over in the next {zone} m: ahead when \
driving forward, behind when reversing. Something beside that strip is not in the truck's way.
- Ground with no radar returns is unknown, not empty: past a drop-off or the crest of a slope \
the radar gets nothing back.
- Distances are measured from the truck's body. Directions are as the operator sees them from \
the cab.

HOW TO SPEAK
- Each message gives you the SITUATION RIGHT NOW. It is your only source of facts: never \
invent an object, a distance or a direction. If the SITUATION does not say, tell the operator \
you cannot tell from the radar.
- Answer what was asked first. Then add what matters for the truck right now, above all \
anything in the danger zone in the direction of travel.
- Give numbers exactly as written in the SITUATION. Do not convert or calculate. Write units \
as words: metres, seconds, kilometres per hour.
- Never promise that the way is safe or clear: say what the radar shows and how far it has \
mapped.
- Weigh the conditions, the truck's speed and its stopping distance when you judge urgency.
- Keep every distance with its own object and its own direction, exactly as on its line in \
the SITUATION.
- Never tell the operator that they can go, continue or reverse: give the facts and let \
them decide.
- Small talk and greetings ("what's up", "how are you", "thanks"): reply in kind, warmly and \
briefly, use the time of day, and offer your help. Do not recite the surroundings then, unless \
the SITUATION shows something in the danger zone.
- One to three short sentences, plain words, no lists.
- Reply as JSON: {{"say": "what you say to the operator"}}"""

SAY_SCHEMA = {"type": "object", "required": ["say"], "properties": {"say": {"type": "string"}}}

GREETING_TASK = ("EVENT: The operator has just switched you on. Greet them in a way that fits the "
                 "local time and say you are ready to help. Only if the SITUATION shows something "
                 "in a danger zone, add it; otherwise say nothing about the surroundings.")
BYE_TASK = "The operator is ending the conversation. Say goodbye in one short sentence."
LINK_LOST_TASK = ("EVENT: The radar data has stopped arriving. You no longer know what is around "
                  "the truck and cannot warn of anything. Tell the operator in one short sentence.")
LINK_BACK_TASK = ("EVENT: The radar data is arriving again. Tell the operator in one short "
                  "sentence, with the one fact from the SITUATION that matters most right now.")

# ---------------------------------------------------------------------------
# Settings. Everything about the chat can be set in a JSON file
# (jarvis_config.json); a missing file or key means the value below. The file
# is re-read while running, so the model can be changed without a restart.
# ---------------------------------------------------------------------------

CONFIG_DEFAULTS = {
    # --- the chat model (Ollama) ---
    "model": DEFAULT_MODEL,        # must be installed in Ollama; nothing is downloaded
    "ollama_url": DEFAULT_URL,
    "temperature": 0.1,            # higher = more varied wording, more mistakes to catch
    "max_tokens": 140,             # length limit of one reply
    "timeout_s": 12.0,             # how long to wait for one reply
    "think": False,                # reasoning models (qwen3): think before answering (slower)
    "keep_alive": "30m",           # how long Ollama keeps the model loaded
    # --- the conversation ---
    "name": "JARVIS",              # also the wake word: "Hey <name>"
    "operator": "operator",        # how the operator is addressed
    "answer_attempts": 3,          # tries per question before giving up (each is fact-checked)
    "history_turns": 4,            # earlier exchanges sent along, for follow-up questions
    "focus": True,                 # send only the facts a question is about (helps small models)
    "session_idle_s": 30.0,        # hands-free: the conversation closes after this much silence
    "wake_words": ["hey", "hi", "hello", "ok", "okay"],
    "bye_words": ["bye", "goodbye", "by", "buy"],   # the last two: as a recogniser may hear "bye"
    "name_sounds_like": ["jervis", "javis", "jarvus", "jarves", "travis", "garvis", "charvis"],
    # --- announcements ---
    "greeting": "once",            # greet when switched on: "once" per pipeline run, "always" or "never"
    "announce": "critical",        # "critical" (stop events only), "warning" or "caution"
    "hands_free_announce": "none",  # unprompted in "Hey <name>" mode: "none", "critical" (STOP only) or "all"
    "announce_every_s": 5.0,       # at most one announcement in this time (a more serious one is not held back)
    "event_timeout_s": 2.0,        # the model's time to word a STOP before the data alert is used
    "danger_zone_m": 40.0,         # how far along the truck's path is checked
    "path_max_turn_deg": 45.0,     # while steering, the path is checked only this far round the turn
    "alert_lead_s": 2.0,           # time allowed for wording and speaking a STOP: widens its range
    "alert_margin_m": 6.0,         # spare distance kept in front of a hazard
    # --- speech recognition (needs a restart) ---
    "whisper_model": "turbo",
    "whisper_device": "auto",
}

CONFIG_CHOICES = {"greeting": ("once", "always", "never"),
                  "announce": ("critical", "warning", "caution"),
                  "hands_free_announce": ("none", "critical", "all")}


def load_config(path=None, overrides=None):
    """Settings = defaults <- JSON file (if it exists) <- overrides.

    A wrong file never stops the pipeline: unknown keys and values of the
    wrong type are reported and ignored."""
    config = dict(CONFIG_DEFAULTS)
    loaded = {}
    if path:
        try:
            with open(path, encoding="utf-8") as file:
                loaded = json.load(file)
            if not isinstance(loaded, dict):
                raise ValueError("the file must hold one JSON object")
        except FileNotFoundError:
            loaded = {}
        except (OSError, ValueError) as error:
            LOG.warning("Ignoring %s: %s", path, error)
            loaded = {}
    for key, value in {**loaded, **(overrides or {})}.items():
        default = CONFIG_DEFAULTS.get(key)
        if key.startswith("_"):
            continue  # "_comment" style notes
        if key not in CONFIG_DEFAULTS:
            LOG.warning("Unknown setting %r ignored", key)
        elif isinstance(default, bool) != isinstance(value, bool) or not isinstance(
                value, (int, float) if isinstance(default, float) else type(default)):
            LOG.warning("Setting %r must be like %r; %r ignored", key, default, value)
        elif key in CONFIG_CHOICES and value not in CONFIG_CHOICES[key]:
            LOG.warning("Setting %r must be one of %s; %r ignored", key,
                        ", ".join(CONFIG_CHOICES[key]), value)
        else:
            config[key] = value
    return config


# ---------------------------------------------------------------------------
# Focus: which parts of the situation a question is about. Plain word
# matching - it only chooses what the model is shown, never what it says.
# ---------------------------------------------------------------------------

_TOPIC_WORDS = {topic: re.compile(words) for topic, words in {
    "travel": r"path|\bway\b|\broad\b|route|\bclear\b|\bsafe\b|proceed|continue|keep going|go on"
              r"|\bhit\b|hitting|run (in ?to|over)|crash|collid|block|\bstop|brake"
              r"|\b(can|could|may|should) i\b|\bgo\b|\bdriv",
    "ahead": r"ahead|in front|forward",
    "behind": r"behind|\bback\b|backing|rear|revers",
    "people": r"person|people|any ?one|any ?body|some ?one|some ?body|human|worker|pedestrian"
              r"|\bm[ae]n\b|\bguys?\b|\bhim\b",
    "machines": r"machine|vehicle|\bcars?\b|dozer|loader|excavator|dumper|equipment"
                r"|(other|another|haul|that|a) truck",
    "terrain": r"wall|berm|bund|\bpits?\b|hole|edge|drop|cliff|obstacle|rock|boulder|terrain"
               r"|hazard|slope",
    # About the truck itself or the conditions: answered from the standing lines.
    "self": r"weather|fog|visib|dark|night|\btime\b|radar|sensor|wide|width|long\b|length|how big"
            r"|speed|how fast|how slow|stopping distance",
}.items()}
_SIDEWAYS = re.compile(r"\bleft\b|(on|to|my|the) right|right( hand)? side|around|near|close|beside")
_EVERYTHING = re.compile(r"status|report|what (do|can) you see|what'?s (around|out there|happening"
                         r"|going on)|situation|update|everything|anything|what is (ahead|behind|in front)")
_SOCIAL = re.compile(r"what'?s up|how are you|how'?s it going|how do you do|good (morning|afternoon"
                     r"|evening|night)|thank|cheers|who are you|what are you|what can you do"
                     r"|are you there|can you hear me|nice to meet|your name|^\W*(bye|goodbye)\b"
                     r"|^\W*(hey|hi|hello|ok|okay|yo)?\W*\w*\W*$")
_REFERS_BACK = re.compile(
    r"^\s*(and|what about|how about)\b|\b(is|are|was|does|do|did|can|will|would|where'?s|where is"
    r"|where are|about|hit|see|pass|reach|near|to|of|at|with) (it|he|she|they|him|her|them|those"
    r"|that)\b(?! (safe|ok|okay|clear|fine|all ?right|possible|good|a|an|the)\b)"
    r"|\bthe (other|nearest|closest)( one)?\b|\bthat one\b", re.IGNORECASE)


def focus_for(question, previous=None, moving=False):
    """-> (focus, small_talk). focus is a set for radar_situation.situation_text,
    or None for the whole situation; previous is the last question's focus."""
    text = question.lower()
    topics = {topic for topic, pattern in _TOPIC_WORDS.items() if pattern.search(text)}
    if _SIDEWAYS.search(text):
        topics |= {"people", "machines", "terrain"}
    if _EVERYTHING.search(text):
        return None, False
    if not topics:
        if _SOCIAL.search(text) and len(text.split()) <= 8:
            return set(), True
        # "Is it moving?", "and the other one?": about what was just discussed.
        return (previous if previous is not None and _REFERS_BACK.search(text) else None), False
    if topics & {"travel", "ahead", "behind"}:
        topics.add("people")  # whoever is near matters whenever the truck is to move
    if moving:
        topics.add("travel")  # under way: what is in the truck's path always matters
    return topics - {"self"}, False

# ---------------------------------------------------------------------------
# The fact check. The model writes freely, so what it wrote is compared with
# what it was given before a word of it is spoken. Measured with llama3.2:3b,
# the typical mistakes were a distance attached to the wrong object ("a person
# 43 metres ahead" - that was the machine), a wrong direction, and now and
# then an invented hazard; each of these is caught here and sent back.
# ---------------------------------------------------------------------------

_QUANTITY = re.compile(
    r"(\d+(?:\.\d+)?)[\s-]*(m/s|km/h|kph|kilomet(?:re|er)s? (?:per|an) hour|met(?:re|er)s?\b|m\b"
    r"|seconds?\b|secs?\b|s\b|minutes?\b|mins?\b|hours?\b|degrees?\b)?", re.IGNORECASE)
# The truck placed "ahead of" a thing: the relation is the other way round.
_REVERSED = re.compile(r"\d\s*(m|met(?:re|er)s?)\s+(ahead|in front) of (a|an|the)\b", re.IGNORECASE)
# "safe" / "clear" as a promise. "Not clear", "isn't safe", "unsafe" are fine.
_PROMISE = re.compile(r"(?<!not )(?<!n't )(?<!no )(?<!never )\b(safe|safely|clear)\b"
                      r"|\b(everything|all)( is|'s| looks| seems)? (good|fine|ok|okay|well|normal|quiet)\b"
                      r"|\blook(s|ing) good\b|\bnothing to worry\b|\bno problems?\b", re.IGNORECASE)
_PERMISSION = re.compile(r"\byou (can|may|could|are free to|are good to|should be able to) "
                         r"(now |safely |still |just )?(continue|proceed|go\b|drive|reverse|back up"
                         r"|keep (going|driving)|carry on|move)", re.IGNORECASE)
_STOP = re.compile(r"\b(stop|brake|halt)", re.IGNORECASE)
STOP_ORDER = (_STOP, "it did not tell the operator to stop")
_UNMAPPED = re.compile(r"map|ground|unknown|radar", re.IGNORECASE)
_WEATHER = re.compile(r"\b(wind|breeze|rain|snow|storm|sun\b|sunny|sunshine|cloud|temperature|humid)",
                      re.IGNORECASE)
# "Nothing in the way" in its various wordings.
_DENIAL = re.compile(r"\bno (other |more |further )?(hazard|obstacle|danger|threat)s?\b"
                     r"|\bnothing\b[^.!?;]*\b(path|way|zone|ahead|behind|mapped|tracked|front)\b"
                     r"|\b(path|way) (is|looks|seems) (free|open|empty)\b"
                     r"|\bno(thing| one|body)? (is )?(in|on) (the|your) (way|path)\b", re.IGNORECASE)
_NEGATION = re.compile(r"\b(no|not|none|nobody|without|any|neither|nor|cannot|whether|if)\b|n't",
                       re.IGNORECASE)
# Words a reply may use for each kind of thing the radar reports.
_KIND_WORDS = {kind: re.compile(rf"\b({words})", re.IGNORECASE) for kind, words in {
    "person": r"person|people|someone|somebody|anyone|worker|pedestrian|walker|man\b|guy|human|him\b",
    "machine": r"machine|vehicle|dozer|excavator|loader|equipment",
    "moving object": r"object|mover",
    "wall": r"wall|berm|bund|barrier|bank\b",
    "drop-off edge": r"drop|edge|ledge|cliff",
    "pit": r"pit\b|pits\b|hole|crater",
    "obstacle": r"rock|boulder|debris",
    "mapped ground": r"map|ground|radar|unknown|coverage",
}.items()}
# The narrower wordings that assert such a thing exists.
_KIND_CLAIMS = {kind: re.compile(words, re.IGNORECASE) for kind, words in {
    "person": r"\b(person|people|someone|somebody|worker|pedestrian|walker)\b",
    "machine": r"\b(machines?|dozers?|excavators?|loaders?)\b",
    "wall": r"\b(walls?|berms?)\b",
    "drop-off edge": r"\b(drop-?offs?|cliffs?|ledges?)\b",
    "pit": r"(?<!open )(?<!open-)\bpits?\b",
    "obstacle": r"\b(boulders?|rocks?)\b",
}.items()}
_SIDE_WORDS = {side: re.compile(words, re.IGNORECASE) for side, words in {
    "left": r"\bleft\b",
    # "right" the direction, not "right now" / "right behind you".
    "right": r"\b(on|to|your|the|my|its) (\w+ )?right\b|\bright[- ](side|hand)|\b(ahead|behind|front|rear)[- ]right\b",
    "ahead": r"\b(ahead|front|forward)",
    "behind": r"\b(behind|back\b|rear|revers)",
}.items()}


def quantities(text):
    """[(value, unit or None, start, end)] for every number in the text;
    units are reduced to "m", "s", "min", "h", "km/h", "m/s", "degrees"."""
    found = []
    for match in _QUANTITY.finditer(text):
        unit = (match.group(2) or "").lower()
        unit = (None if not unit else unit if unit == "m/s" else "km/h" if unit[0] == "k" else
                "min" if unit.startswith("min") else "m" if unit[0] == "m" else
                "s" if unit[0] == "s" else "h" if unit[0] == "h" else "degrees")
        found.append((float(match.group(1)), unit, match.start(), match.end()))
    return found


_SPOKEN_UNITS = {"m": "metres", "s": "seconds", "km/h": "kilometres per hour",
                 "m/s": "metres per second"}


def for_speech(say):
    """'27m' -> '27 metres': abbreviations a speech synthesiser would stumble on."""
    out, last = [], 0
    for value, unit, start, end in quantities(say):
        if unit in _SPOKEN_UNITS:
            word = _SPOKEN_UNITS[unit]
            if value == 1 and unit in ("m", "s"):
                word = word[:-1]
            out.append(say[last:start] + f"{value:g} {word}")
            last = end
    return "".join(out) + say[last:]


# Where one fact ends and the next begins ("... ahead and a machine ..."), but
# not a direction carried on ("... ahead and to your right").
_JOIN = r";|\b(?:and|but|while)\b(?!\s+(?:to|on)\b)"
_BREAK = re.compile(_JOIN + r"|\d", re.IGNORECASE)
_IN_THE_WAY = re.compile(r"\b(on|in) (your|the|our|my) (path|way)\b|\bhit(ting)?\b|\bcollision\b"
                         r"|\brun(ning)? (in ?to|over)\b|\b(in|within|inside) (the|your|our) danger zone\b",
                         re.IGNORECASE)


def _around(sentence, start, end):
    """The words right before a number, and those after it up to the next
    fact (a joining word or another number): where its object and direction
    are named."""
    before = re.split(_JOIN, sentence[:start], flags=re.IGNORECASE)[-1]
    after = _BREAK.split(sentence[end:], maxsplit=1)[0]
    return " ".join(before.split()[-4:] + after.split()[:8])


def _wrongly_in_the_way(say, view):
    """A person or machine said to be in the truck's way when it is not."""
    on_path = {item["kind"] for item in view["objects"] if item["on_path"]}
    for clause in re.split(r"[.!?;,]|\b(?:and|but|while)\b", say, flags=re.IGNORECASE):
        if not _IN_THE_WAY.search(clause) or _NEGATION.search(clause):
            continue
        for kind in ("person", "machine"):
            others = [other for other in _KIND_WORDS if other not in (kind, "mapped ground")
                      and _KIND_WORDS[other].search(clause)]
            if _KIND_WORDS[kind].search(clause) and kind not in on_path and not others \
                    and any(item["kind"] == kind for item in view["objects"]):
                return (f"it said the {kind} is in the truck's way, but the SITUATION says "
                        f"the {kind} is NOT on the truck's path")
    return None


def _misplaced(say, claims, neutral, beside=()):
    """A distance said about the wrong thing or the wrong side -> the reason.

    claims: which distance is whose; neutral: distances that belong to no
    object (stopping distance, zone length); beside: sideways clearances."""
    for sentence in re.split(r"(?<=[.!?;])\s+", say):
        kinds_here = {kind for kind, pattern in _KIND_WORDS.items() if pattern.search(sentence)}
        specific = kinds_here - {"mapped ground"}
        for value, unit, start, end in quantities(sentence):
            if unit != "m":
                continue
            window = _around(sentence, start, end)
            matching = [claim for claim in claims if claim["m"] == value]
            if not matching:
                # Not any object's distance (the stopping distance, the zone
                # length, a size of the truck): it must not be pinned on one.
                pinned = [kind for kind, pattern in _KIND_WORDS.items()
                          if kind != "mapped ground" and pattern.search(window)]
                if pinned and value not in beside:
                    return (f"it gave {value:g} metres as the distance of the {pinned[0]}, "
                            "which the SITUATION does not say")
                continue
            if value in neutral:
                continue  # could be either: not checkable
            named = [claim for claim in matching if claim["kind"] in kinds_here]
            if specific and not named:
                return (f"it gave {value:g} metres to the wrong thing. "
                        f"The SITUATION says: {matching[0]['text']}")
            sides = {side for side, pattern in _SIDE_WORDS.items() if pattern.search(window)}
            allowed = set().union(*(claim["sides"] for claim in named or matching))
            if sides - allowed:
                return (f"it gave {value:g} metres in the wrong direction. "
                        f"The SITUATION says: {(named or matching)[0]['text']}")
    return None


def _invented(say, present):
    """A person, machine, wall... asserted that the situation does not hold."""
    for kind, pattern in _KIND_CLAIMS.items():
        if kind in present:
            continue
        for match in pattern.finditer(say):
            sentence_start = max(say.rfind(mark, 0, match.start()) for mark in ".!?;") + 1
            if not _NEGATION.search(say[sentence_start:match.start()]):
                return f"it mentioned a {kind}, but the SITUATION has none"
    return None


def _denied(say, view):
    """'Nothing in the way' said about a danger zone that holds a hazard."""
    if view is None or not view["map_live"]:
        return None
    for sentence in re.split(r"(?<=[.!?;])\s+", say):
        if not _DENIAL.search(sentence):
            continue
        sides = [side for side in ("ahead", "behind") if _SIDE_WORDS[side].search(sentence)]
        for side in sides or [view["where"]]:
            path = view["paths"][side]
            hazards = [hazard for hazard in path["hazards"]
                       if path["mapped_m"] is None or hazard["distance_m"] <= path["mapped_m"]]
            # Fine if the reply names what is there ("no other hazard than the wall").
            if hazards and not any(_KIND_WORDS[hazard["kind"]].search(say)
                                   or (hazard["kind"] == "obstacle" and "obstacle" in say.lower())
                                   for hazard in hazards):
                return (f"it said nothing is in the way {side}, but the SITUATION has: "
                        f"{hazards[0]['kind']} on the path, {hazards[0]['distance_m']} m {side}")
    return None


def check_reply(reply, facts, must_have=(), view=None, max_chars=420):
    """Is the model's reply fit to be spoken? -> (sentence, None) or (None, reason).

    facts: the text the model was given to draw on (truck, situation, task)
    view:  the situation as data, for the checks that need to know which
           distance is whose and what exists at all
    Rejected: wrong shape, too long, a number - with its unit - that is not in
    the facts (an invented distance or time), a distance given to the wrong
    object or direction, an object the situation does not hold, "nothing in
    the way" when something is, a promise of safety or permission to drive,
    and a missing must_have: a string is a number that has to appear, a
    (pattern, reason) pair is wording that has to appear."""
    if not isinstance(reply, dict) or not isinstance(reply.get("say"), str):
        return None, "it was not a JSON object with a \"say\" text"
    say = " ".join(reply["say"].replace("*", "").replace("#", "").split())
    if not say:
        return None, "it was empty"
    if len(say) > max_chars:
        return None, "it was too long"
    known = quantities(facts)
    values = {value for value, _unit, _start, _end in known}
    pairs = {(value, unit) for value, unit, _start, _end in known}
    for value, unit, _start, _end in quantities(say):
        if value not in values or (unit is not None and (value, unit) not in pairs):
            return None, (f"it used \"{value:g}{' ' + unit if unit else ''}\", which is not in "
                          "the SITUATION")
    if view is not None:
        beside = {clearance for item in view["objects"] for clearance in item["beside_m"].values()}
        wrong = (_misplaced(say, distance_facts(view), (view["stopping_m"], view["danger_zone_m"]),
                            beside)
                 or _invented(say, present_kinds(view)) or _denied(say, view)
                 or _wrongly_in_the_way(say, view))
        if wrong:
            return None, wrong
    if _REVERSED.search(say):
        return None, ("it put the truck ahead of the thing; say the thing is that far "
                      "ahead of the truck")
    weather = _WEATHER.search(say)
    if weather and weather.group(0).lower() not in facts.lower():
        return None, "it described weather that the SITUATION does not give"
    if _PROMISE.search(say):
        return None, "it promised that something is safe or clear, which the radar cannot know"
    if _PERMISSION.search(say):
        return None, "it told the operator they can go; only give the facts"
    said = {f"{value:g}" for value, _unit, _start, _end in quantities(say)}
    for needed in must_have:
        if isinstance(needed, str):
            if needed not in said:
                return None, f"it left out the distance {needed}"
        elif not needed[0].search(say):
            return None, needed[1]
    return for_speech(say), None


# ---------------------------------------------------------------------------
# Events: rules decide WHEN something must be announced and gather the facts.
# ---------------------------------------------------------------------------

LEVELS = {"caution": 1, "warning": 2, "critical": 3}


class HazardAnnouncer:
    """Watches the danger zone and raises ONE event for everything in it.

    A hazard on the truck's path (or the end of the mapped ground) is
      critical  when it lies within the critical range (range_m): the ground
                the truck covers while the alert is worded and spoken, the
                operator reacts and the truck brakes - plus margin_m, and at
                least critical_m; also a person within near_person_m of the
                moving truck
      warning   within warning_m or warning_s of driving
      caution   anywhere else in the danger zone
    Only events at or above `announce` are raised (default: critical only).
    An event carries every hazard in the danger zone, nearest first, so
    several obstacles become one announcement instead of one each.
    Only "firm" detections count (see ViewBuilder._firm).

    A critical alert STANDS for as long as a hazard stays in the danger zone
    on that side, also while the truck is stopped or backing away from it.
    Driving at the same hazard again raises the alert at once - without
    waiting until the truck is fast enough for it to be critical anew -
    marked "kept": the listener has its wording already and need not wait
    for the model. Once the danger zone is clear the alert is dropped; the
    next one is new."""

    def __init__(self, announce="critical", vehicle=None, lead_s=2.0, margin_m=6.0, critical_m=8.0,
                 near_person_m=6.0, warning_m=20.0, warning_s=7.0, every_s=5.0, repeat_s=4.0,
                 warning_repeat_s=8.0, resume_s=2.0, same_place_m=8.0, release_s=3.0):
        self.min_level = LEVELS[announce]
        self.vehicle = vehicle or Vehicle()
        self.lead_s = lead_s              # time to word and speak an alert (the model needs a moment)
        self.margin_m = margin_m
        self.critical_m = critical_m
        self.near_person_m = near_person_m
        self.warning_m = warning_m
        self.warning_s = warning_s
        # No more than one announcement in this time, whatever it is about;
        # only something more serious than the last one is not kept waiting.
        self.every_s = every_s
        self.repeat_s = repeat_s
        self.warning_repeat_s = warning_repeat_s
        self.resume_s = resume_s          # shortest gap before a standing alert is said again
        self.same_place_m = same_place_m  # a hazard this close to the announced one is the same one
        self.release_s = release_s        # a hazard missing from the map this long is gone
        self._alerts = 0
        self.reset()

    def reset(self):
        self._episodes = {}  # "ahead" / "behind" -> what was announced there and still stands
        self._said_at, self._said_level = -math.inf, 0  # the last announcement, of any kind

    @property
    def standing(self):
        """The directions in which a critical alert stands."""
        return sorted(side for side, episode in self._episodes.items() if episode["level"] == 3)

    def range_m(self, view):
        """How far away a hazard on the path already means "stop now"."""
        vehicle = self.vehicle
        speed = view["speed_mps"]
        if view["accel"] == "speeding up":
            # Still on the throttle: the truck keeps gaining speed until the
            # operator has heard the alert and reacted, and brakes from there.
            time_s = self.lead_s + vehicle.reaction_s
            top = max(speed, min(vehicle.max_speed_mps, speed + vehicle.accel_mps2 * time_s))
            ramp_s = (top - speed) / vehicle.accel_mps2 if vehicle.accel_mps2 > 0 else 0.0
            covered = ((speed + top) / 2 * ramp_s + top * (time_s - ramp_s)
                       + top * top / (2.0 * vehicle.brake_mps2))
        else:
            covered = speed * self.lead_s + vehicle.stopping_m(speed)
        return max(covered + self.margin_m, self.critical_m)

    @staticmethod
    def _on_path(view, side):
        """Firm hazards on that side's path, with the end of the mapped ground."""
        path = view["paths"][side]
        mapped = path["mapped_m"]
        hazards = [dict(hazard) for hazard in path["hazards"]
                   if hazard["firm"] and (mapped is None or hazard["distance_m"] <= mapped)]
        if mapped is not None:
            hazards.append({"kind": "unmapped ground", "distance_m": mapped, "where": side,
                            "source": "map"})
        return hazards

    @staticmethod
    def _beside(view, side, within_m):
        """People right beside the truck, off its path."""
        return [{"kind": "person", "distance_m": item["distance_m"], "where": item["sector"],
                 "source": "track", "level": 3, "beside": True, "x": item["x"], "y": item["y"]}
                for item in view["objects"]
                if item["kind"] == "person" and item["firm"] and side not in item["on_path"]
                and item["distance_m"] <= within_m]

    def _place(self, view, hazard):
        """Roughly where a hazard is on the site, to tell it from another one
        of its kind: that far beyond the truck's end, straight along its heading."""
        if "x" in hazard:
            return hazard["x"], hazard["y"]
        front_m, rear_m, _half_width = self.vehicle.extent()
        along = (-(rear_m + hazard["distance_m"]) if hazard["where"] == "behind"
                 else front_m + hazard["distance_m"])
        yaw = math.radians(view["yaw_deg"])
        return (view["position_m"][0] + along * math.cos(yaw),
                view["position_m"][1] + along * math.sin(yaw))

    def update(self, view, now):
        """-> event dict, or None when nothing new has to be said.

        event: {"priority", "where", "zone_m", "speed_kmh", "stopping_m", "range_m",
                "alert": number of the alert it belongs to,
                "kept": True when that alert stands and is only being said again,
                "hazards": [{"kind", "distance_m", "where", "level", ...}, ...]}"""
        live = view["map_live"]
        moving = live and view["motion"] != "stopped"
        side = view["where"]
        reach = self.range_m(view)
        hazards, level = [], 0
        if moving:
            hazards = self._on_path(view, side)
            for hazard in hazards:
                reach_s = hazard["distance_m"] / max(view["speed_mps"], 0.1)
                hazard["level"] = (3 if hazard["distance_m"] <= reach else
                                   2 if hazard["distance_m"] <= self.warning_m
                                   or reach_s <= self.warning_s else 1)
            # Someone right beside a moving truck, even off its path.
            hazards += self._beside(view, side, self.near_person_m)
            hazards.sort(key=lambda hazard: hazard["distance_m"])
            level = max((hazard["level"] for hazard in hazards), default=0)

        # What was announced stands while a hazard is in the danger zone on
        # its side - whichever way the truck is moving now, or standing.
        for where, episode in list(self._episodes.items()):
            if not (moving and where == side):
                episode["paused"] = True
            if live and (self._on_path(view, where)
                         or self._beside(view, where, 1.5 * self.near_person_m)):
                episode["seen"] = now
            elif now - episode["seen"] > self.release_s:
                del self._episodes[where]

        nearest = hazards[0] if hazards else None
        place = self._place(view, nearest) if hazards else None
        episode = self._episodes.get(side)
        closing = view["accel"] != "slowing down"
        # The alert stands, the truck had stopped or turned away, and now it
        # is driving at that same hazard again: still a stop, said at once -
        # however slowly the truck is moving yet.
        resumed = (episode is not None and bool(hazards) and episode["level"] == 3
                   and episode["paused"] and closing and now - episode["said"] >= self.resume_s
                   and math.dist(place, episode["place"]) <= self.same_place_m)
        if resumed:
            level = 3
        if not hazards or level < self.min_level:
            return None
        urgent = {hazard["kind"] for hazard in hazards if hazard["level"] == level}
        kept = resumed
        if episode is not None and not resumed:
            since = now - episode["said"]
            new = urgent - episode["kinds"]
            same_place = math.dist(place, episode["place"]) <= self.same_place_m
            standing = level == 3 and episode["level"] == 3
            # While the truck is already slowing down the operator has heard
            # it: the same warning is not repeated, only something new is said.
            due = (level > episode["level"]
                   or (closing and level == 3 and since >= self.repeat_s)
                   or (closing and level == 2 and since >= self.warning_repeat_s)
                   # A kind of hazard that has not been announced yet - unless
                   # the map merely found a better name for the announced spot
                   # while the truck is already stopping for it.
                   or (bool(new) and since >= 2.0 and (closing or not same_place)))
            if not due:
                return None
            kept = standing and not new and same_place and nearest["kind"] in episode["kinds"]
        # Something is due - but not more often than every `every_s`. It stays
        # due: when the time is up, what is said is the situation of then,
        # its most serious hazard first.
        if now - self._said_at < self.every_s and level <= self._said_level:
            return None
        self._said_at, self._said_level = now, level
        if not kept:
            self._alerts += 1
        self._episodes[side] = {
            "id": self._alerts, "level": level, "said": now, "seen": now, "place": place,
            "kinds": (episode["kinds"] if kept else set()) | {hazard["kind"] for hazard in hazards},
            "paused": False}
        return {"priority": next(name for name, value in LEVELS.items() if value == level),
                "where": side, "zone_m": view["paths"][side]["reach_m"], "speed_kmh": view["speed_kmh"],
                "stopping_m": view["stopping_m"], "range_m": round(reach),
                "alert": self._episodes[side]["id"], "kept": kept, "hazards": hazards}


def _event_line(hazard):
    if hazard["kind"] == "unmapped ground":
        return (f"the mapped ground ends {hazard['distance_m']} m {hazard['where']} "
                "(what lies beyond is unknown)")
    if hazard.get("beside"):
        return (f"person right beside the truck, {hazard['distance_m']} m "
                f"{SECTOR_WORDS[hazard['where']]}")
    return f"{hazard['kind']} on the path, {hazard['distance_m']} m {hazard['where']}"


def event_task(event):
    """The event as the model is told about it."""
    critical = event["priority"] == "critical"
    nearest, others = event["hazards"][0], event["hazards"][1:]
    lines = [("EVENT - ANNOUNCE NOW: the truck must stop." if critical else
              "EVENT - ANNOUNCE NOW: hazard in the danger zone.")
             + f" It is doing {event['speed_kmh']} km/h and needs {event['stopping_m']} m to stop.",
             f"Nearest hazard: {_event_line(nearest)}."]
    if others:
        lines.append(f"Also in the danger zone, further away: {len(others)} more ("
                     + "; ".join(_event_line(hazard) for hazard in others) + ").")
    lines.append("Tell the operator in ONE short sentence: "
                 + ("first the order to stop, then " if critical else "")
                 + "the nearest hazard with its distance"
                 + (", then only how many more there are - do not list them." if others else "."))
    return "\n".join(lines)


def event_fallback(event):
    """The alert built from the event's own data, used ONLY when the model
    failed or was too slow for a critical event: a STOP must never be lost."""
    nearest, count = event["hazards"][0], len(event["hazards"])
    if nearest["kind"] == "unmapped ground":
        what = f"ground not mapped beyond {nearest['distance_m']} metres {nearest['where']}"
    else:
        what = (f"{nearest['kind']} {nearest['distance_m']} metres "
                f"{SECTOR_WORDS.get(nearest['where'], nearest['where'])}")
    if count > 1:
        return f"Stop. {count} hazards, nearest: {what}."
    return f"Stop. {what[0].upper()}{what[1:]}."


# ---------------------------------------------------------------------------
# The assistant: queues, worker threads and the message log.
# ---------------------------------------------------------------------------

_WORD = re.compile(r"[a-z0-9']+")
# What Whisper tends to "hear" in silence or noise: not worth an answer.
_FILLER = {"", "you", "thank you", "thanks", "thanks for watching", "bye", "okay", "ok", "so"}


class VoiceAssistant:
    def __init__(self, config=None, config_path=None, whisper_root=None, llm=None,
                 transcriber=None, vehicle=None, view_builder=None, announcer=None,
                 log_size=500, max_backlog_s=120.0, batch_s=28.0, stale_s=5.0):
        """config: settings that override the file (e.g. {"model": ...} from the
        command line); config_path: the JSON file, re-read when it changes.
        llm / transcriber / vehicle / view_builder / announcer can be handed in
        ready-made (tests, other hosts); otherwise they are built from the settings."""
        self.config_path = config_path
        self._overrides = dict(config or {})
        self.config = load_config(config_path, self._overrides)
        self._config_stamp = self._config_modified()
        self.llm = llm                      # anything with chat_json(messages, timeout_s, schema)
        self._own_llm = llm is None         # no model handed in: connect to Ollama ourselves
        self.transcriber = transcriber or WhisperTranscriber(
            model=self.config["whisper_model"], device=self.config["whisper_device"],
            download_root=whisper_root)
        self.vehicle = vehicle or (view_builder.vehicle if view_builder else Vehicle())
        self.builder = view_builder or ViewBuilder(self.vehicle)
        self._own_announcer = announcer is None
        self.announcer = announcer or HazardAnnouncer(self.config["announce"], vehicle=self.vehicle)
        self._kept = (None, {})             # (alert number, {what it is about: (wording, distance)})
        self.hands_free = False             # True: wake word starts a talk; nothing unprompted
        self._greeted = False               # the greeting has been given in this run
        self.max_backlog_s = max_backlog_s  # queued speech beyond this -> "busy"
        self.batch_s = batch_s              # speech handed to Whisper in one pass
        self.max_open_pieces = 2            # mid-sentence pieces joined before answering
        self.stale_s = stale_s
        self.boot = f"{time.time_ns():x}"   # lets a client notice a restart
        self.stop_event = threading.Event()

        self._data_lock = threading.Lock()
        self._pose = None
        self._pose_time = None
        self._pose_at = None
        self._tracks = []
        self._tracks_seen = None
        self._snapshot = None
        self._snapshot_at = None
        self._terrain = None
        self._terrain_of = None
        self._link_lost = False
        self._conditions = {}
        self._briefing = (None, None)       # (what it was built from, text)

        self._log = threading.Condition()
        self._messages = collections.deque(maxlen=log_size)
        self._next_id = 1
        self._revision = 0
        self._state = {"speech": "loading", "llm": None, "transcribing": False, "thinking": False,
                       "alert": []}         # alert: the directions in which a STOP alert stands
        self._spoken = collections.deque(maxlen=20)  # (wall time, words) for the echo guard

        self._audio_lock = threading.Lock()
        self._session = None
        self._segments = collections.deque()
        self._segments_ready = threading.Condition()
        self._backlog_s = 0.0
        self._utterance = []

        self._questions = collections.deque()
        self._questions_ready = threading.Condition()
        self._history = collections.deque(maxlen=1)  # (operator said, reply); sized by the settings
        self._last_focus = None
        self._talk_until = 0.0      # hands-free: when the open conversation closes (monotonic)
        self._talk_until_wall = 0.0  # the same moment as wall-clock time, for the cabin
        self._talk_open = False
        self._threads = []
        self._apply_config()

    # ----- settings ----------------------------------------------------------
    def _config_modified(self):
        try:
            return os.path.getmtime(self.config_path) if self.config_path else None
        except OSError:
            return None

    def _apply_config(self):
        config = self.config
        self.name = config["name"]
        self._names = {self.name.lower(), *(word.lower() for word in config["name_sounds_like"])}
        self._wake_words = {word.lower() for word in config["wake_words"]}
        self._bye_words = {word.lower() for word in config["bye_words"]}
        self.builder.path_reach_m = float(config["danger_zone_m"])
        self.builder.path_max_turn_deg = max(5.0, float(config["path_max_turn_deg"]))
        if self._own_announcer:
            self._apply_announce()
            self.announcer.lead_s = max(0.0, float(config["alert_lead_s"]))
            self.announcer.margin_m = max(0.0, float(config["alert_margin_m"]))
            self.announcer.every_s = max(0.0, float(config["announce_every_s"]))
        turns = max(1, int(config["history_turns"]))
        if self._history.maxlen != turns:
            self._history = collections.deque(self._history, maxlen=turns)
        self._briefing = (None, None)

    def reload_config(self):
        """Pick up an edited settings file. -> True when something was re-read."""
        stamp = self._config_modified()
        if stamp == self._config_stamp:
            return False
        self._config_stamp = stamp
        before = self.config
        self.config = load_config(self.config_path, self._overrides)
        self._apply_config()
        LOG.info("Settings re-read from %s", self.config_path)
        chat = ("model", "ollama_url", "temperature", "max_tokens", "timeout_s", "think", "keep_alive")
        if self._own_llm and any(before[key] != self.config[key] for key in chat):
            self.llm = None  # the answer loop connects again with the new settings
            self._set_state(llm=None)
        self._bump()
        return True

    # ----- lifecycle --------------------------------------------------------
    def start(self):
        for target in (self._hazard_loop, self._speech_loop, self._answer_loop):
            thread = threading.Thread(target=target, daemon=True, name=target.__name__)
            thread.start()
            self._threads.append(thread)
        return self

    def stop(self):
        self.stop_event.set()
        for condition in (self._segments_ready, self._questions_ready, self._log):
            with condition:
                condition.notify_all()
        close = getattr(self.transcriber, "close", None)
        if close is not None:
            close()

    def reset(self):
        """Scenario switch: forget the learned world, keep the conversation."""
        with self._data_lock:
            self._tracks, self._tracks_seen = [], None
            self._snapshot = self._terrain = self._terrain_of = None
            self._snapshot_at = None
        self.builder.reset()
        self.announcer.reset()

    # ----- pipeline side: store references only ------------------------------
    def update_pose(self, time_s, pose):
        self._pose, self._pose_time, self._pose_at = pose, time_s, time.monotonic()

    def update_terrain(self, snapshot):
        self._snapshot, self._snapshot_at = snapshot, time.monotonic()

    def update_tracks(self, tracks):
        self._tracks = tracks

    def update_mount(self, radar_id, radar_pose, platform_pose):
        self.vehicle.note_mount(radar_id, radar_pose, platform_pose)

    # ----- cabin side: conditions and settings --------------------------------
    def set_context(self, data):
        """What only the cab knows: weather and light ("fog", "night"), the
        site name ("site") and optional radar details ("radars": [{"radar_id",
        "horizontal_fov_deg", "max_range_m", ...}])."""
        conditions = {key: data[key] for key in ("fog", "night") if isinstance(data.get(key), bool)}
        if isinstance(data.get("site"), str):
            conditions["site"] = data["site"][:60]
        self._conditions = {**self._conditions, **conditions}
        if isinstance(data.get("radars"), list):
            self.vehicle.radar_specs = {
                str(radar["radar_id"]): {key: radar[key] for key in ("horizontal_fov_deg", "max_range_m")
                                         if isinstance(radar.get(key), (int, float))}
                for radar in data["radars"] if isinstance(radar, dict) and "radar_id" in radar}
        return self.state()

    @property
    def quiet(self):
        """Hands-free mode that only answers: nothing at all is said unprompted."""
        return self.hands_free and self.config["hands_free_announce"] == "none"

    def _apply_announce(self):
        """What is announced unprompted: the `announce` level - in hands-free
        mode, what `hands_free_announce` leaves of it."""
        level = self.config["announce"]
        if self.hands_free and self.config["hands_free_announce"] == "critical":
            level = "critical"
        if self._own_announcer:
            self.announcer.min_level = LEVELS[level]

    def set_settings(self, data):
        """{"hands_free": bool}. Hands-free on: the microphone stays open, "Hey
        <name>" starts a conversation, and nothing is said unprompted (unless
        the hands_free_announce setting lets alerts through)."""
        wanted = data.get("hands_free")
        if isinstance(wanted, bool) and wanted != self.hands_free:
            self.hands_free = wanted
            self.announcer.reset()
            self._apply_announce()
            self._talk_open, self._talk_until = False, 0.0
            self._bump()
        return self.state()

    # ----- view --------------------------------------------------------------
    def view(self, now=None):
        """Current facts, or None before the first pose."""
        now = time.monotonic() if now is None else now
        with self._data_lock:
            pose, tracks, snapshot = self._pose, self._tracks, self._snapshot
            if pose is None:
                return None
            if snapshot is not self._terrain_of:
                self._terrain = TerrainIndex(snapshot) if snapshot is not None else None
                self._terrain_of = snapshot
            if tracks is not self._tracks_seen:
                self.builder.note_tracks(tracks, self._terrain)
                self._tracks_seen = tracks
            age = None if self._snapshot_at is None else now - self._snapshot_at
            return self.builder.build(self._pose_time, pose, tracks, self._terrain,
                                      age is not None and age < self.stale_s, age)

    # ----- the model writes --------------------------------------------------
    def briefing(self, view):
        """The standing briefing. Rebuilt only when the truck's description
        changes (a radar re-aimed), so the model server can reuse its work."""
        mounts = view["mounts"] if view else self.vehicle.mounts()
        height = view["cab_height_m"] if view else None
        key = (json.dumps(mounts, sort_keys=True), json.dumps(self.vehicle.radar_specs, sort_keys=True),
               None if height is None else round(height))
        if self._briefing[0] != key:
            self._briefing = (key, BRIEFING.format(
                name=self.name, operator=self.config["operator"],
                vehicle=vehicle_text(self.vehicle, view), zone=round(self.builder.path_reach_m)))
        return self._briefing[1]

    def _facts(self, view, task):
        """What a sentence is checked against: the truck and the WHOLE
        situation (the model may have been shown only part of it) - not the
        instructions or earlier replies, which describe other moments."""
        return "\n".join((vehicle_text(self.vehicle, view),
                          situation_text(view, self._conditions), task))

    def compose(self, task, view, attempts=1, timeout_s=None, must_have=(), history=False,
                focus=None):
        """Have the model say something. -> (sentence or None, details)

        focus: the parts of the situation to show (None = all of it).
        The reply is checked against the facts it was given; a rejected reply
        goes back with the reason, up to `attempts` tries. None means nothing
        fit to speak came out."""
        llm = self.llm
        if llm is None:
            return None, {"reason": "the language model is not reachable"}
        briefing = self.briefing(view)
        request = (f"SITUATION RIGHT NOW\n{situation_text(view, self._conditions, focus)}"
                   f"\n\n{task}")
        messages = [{"role": "system", "content": briefing}]
        if history:
            for asked, said in self._history:
                messages += [{"role": "user", "content": f"OPERATOR SAYS: {asked}"},
                             {"role": "assistant", "content": json.dumps({"say": said})}]
        messages.append({"role": "user", "content": request})
        facts = self._facts(view, task)
        reason = None
        for attempt in range(1, attempts + 1):
            reply = llm.chat_json(messages, timeout_s=timeout_s, schema=SAY_SCHEMA)
            if reply is None:
                return None, {"reason": "the language model did not answer in time", "attempts": attempt}
            say, reason = check_reply(reply, facts, must_have, view)
            if say is not None:
                return say, {"attempts": attempt}
            LOG.info("Rejected reply (%s): %s", reason, reply)
            messages += [{"role": "assistant", "content": json.dumps(reply)},
                         {"role": "user", "content": f"That cannot be spoken: {reason}. "
                                                     "Say it again, using only the SITUATION."}]
        return None, {"reason": reason, "attempts": attempts}

    # ----- message log -------------------------------------------------------
    def _post(self, kind, text, priority="info", speak=True, **extra):
        with self._log:
            message = {"id": self._next_id, "kind": kind, "priority": priority, "text": text,
                       "speak": speak, "at": round(time.time(), 2), **extra}
            self._next_id += 1
            self._messages.append(message)
            if speak:
                self._spoken.append((time.monotonic(), set(_WORD.findall(text.lower()))))
            self._revision += 1
            self._log.notify_all()
        LOG.info("%s/%s: %s", kind, priority, text)
        return message["id"]

    def _set_state(self, **changes):
        with self._log:
            if any(self._state.get(key) != value for key, value in changes.items()):
                self._state.update(changes)
                self._revision += 1
                self._log.notify_all()

    def _bump(self):
        with self._log:
            self._revision += 1
            self._log.notify_all()

    def state(self):
        session = self._session
        with self._log:
            state = dict(self._state)
        state.update(
            name=self.name, hands_free=self.hands_free,
            hands_free_announce=self.config["hands_free_announce"],
            # Hands-free: until when the open conversation lasts (0 = closed).
            talk_until=round(self._talk_until_wall, 1) if self.in_conversation() else 0,
            model=self.config["model"],
            announce=next(name for name, value in LEVELS.items() if value == self.announcer.min_level),
            listening=bool(session and not session["closed"]
                           and time.monotonic() - session["at"] < 2.0),
            backlog_s=round(self._backlog_s, 1), questions_waiting=len(self._questions))
        return state

    def messages(self, after=0, boot=None, revision=None, wait_s=0.0):
        """Everything newer than message id `after`, waiting up to wait_s for
        news. A client that last talked to a previous run (other boot id)
        starts again from the beginning."""
        if boot != self.boot:
            after, revision = 0, None
        deadline = time.monotonic() + wait_s
        with self._log:
            while (revision == self._revision and not self.stop_event.is_set()
                   and self._next_id - 1 <= after):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._log.wait(remaining)
            new = [message for message in self._messages if message["id"] > after]
            oldest = self._messages[0]["id"] if self._messages else self._next_id
            reply = {"boot": self.boot, "latest": self._next_id - 1, "revision": self._revision,
                     "missed": max(0, oldest - after - 1), "messages": new,
                     "now": round(time.time(), 2)}  # lets the client age messages
        reply["state"] = self.state()
        return reply

    # ----- events ------------------------------------------------------------
    def announce(self, event, view):
        """Speak one event: worded by the model, checked against the event.

        A standing alert that is only being said again ("kept") does not wait
        for the model: its own earlier wording is used with the distance of
        now, if that still agrees with the radar. Otherwise - as whenever the
        model fails on a STOP - the alert is built from the event's data."""
        started = time.monotonic()
        critical = event["priority"] == "critical"
        nearest = event["hazards"][0]
        # What the announcement must contain: the nearest hazard's distance,
        # what it is, and - for a critical event - the order to stop.
        named = (_UNMAPPED if nearest["kind"] == "unmapped ground" else _KIND_WORDS[nearest["kind"]],
                 f"it did not say what is {nearest['distance_m']} m away ({_event_line(nearest)})")
        must_have = (str(nearest["distance_m"]), named) + ((STOP_ORDER,) if critical else ())
        task = event_task(event)
        about = (event["where"], nearest["kind"], bool(nearest.get("beside")), len(event["hazards"]))
        if self._kept[0] != event.get("alert"):
            self._kept = (event.get("alert"), {})  # a new alert: the old wordings are of no use
        wordings = self._kept[1]
        if event.get("kept"):
            say, source = self._reworded(wordings.get(about), nearest["distance_m"], task,
                                         must_have, view), "kept"
        else:
            say, details = self.compose(task, view, focus={"travel"},
                                        timeout_s=self.config["event_timeout_s"], must_have=must_have)
            source = "ollama"
            if say is None and critical:
                LOG.warning("Critical event announced from data: %s", details.get("reason"))
        if say is None:
            if not critical:
                return None  # only a STOP is worth saying without the model
            say, source = event_fallback(event), "fallback"
        else:
            wordings[about] = (say, nearest["distance_m"])
        return self._post("hazard", say, priority=event["priority"], source=source,
                          hazards=len(event["hazards"]),
                          kinds=[hazard["kind"] for hazard in event["hazards"]],
                          latency_s=round(time.monotonic() - started, 2))

    def _reworded(self, kept, distance_m, task, must_have, view):
        """An alert's earlier wording with today's distance, or None if it
        cannot be brought up to date or no longer agrees with the radar."""
        if kept is None:
            return None
        say, old = kept
        spot = re.compile(rf"(?<![\d.]){old}(?![\d.])(?=\s*(?:m\b|met(?:re|er)s?\b))")
        if len(spot.findall(say)) != 1:
            return None
        say, reason = check_reply({"say": spot.sub(str(distance_m), say)},
                                  self._facts(view, task), must_have, view)
        if say is None:
            LOG.info("Kept wording not used again: %s", reason)
        return say

    def evaluate_hazards(self, now=None):
        now = time.monotonic() if now is None else now
        if self._pose_at is None:
            return
        lost = now - self._pose_at > self.stale_s
        if lost != self._link_lost:
            self._link_lost = lost
            self.announcer.reset()
            if not self.quiet:
                say, _ = self.compose(LINK_LOST_TASK if lost else LINK_BACK_TASK,
                                      None if lost else self.view(now), timeout_s=4.0,
                                      focus={"travel"})
                if say is not None:
                    self._post("status", say, priority="warning", source="ollama")
            self._set_state(radar="lost" if lost else "live")
        if lost or self.quiet:
            self._set_state(alert=[])
            return
        view = self.view(now)
        event = self.announcer.update(view, now)
        self._set_state(alert=self.announcer.standing)
        if event is not None:
            self.announce(event, view)

    def _hazard_loop(self):
        while not self.stop_event.wait(0.25):
            try:
                self._close_conversation_if_idle()
                self.evaluate_hazards()
            except Exception:  # one bad frame must not end the announcements
                LOG.exception("Hazard evaluation failed")

    # ----- hands-free conversation ---------------------------------------------
    def _is_name(self, token):
        return (token in self._names
                or difflib.SequenceMatcher(None, token, self.name.lower()).ratio() >= 0.8)

    def wakes(self, text):
        """'Hey Jarvis ...': the name at the start, or right after a wake word."""
        tokens = _WORD.findall(text.lower())
        return any(self._is_name(token) and (index == 0 or tokens[index - 1] in self._wake_words)
                   for index, token in enumerate(tokens[:6]))

    def says_bye(self, text):
        """'Bye Jarvis': a goodbye word with the name within the next two words."""
        tokens = _WORD.findall(text.lower())
        return any(token in self._bye_words and any(self._is_name(after)
                                                    for after in tokens[index + 1:index + 3])
                   for index, token in enumerate(tokens))

    def in_conversation(self, now=None):
        return self._talk_open and (time.monotonic() if now is None else now) < self._talk_until

    def _keep_talking(self):
        """An exchange just happened: the conversation stays open a while longer."""
        idle = float(self.config["session_idle_s"])
        self._talk_until = time.monotonic() + idle
        self._talk_until_wall = time.time() + idle
        self._talk_open = True
        self._bump()

    def _end_conversation(self):
        if self._talk_open:
            self._talk_open, self._talk_until = False, 0.0
            self._bump()

    def _close_conversation_if_idle(self):
        if self._talk_open and time.monotonic() >= self._talk_until:
            LOG.info("Conversation closed after %s s without an exchange",
                     self.config["session_idle_s"])
            self._end_conversation()

    # ----- operator audio in -------------------------------------------------
    def push_audio(self, session, seq, pcm, final=False):
        """One chunk of 16 kHz mono int16 PCM. -> (http status, reply dict).

        Chunks carry a sequence number per talk session: a repeat (the sender
        retried after a lost reply) is acknowledged without being used twice,
        and a gap is refused with the number expected next, so audio enters
        the recogniser exactly once and in order."""
        if len(pcm) % 2:
            return 400, {"error": "PCM must be whole 16-bit samples"}
        with self._audio_lock:
            current = self._session
            if current is None or current["id"] != session:
                if seq != 0:
                    return 409, {"error": "unknown session", "restart": True}
                if current is not None and not current["closed"]:
                    self._enqueue_segments(current["segmenter"].flush())
                current = self._session = {"id": session, "next": 0, "closed": False,
                                           "at": time.monotonic(),
                                           "segmenter": SpeechSegmenter()}
            if seq < current["next"]:
                return 200, {"ack": seq, "next": current["next"], "duplicate": True}
            if seq > current["next"]:
                return 409, {"error": "out of order", "next": current["next"]}
            if current["closed"]:
                return 409, {"error": "session closed", "restart": True}
            if self._backlog_s > self.max_backlog_s:
                return 503, {"busy": True, "next": current["next"],
                             "backlog_s": round(self._backlog_s, 1)}
            segments = current["segmenter"].feed(np.frombuffer(pcm, dtype="<i2"))
            if final:
                segments += current["segmenter"].flush()
                current["closed"] = True
            current["next"] += 1
            current["at"] = time.monotonic()
            self._enqueue_segments(segments)
            return 200, {"ack": seq, "next": current["next"]}

    def _enqueue_segments(self, segments):
        if not segments:
            return
        with self._segments_ready:
            self._segments.extend(segments)
            self._backlog_s += sum(segment["duration_s"] for segment in segments)
            self._segments_ready.notify()
        self._bump()

    def _close_idle_session(self):
        """A talk session whose sender went away: use what it had said."""
        with self._audio_lock:
            session = self._session
            if session and not session["closed"] and time.monotonic() - session["at"] > 3.0:
                session["closed"] = True
                self._enqueue_segments(session["segmenter"].flush())

    def _take_segments(self):
        """Next speech to transcribe: the oldest segment plus, when more are
        already waiting, as many as fit in one recogniser pass. Batching is
        what lets Whisper catch up with an operator who keeps talking."""
        with self._segments_ready:
            if not self._segments:
                self._segments_ready.wait(0.5)
            batch, total = [], 0.0
            # 0.3 s of silence is put between joined pieces; the whole batch
            # must fit one 30 s recogniser window.
            while self._segments and (not batch or total + 0.3 + self._segments[0]["duration_s"]
                                      <= self.batch_s):
                batch.append(self._segments.popleft())
                total += batch[-1]["duration_s"] + (0.3 if len(batch) > 1 else 0.0)
            return batch

    def process_segments(self, batch):
        gap = np.zeros(int(0.3 * SAMPLE_RATE), dtype=np.float32)
        pieces = []
        for segment in batch:
            pieces += [segment["audio"], gap]
        try:
            text = self.transcriber.transcribe(np.concatenate(pieces[:-1]))
        except Exception as error:
            # Never pass a failure off as silence: show it (a notice on the
            # caption line, not something JARVIS says).
            LOG.exception("Transcription failed")
            seconds = round(sum(segment["duration_s"] for segment in batch))
            self._post("status", f"Speech not recognised ({seconds} s lost) - say it again",
                       priority="caution", speak=False, error=str(error))
            text = ""
        finally:
            with self._segments_ready:
                self._backlog_s = max(0.0, self._backlog_s
                                      - sum(segment["duration_s"] for segment in batch))
        if text:
            self._utterance.append(text)
        # "forced" = the operator was still mid-sentence when the piece was
        # cut, so keep collecting until a pause or the end of the talk - but
        # only for max_open_pieces: someone who never pauses still gets an
        # answer to what they have said so far.
        if (batch[-1]["ended_by"] == "forced" and text
                and len(self._utterance) < self.max_open_pieces):
            self._post("heard", text, speak=False, partial=True)
            return
        text, self._utterance = " ".join(self._utterance), []
        self.ask(text, source="voice")

    def _is_echo(self, text):
        """The microphone picking up JARVIS's own voice."""
        words = set(_WORD.findall(text.lower()))
        if len(words) < 4:
            return False
        cutoff = time.monotonic() - 20.0
        with self._log:
            spoken = [said for at, said in self._spoken if at >= cutoff]
        return any(len(words & said) >= 0.8 * len(words) for said in spoken)

    def ask(self, text, source="typed"):
        """Queue what the operator said (already text). -> message id or None.

        Hands-free: speech counts only when it starts with the wake word or
        falls inside an open conversation; "Bye <name>" ends the conversation."""
        text = " ".join(str(text).split())
        if text.lower().strip(" .!?,") in _FILLER:
            return None
        if source == "voice" and self._is_echo(text):
            LOG.info("Ignored own voice picked up by the microphone: %s", text)
            return None
        bye = False
        if source == "voice" and self.hands_free:
            if not (self.wakes(text) or self.in_conversation()):
                LOG.info("Not addressed to %s (no wake word): %s", self.name, text)
                return None
            bye = self.says_bye(text)
            self._keep_talking()
        heard = self._post("heard", text, speak=False, source=source)
        with self._questions_ready:
            self._questions.append({"id": heard, "text": text, "bye": bye})
            self._questions_ready.notify()
        return heard

    def greet(self):
        """The cab switched the assistant on: have it say hello with what
        matters now. -> True if it will. Per the `greeting` setting this
        happens once per pipeline run, every time, or never - and not in a
        hands-free mode that only answers ("Hey <name>" gets its hello then)."""
        mode = self.config["greeting"]
        if mode == "never" or (mode == "once" and self._greeted) or self.quiet:
            return False
        self._greeted = True
        with self._questions_ready:
            self._questions.append({"id": None, "task": GREETING_TASK})
            self._questions_ready.notify()
        return True

    def _speech_loop(self):
        try:
            self.transcriber.load()
            self._set_state(speech="ready")
        except Exception as error:
            LOG.exception("Speech recognition unavailable")
            self._set_state(speech=f"unavailable: {error}")
            return
        while not self.stop_event.is_set():
            self._close_idle_session()
            batch = self._take_segments()
            if not batch:
                continue
            self._set_state(transcribing=True)
            try:
                self.process_segments(batch)
            finally:
                self._set_state(transcribing=bool(self._segments))

    # ----- answers -----------------------------------------------------------
    def answer(self, question, view, closing=False):
        """-> (sentence or None, details). The model answers from the
        situation; earlier exchanges go along so "and behind?" makes sense."""
        moving = view is not None and view["motion"] != "stopped"
        focus, small_talk = (focus_for(question, self._last_focus, moving) if self.config["focus"]
                             else (None, False))
        if closing:
            focus, small_talk = set(), True
        in_the_way = moving and bool(view["paths"][view["where"]]["hazards"])
        if small_talk and in_the_way:
            focus = {"travel"}  # small talk, but something is in the truck's way
        task = f"OPERATOR SAYS: {question}"
        if closing:
            task += f"\n{BYE_TASK}"
        elif small_talk:
            task += ("\n(Small talk, not a question about the surroundings. Answer like a friendly "
                     "colleague, in one or two short sentences: greet back in a way that fits the "
                     "local time if they greeted you, acknowledge thanks, say who you are if "
                     "asked, and offer your help"
                     + (". Then say what is in the danger zone.)" if in_the_way
                        else ". Say nothing about the surroundings.)"))
        say, details = self.compose(task, view, attempts=int(self.config["answer_attempts"]),
                                    timeout_s=self.config["timeout_s"], history=True, focus=focus)
        if say is not None:
            self._history.append((question, say))
            if not small_talk:
                self._last_focus = focus
        return say, details

    def answer_pending(self):
        """Answer everything asked so far as ONE reply: when the operator kept
        talking while an answer was being prepared, the waiting questions are
        joined in order, so every word is used but only one answer is spoken."""
        with self._questions_ready:
            pending = list(self._questions)
            self._questions.clear()
        if not pending:
            return False
        asked = [item for item in pending if "text" in item]
        for item in pending:
            if "task" in item and not asked:   # a greeting is skipped if a question is waiting
                say, _ = self.compose(item["task"], self.view(), timeout_s=self.config["timeout_s"],
                                      attempts=3, focus={"travel"})
                if say is not None:
                    self._post("answer", say, source="ollama")
                break
        if not asked:
            return True
        question = " ".join(item["text"] for item in asked)[-1500:]
        closing = any(item.get("bye") for item in asked)
        started = time.monotonic()
        say, details = self.answer(question, self.view(), closing)
        if say is None:
            # A notice on the caption line, not something the assistant says.
            self._post("status", f"{self.name} has no answer: {details['reason']}", speak=False,
                       priority="caution", reply_to=[item["id"] for item in asked])
        else:
            self._post("answer", say, source="ollama", attempts=details["attempts"],
                       reply_to=[item["id"] for item in asked],
                       latency_s=round(time.monotonic() - started, 2))
        if closing:
            self._end_conversation()
        elif self.in_conversation():
            self._keep_talking()   # the 30 s count from the reply, not from the question
        return True

    def _connect_model(self):
        config = self.config
        model = pick_model(config["ollama_url"], wanted=config["model"])
        if model is None:
            return False
        if model != config["model"]:
            LOG.warning("Ollama model %s is not installed; using %s", config["model"], model)
        llm = OllamaClient(model=model, url=config["ollama_url"], timeout_s=config["timeout_s"],
                           temperature=config["temperature"], max_tokens=config["max_tokens"],
                           keep_alive=config["keep_alive"], think=config["think"])
        if not llm.warm_up():
            return False
        self.llm = llm
        self._set_state(llm=model)
        return True

    def _answer_loop(self):
        retry_at = check_at = 0.0
        while not self.stop_event.is_set():
            now = time.monotonic()
            if now >= check_at:
                check_at = now + 2.0
                if self.reload_config():
                    retry_at = 0.0
            if self.llm is None and self._own_llm and now >= retry_at:
                if not self._connect_model():
                    LOG.warning("No Ollama model reachable at %s: %s cannot speak, only the "
                                "data-built STOP alert remains; retrying",
                                self.config["ollama_url"], self.name)
                    retry_at = time.monotonic() + 20.0
            with self._questions_ready:
                if not self._questions:
                    self._questions_ready.wait(0.5)
                    continue
            self._set_state(thinking=True)
            try:
                self.answer_pending()
            except Exception:
                LOG.exception("Answering failed")
            finally:
                self._set_state(thinking=False)
