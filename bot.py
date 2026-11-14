"""Position-aware betting semantics layered over the frozen accepted A bot.

The accepted evaluator, equity sampler, discard policy, bank accounting, and
protocol loop live unchanged in accepted_a.py.  This module only replaces the
action policy when an explicit feature flag is enabled.
"""
import hashlib
import json
import math
import os

import accepted_a as A

# Capture before main installs the wrapper. Disabled-feature branches must
# delegate here, not through A.act after it has been monkey-patched.
ORIGINAL_ACT = A.act


try:
    with open(os.path.join(os.path.dirname(__file__), "parameters.json"), encoding="utf-8") as stream:
        P = json.load(stream)
except (OSError, ValueError):
    P = {}

MASTER = bool(P.get("betting_semantics", False))
PREFLOP_POLICY = bool(P.get("semantic_preflop", False))
POT_SIZING = bool(P.get("semantic_pot_sizing", False))

OPEN_ALWAYS = float(P.get("semantic_open_always_raise", .50))
OPEN_MIX_FLOOR = float(P.get("semantic_open_mix_floor", .42))
OPEN_MIX = float(P.get("semantic_open_mix", .25))
BB_ALWAYS = float(P.get("semantic_bb_always_raise", .50))
BB_MIX_FLOOR = float(P.get("semantic_bb_mix_floor", .45))
BB_MIX = float(P.get("semantic_bb_mix", .20))
CALL_BASE = float(P.get("semantic_call_base", .37))
THREEBET = float(P.get("semantic_threebet", .55))
ALLIN_CALL = float(P.get("semantic_allin_call", .68))

OPEN_POT_FRACTION = float(P.get("semantic_open_pot_fraction", .50))
ISO_POT_FRACTION = float(P.get("semantic_iso_pot_fraction", 1.00))
THREEBET_POT_FRACTION = float(P.get("semantic_threebet_pot_fraction", .75))
POSTFLOP_POT_FRACTION = float(P.get("semantic_postflop_pot_fraction", .75))


def fallback(req):
    legal = req.get("legal_actions", [])
    if "check" in legal:
        action = "check"
    elif "fold" in legal:
        action = "fold"
    elif "call" in legal:
        action = "call"
    else:
        action = legal[0] if legal else "fold"
    return {"type": "action", "action": action}


def finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def visible_mix(req, tag):
    """Stable unit variate from information already visible to this bot.

    It deliberately excludes POKER_BOT_SEED, hand_id, results, and any future
    or opponent-private cards.  This is deterministic strategy mixing, not a
    source of hidden deal information.
    """
    state = {
        "tag": tag,
        "hole": sorted(A.hole),
        "street": req.get("street"),
        "board": list(req.get("board", [])),
        "pot": req.get("pot"),
        "my_bet": req.get("my_bet"),
        "opp_bet": req.get("opp_bet"),
        "to_call": req.get("to_call"),
        "raises_left": req.get("raises_left"),
        "history": req.get("history", []),
    }
    payload = json.dumps(state, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") / 2**64


def raise_to(req, fraction):
    legal = req.get("legal_actions", [])
    required = ("pot", "to_call", "opp_bet", "min_raise", "max_raise")
    if "raise" not in legal or not all(finite_number(req.get(key)) for key in required):
        return fallback(req)
    lower, upper = int(req["min_raise"]), int(req["max_raise"])
    if lower > upper:
        return fallback(req)
    # Engine amounts are street totals.  Add a fraction of the pot after a
    # hypothetical call to the opponent's current street total, then clamp.
    pot_after_call = max(1.0, float(req["pot"]) + float(req["to_call"]))
    target = int(req["opp_bet"]) + int(math.ceil(max(0.0, fraction) * pot_after_call))
    amount = max(lower, min(upper, target))
    return {"type": "action", "action": "raise", "amount": amount}


def preflop_history(req):
    history = req.get("history", [])
    if not isinstance(history, list):
        return []
    return [event for event in history
            if isinstance(event, dict) and event.get("street") == "preflop"]


def preflop_action(req):
    legal = req.get("legal_actions", [])
    if len(A.hole) != 3:
        return fallback(req)
    strength = A.preflop_strength(A.hole)
    history = preflop_history(req)
    to_call = float(req.get("to_call", 0)) if finite_number(req.get("to_call", 0)) else 0.0
    my_bet = float(req.get("my_bet", 0)) if finite_number(req.get("my_bet", 0)) else 0.0
    opp_bet = float(req.get("opp_bet", 0)) if finite_number(req.get("opp_bet", 0)) else 0.0
    raises = sum(event.get("action") == "raise" for event in history)

    # Unopened button/small blind: investing one chip to see a flop is a
    # different decision from calling a raise.  Never apply the old arbitrary
    # .56 score cutoff here.  Raise a bounded value/mixed band, otherwise limp.
    unopened_sb = not history and to_call > 0 and my_bet < opp_bet and to_call <= 1
    if unopened_sb:
        should_raise = (strength >= OPEN_ALWAYS or
                        (strength >= OPEN_MIX_FLOOR and visible_mix(req, "open") < OPEN_MIX))
        if should_raise and "raise" in legal:
            return raise_to(req, OPEN_POT_FRACTION)
        if "call" in legal:
            return {"type": "action", "action": "call"}
        return fallback(req)

    # Big blind after a limp: check the weak range and make a modest isolation
    # raise with the strong/mixed band.  Do not turn it into a stack commitment.
    bb_vs_limp = (to_call == 0 and "check" in legal and len(history) == 1 and
                  history[0].get("actor") == "opp" and history[0].get("action") == "call")
    if bb_vs_limp:
        should_raise = (strength >= BB_ALWAYS or
                        (strength >= BB_MIX_FLOOR and visible_mix(req, "iso") < BB_MIX))
        if should_raise and "raise" in legal:
            return raise_to(req, ISO_POT_FRACTION)
        return {"type": "action", "action": "check"}

    if to_call <= 0:
        return {"type": "action", "action": "check"} if "check" in legal else fallback(req)

    pot = float(req.get("pot", 0)) if finite_number(req.get("pot", 0)) else 0.0
    odds = to_call / max(1.0, pot + to_call)
    pressure = max(0.0, odds - .25)
    call_cutoff = min(.70, CALL_BASE + .65 * pressure + .035 * max(0, raises - 1))
    threebet_cutoff = min(.72, THREEBET + .45 * pressure + .04 * max(0, raises - 1))
    stack = float(req.get("my_stack", 0)) if finite_number(req.get("my_stack", 0)) else 0.0
    all_in_pressure = stack > 0 and to_call >= .50 * stack
    if all_in_pressure:
        call_cutoff = max(call_cutoff, ALLIN_CALL)
        threebet_cutoff = max(threebet_cutoff, ALLIN_CALL + .02)

    if "raise" in legal and strength >= threebet_cutoff:
        return raise_to(req, THREEBET_POT_FRACTION)
    if "call" in legal and strength >= call_cutoff:
        return {"type": "action", "action": "call"}
    return {"type": "action", "action": "fold"} if "fold" in legal else fallback(req)


def postflop_sizing_action(req):
    """Retain accepted A's thresholds; change only legal raise translation."""
    legal = req.get("legal_actions", [])
    equity = A.equity(list(req.get("board", [])), req)
    to_call = req.get("to_call", 0)
    pot_odds = to_call / max(1, req.get("pot", 0) + to_call)
    threshold = max(A.CALL, pot_odds + .04)
    if "raise" in legal and equity >= A.RAISE:
        return raise_to(req, POSTFLOP_POT_FRACTION)
    if "check" in legal:
        return {"type": "action", "action": "check"}
    if "call" in legal and equity >= threshold:
        return {"type": "action", "action": "call"}
    return {"type": "action", "action": "fold"}


def act(req):
    # Preserve the accepted bank emergency behavior before any computation.
    if A.ADAPTIVE and req.get("time_left_ms", 30000) < 25:
        return fallback(req)
    if not MASTER:
        return ORIGINAL_ACT(req)
    if req.get("street") == "preflop" and PREFLOP_POLICY:
        return preflop_action(req)
    if req.get("street") != "preflop" and POT_SIZING:
        return postflop_sizing_action(req)
    return ORIGINAL_ACT(req)


def main():
    A.act = act
    A.main()


if __name__ == "__main__":
    main()
