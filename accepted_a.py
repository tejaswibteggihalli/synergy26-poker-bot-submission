"""Isolated Discard Hold'em feature challenger; Python standard library only.

Own implementation of histogram hand ranking, common-random-number Monte
Carlo, conservative discard likelihood weighting, and a remaining-bank budget.
No engine state, stored deal identities, network, subprocesses, or GPU runtime.
"""
import itertools
import json
import math
import os
import random
import sys
import time

RANKS = "23456789TJQKA"
SUITS = "shdc"
RV = {r: i + 2 for i, r in enumerate(RANKS)}
DECK = [r + s for r in RANKS for s in SUITS]
try:
    with open(os.path.join(os.path.dirname(__file__), "parameters.json"), encoding="utf-8") as stream:
        P = json.load(stream)
except (OSError, ValueError):
    P = {}
CALL = float(P.get("call_threshold", .75))
RAISE = float(P.get("raise_threshold", .5))
PREFLOP = float(P.get("preflop_threshold", .5627418011706277))
RAISE_FRAC = float(P.get("raise_fraction", .95))
SAMPLES = max(4, min(256, int(P.get("equity_samples", 16))))
DRAW_WEIGHT = float(P.get("discard_draw_weight", .19566530036837632))
FAST = bool(P.get("fast_evaluator", True))
FLOP_EQUITY = bool(P.get("flop_equity", True))
SHARED_DISCARD = bool(P.get("shared_discard_equity", True))
ADAPTIVE = bool(P.get("adaptive_sampling", True))
RANGE = bool(P.get("discard_conditioned_range", False))
MAX_SAMPLES = max(16, min(512, int(P.get("adaptive_max_samples", 96))))
MIN_SAMPLES = max(4, min(MAX_SAMPLES, int(P.get("adaptive_min_samples", 16))))
RANGE_WEIGHT = max(0.0, min(.5, float(P.get("discard_range_weight", .25))))
DISCARD_MARGIN = max(0.0, float(P.get("discard_switch_margin", .025)))
hole = []
own_discard = None
opp_discard = None
hands_in_leg = 200
hands_seen = 0
rng = random.Random(os.environ.get("POKER_BOT_SEED", "0"))


def rank5(cards):
    """Parent evaluator, retained only for the fast-evaluator ablation."""
    vals = sorted((RV[c[0]] for c in cards), reverse=True)
    flush = len({c[1] for c in cards}) == 1
    uniq = sorted(set(vals), reverse=True)
    straight = uniq[0] if len(uniq) == 5 and uniq[0] - uniq[-1] == 4 else (5 if uniq == [14, 5, 4, 3, 2] else 0)
    groups = sorted(((v, vals.count(v)) for v in set(vals)), key=lambda x: (x[1], x[0]), reverse=True)
    shape, by_group = [n for _, n in groups], tuple(v for v, _ in groups)
    if straight and flush: return (8, straight)
    if shape == [4, 1]: return (7,) + by_group
    if shape == [3, 2]: return (6,) + by_group
    if flush: return (5,) + tuple(vals)
    if straight: return (4, straight)
    if shape == [3, 1, 1]: return (3,) + by_group
    if shape == [2, 2, 1]: return (2,) + by_group
    if shape == [2, 1, 1, 1]: return (1,) + by_group
    return (0,) + tuple(vals)


def straight_high(ranks):
    present = set(ranks)
    if 14 in present:
        present.add(1)
    run, previous, high = 0, -1, 0
    for value in sorted(present):
        run = run + 1 if value == previous + 1 else 1
        if run >= 5:
            high = value
        previous = value
    return high


def best_fast(cards):
    """Exact best five of five to seven cards, in the engine's tuple order."""
    counts = [0] * 15
    suits = {s: [] for s in SUITS}
    for card in cards:
        value = RV[card[0]]
        counts[value] += 1
        suits[card[1]].append(value)
    values = [v for v in range(14, 1, -1) if counts[v]]
    flush_values = next((sorted(v, reverse=True) for v in suits.values() if len(v) >= 5), None)
    if flush_values:
        sf = straight_high(flush_values)
        if sf:
            return (8, sf)
    quads = next((v for v in values if counts[v] == 4), 0)
    if quads:
        return (7, quads, next(v for v in values if v != quads))
    trips = [v for v in values if counts[v] >= 3]
    if trips:
        other_pair = next((v for v in values if v != trips[0] and counts[v] >= 2), 0)
        if other_pair:
            return (6, trips[0], other_pair)
    if flush_values:
        return (5,) + tuple(flush_values[:5])
    straight = straight_high(values)
    if straight:
        return (4, straight)
    if trips:
        return (3, trips[0]) + tuple(v for v in values if v != trips[0])[:2]
    pairs = [v for v in values if counts[v] >= 2]
    if len(pairs) >= 2:
        return (2, pairs[0], pairs[1], next(v for v in values if v not in pairs[:2]))
    if pairs:
        return (1, pairs[0]) + tuple(v for v in values if v != pairs[0])[:3]
    return (0,) + tuple(values[:5])


def best(kept, board):
    cards = list(kept) + list(board)
    if FAST:
        return best_fast(cards)
    return max(rank5(combo) for combo in itertools.combinations(cards, 5))


def discard_score(keep, board, weight=None):
    if weight is None:
        weight = DRAW_WEIGHT
    score = best(keep, board)[0] * 3.0
    vals = sorted((RV[c[0]] for c in keep), reverse=True)
    if vals[0] == vals[1]: score += 1.1 + vals[0] / 30
    if keep[0][1] == keep[1][1]: score += weight
    if abs(vals[0] - vals[1]) <= 2: score += weight * .5
    return score


def heuristic_discard(cards, board, weight=None):
    return max(cards, key=lambda c: discard_score([x for x in cards if x != c], board, weight))


def budget(req, discard=False):
    """Reserve bank for all remaining hands; wall time is only a hard guard."""
    if not ADAPTIVE:
        return SAMPLES, SAMPLES, time.perf_counter() + .5
    left = max(0.0, float(req.get("time_left_ms", 30000)) / 1000)
    remaining = max(1, hands_in_leg - hands_seen + 1)
    # Worst-case many action requests share the per-hand allowance. Keep over
    # half the expected bank untouched for later requests and host variation.
    allowance = min(.03 if discard else .02, left * .35 / (remaining * 7))
    allowance = max(0.0005, allowance)
    minimum = 4 if left < .5 else MIN_SAMPLES
    maximum = max(minimum, MAX_SAMPLES if left > .5 else 8)
    return minimum, maximum, time.perf_counter() + allowance


def showdown_share(ours, theirs):
    return 1.0 if ours > theirs else .5 if ours == theirs else 0.0


def flop_estimates(cards, flop, req):
    """Shared legal deals compare all discards, before either is revealed.

    Opponent starts with three cards sampled uniformly. Its simultaneous
    discard is modeled using the inherited public-flop heuristic. Both
    discards stay dead because runouts are drawn with all six private cards
    excluded. This is a model of showdown equity, not betting-game EV.
    """
    known = set(cards + flop)
    deck = [card for card in DECK if card not in known]
    keeps = [[card for card in cards if card != discard] for discard in cards]
    totals, squares = [0.0] * 3, [0.0] * 3
    differences = {(0, 1): 0.0, (0, 2): 0.0, (1, 2): 0.0}
    minimum, maximum, deadline = budget(req, discard=True)
    n = 0
    for n in range(1, maximum + 1):
        draw = rng.sample(deck, 5)
        opponent, runout = draw[:3], draw[3:]
        discarded = heuristic_discard(opponent, flop, .12)
        opponent_kept = [card for card in opponent if card != discarded]
        board = flop + runout
        theirs = best(opponent_kept, board)
        outcomes = []
        for i, keep in enumerate(keeps):
            outcome = showdown_share(best(keep, board), theirs)
            outcomes.append(outcome)
            totals[i] += outcome
            squares[i] += outcome * outcome
        for pair in differences:
            differences[pair] += (outcomes[pair[0]] - outcomes[pair[1]]) ** 2
        if n >= minimum and n % 4 == 0 and time.perf_counter() >= deadline:
            break
    means = [total / n for total in totals]
    errors = [math.sqrt(max(0.0, squares[i] / n - means[i] ** 2) / max(1, n - 1)) for i in range(3)]
    paired_errors = {pair: math.sqrt(max(0.0, value / n - (means[pair[0]] - means[pair[1]]) ** 2) / max(1, n - 1))
                     for pair, value in differences.items()}
    return means, errors, n, paired_errors


def select_discard_index(cards, flop, means, paired_errors):
    fallback = cards.index(heuristic_discard(cards, flop))
    if not SHARED_DISCARD:
        return fallback
    choice = max(range(3), key=lambda i: means[i])
    if choice == fallback:
        return fallback
    comparison_error = paired_errors[tuple(sorted((choice, fallback)))]
    margin = DISCARD_MARGIN + comparison_error
    return choice if means[choice] - means[fallback] > margin else fallback


def choose_discard(cards, flop, req=None):
    fallback = heuristic_discard(cards, flop)
    if not SHARED_DISCARD or req is None or len(flop) != 3 or req.get("time_left_ms", 30000) < 25:
        return fallback
    means, _, _, paired_errors = flop_estimates(cards, flop, req)
    # Differences use paired outcome variance on the same legal deals.
    return cards[select_discard_index(cards, flop, means, paired_errors)]


def preflop_strength(cards):
    vals = sorted((RV[c[0]] for c in cards), reverse=True)
    counts = sorted((vals.count(v) for v in set(vals)), reverse=True)
    score = .24 + (sum(vals) / 42) * .20
    if counts[0] == 3: score += .25
    elif counts[0] == 2: score += .12 + vals[0] / 100
    suits = [c[1] for c in cards]
    if len(set(suits)) == 1: score += .08
    elif len(set(suits)) == 2: score += .025
    if max(vals) - min(vals) <= 3: score += .035
    return min(.92, score)


def discard_likelihood(opponent, flop, exposed):
    """Soft heuristic likelihood mixed with an uninformative range.

    The likelihood uses the public flop only, exactly when the observed
    simultaneous discard was chosen. Future turn/river cards are excluded.
    """
    triple = list(opponent) + [exposed]
    scores = [discard_score([card for card in triple if card != discard], flop, .12)
              for discard in triple]
    maximum = max(scores)
    masses = [math.exp(max(-25.0, (score - maximum) / .8)) for score in scores]
    observed = masses[2] / sum(masses)
    return (1.0 - RANGE_WEIGHT) + RANGE_WEIGHT * 3.0 * observed


def equity(board, req=None):
    req = req or {}
    if len(hole) == 3:
        if FLOP_EQUITY and len(board) == 3:
            means, _, _, paired_errors = flop_estimates(list(hole), list(board), req)
            selected = select_discard_index(list(hole), list(board), means, paired_errors)
            return means[selected]
        return preflop_strength(hole)
    kept = [card for card in hole if card != own_discard]
    known = set(kept + board + ([own_discard] if own_discard else []) + ([opp_discard] if opp_discard else []))
    deck = [card for card in DECK if card not in known]
    missing = 5 - len(board)
    total, weight_sum, squared = 0.0, 0.0, 0.0
    minimum, maximum, deadline = budget(req)
    n = 0
    for n in range(1, maximum + 1):
        draw = rng.sample(deck, 2 + missing)
        opponent, final_board = draw[:2], board + draw[2:]
        weight = discard_likelihood(opponent, board[:3], opp_discard) if RANGE and opp_discard and len(board) >= 3 else 1.0
        outcome = showdown_share(best(kept, final_board), best(opponent, final_board))
        total += weight * outcome
        weight_sum += weight
        squared += outcome * outcome
        if n >= minimum and n % 4 == 0:
            if time.perf_counter() >= deadline:
                break
            if ADAPTIVE and not RANGE:
                mean = total / weight_sum
                stderr = math.sqrt(max(0.0, squared / n - mean * mean) / max(1, n - 1))
                odds = req.get("to_call", 0) / max(1, req.get("pot", 0) + req.get("to_call", 0))
                cutoffs = (RAISE, max(CALL, odds + .04))
                if min(abs(mean - cutoff) for cutoff in cutoffs) > 2.0 * stderr + .02:
                    break
    return total / max(1e-12, weight_sum)


def act(req):
    legal = req.get("legal_actions", [])
    if ADAPTIVE and req.get("time_left_ms", 30000) < 25:
        return {"type": "action", "action": "check" if "check" in legal else "fold"}
    eq = equity(list(req.get("board", [])), req)
    to_call = req.get("to_call", 0)
    pot_odds = to_call / max(1, req.get("pot", 0) + to_call)
    threshold = max(CALL, pot_odds + .04)
    if "raise" in legal and eq >= RAISE:
        lo, hi = req["min_raise"], req["max_raise"]
        target = lo + int((hi - lo) * RAISE_FRAC)
        return {"type": "action", "action": "raise", "amount": max(lo, min(hi, target))}
    if "check" in legal: return {"type": "action", "action": "check"}
    if "call" in legal and eq >= (PREFLOP if req.get("street") == "preflop" else threshold):
        return {"type": "action", "action": "call"}
    return {"type": "action", "action": "fold"}


def main():
    global hole, own_discard, opp_discard, hands_in_leg, hands_seen
    for line in sys.stdin:
        try:
            msg = json.loads(line)
        except (ValueError, TypeError):
            continue
        kind = msg.get("type")
        if kind == "init":
            hands_in_leg = max(1, int(msg.get("total_hands", 200)))
            hands_seen = 0
            hole, own_discard, opp_discard = [], None, None
        elif kind == "new_hand":
            hands_seen += 1
            hole = list(msg.get("hole_cards", []))
            own_discard = opp_discard = None
            rng.seed(f"{os.environ.get('POKER_BOT_SEED', '0')}:{msg.get('seat')}:{msg.get('hand_id')}")
        elif kind == "discard_result":
            own_discard, opp_discard = msg.get("my_discard"), msg.get("opp_discard")
            hole = list(msg.get("hole_cards", hole))
        elif kind == "action_request":
            print(json.dumps(act(msg), separators=(",", ":")), flush=True)
        elif kind == "discard_request":
            hole = list(msg.get("hole_cards", hole))
            card = choose_discard(hole, list(msg.get("board", [])), msg)
            print(json.dumps({"type": "discard", "card": card}, separators=(",", ":")), flush=True)
        elif kind == "match_end":
            break


if __name__ == "__main__":
    main()
