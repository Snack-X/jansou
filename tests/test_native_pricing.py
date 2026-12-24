"""Differential tests: the native pricing against the pure pricing.

``jansou.analysis.ev._value`` is the reference. The native port gives the same
integer for every completion, so worths are compared exactly. Hands are built
around themes under a fixed seed, and a tally of what the reference scored
proves that the sample reaches every yaku and limit the pricing can meet.
"""

from __future__ import annotations

import random
import zlib
from collections import Counter
from dataclasses import replace

import jansou_native
import pytest

from jansou.analysis import ev
from jansou.analysis.ev import Valuation, _completed, _native_pricing, _value
from jansou.analysis.shanten import _table_bytes
from jansou.core.hand import CallSource, Meld, MeldType
from jansou.core.notation import parse_mpsz
from jansou.core.rules import Rules
from jansou.core.tiles import FIVE_KINDS, NUM_KINDS, YAOCHUU_KINDS, Tile, TileKind, Wind, counts_by_kind
from jansou.scoring.context import WinContext
from jansou.scoring.score import LimitTier, ScoringError, score
from jansou.scoring.yaku import Yaku

_SEED = 20261210
_CASES = 12_000

_HONORS = list(range(27, NUM_KINDS))
_YAOCHUU = sorted(YAOCHUU_KINDS)
_GREEN = [19, 20, 21, 23, 25, 32]

#: The yaku a self-drawn win with no riichi and no situational flag can score.
_REACHABLE = set(Yaku) - {
    Yaku.RIICHI,
    Yaku.IPPATSU,
    Yaku.HAITEI,
    Yaku.HOUTEI,
    Yaku.RINSHAN,
    Yaku.CHANKAN,
    Yaku.DOUBLE_RIICHI,
    Yaku.TENHOU,
    Yaku.CHIIHOU,
}

_THEMES = {
    "any": list(range(NUM_KINDS)),
    "simple": [kind for kind in range(27) if kind % 9 not in (0, 8)],
    "terminal": [0, 8, 9, 17, 18, 26],
    "yaochuu": _YAOCHUU,
    "outside": [0, 6, 9, 15, 18, 24, *_YAOCHUU],
    "honor": _HONORS,
    "wind": [27, 28, 29, 30, 0, 1, 2],
    "dragon": [31, 32, 33, 9, 10, 11],
    "green": _GREEN,
}


def counts(mpsz: str) -> list[int]:
    return counts_by_kind(parse_mpsz(mpsz))


def _pool(rng: random.Random) -> tuple[str, list[int]]:
    theme = rng.choice([*["any"] * 6, "flush", "flush", "half", "half", *list(_THEMES)[1:], "outside"])
    if theme in _THEMES:
        return theme, _THEMES[theme]
    suit = rng.randrange(3) * 9
    return theme, [*range(suit, suit + 9), *(_HONORS if theme == "half" else [])]


def _sets(rng: random.Random, theme: str, pool: list[int], total: list[int]) -> list[tuple[bool, int]]:
    """Four sets drawn from the pool, each as ``(is_run, low kind)``, or fewer when the pool runs dry."""
    triplet_share = rng.choice([0.1, 0.3, 0.5, 0.9, 1.0])
    plan = rng.choice(["free", "free", "free", "three colours", "straight"]) if theme == "any" else "free"
    rank, suit = rng.randrange(7), rng.randrange(3) * 9
    sets: list[tuple[bool, int]] = []
    for _ in range(200):
        if len(sets) == 4:
            break
        is_run = rng.random() >= triplet_share
        kind = rng.choice(pool)
        if plan == "three colours" and len(sets) < 3:
            kind = len(sets) * 9 + rank
        elif plan == "straight" and len(sets) < 3:
            is_run, kind = True, suit + len(sets) * 3
        elif is_run and theme == "outside":
            kind = kind // 9 * 9 + rng.choice([0, 6])
        used = [kind, kind + 1, kind + 2] if is_run else [kind] * 3
        if is_run and (kind >= 27 or kind % 9 > 6 or (theme not in ("any", "outside") and not set(used) <= set(pool))):
            continue
        if any(total[tile] + used.count(tile) > 4 for tile in used):
            continue
        for tile in used:
            total[tile] += 1
        sets.append((is_run, kind))
    return sets


def _meld(rng: random.Random, kind: int, total: list[int], *, is_run: bool) -> Meld:
    if is_run:
        tiles = tuple(Tile(TileKind(k), red=k in FIVE_KINDS and rng.random() < 0.3) for k in range(kind, kind + 3))
        return Meld(MeldType.CHII, tiles, rng.choice(tiles), CallSource.KAMICHA)
    meld_type = rng.choice([MeldType.PON, MeldType.PON, MeldType.DAIMINKAN, MeldType.SHOUMINKAN, MeldType.ANKAN])
    if meld_type is not MeldType.PON and total[kind] > 3:
        meld_type = MeldType.PON
    size = 3 if meld_type is MeldType.PON else 4
    total[kind] += size - 3
    red = kind in FIVE_KINDS and rng.random() < 0.4
    tiles = tuple(Tile(TileKind(kind), red=red and index == 0) for index in range(size))
    if meld_type is MeldType.ANKAN:
        return Meld(meld_type, tiles)
    added = tiles[1] if meld_type is MeldType.SHOUMINKAN else None
    return Meld(meld_type, tiles, tiles[-1], rng.choice(list(CallSource)), added)


def _standard(rng: random.Random) -> tuple[list[int], list[Meld]] | None:
    theme, pool = _pool(rng)
    total = [0] * NUM_KINDS
    sets = _sets(rng, theme, pool, total)
    heads = [kind for kind in pool if total[kind] <= 2]
    if len(sets) < 4 or not heads:
        return None
    rng.shuffle(sets)
    called = rng.choice([0, 0, 0, 1, 1, 2, 3, 4])
    melds = [_meld(rng, kind, total, is_run=is_run) for is_run, kind in sets[:called]]
    concealed = [0] * NUM_KINDS
    for is_run, kind in sets[called:]:
        for tile in [kind, kind + 1, kind + 2] if is_run else [kind] * 3:
            concealed[tile] += 1
    concealed[rng.choice(heads)] += 2
    return concealed, melds


def _special(rng: random.Random) -> list[int]:
    """Seven pairs, thirteen orphans, or nine gates."""
    concealed = [0] * NUM_KINDS
    shape = rng.randrange(3)
    if shape == 0:
        for kind in rng.sample(rng.choice([list(range(NUM_KINDS)), _HONORS, _YAOCHUU]), 7):
            concealed[kind] = 2
    elif shape == 1:
        for kind in _YAOCHUU:
            concealed[kind] = 1
        concealed[rng.choice(_YAOCHUU)] += 1
    else:
        suit = rng.randrange(3) * 9
        for rank, copies in enumerate((3, 1, 1, 1, 1, 1, 1, 1, 3)):
            concealed[suit + rank] = copies
        concealed[suit + rng.randrange(1, 8)] += 1
    return concealed


def _valuation(rng: random.Random, state: list[int], melds: list[Meld]) -> Valuation:
    players = rng.choice([3, 4, 4, 4])
    rules = Rules(
        player_count=players,
        starting_points=35_000 if players == 3 else 25_000,
        sudden_death_target=40_000 if players == 3 else 30_000,
        kuitan=rng.random() < 0.6,
        double_yakuman=rng.random() < 0.5,
        multiple_yakuman=rng.random() < 0.5,
        kazoe_yakuman=rng.random() < 0.5,
        kiriage_mangan=rng.random() < 0.5,
        aka_dora=rng.random() < 0.7,
        double_wind_fu=rng.choice([2, 4]),
    )
    held = [kind for kind in range(NUM_KINDS) if state[kind]]
    indicators = [rng.choice(held) if rng.random() < 0.5 else rng.randrange(NUM_KINDS) for _ in range(rng.randrange(6))]
    red_fives = [0] * NUM_KINDS
    for kind in FIVE_KINDS:
        # A mark above the copies held is a marked five that the candidate has cut.
        red_fives[kind] = rng.choice([0, 0, 1, 1, 2, state[kind]])
    round_wind = Wind(rng.randrange(4))
    return Valuation(
        rules=rules,
        melds=tuple(melds),
        dora_indicators=tuple(Tile(TileKind(kind)) for kind in indicators),
        round_wind=round_wind,
        # A shared wind is common enough to reach the double-wind pair.
        seat_wind=round_wind if rng.random() < 0.4 else Wind(rng.randrange(4)),
        red_fives=tuple(red_fives) if rng.random() < 0.9 else (),
    )


def _case(rng: random.Random) -> tuple[Valuation, tuple[int, ...], int] | None:
    """A valuation, a resting hand and a drawn kind; most complete the hand."""
    built = _standard(rng) if rng.random() < 0.9 else (_special(rng), [])
    if built is None:
        return None
    concealed, melds = built
    drawn = rng.choice([kind for kind in range(NUM_KINDS) if concealed[kind]])
    concealed[drawn] -= 1
    if rng.random() < 0.06:  # move one tile, which usually breaks the hand
        source = rng.choice([kind for kind in range(NUM_KINDS) if concealed[kind]])
        target = rng.randrange(NUM_KINDS)
        if concealed[target] < 4:
            concealed[source] -= 1
            concealed[target] += 1
    if concealed[drawn] >= 4:
        return None
    return _valuation(rng, concealed, melds), tuple(concealed), drawn


def _native_worth(valuation: Valuation, state: tuple[int, ...], drawn: int) -> int:
    return jansou_native.completion_worth(_native_pricing(valuation), list(state), drawn, valuation.nuki_count)


def _with_norths(rng: random.Random, valuation: Valuation, state: tuple[int, ...]) -> Valuation:
    """The same three-player table with Norths set aside, and at times an indicator that names them."""
    melded = sum(tile.kind is TileKind.NORTH for meld in valuation.melds for tile in meld.tiles)
    left = max(4 - state[TileKind.NORTH] - melded, 0)
    wests = (Tile(TileKind.WEST),) * rng.choice([0, 0, 1, 2])
    return replace(
        valuation,
        rules=replace(valuation.rules, nuki_dora=rng.random() < 0.7),
        dora_indicators=valuation.dora_indicators + wests,
        nuki_count=rng.randrange(left + 1),
    )


def _tally(tally: Counter, valuation: Valuation, state: tuple[int, ...], drawn: int) -> None:
    """Record what the reference scoring found in this completion."""
    context = WinContext(
        rules=valuation.rules,
        round_wind=valuation.round_wind,
        seat_wind=valuation.seat_wind,
        is_tsumo=True,
        dora_indicators=valuation.dora_indicators,
        nuki_count=valuation.nuki_count,
    )
    try:
        result = score(_completed(state, drawn, valuation), Tile(TileKind(drawn)), context)
    except ScoringError as error:
        tally[str(error)] += 1
        return
    tally[result.limit] += 1
    tally[f"{len(valuation.melds)} melds"] += 1
    tally[f"{valuation.rules.player_count} players"] += 1
    tally["dealer" if valuation.seat_wind is Wind.EAST else "non-dealer"] += 1
    tally[f"{result.fu.total} fu"] += 1
    tally["red five"] += bool(result.dora.aka)
    tally["dora"] += bool(result.dora.dora)
    tally[f"{result.dora.nuki} nuki dora"] += 1
    tally["norths without the rule"] += bool(valuation.nuki_count) and not valuation.rules.nuki_dora
    tally["several yakuman"] += result.is_yakuman and len(result.yaku) > 1
    for value in result.yaku:
        tally[value.yaku] += 1
        tally[f"double {value.yaku.name}"] += result.is_yakuman and value.value == 2
    for meld in valuation.melds:
        tally[meld.type] += 1


def test_worths_match_the_pure_pricing() -> None:
    rng = random.Random(_SEED)
    norths = random.Random(_SEED + 1)
    tally: Counter = Counter()
    cases = 0
    while cases < _CASES:
        case = _case(rng)
        if case is None:
            continue
        cases += 1
        valuation, state, drawn = case
        tables = [valuation]
        if valuation.rules.is_sanma:
            tables.append(_with_norths(norths, valuation, state))
        for table in tables:
            ev._VALUES.clear()
            expected = _value(state, drawn, table)
            assert float(_native_worth(table, state, drawn)) == expected, (table, state, drawn)
            _tally(tally, table, state, drawn)
    # The sample must reach everything the pricing can meet, or equality proves little.
    wanted = [
        *_REACHABLE,
        *LimitTier,
        *MeldType,
        "hand does not form a complete hand",
        "hand has no yaku and cannot win",
        *(f"{melds} melds" for melds in range(5)),
        "3 players",
        "4 players",
        "dealer",
        "non-dealer",
        "20 fu",
        "25 fu",
        "30 fu",
        "110 fu",
        "red five",
        "dora",
        *(f"{norths} nuki dora" for norths in range(5)),
        "norths without the rule",
        "several yakuman",
        "double KOKUSHI",
        "double SUUANKOU",
        "double CHUUREN",
        "double DAISUUSHI",
    ]
    assert [key for key in wanted if not tally[key]] == []


_SANMA = Rules(player_count=3, starting_points=35_000, sudden_death_target=40_000)
_OPEN_RUN = Meld(
    MeldType.CHII,
    (Tile(TileKind.S6), Tile(TileKind.S7), Tile(TileKind.S8)),
    Tile(TileKind.S6),
    CallSource.KAMICHA,
)


@pytest.mark.parametrize(
    ("mpsz", "drawn", "changes", "expected"),
    [
        # Pinfu tsumo, 20 fu 2 han: 400 and 700 to a non-dealer, 700 from each seat to the dealer.
        ("123m456p678s34m99p", TileKind.M2, {"seat_wind": Wind.SOUTH}, 400 * 2 + 700),
        ("123m456p678s34m99p", TileKind.M2, {}, 700 * 3),
        ("123m456p678s34m99p", TileKind.M2, {"rules": _SANMA}, 700 * 2),
        # A double-wind pair of two or four fu decides 30 against 40 fu.
        ("222m456p678s13m11z", TileKind.M2, {"rules": Rules(double_wind_fu=2)}, 500 * 3),
        ("222m456p678s13m11z", TileKind.M2, {"rules": Rules(double_wind_fu=4)}, 700 * 3),
        # 30 fu 4 han is a base of 1920, which only kiriage rounds up to mangan.
        ("234m234p24s678p66m", TileKind.S3, {"rules": Rules(kiriage_mangan=False)}, 3900 * 3),
        ("234m234p24s678p66m", TileKind.S3, {"rules": Rules(kiriage_mangan=True)}, 4000 * 3),
        # The 1m indicator names 2m in yonma, and 9m in sanma.
        ("111m456p678s34p99m", TileKind.P2, {"dora_indicators": (Tile(TileKind.M1),)}, 500 * 3),
        ("111m456p678s34p99m", TileKind.P2, {"dora_indicators": (Tile(TileKind.M1),), "rules": _SANMA}, 2000 * 2),
        # Thirteen han is a counted yakuman, or a sanbaiman without the rule.
        ("123456789m2399m", TileKind.M4, {"dora_indicators": (Tile(TileKind.M8),)}, 16000 * 3),
        (
            "123456789m2399m",
            TileKind.M4,
            {"dora_indicators": (Tile(TileKind.M8),), "rules": Rules(kazoe_yakuman=False)},
            12000 * 3,
        ),
        # The pure nine gates is a double yakuman where the rules allow one.
        ("1112345678999m", TileKind.M5, {"rules": Rules(double_yakuman=False)}, 16000 * 3),
        ("1112345678999m", TileKind.M5, {}, 32000 * 3),
        # An open hand of simples wins only with kuitan.
        ("234m567m23p55s", TileKind.P4, {"melds": (_OPEN_RUN,), "rules": Rules(kuitan=True)}, 500 * 3),
        ("234m567m23p55s", TileKind.P4, {"melds": (_OPEN_RUN,), "rules": Rules(kuitan=False)}, 0),
        # A red five counts only while the rules play red fives.
        (
            "123m456p678s34m55p",
            TileKind.M2,
            {"red_fives": tuple(int(kind == TileKind.P5) for kind in TileKind)},
            1300 * 3,
        ),
        (
            "123m456p678s34m55p",
            TileKind.M2,
            {"red_fives": tuple(int(kind == TileKind.P5) for kind in TileKind), "rules": Rules(aka_dora=False)},
            700 * 3,
        ),
    ],
)
def test_named_completions(mpsz: str, drawn: TileKind, changes: dict, expected: int) -> None:
    valuation = Valuation(**{"rules": Rules(), **changes})
    state = tuple(counts(mpsz))
    assert _native_worth(valuation, state, drawn) == expected
    assert _value(state, drawn, valuation) == float(expected)


def test_priced_curve_matches_the_caller_priced_curve() -> None:
    solver = jansou_native.OutlookSolver(zlib.decompress(_table_bytes()))
    hand = counts("123m456p78s11z234s")
    visible = [1] * 27 + [0] * 7
    valuation = Valuation(rules=Rules(), dora_indicators=(Tile(TileKind.M1),))
    entries = solver.pricing_entries(hand, 0, 8, 4, 1)
    worths = [_value(tuple(state), kind, valuation) for state, kind in entries]
    assert any(worths)
    priced = solver.priced_points_curve(hand, 0, 8, visible, _native_pricing(valuation), 4, 1)
    assert priced == solver.points_curve(hand, 0, 8, visible, worths, 4, 1)


@pytest.mark.parametrize(
    ("position", "value", "message"),
    [
        (2, 5, "player count"),
        (3, 4, "wind"),
        (5, [34], "dora indicator"),
        (6, [0] * 33, "red fives"),
        (7, [(1, 0, 0)] * 5, "at most 4 melds"),
        (7, [(1, 34, 0)], "meld kind"),
        (7, [(4, 0, 0)], "meld code"),
        (7, [(0, 7, 0)], "no run starts"),
        (7, [(0, 27, 0)], "no run starts"),
    ],
)
def test_malformed_pricing_is_rejected(position: int, value: object, message: str) -> None:
    packed = list(_native_pricing(Valuation(rules=Rules())))
    packed[position] = value
    with pytest.raises(ValueError, match=message):
        jansou_native.completion_worth(tuple(packed), counts("123m456p789s1122z"), TileKind.EAST)


def test_a_fifth_north_is_rejected() -> None:
    packed = _native_pricing(Valuation(rules=Rules()))
    with pytest.raises(ValueError, match="at most 4 norths"):
        jansou_native.completion_worth(packed, counts("123m456p789s1122z"), TileKind.EAST, 5)


def test_an_impossible_draw_is_rejected() -> None:
    packed = _native_pricing(Valuation(rules=Rules()))
    with pytest.raises(ValueError, match="cannot be drawn"):
        jansou_native.completion_worth(packed, counts("1111m456p789s112z"), TileKind.M1)
    with pytest.raises(ValueError, match="cannot be drawn"):
        jansou_native.completion_worth(packed, counts("123m456p789s1122z"), 34)
