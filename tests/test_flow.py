"""Tests for deal flow and round resolution."""

from __future__ import annotations

import pytest

from jansou.core.hand import CallSource, Hand, Meld, MeldType
from jansou.core.notation import parse_mpsz
from jansou.core.rules import Rules, preset
from jansou.core.tiles import Tile, TileKind, Wind, full_tile_set
from jansou.game.actions import (
    AddedKan,
    Chii,
    ClosedKan,
    DeclareTenpai,
    Discard,
    NineTerminals,
    Nuki,
    OpenKan,
    Pass,
    Pon,
    Riichi,
    Ron,
    Tsumo,
)
from jansou.game.events import (
    Call,
    DealStart,
    Draw,
    IndicatorReveal,
    NorthExtraction,
    RiichiAccepted,
    Ryuukyoku,
    RyuukyokuKind,
    ScoreChange,
    Win,
)
from jansou.game.events import Discard as DiscardEvent
from jansou.game.flow import (
    DecisionKind,
    IllegalActionError,
    Position,
    _apply_wins,
    _find_liability,
    _is_yaku_ready,
    _noten_deltas,
    _record_liability,
    _score_one_win,
    _WinRecord,
    new_deal,
    play_deal,
)
from jansou.game.state import Discard as DiscardMark
from jansou.game.state import GameState, Liability, PlayerState
from jansou.game.wall import Wall
from jansou.scoring.context import WinContext
from jansou.scoring.score import score
from jansou.scoring.yaku import Yaku

_JUNK = "159m159p159s1234z"


def discard_of(actions: list, tile: Tile) -> Discard | None:
    return next((action for action in actions if isinstance(action, Discard) and action.tile == tile), None)


def flow_state(
    hands: list[str],
    *,
    sequence: tuple | None = None,
    dealer: int = 0,
    player_count: int = 4,
    rules: Rules | None = None,
    drain: int = 0,
    **overrides: object,
) -> GameState:
    seq = sequence if sequence is not None else tuple(full_tile_set(player_count, aka_dora=False))
    wall = Wall(seq)
    for _ in range(drain):
        wall.draw_live()
    players = [PlayerState(concealed=list(parse_mpsz(hand))) for hand in hands]
    state = GameState(
        rules=rules or Rules(player_count=player_count),
        scores=[25000] * player_count,
        wall=wall,
        dealer=dealer,
        round_wind=Wind.EAST,
        round_number=1,
        honba=0,
        deposit_pool=0,
        players=players,
        current_player=dealer,
    )
    for name, value in overrides.items():
        setattr(state, name, value)
    return state


def sequence_with(**index_tiles: Tile) -> tuple:
    seq = list(full_tile_set(4, aka_dora=False))
    for key, tile in index_tiles.items():
        seq[int(key[1:])] = tile
    return tuple(seq)


def just_discard(_seat: int, kind: DecisionKind, actions: list) -> object:
    if kind is DecisionKind.SELF:
        return next(action for action in actions if isinstance(action, Discard))
    if kind is DecisionKind.TENPAI:
        return next(action for action in actions if isinstance(action, DeclareTenpai) and action.declare)
    return next(action for action in actions if isinstance(action, Pass))


class Recorder:
    def __init__(self) -> None:
        self.events: list = []

    def __call__(self, event: object) -> None:
        self.events.append(event)

    def of(self, event_type: type) -> list:
        return [event for event in self.events if isinstance(event, event_type)]


def test_full_deal_runs_to_exhaustive_draw() -> None:
    wall = Wall(tuple(full_tile_set(4, aka_dora=False)))
    state = new_deal(Rules(), wall, Position(0, Wind.EAST, 1, 0), [25000] * 4, 0)
    rec = Recorder()
    outcome = play_deal(state, just_discard, rec)
    assert outcome.is_draw
    assert not outcome.is_abortive
    assert rec.of(DealStart)
    assert len(rec.of(Draw)) == 70  # the live wall's ordinary draws
    assert rec.of(Ryuukyoku)[0].kind is RyuukyokuKind.EXHAUSTIVE
    assert rec.of(ScoreChange)


class TestTsumogiriMark:
    def _decide_with(self, chosen: Discard) -> object:
        def decide(seat: int, kind: DecisionKind, actions: list) -> object:
            if kind is DecisionKind.SELF and chosen in actions:
                return chosen
            return just_discard(seat, kind, actions)

        return decide

    def test_tedashi_of_a_drawn_duplicate(self) -> None:
        seq = sequence_with(i14=Tile(TileKind.M5))
        state = flow_state(["34555m567p789s22s", _JUNK, _JUNK, _JUNK], sequence=seq)
        rec = Recorder()
        play_deal(state, self._decide_with(Discard(Tile(TileKind.M5))), rec)
        first = rec.of(DiscardEvent)[0]
        assert first.seat == 0
        assert first.tile == Tile(TileKind.M5)
        assert first.tsumogiri is False

    def test_tsumogiri_of_a_drawn_duplicate(self) -> None:
        seq = sequence_with(i14=Tile(TileKind.M5))
        state = flow_state(["34555m567p789s22s", _JUNK, _JUNK, _JUNK], sequence=seq)
        rec = Recorder()
        play_deal(state, self._decide_with(Discard(Tile(TileKind.M5), tsumogiri=True)), rec)
        first = rec.of(DiscardEvent)[0]
        assert first.seat == 0
        assert first.tile == Tile(TileKind.M5)
        assert first.tsumogiri is True


class TestWins:
    def test_dealer_tsumo(self) -> None:
        seq = sequence_with(i14=Tile(TileKind.S8))
        state = flow_state(["234m345m567p234s8s", _JUNK, _JUNK, _JUNK], sequence=seq)
        rec = Recorder()

        def decide(seat: int, kind: DecisionKind, actions: list) -> object:
            if kind is DecisionKind.SELF and any(isinstance(a, Tsumo) for a in actions):
                return Tsumo()
            return just_discard(seat, kind, actions)

        outcome = play_deal(state, decide, rec)
        assert outcome.winners == (0,)
        assert outcome.dealer_repeats
        assert not outcome.is_draw
        win = rec.of(Win)[0]
        assert win.seat == 0
        assert win.from_seat is None
        assert win.ura_indicators == ()  # the concealed ura stay hidden without riichi
        assert state.scores[0] > 25000

    def test_ron_off_the_dealer(self) -> None:
        seq = sequence_with(i14=Tile(TileKind.S8))
        state = flow_state([_JUNK, "234m345m567p234s8s", _JUNK, _JUNK], sequence=seq)
        state.players[1].riichi = True

        def decide(seat: int, kind: DecisionKind, actions: list) -> object:
            if kind is DecisionKind.DISCARD_REACTION and any(isinstance(a, Ron) for a in actions):
                return Ron()
            return just_discard(seat, kind, actions)

        rec = Recorder()
        outcome = play_deal(state, decide, rec)
        assert outcome.winners == (1,)
        assert not outcome.dealer_repeats
        assert state.scores[1] > 25000
        assert state.scores[0] < 25000


class TestRiichi:
    def test_riichi_is_accepted_and_banked(self) -> None:
        seq = sequence_with(i14=Tile(TileKind.M1))
        state = flow_state(["234m345m567p234s8s", _JUNK, _JUNK, _JUNK], sequence=seq)
        rec = Recorder()

        def decide(seat: int, kind: DecisionKind, actions: list) -> object:
            if seat == 0 and kind is DecisionKind.SELF and any(isinstance(a, Riichi) for a in actions):
                return next(a for a in actions if isinstance(a, Riichi))
            return just_discard(seat, kind, actions)

        outcome = play_deal(state, decide, rec)
        assert rec.of(RiichiAccepted)
        assert outcome.is_draw
        assert state.deposit_pool == 1000  # the banked deposit stays on the table at a draw
        assert sum(state.scores) + state.deposit_pool == 100_000  # points are conserved

    def test_called_riichi_discard_still_banks_the_declaration(self) -> None:
        seq = sequence_with(i14=Tile(TileKind.M1))
        state = flow_state(["234m345m567p234s8s", "119m159p159s1234z", _JUNK, _JUNK], sequence=seq)
        rec = Recorder()

        def decide(seat: int, kind: DecisionKind, actions: list) -> object:
            if seat == 0 and kind is DecisionKind.SELF:
                riichi = next((a for a in actions if isinstance(a, Riichi) and a.tsumogiri), None)
                if riichi is not None:
                    return riichi
            if seat == 1 and kind is DecisionKind.DISCARD_REACTION and any(isinstance(a, Pon) for a in actions):
                return next(a for a in actions if isinstance(a, Pon))
            return just_discard(seat, kind, actions)

        play_deal(state, decide, rec)
        accepted = rec.of(RiichiAccepted)
        assert accepted
        assert accepted[0].seat == 0
        # The declaration completes when the discard is claimed, not later.
        assert rec.events.index(accepted[0]) < rec.events.index(rec.of(Call)[0])
        assert state.players[0].is_riichi  # an uninterrupted first discard makes it a double riichi

    def test_ronned_riichi_discard_pays_no_deposit(self) -> None:
        seq = sequence_with(i14=Tile(TileKind.M1))
        state = flow_state(["234m345m567p234s8s", "1m234p345p567p234s", _JUNK, _JUNK], sequence=seq)
        state.players[1].riichi = True
        rec = Recorder()

        def decide(seat: int, kind: DecisionKind, actions: list) -> object:
            if seat == 0 and kind is DecisionKind.SELF:
                riichi = next((a for a in actions if isinstance(a, Riichi) and a.tsumogiri), None)
                if riichi is not None:
                    return riichi
            if seat == 1 and kind is DecisionKind.DISCARD_REACTION and any(isinstance(a, Ron) for a in actions):
                return Ron()
            return just_discard(seat, kind, actions)

        outcome = play_deal(state, decide, rec)
        assert outcome.winners == (1,)
        # The ronned declaration never completes: no banking, no deposit in the pot.
        assert not rec.of(RiichiAccepted)
        assert not state.players[0].is_riichi
        assert state.deposit_pool == 0
        change = rec.of(ScoreChange)[0]
        assert sum(change.deltas) == 0
        assert state.scores[0] == 25_000 + change.deltas[0]  # the declarer pays only the ron


class TestCalls:
    def test_pon_redirects_the_turn(self) -> None:
        seq = sequence_with(i14=Tile(TileKind.WEST))
        state = flow_state([_JUNK, "33z123m456p789s11z", _JUNK, _JUNK], sequence=seq)

        def decide(seat: int, kind: DecisionKind, actions: list) -> object:
            if seat == 0 and kind is DecisionKind.SELF and (west := discard_of(actions, Tile(TileKind.WEST))):
                return west
            if seat == 1 and kind is DecisionKind.DISCARD_REACTION and any(isinstance(a, Pon) for a in actions):
                return next(a for a in actions if isinstance(a, Pon))
            return just_discard(seat, kind, actions)

        rec = Recorder()
        play_deal(state, decide, rec)
        calls = rec.of(Call)
        assert calls
        assert calls[0].meld_type is MeldType.PON
        assert any(meld.type is MeldType.PON for meld in state.players[1].melds)
        assert state.players[0].discards[0].called_away  # the discard was claimed

    def test_off_menu_discard_after_a_pon_is_rejected(self) -> None:
        seq = sequence_with(i14=Tile(TileKind.EAST))
        rules = Rules(kuikae_ban=True)
        state = flow_state([_JUNK, "111z23456m123p45s", _JUNK, _JUNK], sequence=seq, rules=rules)

        def decide(seat: int, kind: DecisionKind, actions: list) -> object:
            if seat == 0 and kind is DecisionKind.SELF and (east := discard_of(actions, Tile(TileKind.EAST))):
                return east
            if seat == 1 and kind is DecisionKind.DISCARD_REACTION and any(isinstance(a, Pon) for a in actions):
                return next(a for a in actions if isinstance(a, Pon))
            if seat == 1 and kind is DecisionKind.SELF:
                return Discard(Tile(TileKind.EAST))  # the swap-banned kind, absent from the menu
            return just_discard(seat, kind, actions)

        with pytest.raises(IllegalActionError, match="seat 1"):
            play_deal(state, decide, Recorder())

    def test_open_kan_draws_replacement_and_reveals(self) -> None:
        seq = sequence_with(i14=Tile(TileKind.S5))
        state = flow_state([_JUNK, "555s123m456p789p1z", _JUNK, _JUNK], sequence=seq)

        def decide(seat: int, kind: DecisionKind, actions: list) -> object:
            if seat == 0 and kind is DecisionKind.SELF and (five := discard_of(actions, Tile(TileKind.S5))):
                return five
            if seat == 1 and kind is DecisionKind.DISCARD_REACTION and any(isinstance(a, OpenKan) for a in actions):
                return next(a for a in actions if isinstance(a, OpenKan))
            return just_discard(seat, kind, actions)

        rec = Recorder()
        play_deal(state, decide, rec)
        assert any(meld.type is MeldType.DAIMINKAN for meld in state.players[1].melds)
        assert state.kans == 1
        assert rec.of(IndicatorReveal)


class TestKans:
    def test_closed_kan_then_rinshan_tsumo(self) -> None:
        seq = sequence_with(i14=Tile(TileKind.M1))
        seq = list(seq)
        seq[0] = Tile(TileKind.S9)  # the replacement completes the tanki
        state = flow_state(["111m234p567p789p9s", _JUNK, _JUNK, _JUNK], sequence=tuple(seq))

        def decide(seat: int, kind: DecisionKind, actions: list) -> object:
            if kind is DecisionKind.SELF and any(isinstance(a, ClosedKan) for a in actions):
                return next(a for a in actions if isinstance(a, ClosedKan))
            if kind is DecisionKind.SELF and any(isinstance(a, Tsumo) for a in actions):
                return Tsumo()
            return just_discard(seat, kind, actions)

        rec = Recorder()
        outcome = play_deal(state, decide, rec)
        assert outcome.winners == (0,)
        assert Yaku.RINSHAN in {value.yaku for value in rec.of(Win)[0].result.yaku}
        assert any(meld.type is MeldType.ANKAN for meld in state.players[0].melds)

    def test_deferred_reveal_after_discard(self) -> None:
        seq = sequence_with(i14=Tile(TileKind.M1))
        rules = Rules(closed_kan_indicator_immediate=False)
        state = flow_state(["111m234p567p789p9s", _JUNK, _JUNK, _JUNK], sequence=seq, rules=rules)

        def decide(seat: int, kind: DecisionKind, actions: list) -> object:
            if seat == 0 and kind is DecisionKind.SELF and any(isinstance(a, ClosedKan) for a in actions):
                return next(a for a in actions if isinstance(a, ClosedKan))
            return just_discard(seat, kind, actions)

        rec = Recorder()
        play_deal(state, decide, rec)
        assert rec.of(IndicatorReveal)  # the deferred reveal still lands

    def test_chankan_robs_an_added_kan(self) -> None:
        pon = Meld(MeldType.PON, tuple(parse_mpsz("555s")), called=Tile(TileKind.S5), source=CallSource.TOIMEN)
        seq = sequence_with(i14=Tile(TileKind.EAST))
        state = flow_state(["5s123m456m789m", "234m345m678p234s5s", _JUNK, _JUNK], sequence=seq)
        state.players[0].melds = [pon]
        state.players[1].riichi = True
        rec = Recorder()

        def decide(seat: int, kind: DecisionKind, actions: list) -> object:
            if seat == 0 and kind is DecisionKind.SELF and any(isinstance(a, AddedKan) for a in actions):
                return next(a for a in actions if isinstance(a, AddedKan))
            if seat == 1 and kind is DecisionKind.ROBBED_KAN:
                # The robbing seat decides with the kan already shown.
                assert state.players[0].melds[0].type is MeldType.SHOUMINKAN
                assert [call.meld_type for call in rec.of(Call)] == [MeldType.SHOUMINKAN]
                return Ron()
            return just_discard(seat, kind, actions)

        outcome = play_deal(state, decide, rec)
        assert outcome.winners == (1,)
        assert Yaku.CHANKAN in {value.yaku for value in rec.of(Win)[0].result.yaku}
        assert state.kans == 0  # a robbed kan never completes
        assert not rec.of(IndicatorReveal)
        assert not any(draw.replacement for draw in rec.of(Draw))

    def test_declined_rob_completes_the_kan_after_its_call(self) -> None:
        pon = Meld(MeldType.PON, tuple(parse_mpsz("555s")), called=Tile(TileKind.S5), source=CallSource.TOIMEN)
        seq = sequence_with(i14=Tile(TileKind.EAST))
        state = flow_state(["5s123m456m789m", "234m345m678p234s5s", _JUNK, _JUNK], sequence=seq)
        state.players[0].melds = [pon]
        state.players[1].riichi = True
        rec = Recorder()

        def decide(seat: int, kind: DecisionKind, actions: list) -> object:
            if seat == 0 and kind is DecisionKind.SELF and any(isinstance(a, AddedKan) for a in actions):
                return next(a for a in actions if isinstance(a, AddedKan))
            if seat == 1 and kind is DecisionKind.ROBBED_KAN:
                assert len(rec.of(Call)) == 1
                assert state.kans == 0
                assert not rec.of(IndicatorReveal)
            return just_discard(seat, kind, actions)

        play_deal(state, decide, rec)
        kinds = [type(event) for event in rec.events if isinstance(event, (Call, IndicatorReveal, Draw))]
        # The draw before the kan, the call, then the reveal and the replacement draw.
        assert kinds[:4] == [Draw, Call, IndicatorReveal, Draw]
        assert len(rec.of(Call)) == 1
        assert state.kans == 1

    def _kans_after_a_deferred_reveal(self, concealed: str) -> list[type]:
        """Play seat 0's kans, added ones first, and list its calls and reveals in order."""
        pon = Meld(MeldType.PON, tuple(parse_mpsz("888s")), called=Tile(TileKind.S8), source=CallSource.TOIMEN)
        second = Meld(MeldType.PON, tuple(parse_mpsz("777p")), called=Tile(TileKind.P7), source=CallSource.TOIMEN)
        rules = Rules(open_kan_indicator_immediate=False)
        state = flow_state(
            [concealed, _JUNK, _JUNK, _JUNK], sequence=sequence_with(i14=Tile(TileKind.EAST)), rules=rules
        )
        state.players[0].melds = [pon, second]

        def decide(seat: int, kind: DecisionKind, actions: list) -> object:
            if seat == 0 and kind is DecisionKind.SELF:
                kans = [a for a in actions if isinstance(a, AddedKan)] or [
                    a for a in actions if isinstance(a, ClosedKan)
                ]
                if kans:
                    return kans[0]
            return just_discard(seat, kind, actions)

        rec = Recorder()
        play_deal(state, decide, rec)
        return [type(event) for event in rec.events if isinstance(event, (Call, IndicatorReveal))]

    def test_deferred_indicator_turns_after_a_further_added_kan_shows(self) -> None:
        # The second added kan is robbable, so the first kan's indicator waits for its call.
        order = self._kans_after_a_deferred_reveal("8s7p23467m")
        assert order[:3] == [Call, Call, IndicatorReveal]

    def test_deferred_indicator_turns_before_a_closed_kan_shows(self) -> None:
        order = self._kans_after_a_deferred_reveal("8s2222m34p")
        assert order[:4] == [Call, IndicatorReveal, Call, IndicatorReveal]

    def test_kokushi_robs_a_closed_kan(self) -> None:
        seq = sequence_with(i14=Tile(TileKind.M1))
        rules = Rules(kokushi_ankan_chankan=True)
        state = flow_state(["111m234p567p789p9s", "9m19p19s12345677z", _JUNK, _JUNK], sequence=seq, rules=rules)
        rec = Recorder()

        def decide(seat: int, kind: DecisionKind, actions: list) -> object:
            if seat == 0 and kind is DecisionKind.SELF and any(isinstance(a, ClosedKan) for a in actions):
                return next(a for a in actions if isinstance(a, ClosedKan))
            if seat == 1 and kind is DecisionKind.ROBBED_KAN:
                # The robbing seat decides with the kan already shown.
                assert state.players[0].melds[0].type is MeldType.ANKAN
                assert [call.meld_type for call in rec.of(Call)] == [MeldType.ANKAN]
                return Ron()
            return just_discard(seat, kind, actions)

        outcome = play_deal(state, decide, rec)
        assert outcome.winners == (1,)
        assert Yaku.KOKUSHI in {value.yaku for value in rec.of(Win)[0].result.yaku}
        assert state.kans == 0  # a robbed kan never completes
        assert not rec.of(IndicatorReveal)
        assert not any(draw.replacement for draw in rec.of(Draw))

    def test_added_kan_keeps_the_prior_draw(self) -> None:
        pon = Meld(MeldType.PON, tuple(parse_mpsz("555s")), called=Tile(TileKind.S5), source=CallSource.TOIMEN)
        seq = sequence_with(i14=Tile(TileKind.EAST))
        state = flow_state(["5s123m456m789m", _JUNK, _JUNK, _JUNK], sequence=seq)
        state.players[0].melds = [pon]

        def decide(seat: int, kind: DecisionKind, actions: list) -> object:
            if seat == 0 and kind is DecisionKind.SELF:
                kan = next((a for a in actions if isinstance(a, AddedKan)), None)
                if kan is not None:
                    return kan
                east = discard_of(actions, Tile(TileKind.EAST))
                if east is not None:
                    return east
            return just_discard(seat, kind, actions)

        rec = Recorder()
        play_deal(state, decide, rec)
        first = rec.of(DiscardEvent)[0]
        assert first.seat == 0
        assert first.tile == Tile(TileKind.EAST)  # the pre-kan draw survived the kan

    def test_deferred_indicator_turns_at_a_ronned_kan_discard(self) -> None:
        seq = sequence_with(i0=Tile(TileKind.S2), i14=Tile(TileKind.M4))
        rules = Rules(open_kan_indicator_immediate=False)
        state = flow_state(
            ["555s888m999m11p77z", "5s234m234p234s678p", _JUNK, "123m123p13s555z66z"],
            sequence=seq,
            rules=rules,
        )

        def decide(seat: int, kind: DecisionKind, actions: list) -> object:
            if kind is DecisionKind.SELF:
                if seat == 1 and (five := discard_of(actions, Tile(TileKind.S5))):
                    return five
                return next(a for a in actions if isinstance(a, Discard) and a.tsumogiri)
            if seat == 0 and any(isinstance(a, OpenKan) for a in actions):
                return OpenKan()
            if seat == 3 and any(isinstance(a, Ron) for a in actions):
                return Ron()
            return just_discard(seat, kind, actions)

        rec = Recorder()
        outcome = play_deal(state, decide, rec)
        assert outcome.winners == (3,)
        reveals = rec.of(IndicatorReveal)
        assert len(reveals) == 1  # the kan indicator turned even though the discard was ronned
        kan_discard = next(e for e in rec.of(DiscardEvent) if e.tile == Tile(TileKind.S2))
        assert rec.events.index(reveals[0]) < rec.events.index(kan_discard)

    def test_consecutive_deferred_indicators_all_turn(self) -> None:
        seq = sequence_with(i14=Tile(TileKind.M1))
        rules = Rules(closed_kan_indicator_immediate=False)
        state = flow_state(["44447777z888p22p", _JUNK, _JUNK, _JUNK], sequence=seq, rules=rules)

        def decide(seat: int, kind: DecisionKind, actions: list) -> object:
            if seat == 0 and kind is DecisionKind.SELF and any(isinstance(a, ClosedKan) for a in actions):
                return next(a for a in actions if isinstance(a, ClosedKan))
            return just_discard(seat, kind, actions)

        rec = Recorder()
        play_deal(state, decide, rec)
        assert len(rec.of(IndicatorReveal)) == 2  # one per kan; a single flag would drop one


class TestNotenPayment:
    @pytest.mark.parametrize("name", ["tenhou-3p", "mahjong-soul-3p"])
    @pytest.mark.parametrize(
        ("ready", "expected"),
        [({0}, [2000, -1000, -1000]), ({0, 2}, [1000, -2000, 1000]), ({0, 1, 2}, [0, 0, 0]), (set(), [0, 0, 0])],
    )
    def test_platform_sanma_moves_two_thousand(self, name: str, ready: set[int], expected: list[int]) -> None:
        state = flow_state([_JUNK] * 3, player_count=3, rules=preset(name))
        deltas = [0, 0, 0]
        _noten_deltas(state, frozenset(ready), deltas)
        assert deltas == expected


class TestSanma:
    def test_nuki_extraction(self) -> None:
        seq = sequence_with(i14=Tile(TileKind.M1))
        state = flow_state(
            ["4z123p456p789p111s", _JUNK, _JUNK],
            sequence=tuple(full_tile_set(3, aka_dora=False)[:14]) + seq[14:],
            player_count=3,
            rules=Rules(player_count=3),
        )

        def decide(seat: int, kind: DecisionKind, actions: list) -> object:
            if seat == 0 and kind is DecisionKind.SELF and any(isinstance(a, Nuki) for a in actions):
                return Nuki()
            return just_discard(seat, kind, actions)

        rec = Recorder()
        play_deal(state, decide, rec)
        assert rec.of(NorthExtraction)
        assert state.players[0].nuki_count == len(rec.of(NorthExtraction))

    def test_north_can_be_robbed(self) -> None:
        seq = sequence_with(i14=Tile(TileKind.M1))
        seq = tuple(full_tile_set(3, aka_dora=False)[:14]) + seq[14:]
        state = flow_state(
            ["4z123p456p789p111s", "44z123p456p789p11s", _JUNK],
            sequence=seq,
            player_count=3,
            rules=Rules(player_count=3),
        )
        state.players[1].riichi = True
        rec = Recorder()

        def decide(seat: int, kind: DecisionKind, actions: list) -> object:
            if seat == 0 and kind is DecisionKind.SELF and any(isinstance(a, Nuki) for a in actions):
                return Nuki()
            if seat == 1 and kind is DecisionKind.NORTH_REACTION:
                # The robbing seat decides with the North already set aside.
                assert state.players[0].nuki_count == 1
                assert len(rec.of(NorthExtraction)) == 1
                return Ron()
            return just_discard(seat, kind, actions)

        outcome = play_deal(state, decide, rec)
        assert outcome.winners == (1,)
        assert not any(draw.replacement for draw in rec.of(Draw))

    def test_honba_ron_moves_two_shares_per_counter(self) -> None:
        def ron_deltas(honba: int) -> tuple[int, int]:
            seq = sequence_with(i14=Tile(TileKind.S8))
            seq = tuple(full_tile_set(3, aka_dora=False)[:14]) + seq[14:]
            state = flow_state(
                [_JUNK, "123p456p789p234s8s", _JUNK],
                sequence=seq,
                player_count=3,
                rules=Rules(player_count=3),
                honba=honba,
            )
            state.players[1].riichi = True

            def decide(seat: int, kind: DecisionKind, actions: list) -> object:
                if kind is DecisionKind.DISCARD_REACTION and any(isinstance(a, Ron) for a in actions):
                    return Ron()
                return just_discard(seat, kind, actions)

            rec = Recorder()
            outcome = play_deal(state, decide, rec)
            assert outcome.winners == (1,)
            change = rec.of(ScoreChange)[0]
            return change.deltas[1], change.deltas[0]

        plain_gain, plain_paid = ron_deltas(0)
        honba_gain, honba_paid = ron_deltas(2)
        # Each counter moves two 100-point shares in sanma, both paid by the discarder.
        assert honba_gain - plain_gain == 400
        assert plain_paid - honba_paid == 400


class TestAborts:
    def test_nine_terminals(self) -> None:
        seq = sequence_with(i14=Tile(TileKind.CHUN))
        state = flow_state(["19m19p19s1234567z", _JUNK, _JUNK, _JUNK], sequence=seq)

        def decide(seat: int, kind: DecisionKind, actions: list) -> object:
            if kind is DecisionKind.SELF and any(isinstance(a, NineTerminals) for a in actions):
                return NineTerminals()
            return just_discard(seat, kind, actions)

        rec = Recorder()
        outcome = play_deal(state, decide, rec)
        assert outcome.is_abortive
        assert rec.of(Ryuukyoku)[0].kind is RyuukyokuKind.NINE_TERMINALS

    def test_four_winds(self) -> None:
        seq = list(full_tile_set(4, aka_dora=False))
        for index in (14, 15, 16, 17):
            seq[index] = Tile(TileKind.EAST)
        state = flow_state([_JUNK, _JUNK, _JUNK, _JUNK], sequence=tuple(seq))

        def decide(seat: int, kind: DecisionKind, actions: list) -> object:
            if kind is DecisionKind.SELF and (east := discard_of(actions, Tile(TileKind.EAST))):
                return east
            return just_discard(seat, kind, actions)

        rec = Recorder()
        outcome = play_deal(state, decide, rec)
        assert outcome.is_abortive
        assert rec.of(Ryuukyoku)[0].kind is RyuukyokuKind.FOUR_WINDS

    def test_four_riichi(self) -> None:
        seq = list(full_tile_set(4, aka_dora=False))
        for index in (14, 15, 16, 17):
            seq[index] = Tile(TileKind.M1)
        state = flow_state(["234m345m567p234s8s"] * 4, sequence=tuple(seq))

        def decide(seat: int, kind: DecisionKind, actions: list) -> object:
            if kind is DecisionKind.SELF and any(isinstance(a, Riichi) for a in actions):
                return next(a for a in actions if isinstance(a, Riichi))
            return just_discard(seat, kind, actions)

        rec = Recorder()
        play_deal(state, decide, rec)
        assert rec.of(Ryuukyoku)[0].kind is RyuukyokuKind.FOUR_RIICHI

    def test_four_kans_across_players(self) -> None:
        seq = sequence_with(i14=Tile(TileKind.M1))
        state = flow_state(["1111m234p567p789p", _JUNK, _JUNK, _JUNK], sequence=seq, kans=3)
        state.players[1].melds = [Meld(MeldType.ANKAN, tuple(parse_mpsz("2222m")))]
        state.players[2].melds = [Meld(MeldType.ANKAN, tuple(parse_mpsz("3333m")))]
        state.players[1].concealed = list(parse_mpsz("456p789p123s1z"))
        state.players[2].concealed = list(parse_mpsz("456p789p123s1z"))

        def decide(seat: int, kind: DecisionKind, actions: list) -> object:
            if seat == 0 and kind is DecisionKind.SELF and any(isinstance(a, ClosedKan) for a in actions):
                return next(a for a in actions if isinstance(a, ClosedKan))
            return just_discard(seat, kind, actions)

        rec = Recorder()
        outcome = play_deal(state, decide, rec)
        assert rec.of(Ryuukyoku)[0].kind is RyuukyokuKind.FOUR_KANS
        assert outcome.is_abortive

    @pytest.mark.parametrize(("next_hand", "offered"), [("456p89p123s11z", []), ("345p68p234s66s", [Ron, Pass])])
    def test_discard_after_fourth_kan_takes_ron_alone(self, next_hand: str, offered: list) -> None:
        seq = sequence_with(i14=Tile(TileKind.M1))
        state = flow_state(["1111m234p567p789p", _JUNK, _JUNK, _JUNK], sequence=seq, kans=3)
        state.players[1].melds = [Meld(MeldType.ANKAN, tuple(parse_mpsz("2222m")))]
        state.players[2].melds = [Meld(MeldType.ANKAN, tuple(parse_mpsz("3333m")))]
        state.players[1].concealed = list(parse_mpsz(next_hand))
        state.players[2].concealed = list(parse_mpsz("456p789p123s1z"))
        reactions: list = []

        def decide(seat: int, kind: DecisionKind, actions: list) -> object:
            if seat == 0 and kind is DecisionKind.SELF and any(isinstance(a, ClosedKan) for a in actions):
                return next(a for a in actions if isinstance(a, ClosedKan))
            if kind is DecisionKind.SELF and state.kans == 4:
                return discard_of(actions, Tile(TileKind.P7))
            if kind is DecisionKind.SELF and seat != 0:
                return next(a for a in actions if isinstance(a, Discard) and a.tsumogiri)
            if state.kans == 4:
                reactions.append([type(action) for action in actions])
            return just_discard(seat, kind, actions)

        rec = Recorder()
        play_deal(state, decide, rec)
        assert reactions == ([offered] if offered else [])
        assert not rec.of(Call)[1:]
        assert rec.of(Ryuukyoku)[0].kind is RyuukyokuKind.FOUR_KANS

    @staticmethod
    def _play_north_after_fourth_kan(state: GameState, reactions: list, *, ron: bool = False) -> Recorder:
        def decide(seat: int, kind: DecisionKind, actions: list) -> object:
            if kind is DecisionKind.SELF:
                declared = next((a for a in actions if isinstance(a, (ClosedKan, Nuki))), None)
                return declared or just_discard(seat, kind, actions)
            if kind is DecisionKind.NORTH_REACTION:
                reactions.append((seat, [type(action) for action in actions]))
                return Ron() if ron else Pass()
            return just_discard(seat, kind, actions)

        rec = Recorder()
        play_deal(state, decide, rec)
        return rec

    @pytest.mark.parametrize("ron", [False, True])
    def test_north_after_fourth_kan_takes_ron_then_ends_the_round(self, *, ron: bool) -> None:
        sequence = list(full_tile_set(3, aka_dora=False))
        sequence[0] = Tile(TileKind.NORTH)  # the fourth kan's replacement tile
        hands = ["1111p234s567s789s", "456p789p555z4z", "456p1s123z"]
        state = flow_state(hands, sequence=tuple(sequence), player_count=3, rules=preset("tenhou-3p"), kans=3)
        state.players[1].melds = [Meld(MeldType.ANKAN, tuple(parse_mpsz("2222p")))]
        state.players[2].melds = [Meld(MeldType.ANKAN, tuple(parse_mpsz(kan))) for kan in ("3333p", "1111m")]
        reactions: list = []

        rec = self._play_north_after_fourth_kan(state, reactions, ron=ron)

        assert reactions == [(1, [Ron, Pass])]
        assert len(rec.of(NorthExtraction)) == 1
        assert len([draw for draw in rec.of(Draw) if draw.replacement]) == 1
        assert [win.seat for win in rec.of(Win)] == ([1] if ron else [])
        assert [draw.kind for draw in rec.of(Ryuukyoku)] == ([] if ron else [RyuukyokuKind.FOUR_KANS])

    def test_north_after_four_kans_of_one_seat_draws_a_replacement(self) -> None:
        sequence = list(full_tile_set(3, aka_dora=False))
        sequence[0] = Tile(TileKind.NORTH)
        hands = ["1111p", "456p789p123s1235z", "456p789p123s1235z"]
        state = flow_state(hands, sequence=tuple(sequence), player_count=3, rules=preset("tenhou-3p"), kans=3)
        state.players[0].melds = [Meld(MeldType.ANKAN, tuple(parse_mpsz(kan))) for kan in ("2222p", "3333p", "1111m")]

        rec = self._play_north_after_fourth_kan(state, [])

        north = rec.events.index(rec.of(NorthExtraction)[0])
        assert isinstance(rec.events[north + 1], Draw)
        assert rec.events[north + 1].replacement
        assert RyuukyokuKind.FOUR_KANS not in [draw.kind for draw in rec.of(Ryuukyoku)]

    def test_triple_ron_aborts(self) -> None:
        seq = sequence_with(i14=Tile(TileKind.S8))
        state = flow_state([_JUNK, "234m345m567p234s8s", "234m345m567p234s8s", "234m345m567p234s8s"], sequence=seq)
        for seat in (1, 2, 3):
            state.players[seat].riichi = True

        def decide(seat: int, kind: DecisionKind, actions: list) -> object:
            if kind is DecisionKind.DISCARD_REACTION and any(isinstance(a, Ron) for a in actions):
                return Ron()
            return just_discard(seat, kind, actions)

        rec = Recorder()
        outcome = play_deal(state, decide, rec)
        assert outcome.is_abortive
        assert rec.of(Ryuukyoku)[0].kind is RyuukyokuKind.TRIPLE_RON


class TestMultipleRon:
    def test_double_ron_both_win(self) -> None:
        seq = sequence_with(i14=Tile(TileKind.S8))
        rules = Rules(multiple_ron=True)
        state = flow_state([_JUNK, "234m345m567p234s8s", "234m345m567p234s8s", _JUNK], sequence=seq, rules=rules)
        state.players[1].riichi = True
        state.players[2].riichi = True

        def decide(seat: int, kind: DecisionKind, actions: list) -> object:
            if kind is DecisionKind.DISCARD_REACTION and any(isinstance(a, Ron) for a in actions):
                return Ron()
            return just_discard(seat, kind, actions)

        rec = Recorder()
        outcome = play_deal(state, decide, rec)
        assert set(outcome.winners) == {1, 2}
        assert len(rec.of(Win)) == 2

    def test_head_bump_keeps_nearest(self) -> None:
        seq = sequence_with(i14=Tile(TileKind.S8))
        state = flow_state([_JUNK, "234m345m567p234s8s", "234m345m567p234s8s", _JUNK], sequence=seq)
        state.players[1].riichi = True
        state.players[2].riichi = True

        def decide(seat: int, kind: DecisionKind, actions: list) -> object:
            if kind is DecisionKind.DISCARD_REACTION and any(isinstance(a, Ron) for a in actions):
                return Ron()
            return just_discard(seat, kind, actions)

        rec = Recorder()
        outcome = play_deal(state, decide, rec)
        assert outcome.winners == (1,)  # nearest to the discarder in turn order


class TestTemporaryFuriten:
    def _play(self, state: GameState, waiter: int, plans: dict[int, list[Tile]]) -> tuple[list[bool], Recorder]:
        """Play the planned discards; report whether each of the waiter's reaction menus held a ron."""
        ron_offers: list[bool] = []

        def decide(seat: int, kind: DecisionKind, actions: list) -> object:
            if seat == waiter and kind is DecisionKind.DISCARD_REACTION:
                ron_offers.append(Ron() in actions)
                return Ron() if Ron() in actions else Pass()
            if seat == waiter and kind is DecisionKind.SELF:
                return next(action for action in actions if isinstance(action, Discard) and action.tsumogiri)
            if kind is DecisionKind.SELF and plans.get(seat):
                return discard_of(actions, plans[seat].pop(0))
            return just_discard(seat, kind, actions)

        rec = Recorder()
        play_deal(state, decide, rec)
        return ron_offers, rec

    def test_yakuless_wait_passing_by_blocks_ron_until_own_discard(self) -> None:
        # Seat 3 waits on 9m (no yaku) and haku (yakuhai), so the 9m offers a pon but no ron.
        chii = Meld(MeldType.CHII, tuple(parse_mpsz("123m")), called=Tile(TileKind.M1), source=CallSource.KAMICHA)
        haku_holder = "159m159p159s1235z"
        state = flow_state([haku_holder, haku_holder, _JUNK, "99m456p789s55z"])
        state.players[3].melds = [chii]
        plans = {0: [Tile(TileKind.M9), Tile(TileKind.HAKU)], 1: [Tile(TileKind.HAKU)]}

        ron_offers, rec = self._play(state, 3, plans)

        # The 9m, the haku in the same go-around, then the haku after seat 3's own discard.
        assert ron_offers == [False, False, True]
        assert rec.of(Win)[0].seat == 3

    def test_yakuless_wait_with_no_reaction_offered_blocks_ron(self) -> None:
        # Seat 2 waits on 3s and 6s (tanyao) and 9s (no yaku); the 9s offers it nothing at all.
        six_holder = "159m159p156s1234z"
        state = flow_state([_JUNK, six_holder, "222m456p3456678s", six_holder])
        plans = {0: [Tile(TileKind.S9)], 1: [Tile(TileKind.S6)], 3: [Tile(TileKind.S6)]}

        ron_offers, rec = self._play(state, 2, plans)

        # Seat 1's 6s in the same go-around, then seat 3's 6s after seat 2's own discard.
        assert ron_offers == [False, True]
        assert rec.of(Win)[0].seat == 2


def _ankan(text: str) -> Meld:
    return Meld(MeldType.ANKAN, tuple(parse_mpsz(text)))


def _pon(text: str, called: str) -> Meld:
    return Meld(MeldType.PON, tuple(parse_mpsz(text)), called=parse_mpsz(called)[0], source=CallSource.TOIMEN)


def _karaten_state(concealed: str, melds: list[Meld], *, drain: int = 0, **flags: bool) -> GameState:
    rules = Rules(formal_tenpai=True, nagashi_mangan=False, **flags)
    state = flow_state([concealed, _JUNK, _JUNK, _JUNK], rules=rules, drain=drain)
    state.players[0].melds = melds
    return state


class TestKaratenTenpai:
    # Both waits (2s, 5s) sit in the two closed kans.
    _MELD_ONLY = ("123m99p34s", [_ankan("2222s"), _ankan("5555s")])
    # The only wait (2s) is a pon plus the concealed tanki tile.
    _MIXED = ("123m456m789p2s", [_pon("222s", "2s")])

    @pytest.mark.parametrize("case", [_MELD_ONLY, _MIXED])
    def test_meld_copies_count_as_ready_with_the_flag(self, case: tuple[str, list[Meld]]) -> None:
        assert _is_yaku_ready(_karaten_state(*case, karaten_tenpai=True), 0)

    @pytest.mark.parametrize("case", [_MELD_ONLY, _MIXED])
    def test_meld_copies_are_noten_without_the_flag(self, case: tuple[str, list[Meld]]) -> None:
        assert not _is_yaku_ready(_karaten_state(*case), 0)

    def test_four_concealed_copies_are_noten_even_with_the_flag(self) -> None:
        state = _karaten_state("123m456m789m1111p", [], karaten_tenpai=True)
        assert not _is_yaku_ready(state, 0)

    def test_four_concealed_copies_beside_a_triplet_are_noten_with_the_flag(self) -> None:
        state = _karaten_state("1111234444s555m", [], karaten_tenpai=True)
        assert not _is_yaku_ready(state, 0)

    def test_the_flag_needs_formal_tenpai(self) -> None:
        state = _karaten_state(*self._MIXED, karaten_tenpai=True)
        state.rules = Rules(formal_tenpai=False, karaten_tenpai=True)
        assert not _is_yaku_ready(state, 0)

    def test_a_hand_that_is_not_ready_by_shape_stays_noten(self) -> None:
        state = _karaten_state("123m456m79p25s", [_pon("222s", "2s")], karaten_tenpai=True)
        assert not _is_yaku_ready(state, 0)

    def test_payments_and_dealer_repeat_follow_the_flag(self) -> None:
        concealed, melds = self._MIXED
        for flag, ready in ((True, True), (False, False)):
            state = _karaten_state(concealed, melds, drain=121, karaten_tenpai=flag)
            seq = list(state.wall.sequence)
            seq[135] = Tile(TileKind.EAST)
            state.wall._sequence = tuple(seq)

            def decide(seat: int, kind: DecisionKind, actions: list) -> object:
                if seat == 0 and kind is DecisionKind.SELF and (east := discard_of(actions, Tile(TileKind.EAST))):
                    return east
                return just_discard(seat, kind, actions)

            rec = Recorder()
            outcome = play_deal(state, decide, rec)
            assert outcome.dealer_repeats is ready
            assert state.scores == ([28000, 24000, 24000, 24000] if ready else [25000] * 4)


class TestExhaustiveVariants:
    def test_formal_tenpai_counts_yakuless_shapes(self) -> None:
        # A concealed yakuless tenpai counts as ready only under the formal-tenpai flag.
        rules = Rules(formal_tenpai=True)
        state = flow_state(["123m456p789p123s9s", _JUNK, _JUNK, _JUNK], rules=rules, drain=121)
        seq = list(state.wall.sequence)
        seq[135] = Tile(TileKind.M1)
        state.wall._sequence = tuple(seq)

        rec = Recorder()
        outcome = play_deal(state, just_discard, rec)
        assert outcome.is_draw
        assert 0 in rec.of(Ryuukyoku)[0].counted_ready

    def test_nagashi_mangan(self) -> None:
        state = flow_state([_JUNK, _JUNK, _JUNK, _JUNK], drain=121)
        seq = list(state.wall.sequence)
        seq[135] = Tile(TileKind.EAST)  # a terminal-or-honor final discard
        state.wall._sequence = tuple(seq)
        state.players[0].discards = [DiscardMark(tile=Tile(TileKind.M1))]

        def decide(seat: int, kind: DecisionKind, actions: list) -> object:
            if seat == 0 and kind is DecisionKind.SELF and (east := discard_of(actions, Tile(TileKind.EAST))):
                return east
            return just_discard(seat, kind, actions)

        rec = Recorder()
        play_deal(state, decide, rec)
        assert state.scores[0] == 25000 + 12000  # dealer nagashi mangan
        assert rec.of(Ryuukyoku)[0].kind is RyuukyokuKind.NAGASHI

    def test_no_dealer_repeat_when_dealer_noten(self) -> None:
        rules = Rules(dealer_repeat_on_tenpai=True)
        state = flow_state([_JUNK, "234m345m567p234s8s", _JUNK, _JUNK], rules=rules)
        rec = Recorder()
        outcome = play_deal(state, just_discard, rec)
        assert not outcome.dealer_repeats  # the dealer's junk hand is noten


class TestPao:
    def test_pao_tsumo_shifts_payment_to_the_liable(self) -> None:
        hand = Hand(tuple(parse_mpsz("555z666z777z789s11p")))
        winning = parse_mpsz("7s")[0]
        result = score(hand, winning, WinContext(rules=Rules(), is_tsumo=True, seat_wind=Wind.SOUTH))
        state = flow_state([_JUNK, _JUNK, _JUNK, _JUNK])
        state.players[0].melds = [
            Meld(MeldType.PON, tuple(parse_mpsz("555z")), called=Tile(TileKind.HAKU), source=CallSource.TOIMEN)
        ]
        state.liabilities = [
            Liability(beneficiary=1, payer=3, shape=Yaku.DAISUUSHI),  # a non-matching mark, skipped first
            Liability(beneficiary=0, payer=2, shape=Yaku.DAISANGEN),
        ]
        record = _WinRecord(seat=0, from_seat=None, tile=winning, result=result)
        deltas = [0, 0, 0, 0]
        _score_one_win(state, record, deltas, _find_liability(state, record))
        assert deltas[2] < 0  # the liable player pays
        assert deltas[1] == 0  # the others pay nothing
        assert deltas[3] == 0
        assert deltas[0] == -sum(deltas[i] for i in (1, 2, 3))

    def test_pao_ron_splits_the_base(self) -> None:
        hand = Hand(tuple(parse_mpsz("555z666z777z789s11p")))
        winning = parse_mpsz("7s")[0]
        result = score(hand, winning, WinContext(rules=Rules(), seat_wind=Wind.SOUTH))
        state = flow_state([_JUNK, _JUNK, _JUNK, _JUNK])
        state.liabilities = [Liability(beneficiary=0, payer=2, shape=Yaku.DAISANGEN)]
        record = _WinRecord(seat=0, from_seat=1, tile=winning, result=result)
        deltas = [0, 0, 0, 0]
        _score_one_win(state, record, deltas, _find_liability(state, record))
        assert deltas[1] < 0  # the discarder pays half
        assert deltas[2] < 0  # the liable pays half
        assert deltas[0] == 32000

    def test_pao_win_event_names_the_liable_seat(self) -> None:
        hand = Hand(tuple(parse_mpsz("555z666z777z789s11p")))
        winning = parse_mpsz("7s")[0]
        result = score(hand, winning, WinContext(rules=Rules(), seat_wind=Wind.SOUTH))
        state = flow_state([_JUNK, _JUNK, _JUNK, _JUNK])
        state.liabilities = [Liability(beneficiary=0, payer=2, shape=Yaku.DAISANGEN)]
        record = _WinRecord(seat=0, from_seat=1, tile=winning, result=result)
        rec = Recorder()
        _apply_wins(state, [record], rec)
        assert rec.of(Win)[0].liable_seat == 2

    def test_pao_ron_honba_follows_the_ruleset(self) -> None:
        hand = Hand(tuple(parse_mpsz("555z666z777z789s11p")))
        winning = parse_mpsz("7s")[0]

        def deltas_for(rules: Rules) -> list[int]:
            result = score(hand, winning, WinContext(rules=rules, seat_wind=Wind.SOUTH, honba=2))
            state = flow_state([_JUNK, _JUNK, _JUNK, _JUNK], rules=rules, honba=2)
            state.liabilities = [Liability(beneficiary=0, payer=2, shape=Yaku.DAISANGEN)]
            record = _WinRecord(seat=0, from_seat=1, tile=winning, result=result)
            deltas = [0, 0, 0, 0]
            _score_one_win(state, record, deltas, _find_liability(state, record))
            return deltas

        # Tenhou and M.League give the honba to the liable player; renmei to the discarder.
        assert deltas_for(Rules()) == [32600, -16000, -16600, 0]
        assert deltas_for(Rules(pao_honba_to_liable=False)) == [32600, -16600, -16000, 0]


def _dragon_pon(kind: TileKind) -> Meld:
    tile = Tile(kind)
    return Meld(MeldType.PON, (tile, tile, tile), called=tile, source=CallSource.TOIMEN)


class TestCoverageGaps:
    def test_added_kan_completes_unrobbed(self) -> None:
        chii = Meld(MeldType.CHII, tuple(parse_mpsz("123m")), called=Tile(TileKind.M1), source=CallSource.KAMICHA)
        pon = Meld(MeldType.PON, tuple(parse_mpsz("555s")), called=Tile(TileKind.S5), source=CallSource.TOIMEN)
        seq = sequence_with(i14=Tile(TileKind.EAST))
        state = flow_state(["5s456m789m", _JUNK, _JUNK, _JUNK], sequence=seq)
        state.players[0].melds = [chii, pon]  # the chii precedes the pon in _upgrade_pon's search

        def decide(seat: int, kind: DecisionKind, actions: list) -> object:
            if seat == 0 and kind is DecisionKind.SELF and any(isinstance(a, AddedKan) for a in actions):
                return next(a for a in actions if isinstance(a, AddedKan))
            return just_discard(seat, kind, actions)

        rec = Recorder()
        play_deal(state, decide, rec)
        assert any(meld.type is MeldType.SHOUMINKAN for meld in state.players[0].melds)
        assert state.kans == 1

    def test_kan_dora_off_reveals_nothing(self) -> None:
        seq = sequence_with(i14=Tile(TileKind.M1))
        rules = Rules(kan_dora=False)
        state = flow_state(["111m234p567p789p9s", _JUNK, _JUNK, _JUNK], sequence=seq, rules=rules)

        def decide(seat: int, kind: DecisionKind, actions: list) -> object:
            if seat == 0 and kind is DecisionKind.SELF and any(isinstance(a, ClosedKan) for a in actions):
                return next(a for a in actions if isinstance(a, ClosedKan))
            return just_discard(seat, kind, actions)

        rec = Recorder()
        play_deal(state, decide, rec)
        assert not rec.of(IndicatorReveal)

    def test_chii_with_kuikae_ban(self) -> None:
        seq = sequence_with(i14=Tile(TileKind.M3))
        rules = Rules(kuikae_ban=True)
        state = flow_state([_JUNK, "45m123p456p789p11z", _JUNK, _JUNK], sequence=seq, rules=rules)

        def decide(seat: int, kind: DecisionKind, actions: list) -> object:
            if seat == 0 and kind is DecisionKind.SELF and (three := discard_of(actions, Tile(TileKind.M3))):
                return three
            if seat == 1 and kind is DecisionKind.DISCARD_REACTION and any(isinstance(a, Chii) for a in actions):
                return next(a for a in actions if isinstance(a, Chii))
            return just_discard(seat, kind, actions)

        rec = Recorder()
        play_deal(state, decide, rec)
        assert any(call.meld_type is MeldType.CHII for call in rec.of(Call))

    def test_passing_a_robbable_ron_under_riichi_locks_furiten(self) -> None:
        pon = Meld(MeldType.PON, tuple(parse_mpsz("555s")), called=Tile(TileKind.S5), source=CallSource.TOIMEN)
        seq = sequence_with(i14=Tile(TileKind.EAST))
        state = flow_state(["5s123m456m789m", "234m345m678p234s5s", _JUNK, _JUNK], sequence=seq)
        state.players[0].melds = [pon]
        state.players[1].riichi = True

        def decide(seat: int, kind: DecisionKind, actions: list) -> object:
            if seat == 0 and kind is DecisionKind.SELF and any(isinstance(a, AddedKan) for a in actions):
                return next(a for a in actions if isinstance(a, AddedKan))
            if seat == 1 and kind is DecisionKind.ROBBED_KAN:
                return Pass()
            return just_discard(seat, kind, actions)

        rec = Recorder()
        play_deal(state, decide, rec)
        assert state.players[1].riichi_furiten

    def test_single_riichi_when_not_first_discard(self) -> None:
        seq = sequence_with(i14=Tile(TileKind.M1))
        state = flow_state(
            ["234m345m567p234s8s", _JUNK, _JUNK, _JUNK],
            sequence=seq,
            first_go_around=False,
        )
        state.players[0].discards = [DiscardMark(tile=Tile(TileKind.M9))]

        def decide(seat: int, kind: DecisionKind, actions: list) -> object:
            if seat == 0 and kind is DecisionKind.SELF and any(isinstance(a, Riichi) for a in actions):
                return next(a for a in actions if isinstance(a, Riichi))
            return just_discard(seat, kind, actions)

        rec = Recorder()
        play_deal(state, decide, rec)
        assert state.players[0].riichi
        assert not state.players[0].double_riichi

    def test_tenpai_declaration_can_decline(self) -> None:
        rules = Rules(tenpai_declaration=True)
        state = flow_state(["234m345m567p234s8s", _JUNK, _JUNK, _JUNK], rules=rules, drain=121)
        seq = list(state.wall.sequence)
        seq[135] = Tile(TileKind.M1)
        state.wall._sequence = tuple(seq)
        state.players[0].riichi = True

        def decide(seat: int, kind: DecisionKind, actions: list) -> object:
            if kind is DecisionKind.TENPAI:
                return DeclareTenpai(declare=False)
            return just_discard(seat, kind, actions)

        rec = Recorder()
        play_deal(state, decide, rec)
        assert 0 not in rec.of(Ryuukyoku)[0].counted_ready  # declined despite being ready

    def test_tenpai_declaration_can_accept(self) -> None:
        rules = Rules(tenpai_declaration=True)
        state = flow_state(["234m345m567p234s8s", _JUNK, _JUNK, _JUNK], rules=rules, drain=121)
        seq = list(state.wall.sequence)
        seq[135] = Tile(TileKind.M1)
        state.wall._sequence = tuple(seq)
        state.players[0].riichi = True

        rec = Recorder()
        play_deal(state, just_discard, rec)
        assert 0 in rec.of(Ryuukyoku)[0].counted_ready  # declared and ready

    def test_yakuless_tenpai_is_not_counted_ready(self) -> None:
        rules = Rules(dealer_repeat_on_tenpai=False, nagashi_mangan=False)
        state = flow_state(["123m456p789p123s9s", _JUNK, _JUNK, _JUNK], rules=rules, drain=121)
        seq = list(state.wall.sequence)
        seq[135] = Tile(TileKind.M1)
        state.wall._sequence = tuple(seq)

        rec = Recorder()
        outcome = play_deal(state, just_discard, rec)
        assert 0 not in rec.of(Ryuukyoku)[0].counted_ready  # a concealed yakuless tenpai fails the strict test
        assert not outcome.dealer_repeats

    def test_record_liability_shapes(self) -> None:
        state = flow_state([_JUNK, _JUNK, _JUNK, _JUNK])
        daisangen = [_dragon_pon(TileKind.HAKU), _dragon_pon(TileKind.HATSU), _dragon_pon(TileKind.CHUN)]
        state.players[0].melds = daisangen
        _record_liability(state, 0, 2, daisangen[2])
        assert state.liabilities[-1].shape is Yaku.DAISANGEN

        state.liabilities.clear()
        winds = [
            Meld(MeldType.PON, (Tile(w), Tile(w), Tile(w)), called=Tile(w), source=CallSource.TOIMEN)
            for w in (TileKind.EAST, TileKind.SOUTH, TileKind.WEST, TileKind.NORTH)
        ]
        state.players[1].melds = winds
        _record_liability(state, 1, 3, winds[3])
        assert state.liabilities[-1].shape is Yaku.DAISUUSHI

    def test_record_liability_suukantsu(self) -> None:
        rules = Rules(pao_suukantsu=True)
        state = flow_state([_JUNK, _JUNK, _JUNK, _JUNK], rules=rules)
        kans = [Meld(MeldType.ANKAN, (Tile(k),) * 4) for k in (TileKind.M1, TileKind.M2, TileKind.M3, TileKind.M4)]
        state.players[0].melds = kans
        _record_liability(state, 0, 1, kans[3])
        assert state.liabilities[-1].shape is Yaku.SUUKANTSU

    def test_find_liability_ignores_non_yakuman(self) -> None:
        hand = Hand(tuple(parse_mpsz("234m345m567p234s88s")))
        result = score(hand, parse_mpsz("2m")[0], WinContext(rules=Rules(), riichi=True, seat_wind=Wind.SOUTH))
        state = flow_state([_JUNK, _JUNK, _JUNK, _JUNK])
        state.liabilities = [Liability(beneficiary=0, payer=2, shape=Yaku.DAISANGEN)]
        record = _WinRecord(seat=0, from_seat=1, tile=parse_mpsz("2m")[0], result=result)
        assert _find_liability(state, record) is None
