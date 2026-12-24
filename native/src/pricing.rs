//! The worth of a winning completion, for the outlook's points curve.
//!
//! A native port of the pricing in `jansou.analysis.ev` (`_value`), which
//! stays the reference. That pricing scores a self-drawn win with no riichi
//! and no situational yaku, and keeps only the payment total. The total
//! depends on the base points alone, so this port computes the largest base
//! over every reading that carries a yaku, and no yaku names or fu breakdown.
//!
//! The readings, the fu, the yaku and the limits mirror
//! `jansou.analysis.decompose` and `jansou.scoring`. Every value is an
//! integer, so the result equals the Python pricing exactly.

use crate::shanten::NUM_KINDS;

const SUITED_KINDS: usize = 27;
const EAST: u8 = 27;
const NORTH: u8 = 30;
const HAKU: u8 = 31;
const SET_SIZE: u32 = 3;
const PAIR_SIZE: u8 = 2;
const MAX_MELDS: usize = 4;
const MAX_NUKI: u32 = 4;
const COMPLETE_SIZE: u32 = 14;
const MANGAN_BASE: u32 = 2000;
const YAKUMAN_BASE: u32 = 8000;
const KIRIAGE_RAW: u32 = 1920;
const CHIITOI_FU: u32 = 25;
/// The kinds a green hand may hold: 2s 3s 4s 6s 8s and the green dragon.
const GREEN_KINDS: [u8; 6] = [19, 20, 21, 23, 25, 32];

type Counts = [u8; NUM_KINDS];

#[derive(Clone, Copy, PartialEq, Eq)]
enum SetType {
    Run,
    Triplet,
    Quad,
}

/// One set of a reading: `kind` is the low tile of a run, else the repeated tile.
#[derive(Clone, Copy)]
struct Set {
    kind: u8,
    set_type: SetType,
    concealed: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Wait {
    Ryanmen,
    Kanchan,
    Penchan,
    Shanpon,
    Tanki,
}

/// The table a completion is priced against: the rules that move a self-drawn
/// win's value, the winds, the dora, and the called sets.
pub struct Pricing {
    player_count: u32,
    kuitan: bool,
    double_yakuman: bool,
    multiple_yakuman: bool,
    kazoe_yakuman: bool,
    kiriage_mangan: bool,
    aka_dora: bool,
    nuki_dora: bool,
    double_wind_fu: u32,
    round_wind: u8,
    seat_wind: u8,
    dora: Vec<u8>,
    /// The dora han of the Norths set aside, which are outside the hand's tiles.
    nuki_han: u32,
    red_fives: Counts,
    melds: Vec<Set>,
    meld_counts: Counts,
    meld_reds: u32,
    menzen: bool,
}

/// The flag bits of `Pricing::new`, in the order the Python side packs them.
pub const FLAG_KUITAN: u32 = 1;
pub const FLAG_DOUBLE_YAKUMAN: u32 = 1 << 1;
pub const FLAG_MULTIPLE_YAKUMAN: u32 = 1 << 2;
pub const FLAG_KAZOE_YAKUMAN: u32 = 1 << 3;
pub const FLAG_KIRIAGE_MANGAN: u32 = 1 << 4;
pub const FLAG_AKA_DORA: u32 = 1 << 5;
pub const FLAG_NUKI_DORA: u32 = 1 << 6;

/// The meld codes of `Pricing::new`: a chii, a pon, an open or added kan, a closed kan.
const MELD_CHII: u8 = 0;
const MELD_PON: u8 = 1;
const MELD_OPEN_KAN: u8 = 2;
const MELD_CLOSED_KAN: u8 = 3;

fn is_honor(kind: u8) -> bool {
    kind >= EAST
}

fn is_wind(kind: u8) -> bool {
    (EAST..HAKU).contains(&kind)
}

fn is_dragon(kind: u8) -> bool {
    kind >= HAKU
}

fn is_terminal(kind: u8) -> bool {
    !is_honor(kind) && matches!(kind % 9, 0 | 8)
}

fn is_yaochuu(kind: u8) -> bool {
    is_honor(kind) || is_terminal(kind)
}

/// The kind a dora indicator designates; sanma contracts the manzu cycle to 1m and 9m.
fn successor(kind: u8, sanma: bool) -> u8 {
    if is_wind(kind) {
        return EAST + (kind - EAST + 1) % 4;
    }
    if is_dragon(kind) {
        return HAKU + (kind - HAKU + 1) % 3;
    }
    if sanma && kind == 0 {
        return 8;
    }
    if sanma && kind == 8 {
        return 0;
    }
    let base = kind / 9 * 9;
    base + (kind - base + 1) % 9
}

fn ceil_hundred(value: u32) -> u32 {
    value.div_ceil(100) * 100
}

impl Pricing {
    /// The pricing for one table.
    ///
    /// `winds` are the round and seat winds, zero for East. `indicators` are
    /// the kinds of the dora indicators turned so far. `red_fives` holds the
    /// red copies marked per kind, or is empty for none. Each meld is its
    /// code, its lowest kind, and how many of its tiles are red.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        flags: u32,
        double_wind_fu: u32,
        player_count: u32,
        winds: (u8, u8),
        indicators: &[u8],
        red_fives: &[u8],
        melds: &[(u8, u8, u8)],
    ) -> Result<Pricing, String> {
        if player_count != 3 && player_count != 4 {
            return Err(format!("player count must be 3 or 4, got {player_count}"));
        }
        if winds.0 > 3 || winds.1 > 3 {
            return Err("a wind must be 0 to 3".into());
        }
        if melds.len() > MAX_MELDS {
            return Err(format!(
                "a hand has at most {MAX_MELDS} melds, got {}",
                melds.len()
            ));
        }
        let mut dora = Vec::with_capacity(indicators.len());
        for &kind in indicators {
            if kind as usize >= NUM_KINDS {
                return Err(format!(
                    "a dora indicator must be a kind below {NUM_KINDS}, got {kind}"
                ));
            }
            dora.push(successor(kind, player_count == 3));
        }
        let mut marked = [0u8; NUM_KINDS];
        if !red_fives.is_empty() {
            if red_fives.len() != NUM_KINDS {
                return Err(format!(
                    "red fives must be a count per kind, got {}",
                    red_fives.len()
                ));
            }
            marked.copy_from_slice(red_fives);
        }
        let mut sets = Vec::with_capacity(melds.len());
        let mut meld_counts = [0u8; NUM_KINDS];
        let mut meld_reds = 0u32;
        let mut menzen = true;
        for &(code, kind, reds) in melds {
            if kind as usize >= NUM_KINDS {
                return Err(format!("a meld kind must be below {NUM_KINDS}, got {kind}"));
            }
            let slot = kind as usize;
            let (set_type, concealed) = match code {
                MELD_CHII => (SetType::Run, false),
                MELD_PON => (SetType::Triplet, false),
                MELD_OPEN_KAN => (SetType::Quad, false),
                MELD_CLOSED_KAN => (SetType::Quad, true),
                _ => return Err(format!("unknown meld code {code}")),
            };
            match set_type {
                SetType::Run => {
                    if slot >= SUITED_KINDS || slot % 9 > 6 {
                        return Err(format!("no run starts at kind {kind}"));
                    }
                    for offset in 0..3 {
                        meld_counts[slot + offset] += 1;
                    }
                }
                SetType::Triplet => meld_counts[slot] += 3,
                SetType::Quad => meld_counts[slot] += 4,
            }
            menzen &= concealed;
            meld_reds += reds as u32;
            sets.push(Set {
                kind,
                set_type,
                concealed,
            });
        }
        Ok(Pricing {
            player_count,
            kuitan: flags & FLAG_KUITAN != 0,
            double_yakuman: flags & FLAG_DOUBLE_YAKUMAN != 0,
            multiple_yakuman: flags & FLAG_MULTIPLE_YAKUMAN != 0,
            kazoe_yakuman: flags & FLAG_KAZOE_YAKUMAN != 0,
            kiriage_mangan: flags & FLAG_KIRIAGE_MANGAN != 0,
            aka_dora: flags & FLAG_AKA_DORA != 0,
            nuki_dora: flags & FLAG_NUKI_DORA != 0,
            double_wind_fu,
            round_wind: EAST + winds.0,
            seat_wind: EAST + winds.1,
            dora,
            nuki_han: 0,
            red_fives: marked,
            melds: sets,
            meld_counts,
            meld_reds,
            menzen,
        })
    }

    /// The same table with `count` Norths set aside.
    ///
    /// Each is a dora under the nuki-dora rule, and one more for every
    /// indicator that designates the North.
    pub fn with_nuki(mut self, count: u32) -> Result<Pricing, String> {
        if count > MAX_NUKI {
            return Err(format!(
                "at most {MAX_NUKI} norths can be set aside, got {count}"
            ));
        }
        let designated = self.dora.iter().filter(|&&kind| kind == NORTH).count() as u32;
        self.nuki_han = count * (designated + self.nuki_dora as u32);
        Ok(self)
    }

    /// What the completion pays its winner, or zero when no reading carries a yaku.
    ///
    /// `state` is the resting hand and `drawn` the kind that completes it.
    pub fn worth(&self, state: &Counts, drawn: u8) -> u32 {
        let mut counts = *state;
        counts[drawn as usize] += 1;
        let hand = Whole::new(self, state, &counts, drawn);
        let mut best = 0u32;
        let need_sets = MAX_MELDS - self.melds.len();
        let concealed: u32 = counts.iter().map(|&copies| copies as u32).sum();
        if concealed == need_sets as u32 * SET_SIZE + PAIR_SIZE as u32 {
            let mut sets = [Set {
                kind: 0,
                set_type: SetType::Run,
                concealed: false,
            }; MAX_MELDS];
            sets[..self.melds.len()].copy_from_slice(&self.melds);
            for pair in 0..NUM_KINDS {
                if counts[pair] < PAIR_SIZE {
                    continue;
                }
                counts[pair] -= PAIR_SIZE;
                self.partitions(
                    &hand,
                    &mut counts,
                    &mut sets,
                    self.melds.len(),
                    pair as u8,
                    drawn,
                    &mut best,
                );
                counts[pair] += PAIR_SIZE;
            }
        }
        if self.melds.is_empty() && concealed == COMPLETE_SIZE {
            if is_chiitoi(&counts) {
                best = best.max(self.chiitoi_base(&hand));
            }
            if is_kokushi(&counts) {
                let thirteen = counts[drawn as usize] == PAIR_SIZE;
                let kokushi = if thirteen && self.double_yakuman {
                    2
                } else {
                    1
                };
                best = best.max(self.yakuman_base(&[hand.yakuman, kokushi]));
            }
        }
        self.payment(best)
    }

    /// Every way to fill the open set slots from the counts, each priced at its leaf.
    #[allow(clippy::too_many_arguments)]
    fn partitions(
        &self,
        hand: &Whole,
        counts: &mut Counts,
        sets: &mut [Set; MAX_MELDS],
        filled: usize,
        pair: u8,
        drawn: u8,
        best: &mut u32,
    ) {
        let Some(low) = counts.iter().position(|&copies| copies > 0) else {
            if filled == MAX_MELDS {
                self.readings(hand, sets, pair, drawn, best);
            }
            return;
        };
        if filled == MAX_MELDS {
            return;
        }
        if counts[low] >= 3 {
            counts[low] -= 3;
            sets[filled] = Set {
                kind: low as u8,
                set_type: SetType::Triplet,
                concealed: true,
            };
            self.partitions(hand, counts, sets, filled + 1, pair, drawn, best);
            counts[low] += 3;
        }
        if low < SUITED_KINDS && low % 9 <= 6 && counts[low + 1] > 0 && counts[low + 2] > 0 {
            for offset in 0..3 {
                counts[low + offset] -= 1;
            }
            sets[filled] = Set {
                kind: low as u8,
                set_type: SetType::Run,
                concealed: true,
            };
            self.partitions(hand, counts, sets, filled + 1, pair, drawn, best);
            for offset in 0..3 {
                counts[low + offset] += 1;
            }
        }
    }

    /// One reading per concealed block the drawn tile can complete.
    fn readings(&self, hand: &Whole, sets: &[Set; MAX_MELDS], pair: u8, drawn: u8, best: &mut u32) {
        for set in &sets[self.melds.len()..] {
            let wait = match set.set_type {
                SetType::Triplet if set.kind == drawn => Wait::Shanpon,
                SetType::Run if (set.kind..set.kind + 3).contains(&drawn) => {
                    run_wait(set.kind, drawn)
                }
                _ => continue,
            };
            *best = (*best).max(self.standard_base(hand, sets, pair, wait));
        }
        if pair == drawn {
            *best = (*best).max(self.standard_base(hand, sets, pair, Wait::Tanki));
        }
    }

    /// The base of a four-sets-and-a-pair reading, or zero when it carries no yaku.
    fn standard_base(&self, hand: &Whole, sets: &[Set; MAX_MELDS], pair: u8, wait: Wait) -> u32 {
        let is_triplet = |set: &&Set| set.set_type != SetType::Run;
        let triplets = sets.iter().filter(is_triplet).count();
        let runs = MAX_MELDS - triplets;
        let quads = sets
            .iter()
            .filter(|set| set.set_type == SetType::Quad)
            .count();
        let winds = sets
            .iter()
            .filter(is_triplet)
            .filter(|set| is_wind(set.kind))
            .count();
        let dragons = sets
            .iter()
            .filter(is_triplet)
            .filter(|set| is_dragon(set.kind))
            .count();
        let concealed = sets
            .iter()
            .filter(is_triplet)
            .filter(|set| set.concealed)
            .count();

        let mut yakuman = [0u32; 6];
        yakuman[0] = hand.yakuman;
        if dragons == 3 {
            yakuman[1] = 1;
        }
        if winds == 4 {
            yakuman[2] = if self.double_yakuman { 2 } else { 1 };
        } else if winds == 3 && is_wind(pair) {
            yakuman[2] = 1;
        }
        if quads == 4 {
            yakuman[3] = 1;
        }
        if concealed == 4 && self.menzen {
            yakuman[4] = if wait == Wait::Tanki && self.double_yakuman {
                2
            } else {
                1
            };
        }
        yakuman[5] = hand.chuuren;
        let limit = self.yakuman_base(&yakuman);
        if limit > 0 {
            return limit;
        }

        let pair_fu = self.pair_fu(pair);
        let pinfu = self.menzen && wait == Wait::Ryanmen && runs == MAX_MELDS && pair_fu == 0;
        let open_or_closed = |closed: u32| if self.menzen { closed } else { closed - 1 };
        let mut han = hand.han;
        if pinfu {
            han += 1;
        }
        if runs == 0 {
            han += 2;
        }
        if self.menzen {
            han += peikou_han(sets);
        }
        for set in sets.iter().filter(is_triplet) {
            han += is_dragon(set.kind) as u32
                + (set.kind == self.round_wind) as u32
                + (set.kind == self.seat_wind) as u32;
        }
        if sanshoku(sets, SetType::Run) {
            han += open_or_closed(2);
        }
        if ittsu(sets) {
            han += open_or_closed(2);
        }
        let outside = sets.iter().all(|set| match set.set_type {
            SetType::Run => matches!(set.kind % 9, 0 | 6),
            _ => is_yaochuu(set.kind),
        });
        if runs > 0 && outside && is_yaochuu(pair) {
            han += open_or_closed(if hand.any_honor { 2 } else { 3 });
        }
        if concealed == 3 {
            han += 2;
        }
        if sanshoku(sets, SetType::Triplet) {
            han += 2;
        }
        if quads == 3 {
            han += 2;
        }
        if dragons == 2 && is_dragon(pair) {
            han += 2;
        }
        if han == 0 {
            return 0;
        }

        let fu = if pinfu {
            20
        } else {
            let mut raw = 20 + 2 + pair_fu;
            for set in sets.iter().filter(is_triplet) {
                let mut value = if set.set_type == SetType::Quad { 8 } else { 2 };
                if is_yaochuu(set.kind) {
                    value *= 2;
                }
                if set.concealed {
                    value *= 2;
                }
                raw += value;
            }
            if matches!(wait, Wait::Kanchan | Wait::Penchan | Wait::Tanki) {
                raw += 2;
            }
            raw.div_ceil(10).max(3) * 10
        };
        self.base_points(han + hand.dora, fu)
    }

    /// The base of the seven-pairs reading; the hand is concealed, so it always carries a yaku.
    fn chiitoi_base(&self, hand: &Whole) -> u32 {
        let limit = self.yakuman_base(&[hand.yakuman]);
        if limit > 0 {
            return limit;
        }
        self.base_points(hand.han + 2 + hand.dora, CHIITOI_FU)
    }

    /// The base of the yakuman found, each given as its multiple, or zero for none.
    fn yakuman_base(&self, multiples: &[u32]) -> u32 {
        let total: u32 = if self.multiple_yakuman {
            multiples.iter().sum()
        } else {
            multiples.iter().copied().max().unwrap_or(0)
        };
        YAKUMAN_BASE * total
    }

    /// The fu a pair of this kind adds: a dragon, or a wind of the round or seat.
    fn pair_fu(&self, pair: u8) -> u32 {
        if is_dragon(pair) {
            return 2;
        }
        match (pair == self.round_wind, pair == self.seat_wind) {
            (true, true) => self.double_wind_fu,
            (false, false) => 0,
            _ => 2,
        }
    }

    /// The base points of an ordinary hand of the given han and fu.
    fn base_points(&self, han: u32, fu: u32) -> u32 {
        match han {
            0..=4 => {
                let raw = fu << (han + 2);
                if raw >= MANGAN_BASE || (self.kiriage_mangan && raw == KIRIAGE_RAW) {
                    MANGAN_BASE
                } else {
                    raw
                }
            }
            5 => MANGAN_BASE,
            6..=7 => 3000,
            8..=10 => 4000,
            11..=12 => 6000,
            _ if self.kazoe_yakuman => YAKUMAN_BASE,
            _ => 6000,
        }
    }

    /// The total a self-drawn win of this base collects from the other seats.
    fn payment(&self, base: u32) -> u32 {
        if self.seat_wind == EAST {
            ceil_hundred(2 * base) * (self.player_count - 1)
        } else {
            ceil_hundred(2 * base) + ceil_hundred(base) * (self.player_count - 2)
        }
    }
}

/// What every reading of one completion shares: the yaku, yakuman and dora of the tiles alone.
struct Whole {
    /// The han of the yaku that need no reading: the self-draw and the suit and terminal yaku.
    han: u32,
    dora: u32,
    /// The combined multiple of the all-honors, all-terminals and all-green yakuman.
    yakuman: u32,
    /// The nine-gates multiple, which only a standard reading may claim.
    chuuren: u32,
    any_honor: bool,
}

impl Whole {
    fn new(pricing: &Pricing, state: &Counts, concealed: &Counts, drawn: u8) -> Whole {
        let mut all = *concealed;
        for (total, &melded) in all.iter_mut().zip(&pricing.meld_counts) {
            *total += melded;
        }
        let held = |kind: usize| all[kind] > 0;
        let every =
            |test: fn(u8) -> bool| (0..NUM_KINDS).all(|kind| !held(kind) || test(kind as u8));
        let any_honor = (EAST as usize..NUM_KINDS).any(held);
        let all_yaochuu = every(is_yaochuu);
        let suits = (0..3)
            .filter(|suit| (suit * 9..suit * 9 + 9).any(held))
            .count();

        let mut han = 0;
        if pricing.menzen {
            han += 1;
        }
        if every(|kind| !is_yaochuu(kind)) && (pricing.menzen || pricing.kuitan) {
            han += 1;
        }
        if suits == 1 {
            let closed = if any_honor { 3 } else { 6 };
            han += if pricing.menzen { closed } else { closed - 1 };
        }
        if all_yaochuu {
            han += 2;
        }

        let mut yakuman = [0u32; 3];
        yakuman[0] = every(is_honor) as u32;
        yakuman[1] = every(is_terminal) as u32;
        yakuman[2] = every(|kind| GREEN_KINDS.contains(&kind)) as u32;
        let yakuman = if pricing.multiple_yakuman {
            yakuman.iter().sum()
        } else {
            yakuman.iter().copied().max().unwrap_or(0)
        };

        let mut dora: u32 = pricing
            .dora
            .iter()
            .map(|&kind| all[kind as usize] as u32)
            .sum::<u32>()
            + pricing.nuki_han;
        if pricing.aka_dora {
            dora += pricing.meld_reds;
            for (kind, &marked) in pricing.red_fives.iter().enumerate() {
                dora += marked.min(state[kind]) as u32;
            }
        }
        Whole {
            han,
            dora,
            yakuman,
            chuuren: chuuren(pricing, &all, drawn, any_honor, suits),
            any_honor,
        }
    }
}

/// The nine-gates multiple: 1112345678999 of one suit plus any tile of it, on a hand with no meld.
fn chuuren(pricing: &Pricing, all: &Counts, drawn: u8, any_honor: bool, suits: usize) -> u32 {
    if !pricing.melds.is_empty() || any_honor || suits != 1 {
        return 0;
    }
    let base = (drawn / 9 * 9) as usize;
    let mut ranks = [0u8; 9];
    ranks.copy_from_slice(&all[base..base + 9]);
    if ranks[0] < 3 || ranks[8] < 3 || ranks[1..8].contains(&0) {
        return 0;
    }
    ranks[(drawn % 9) as usize] -= 1;
    let pure = ranks[0] == 3 && ranks[8] == 3 && ranks[1..8].iter().all(|&copies| copies == 1);
    if pure && pricing.double_yakuman {
        2
    } else {
        1
    }
}

fn is_chiitoi(counts: &Counts) -> bool {
    counts
        .iter()
        .all(|&copies| copies == 0 || copies == PAIR_SIZE)
        && counts.iter().filter(|&&copies| copies == PAIR_SIZE).count() == 7
}

fn is_kokushi(counts: &Counts) -> bool {
    let mut total = 0u32;
    for (kind, &copies) in counts.iter().enumerate() {
        if is_yaochuu(kind as u8) {
            if copies == 0 {
                return false;
            }
            total += copies as u32;
        } else if copies > 0 {
            return false;
        }
    }
    total == COMPLETE_SIZE
}

/// The wait when the drawn tile completes the run that starts at `low`.
fn run_wait(low: u8, drawn: u8) -> Wait {
    let rank = low % 9;
    if drawn == low + 1 {
        Wait::Kanchan
    } else if (drawn == low + 2 && rank == 0) || (drawn == low && rank == 6) {
        Wait::Penchan
    } else {
        Wait::Ryanmen
    }
}

/// The han of identical runs: one pair of them, or two.
fn peikou_han(sets: &[Set; MAX_MELDS]) -> u32 {
    let mut pairs = 0;
    for (index, set) in sets.iter().enumerate() {
        if set.set_type != SetType::Run || sets[..index].iter().any(|seen| same_run(seen, set)) {
            continue;
        }
        pairs += sets.iter().filter(|other| same_run(other, set)).count() / 2;
    }
    match pairs {
        0 => 0,
        1 => 1,
        _ => 3,
    }
}

fn same_run(left: &Set, right: &Set) -> bool {
    left.set_type == SetType::Run && right.set_type == SetType::Run && left.kind == right.kind
}

/// Whether one rank's run, or one rank's triplet, appears in all three suits.
fn sanshoku(sets: &[Set; MAX_MELDS], wanted: SetType) -> bool {
    let mut suits_by_rank = [0u8; 9];
    for set in sets {
        let matches = match wanted {
            SetType::Run => set.set_type == SetType::Run,
            _ => set.set_type != SetType::Run && !is_honor(set.kind),
        };
        if matches {
            suits_by_rank[(set.kind % 9) as usize] |= 1 << (set.kind / 9);
        }
    }
    suits_by_rank.contains(&0b111)
}

/// Whether one suit holds the runs that start at one, four and seven.
fn ittsu(sets: &[Set; MAX_MELDS]) -> bool {
    let mut starts_by_suit = [0u16; 3];
    for set in sets {
        if set.set_type == SetType::Run {
            starts_by_suit[(set.kind / 9) as usize] |= 1 << (set.kind % 9);
        }
    }
    starts_by_suit
        .iter()
        .any(|&starts| starts & 0b100_1001 == 0b100_1001)
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL_RULES: u32 = FLAG_KUITAN
        | FLAG_DOUBLE_YAKUMAN
        | FLAG_MULTIPLE_YAKUMAN
        | FLAG_KAZOE_YAKUMAN
        | FLAG_AKA_DORA;

    fn pricing(seat_wind: u8, indicators: &[u8], melds: &[(u8, u8, u8)]) -> Pricing {
        Pricing::new(ALL_RULES, 4, 4, (0, seat_wind), indicators, &[], melds).unwrap()
    }

    fn state(kinds: &[u8]) -> Counts {
        let mut counts = [0u8; NUM_KINDS];
        for &kind in kinds {
            counts[kind as usize] += 1;
        }
        counts
    }

    #[test]
    fn successor_wraps_within_each_cycle() {
        assert_eq!(successor(8, false), 0);
        assert_eq!(successor(17, false), 9);
        assert_eq!(successor(30, false), 27);
        assert_eq!(successor(33, false), 31);
        assert_eq!(successor(0, false), 1);
        assert_eq!(successor(0, true), 8);
        assert_eq!(successor(8, true), 0);
    }

    #[test]
    fn run_waits_follow_the_drawn_end() {
        assert_eq!(run_wait(0, 1), Wait::Kanchan);
        assert_eq!(run_wait(0, 2), Wait::Penchan);
        assert_eq!(run_wait(0, 0), Wait::Ryanmen);
        assert_eq!(run_wait(6, 6), Wait::Penchan);
        assert_eq!(run_wait(6, 8), Wait::Ryanmen);
        assert_eq!(run_wait(3, 3), Wait::Ryanmen);
    }

    #[test]
    fn pinfu_tsumo_pays_by_seat() {
        // 123m 456p 678s 34m 99p, drawing 2m: 20 fu, 2 han.
        let hand = state(&[0, 1, 2, 2, 3, 12, 13, 14, 23, 24, 25, 17, 17]);
        assert_eq!(pricing(0, &[], &[]).worth(&hand, 1), 2100);
        assert_eq!(pricing(1, &[], &[]).worth(&hand, 1), 1500);
        // The 8p indicator makes the pair of 9p two dora: 20 fu, 4 han.
        assert_eq!(pricing(1, &[16], &[]).worth(&hand, 1), 1300 * 2 + 2600);
    }

    #[test]
    fn an_open_hand_without_a_yaku_is_worth_nothing() {
        // 123m 456p 34s 99p beside an open 111z pon, on the south seat: the pon is no yakuhai.
        let hand = state(&[0, 1, 2, 12, 13, 14, 20, 21, 17, 17]);
        assert_eq!(pricing(1, &[], &[(MELD_PON, 30, 0)]).worth(&hand, 19), 0);
        // The same hand with a pon of the white dragon holds a yaku: 30 fu, 1 han.
        assert_eq!(
            pricing(1, &[], &[(MELD_PON, 31, 0)]).worth(&hand, 19),
            300 * 2 + 500
        );
    }

    #[test]
    fn norths_set_aside_are_dora() {
        // 123p 456p 678s 34p 99s, drawing 2p on the south seat: 20 fu, 2 han before the Norths.
        let hand = state(&[9, 10, 11, 12, 13, 14, 23, 24, 25, 11, 12, 26, 26]);
        let table = |flags, indicators: &[u8], count| {
            Pricing::new(flags, 4, 3, (0, 1), indicators, &[], &[])
                .unwrap()
                .with_nuki(count)
                .unwrap()
                .worth(&hand, 10)
        };
        assert_eq!(table(FLAG_NUKI_DORA, &[], 0), 400 + 700);
        assert_eq!(table(FLAG_NUKI_DORA, &[], 1), 700 + 1300);
        assert_eq!(table(FLAG_NUKI_DORA, &[], 2), 1300 + 2600);
        // The West indicator designates the North, with the nuki-dora rule or without it.
        assert_eq!(table(FLAG_NUKI_DORA, &[29], 1), 1300 + 2600);
        assert_eq!(table(0, &[29], 1), 700 + 1300);
        assert_eq!(table(0, &[], 2), 400 + 700);
    }

    #[test]
    fn a_north_set_aside_is_no_yaku() {
        // The open hand without a yaku of the test above, in the three-player game.
        let hand = state(&[9, 10, 11, 12, 13, 14, 20, 21, 17, 17]);
        let table =
            Pricing::new(FLAG_NUKI_DORA, 4, 3, (0, 1), &[], &[], &[(MELD_PON, 29, 0)]).unwrap();
        assert_eq!(table.with_nuki(3).unwrap().worth(&hand, 19), 0);
    }

    #[test]
    fn an_incomplete_hand_is_worth_nothing() {
        let hand = state(&[0, 1, 2, 12, 13, 14, 20, 21, 17, 17, 27, 28, 29]);
        assert_eq!(pricing(0, &[], &[]).worth(&hand, 19), 0);
    }

    #[test]
    fn special_shapes_are_read() {
        // Seven pairs of simples: tsumo, chiitoi and tanyao at 25 fu.
        let pairs = state(&[1, 1, 3, 3, 5, 5, 10, 10, 12, 12, 20, 20, 22]);
        assert_eq!(pricing(0, &[], &[]).worth(&pairs, 22), 3200 * 3);
        // Thirteen orphans on a thirteen-sided wait is a double yakuman here.
        let orphans = state(&[0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33]);
        assert_eq!(pricing(0, &[], &[]).worth(&orphans, 27), 32000 * 3);
        let single = state(&[0, 0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32]);
        assert_eq!(pricing(0, &[], &[]).worth(&single, 33), 16000 * 3);
    }

    #[test]
    fn malformed_tables_are_rejected() {
        assert!(Pricing::new(0, 4, 5, (0, 0), &[], &[], &[]).is_err());
        assert!(Pricing::new(0, 4, 4, (4, 0), &[], &[], &[]).is_err());
        assert!(Pricing::new(0, 4, 4, (0, 0), &[34], &[], &[]).is_err());
        assert!(Pricing::new(0, 4, 4, (0, 0), &[], &[0; 33], &[]).is_err());
        assert!(Pricing::new(0, 4, 4, (0, 0), &[], &[], &[(MELD_CHII, 7, 0)]).is_err());
        assert!(Pricing::new(0, 4, 4, (0, 0), &[], &[], &[(9, 0, 0)]).is_err());
        assert!(Pricing::new(0, 4, 4, (0, 0), &[], &[], &[(MELD_PON, 0, 0); 5]).is_err());
        assert!(pricing(0, &[], &[]).with_nuki(5).is_err());
    }
}
