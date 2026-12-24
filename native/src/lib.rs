//! Native kernels for jansou's analysis layer.
//!
//! The Python side imports this as `jansou_native` and falls back to the pure
//! implementation when the module is absent. Every error surfaces as a Python
//! `ValueError`, matching the pure kernel's messages where behaviour overlaps.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

mod outlook;
mod pricing;
mod shanten;

fn as_counts(counts: &[u8]) -> PyResult<[u8; shanten::NUM_KINDS]> {
    counts.try_into().map_err(|_| {
        PyValueError::new_err(format!(
            "counts must have {} entries, got {}",
            shanten::NUM_KINDS,
            counts.len()
        ))
    })
}

/// The table-driven shanten kernel, parsed from the shipped table payload.
///
/// Construct it with the decompressed bytes of `shanten_blocks.bin`. Counts
/// beyond four copies of a kind are refused with a `ValueError`; the caller
/// routes those to the pure path.
#[pyclass(frozen)]
struct ShantenKernel {
    kernel: shanten::Kernel,
}

#[pymethods]
impl ShantenKernel {
    #[new]
    fn new(payload: &[u8]) -> PyResult<Self> {
        shanten::Kernel::from_payload(payload)
            .map(|kernel| Self { kernel })
            .map_err(PyValueError::new_err)
    }

    /// The shanten of concealed counts given the meld count.
    fn shanten_counts(&self, counts: Vec<u8>, num_melds: i64) -> PyResult<i64> {
        self.kernel
            .shanten_counts(&as_counts(&counts)?, num_melds)
            .map_err(PyValueError::new_err)
    }

    /// The shanten after changing each kind's count by one tile, for every kind.
    fn probe_shantens(
        &self,
        counts: Vec<u8>,
        num_melds: i64,
        delta: i64,
    ) -> PyResult<Vec<Option<i8>>> {
        self.kernel
            .probe_shantens(&as_counts(&counts)?, num_melds, delta)
            .map_err(PyValueError::new_err)
    }
}

/// A valuation as the Python side packs it; see `OutlookSolver::priced_points_curve`.
type PackedPricing = (u32, u32, u32, u8, u8, Vec<u8>, Vec<u8>, Vec<(u8, u8, u8)>);

fn unpack(packed: PackedPricing, nuki_count: u32) -> PyResult<pricing::Pricing> {
    let (flags, double_wind_fu, player_count, round_wind, seat_wind, indicators, red_fives, melds) =
        packed;
    pricing::Pricing::new(
        flags,
        double_wind_fu,
        player_count,
        (round_wind, seat_wind),
        &indicators,
        &red_fives,
        &melds,
    )
    .and_then(|pricing| pricing.with_nuki(nuki_count))
    .map_err(PyValueError::new_err)
}

/// What a self-drawn completion pays: `counts` is the resting hand, `drawn` the kind that completes it.
///
/// The price `OutlookSolver.priced_points_curve` gives each winning completion,
/// exposed so that it can be checked against the Python pricing one hand at a time.
#[pyfunction]
#[pyo3(signature = (pricing, counts, drawn, nuki_count=0))]
fn completion_worth(
    pricing: PackedPricing,
    counts: Vec<u8>,
    drawn: u8,
    nuki_count: u32,
) -> PyResult<u32> {
    let counts = as_counts(&counts)?;
    if drawn as usize >= shanten::NUM_KINDS || counts[drawn as usize] >= 4 {
        return Err(PyValueError::new_err(format!(
            "kind {drawn} cannot be drawn into this hand"
        )));
    }
    Ok(unpack(pricing, nuki_count)?.worth(&counts, drawn))
}

/// The single-player outlook solver, a native port of `jansou.analysis.ev`.
///
/// Construct it with the decompressed bytes of `shanten_blocks.bin`. It keeps
/// its own graph and expansion caches, so one long-lived instance should serve
/// a process. `priced_points_curve` prices the winning completions itself. A
/// caller with its own pricing uses `pricing_entries`, which lists the
/// completions a graph can win with, and `points_curve`, which takes their
/// worths back in the same order.
#[pyclass]
struct OutlookSolver {
    solver: outlook::Solver,
}

#[pymethods]
impl OutlookSolver {
    /// Marks a solver whose `priced_points_curve` takes `nuki_count`; 0.1.1 has no such argument.
    #[classattr]
    const PRICES_NUKI: bool = true;

    #[new]
    fn new(payload: &[u8]) -> PyResult<Self> {
        outlook::Solver::from_payload(payload)
            .map(|solver| Self { solver })
            .map_err(PyValueError::new_err)
    }

    /// The ready and win curves for a resting hand, over zero to `max_draws`.
    #[pyo3(signature = (counts, num_melds, max_draws, visible, player_count=4, beam=None))]
    fn solve(
        &mut self,
        counts: Vec<u8>,
        num_melds: u8,
        max_draws: i64,
        visible: Vec<u8>,
        player_count: u8,
        beam: Option<u32>,
    ) -> PyResult<(Vec<f64>, Vec<f64>)> {
        self.solver
            .solve_curves(
                &as_counts(&counts)?,
                num_melds,
                max_draws,
                &as_counts(&visible)?,
                player_count,
                beam,
            )
            .map_err(PyValueError::new_err)
    }

    /// Every completion the hand's graph can win with, as `(counts, kind)` pairs.
    #[pyo3(signature = (counts, num_melds, depth, player_count=4, beam=None))]
    fn pricing_entries(
        &mut self,
        counts: Vec<u8>,
        num_melds: u8,
        depth: i64,
        player_count: u8,
        beam: Option<u32>,
    ) -> PyResult<Vec<(Vec<u8>, u8)>> {
        Ok(self
            .solver
            .pricing_entries(&as_counts(&counts)?, num_melds, depth, player_count, beam)
            .map_err(PyValueError::new_err)?
            .into_iter()
            .map(|(state, kind)| (state.to_vec(), kind))
            .collect())
    }

    /// The points curve, given each pricing entry's worth in entry order.
    #[pyo3(signature = (counts, num_melds, max_draws, visible, worths, player_count=4, beam=None))]
    #[allow(clippy::too_many_arguments)]
    fn points_curve(
        &mut self,
        counts: Vec<u8>,
        num_melds: u8,
        max_draws: i64,
        visible: Vec<u8>,
        worths: Vec<f64>,
        player_count: u8,
        beam: Option<u32>,
    ) -> PyResult<Vec<f64>> {
        self.solver
            .points_curve(
                &as_counts(&counts)?,
                num_melds,
                max_draws,
                &as_counts(&visible)?,
                player_count,
                beam,
                &worths,
            )
            .map_err(PyValueError::new_err)
    }

    /// The points curve, with every winning completion priced natively.
    ///
    /// `pricing` packs the valuation: the rule flags, the double-wind pair fu,
    /// the rules' player count, the round and seat winds, the dora indicator
    /// kinds, the red fives per kind (or none), and each meld as its code,
    /// lowest kind and red count. `nuki_count` is the number of Norths the
    /// seat has set aside.
    #[pyo3(signature = (counts, num_melds, max_draws, visible, pricing, player_count=4, beam=None, nuki_count=0))]
    #[allow(clippy::too_many_arguments)]
    fn priced_points_curve(
        &mut self,
        counts: Vec<u8>,
        num_melds: u8,
        max_draws: i64,
        visible: Vec<u8>,
        pricing: PackedPricing,
        player_count: u8,
        beam: Option<u32>,
        nuki_count: u32,
    ) -> PyResult<Vec<f64>> {
        let pricing = unpack(pricing, nuki_count)?;
        self.solver
            .priced_points_curve(
                &as_counts(&counts)?,
                num_melds,
                max_draws,
                &as_counts(&visible)?,
                player_count,
                beam,
                &pricing,
            )
            .map_err(PyValueError::new_err)
    }
}

#[pymodule]
fn jansou_native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<ShantenKernel>()?;
    module.add_class::<OutlookSolver>()?;
    module.add_function(wrap_pyfunction!(completion_worth, module)?)?;
    Ok(())
}
