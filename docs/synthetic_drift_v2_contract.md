# Synthetic drift v2 (Step 18, Stage 1): implementation contract

Agreed with the user on 2026-12-17. Sources: one-pager `docs/ideas/local-global-drift-across-sessions.md` and log
`research_logs/2026-12-10_bilevel-synthetic-drift-...md` (both in the **main checkout's** `.research_assistant/`, not this
worktree). This file is the single interface between the generator (Agent A) and the harness (Agent B).

## 1. Design (decided)

- **Patient** = one G5 base map (v1 `draw_g5`, seeded `("drift_synthetic_map", d)`, so base maps equal v1's draws).
- **Series** = `n_sessions = 17` sessions of `session_length = 960` stimulations (16 past + 1 target, the last).
- **Clock** `t` in hours: `t = s * session_spacing_hours + j * session_duration_hours / session_length`, spacing 24 h,
  duration 1 h. Session start is deterministic (no daily cycle in Stage 1).
- **Noise**: v1 `NoiseModel` (A3 fit), unchanged. `truth = noise.mean(signal)`.
- **Delivery**: v1 `delivery_order`, protocol `shuffle` (one order per session, seeded per session).
- **8 conditions** (no drift + 7 operations). Global ops = the same log2 gain on every electrode (all territories).

| Condition | type | speed | Definition |
|---|---|---|---|
| `null` | null | – | base map in every session |
| `swap_fast` | swap | fast | each session, with prob. `event_probability` (0.5), an event: k territories' gains cross along a logistic in `j` (centre ~ U(`cross_range` = [192, 768]), 10–90 % span `width` = 128); reset at the next session start |
| `swap_slow` | swap | slow | one event per patient: logistic in clock time, centre (in sessions) ~ U(`centre_session_range` = [2, 15]), span `width_sessions` = 3 |
| `migration_fast` | local_migration | fast | as `swap_fast` but peaks of the k territories migrate (below) |
| `migration_slow` | local_migration | slow | as `swap_slow` but migration |
| `fatigue` | fatigue | fast | every session: log2 gain(j) = −`depth_log2`·(1 − exp(−j/`tau_stimulations`)), 0.5 and 320; full recovery |
| `trend` | trend | slow | log2 gain linear in clock time, `total_log2` = −0.75 between t of the first and last stimulation of the series |
| `baseline` | baseline | per session | log2 gain b_s ~ N(0, `sd_log2`²), sd 0.25, constant within session s, every session |

**k (local share):** `k = max(min_territories, round(share * n_nonsilent))`, `share = 1/3`, `min_territories = 2`,
chosen uniformly among non-silent territories that hold an electrode. Same rule for fast and slow (user).

**Swap with k territories:** a random cyclic permutation π of the k chosen territories (k = 2 is a swap). Territory i's
log2 offset goes `0 → log2(mass[π(i)] / mass[i])` along the logistic (k = 2 reproduces v1's crossing: masses equal at
the centre). `mass` = v1 `territory_mass`.

**Local migration (new; borders fixed):** a peak belongs to the territory holding its centre at baseline. Each chosen
territory draws `r ~ LogNormal(jump_log_mean = 0.871, jump_log_sd = 0.592)` electrodes and a direction from its seed
toward the nearest other territory seed. Its peaks translate by `s(·) * r * direction`. The **territory of an electrode
is evaluated at the unshifted position** (borders do not move), so a peak crossing a border takes the neighbour's gain.
Background bumps do not move. This needs a per-peak shift evaluator; v1 `_raw_and_territory` shifts everything. **No array margin** (user, 2026-12-17: accepted and disclosed): a moved peak may leave the array.

**Minimum effect (v1 rule kept):** local ops must move the noiseless best electrode ≥ `min_effect_electrodes` = 1.0:
slow → between the first stimulation of session 0 and the last of the final session; fast → within each event's own
session (first vs last stimulation). A failing event redraws its territories/parameters up to `event_tries` = 16 times;
if all fail the patient is dropped from that condition and replaced by the next draw index (v1 `max_draws` rule).
`force_target_event: false` (default): the target session's fast event is random like the others; record it.

## 2. Config block (Agent A validates it strictly; Agent B writes it in the experiment YAML)

```yaml
synthetic_sessions:
  n_draws: 20
  max_draws: 60
  n_sessions: 17
  session_length: 960
  session_spacing_hours: 24.0
  session_duration_hours: 1.0
  n_electrodes_side: 8
  drifted_rtol: 1.0e-3     # drifted flag tolerance (added at review, 2026-12-17)
  protocols: [shuffle]
  generator: { ...exactly v1's block (configs/experiment/drift_forecast_synthetic.yaml)... }
  noise: { ...exactly v1's block... }
  conditions:
    "null": {type: "null"}
    swap_fast: {type: swap, speed: fast, event_probability: 0.5, force_target_event: false, share: 0.3333333333,
                min_territories: 2, cross_range: [192, 768], width: 128, min_effect_electrodes: 1.0, event_tries: 16}
    swap_slow: {type: swap, speed: slow, share: 0.3333333333, min_territories: 2, centre_session_range: [2, 15],
                width_sessions: 3, min_effect_electrodes: 1.0, event_tries: 16}
    migration_fast: {type: local_migration, speed: fast, event_probability: 0.5, force_target_event: false,
                     share: 0.3333333333, min_territories: 2, jump_log_mean: 0.871, jump_log_sd: 0.592,
                     cross_range: [192, 768], width: 128, min_effect_electrodes: 1.0, event_tries: 16}
    migration_slow: {type: local_migration, speed: slow, share: 0.3333333333, min_territories: 2, jump_log_mean: 0.871,
                     jump_log_sd: 0.592, centre_session_range: [2, 15], width_sessions: 3, min_effect_electrodes: 1.0,
                     event_tries: 16}
    fatigue: {type: fatigue, depth_log2: 0.5, tau_stimulations: 320}
    trend: {type: trend, total_log2: -0.75}
    baseline: {type: baseline, sd_log2: 0.25}
```

## 3. Generator API — `src/pfns4neurostim/data/synthetic_drift_sessions.py` (Agent A)

```python
COHORT: str = "synthetic-drift-sessions-2026-12-17"
CONDITION_TYPES: dict[str, ...]                     # registry: null, swap, local_migration, fatigue, trend, baseline
def validate_sessions_block(block: Mapping[str, Any]) -> None
def condition_of(implant: str, block: Mapping[str, Any]) -> str      # implant f"msynth_{condition}_{protocol}"
def condition_block(block: Mapping[str, Any], condition: str) -> dict # per-condition cell stamp (v1 scenario_block analogue)
def session_clock(block: Mapping[str, Any]) -> np.ndarray             # t in hours, shape [S, J]
def build_series(block, seed: int, conditions: Sequence[str] | None = None) -> dict[str, SyntheticSessionSeries]

@dataclass(frozen=True, eq=False)
class SyntheticSessionSeries:
    implant: str                       # f"msynth_{condition}_{protocol}"
    emg_names: tuple[str, ...]         # f"draw{d:02d}", original draw index (gaps kept, as v1)
    ch2xy: np.ndarray                  # [E, 2]
    trials: pd.DataFrame               # one row per (muscle, session, j): muscle, session, j (within session),
                                       # t (clock hours), electrode, p0, p1, y, mu (= truth at that trial)
    truth: dict[str, np.ndarray]       # {muscle: [S, J, E]} E[y | x, t]
    noise: NoiseModel
    drifted: dict[str, np.ndarray]     # {muscle: bool [S, E]}: electrode's signal differs from the base map anywhere
                                       # in session s (global ops: all True; null: all False)
    events: pd.DataFrame               # muscle, session (or -1 for a whole-series slow event), kind, territories
                                       # (tuple[int, ...]), params (JSON str), best_moved_electrodes
```

Seeds (per coordinate, `rng_for`): base map `("drift_synthetic_map", d)` (= v1); condition randomness
`("sessions_condition", condition, d)`; order `("sessions_order", protocol, d, s)`; noise
`("sessions_noise", condition, protocol, d, s)`.

## 4. Harness — Agent B

- Cell = (implant, muscle, history `h ∈ [0, 1, 2, 4, 8, 16]`, origin `j0 ∈ [240, 480, 720]` in the target session
  `S−1`, model row). Context = every trial of sessions `S−1−h … S−2` plus target-session trials with `j < j0`.
  Targets = target-session trials with `j0 ≤ j < j0 + horizon` (horizon 64). Grid forecast at `t(S−1, j0)`.
- Time input to every model = the clock column `t` (hours).
- Scores as v1 synthetic: CRPS, causal-bin log score, PIT, exp_crps / exp_log_score, mean error vs `mu`, regret of the
  grid argmax against the true map at `(S−1, j0)`. Per target also store `drifted[S−1, electrode]`.
- **GP context rules** (cap `max_context: 2500`): `latest` (the 2500 most recent by t) and `stratified` (every
  target-session point, the remainder split evenly across the past sessions, uniform within a session, seeded). When the
  context is ≤ cap, no rule binds: the cell identity must then be rule-free so both rules share one cell.
- **New GP rows:** `gp_periodic_fixed` = Scale(M52-ARD(x) · M12(t) · Periodic(t, period = 24 h fixed)) and
  `gp_periodic_learned` = same kernel, period learned by type-II ML from gpytorch's default initialisation (no 24 h
  hint). Watch the t-scaling to [0, 1] in `drift_gp.py`: the fixed period must be expressed in scaled units.
- Model lineup: `tabpfn_v2_5_t`; `gp_static`, `gp_drift`, `gp_forget`, `gp_periodic_fixed`, `gp_periodic_learned`, each
  under both context rules.
- **Existing caches stay valid:** no change to the identity of any v1 synthetic or spinal `drift_forecast` cell.
- Config: `configs/experiment/drift_forecast_sessions_synthetic.yaml`, pre-registered header dated 2026-12-17, output
  `output/neural-drift/drift-synthetic-sessions/forecast`, tag `stage1`.
