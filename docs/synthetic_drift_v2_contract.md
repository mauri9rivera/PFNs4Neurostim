# Synthetic drift v2, phase 1 (Step 18, Stage 1): implementation contract

Agreed with the user on 2026-12-18; it replaces the 2026-12-17 design (committed in `d42b291`). Sources: one-pager
`docs/ideas/local-global-drift-across-sessions.md` and log `research_logs/2026-12-10_bilevel-synthetic-drift-...md` (both
in the **main checkout's** `.research_assistant/`, not this worktree). This file is the single interface between the
generator (Agent A) and the harness (Agent B).

**Phase 1 = one operation *type* per patient** (a local condition repeats its operation as sequential events at 0.5 per
session; the target event is the last). Values proposed by the orchestrator and confirmed by the user on 2026-12-18:
`exit_share` 0.075 (user: 5–10 %), `activation_floor` 0.4, `control_duration_range` [8, 64], `direction_neighbours` 3,
drawing `j0` first and placing the onset backward from it (needed for matched origins; same (u, D) distribution), the exit
fallback, controls by kept position, and the minimum effect on the target event only. A later phase will compose operations (a random operation at a random time,
with the forecast kept running); nothing here should make that harder, but it is out of scope now.

## 0. What changed from 2026-12-17, and why (user, 2026-12-18)

| Before | Now | Why |
|---|---|---|
| clock in hours (24 h spacing, 1 h sessions) | **no clock**: time = cumulative stimulation index `tau = s * J + j` | the user: there is no notion of clock |
| fast / slow local conditions (4) | **one `swap` and one `migration` condition**, each event with its own random duration | a random duration replaces the fast/slow split |
| fast events reset at the next session | **every local change persists** until a later event changes the map again | displacement does not undo itself overnight |
| events overlap freely | **events of a condition are sequential** (the next starts after the previous ends) | the user; overlap/composition is a later phase |
| three fixed origins `j0 in {240, 480, 720}` | **one origin per patient, placed inside the target event's transition** (+ a 10 % control with the onset inside the horizon) | a forecast is open-loop: an onset inside the horizon is invisible to every model |
| local migration with no array margin | **at most `exit_share` = 7.5 % of migration events push a moved peak off the array** + an activation floor | the user chose "any moved peak exits" for a 5–10 % cap |
| periodic GP with a 24 h period | period = **one session (960 stimulations)** | the clock is gone; the session is the only period left (fatigue restarts every session; since 2026-12-28 at a random level and rate) |

## 1. Design (decided)

- **Patient** = one G5 base map (v1 `draw_g5`, seeded `("drift_synthetic_map", d)`, so base maps equal v1's draws).
- **Series** = `n_sessions = 17` sessions of `session_length = J = 960` stimulations (16 past + 1 target, the last).
- **Time** `tau = s * J + j` (float column `t` in the trials table, in stimulations). Sessions are joined end to end:
  nothing happens between sessions, and a transition still running at a session's end continues at the next session's
  start (local conditions). There is no hours clock anywhere.
- **Noise**: v1 `NoiseModel` (A3 fit), unchanged. `truth = noise.mean(signal)`.
- **Delivery**: v1 `delivery_order`, protocol `shuffle` (one order per session, seeded per session).
- **6 conditions**: `null`, `swap`, `migration` (local), `fatigue`, `trend`, `baseline` (global = the same log2 gain on
  every electrode).

| Condition | type | Definition |
|---|---|---|
| `null` | null | base map throughout |
| `swap` | swap | sequence of local swap events (section 1.2) ending with the **target event** |
| `migration` | local_migration | the same with local migrations |
| `fatigue` | fatigue | session s: log2 gain(j) = b_s − `depth_log2`·(1 − exp(−j/τ_s)), depth 0.5; b_s ~ N(0, `sd_log2`²), sd 0.25 (as `baseline`), and τ_s ~ LogUniform(`tau_range`) = [80, 1280] stimulations, both **redrawn** every session (user, 2026-12-28; before: b_s = 0, τ = 320) |
| `trend` | trend | log2 gain linear in `tau`, 0 at the first stimulation and `total_log2` = −0.75 at the last of the series |
| `baseline` | baseline | log2 gain b_s ~ N(0, `sd_log2`²), sd 0.25, constant within session s, **redrawn** every session (reset) |

### 1.1 Origin (every condition) and the control share

- Each patient index `d` draws one origin `j0_d ~ U{origin_range}` = U{64, …, 896} (integer, inclusive) from the stream
  `("sessions_origin", d)` — **independent of the condition**, so a patient's `j0` is the same in every condition
  (matched origins, user 2026-12-18). The forecast fits on the context before `(S−1, j0)` and scores
  `j0 … j0 + horizon − 1` of the target session (horizon 64; `origin_range[1] + horizon <= J` is validated).
- **Control patients** (local conditions only): among the kept patients of a condition, in kept order, the patient at
  position `p` (0-based) is a control iff `(p + 1) % round(1 / control_share) == 0` (control_share 0.1 → positions 9 and
  19 of 20: exactly `floor(n_draws * control_share)` controls). Global/null conditions carry the flag as False.

### 1.2 Local events (swap, migration)

**Ramp.** An event with onset `o` (in `tau`) and duration `D` follows the progress
`c(tau) = 0` for `tau <= o`, `(1 − cos(pi * (tau − o) / D)) / 2` for `o < tau < o + D`, `1` afterwards (finite support:
onset and completion are exact). `D ~ LogUniform(duration_range)` = [8, 1920] stimulations (near-abrupt to two
sessions), **the full duration from onset to completion**.

**Target event** (the last event of the series):
- non-control: `u ~ U(origin_u_range)` = U(0.05, 1.0); onset `o = tau(S−1, j0) − u * origin_overshoot * D`
  (`origin_overshoot` = 1.25), rounded down to an integer. So `j0` falls from just after the onset to 25 % of `D` past
  completion (short events are often complete at `j0`: the tracking case). The onset may lie in an earlier session.
- control: `o = tau(S−1, j0) + U{0, …, horizon − 1}` (the onset is inside the horizon; no model can see it coming), and
  `D ~ LogUniform(control_duration_range)` = [8, 64] so the change actually happens inside the horizon (otherwise half
  the controls would barely change before the horizon ends).
- `o >= 0` is required; if not, redraw `D` and `u` (up to `event_tries`, then the patient is infeasible).

**Past events**: a renewal process from `tau = 0`: gap from the previous event's completion (or from 0) ~
Exponential(mean `session_length / event_rate − E[D]`), `E[D] = (b − a) / ln(b / a)` for `duration_range = [a, b]`
(≈ 349, gap mean ≈ 1571), so that onsets come at `event_rate` = 0.5 per session; each event draws its own `D`.
An event is kept only if it **completes before the target onset**; the first one that would not is discarded and the
process stops. Events never overlap (sequential, user).

**Each event** draws, from the current map, `k = max(min_territories, round(share * n_nonsilent))` territories
(share 1/3, min 2) uniformly among non-silent territories holding an electrode:
- **swap**: a random k-cycle π; territory i's log2 offset moves by `log2(mass_cur[π(i)] / mass_cur[i])` along the ramp,
  where `mass_cur` = v1 `territory_mass` of the **current** map (base gains × 2^(accumulated offsets)). Offsets
  accumulate across events.
- **migration**: each chosen territory draws `r ~ LogNormal(jump_log_mean = 0.871, jump_log_sd = 0.592)` electrodes and
  a direction from the **current** centroid of its peaks toward a seed drawn uniformly among its `direction_neighbours`
  = 3 nearest other seeds (redrawn on every try). Its peaks (`peak_territory`, baseline ownership) move by
  `c * r * direction`. (Changed at review 2026-12-18: the 12-17 rule — seed to the single nearest seed — is a one-way
  conveyor once displacements accumulate, pushing repeatedly chosen territories off the array.) Displacements accumulate across events. Territory borders are evaluated at the unshifted
  position (borders fixed); background bumps do not move.

**Acceptance of an event draw** (up to `event_tries` = 16 redraws of territories and parameters, then the patient is
dropped from that condition and replaced by the next draw index, v1 `max_draws` rule):
1. **minimum effect (target event only; user, 2026-12-18)**: the noiseless best electrode before vs after the event
   moves ≥ `min_effect_electrodes` = 1.0. Applied to every past event it compounded over ~7 events and dropped 12 of 32
   migration draws, biasing the kept patients toward fewer events (0.42 per session against 0.5);
2. **activation floor**: after the event, the map's maximum signal ≥ `activation_floor` = 0.4 × the base map's maximum;
3. **array exits (migration only)**: each event first draws `exit ~ Bernoulli(exit_share = 0.075)`. The array extent is
   `[min(xy) − 0.5, max(xy) + 0.5]` per axis. If `exit` is False, no moved peak may end outside the extent unless it
   already started outside, and then it may not move further out (accumulated position). If `exit` is True, at least one
   moved peak must end outside; if no such draw is found in `event_tries`, accept the best non-exiting draw that passes
   1–2 and record `exit_realised: false`.

Only the target event is drawn with `D` and `o` fixed by the origin rule; redraws of the target event redraw
territories/parameters (and `D`, `u` only for the `o >= 0` rule).

## 2. Config block (Agent A validates it strictly; Agent B writes it in the experiment YAML)

```yaml
synthetic_sessions:
  n_draws: 20
  max_draws: 60
  n_sessions: 17
  session_length: 960
  n_electrodes_side: 8
  drifted_rtol: 1.0e-3
  protocols: [shuffle]
  origin_range: [64, 896]        # j0 in the target session, integer, inclusive; matched across conditions
  horizon: 64                    # validated: origin_range[1] + horizon <= session_length
  control_share: 0.1             # local conditions: onset inside the horizon
  control_duration_range: [8, 64]  # controls: the change happens inside the horizon
  generator: { ...exactly v1's block... }
  noise: { ...exactly v1's block... }
  conditions:
    "null": {type: "null"}
    swap: {type: swap, share: 0.3333333333, min_territories: 2, event_rate: 0.5, duration_range: [8, 1920],
           origin_u_range: [0.05, 1.0], origin_overshoot: 1.25, min_effect_electrodes: 1.0, activation_floor: 0.4,
           event_tries: 16}
    migration: {type: local_migration, share: 0.3333333333, min_territories: 2, event_rate: 0.5,
                duration_range: [8, 1920], origin_u_range: [0.05, 1.0], origin_overshoot: 1.25,
                jump_log_mean: 0.871, jump_log_sd: 0.592, direction_neighbours: 3, exit_share: 0.075, min_effect_electrodes: 1.0,
                activation_floor: 0.4, event_tries: 16}
    fatigue: {type: fatigue, depth_log2: 0.5, sd_log2: 0.25, tau_range: [80, 1280]}   # tau in stimulations
    trend: {type: trend, total_log2: -0.75}
    baseline: {type: baseline, sd_log2: 0.25}
```

The harness's top-level `horizon` and the block's `horizon` must agree (the harness validates it). The top-level
`origins` key is removed.

## 3. Generator API — `src/pfns4neurostim/data/synthetic_drift_sessions.py` (Agent A)

```python
COHORT: str = "synthetic-drift-sessions-2026-12-18"
CONDITION_TYPES: dict[str, ...]                     # registry: null, swap, local_migration, fatigue, trend, baseline
def validate_sessions_block(block: Mapping[str, Any]) -> None
def condition_of(implant: str, block: Mapping[str, Any]) -> str      # implant f"msynth_{condition}_{protocol}"
def condition_block(block: Mapping[str, Any], condition: str) -> dict # per-condition cell stamp
def session_time(block: Mapping[str, Any]) -> np.ndarray              # tau, float, shape [S, J] (replaces session_clock)
def patient_origins(block: Mapping[str, Any], seed: int, d: int) -> dict[int, int]  # {target session: j0} (§5)
def build_series(block, seed: int, conditions: Sequence[str] | None = None) -> dict[str, SyntheticSessionSeries]

@dataclass(frozen=True, eq=False)
class SyntheticSessionSeries:
    implant: str
    emg_names: tuple[str, ...]         # f"draw{d:02d}", original draw index (gaps kept)
    ch2xy: np.ndarray                  # [E, 2]
    trials: pd.DataFrame               # muscle, session, j, t (= tau, stimulations), electrode, p0, p1, y, mu
    truth: dict[str, np.ndarray]       # {muscle: [S, J, E]}
    noise: NoiseModel
    drifted: dict[str, np.ndarray]     # {muscle: bool [S, E]} vs the base map (global: all True; null: all False);
                                       # nearly all True late in local series: NOT the analysis split
    target_changed: dict[str, dict[int, np.ndarray]]  # {muscle: {target session: bool [E]}} signal at the horizon's
                                       # last stimulation differs from the map at that target event's onset (local;
                                       # global: all True; null: all False)
    origins: dict[str, dict[int, int]]     # {muscle: {target session: j0}}
    controls: dict[str, dict[int, bool]]   # {muscle: {target session: onset inside the horizon}}
    events: pd.DataFrame               # muscle, kind, onset (tau), duration, is_target, target_session (Int64, the
                                       # target event's session, else missing), territories, params (JSON:
                                       # swap offsets / migration jumps, directions, exit, exit_realised, n_off_array),
                                       # best_moved_electrodes, max_ratio (post-event max / base max), tries
```

Seeds (per coordinate, `rng_for`): base map `("drift_synthetic_map", d)`; origin `("sessions_origin", d)`; condition
randomness `("sessions_condition", condition, d)`; order `("sessions_order", protocol, d, s)`; noise
`("sessions_noise", condition, protocol, d, s)`.

## 4. Harness — Agent B (`experiments/drift_forecast_sessions.py`)

- Cell = (implant, muscle, history `h ∈ [0, 1, 2, 4, 8, 16]`, model row); `j0 = series.origins[muscle]`. Context =
  every trial of sessions `S−1−h … S−2` plus target-session trials with `j < j0`. Targets = target-session trials with
  `j0 ≤ j < j0 + horizon`. Grid forecast at `tau(S−1, j0)`.
- Time input to every model = the `t` column (= `tau`, stimulations).
- Scores unchanged. Origins table gains `j0`, `control`, and (local) the target event's `onset`, `duration`,
  `progress_at_j0` = c(tau(S−1, j0)) and `complete_at_j0`. Per target also store `target_changed[electrode]`. The
  analysis splits on `control` and `progress_at_j0`, not on `drifted`.
- GP context rules unchanged (`latest`, `stratified`, cap 2500; rule-free identity when not binding).
- **Periodic GP rows**: `gp_periodic_fixed` period = `period_stimulations: 960` (one session), converted to the GP's
  scaled-t units and frozen; `gp_periodic_learned` unchanged (period learned from gpytorch's default initialisation).
- Existing v1 synthetic and spinal `drift_forecast` cell identities stay byte-identical (keep the pinning test).
- Config `configs/experiment/drift_forecast_sessions_synthetic.yaml`: header re-dated 2026-12-18, cohort above, tag
  `stage1`.

## 5. Target sessions and phase 2 snapshots (user, 2026-12-20)

- Block key `target_sessions` (strict, required): increasing session indices. Phase 1 = `[16]` (the series are bit-for-bit
  those of the 2026-12-18 generator; checked against commit 3d2c69e on all six conditions x 20 patients). Phase 2 =
  `[4, 8, 12, 16]`, config `configs/experiment/drift_forecast_sessions_snapshots.yaml`, tag `phase2-snapshots`, histories
  `[0, 1, 4, 8, 16]`, a cell only when `h <= s`: 16 (s, h) pairs per patient x condition x row.
- Origins: one `j0_s ~ U{origin_range}` per target session, scalar draws in order from `("sessions_origin", d)`;
  matched across conditions.
- Local conditions: one target event per target session, placed from its `j0_s` as in §1.2. A target event's onset must
  be `>=` the later of the previous target event's completion and the previous target's horizon end (`tau(s', j0_s') +
  horizon`), redrawn within `event_tries` (else the patient is replaced). Past events fill each gap with the renewal
  process restarted from that bound; nothing is generated after the last target. Every target event carries the minimum
  effect.
- Controls: pair (kept position `p`, `k`-th target) is a control iff `(p + k * c + 1) % P == 0`, `P = round(1 /
  control_share)`, `c = max(1, P // n_targets)`: a `1/P` share per target session, from distinct patients;
  `n_targets <= P` is validated. One target reduces to §1.1.
- Harness: one channel per (implant, muscle, target session); the identity gains `target_session` (cache version 3, so
  phase-1 cells computed before 2026-12-20 are recomputed); context = sessions `s - h .. s - 1` + session-`s` trials with
  `j < j0_s`; targets, grid, regret, `drifted` and `target_changed` at session `s`. Tables gain `target_session`.
- Generator audit (2026-12-20, no model): migration keeps 20 of 31 draws (10 dropped on a target event's minimum
  effect), swap 20 of 21; past events 0.36 (swap) / 0.42 (migration) per session against the declared 0.5, plus 0.25 target
  events per session (see the phase-2 header, disclosure 8).
