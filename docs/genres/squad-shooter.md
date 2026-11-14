# Squad and cover shooters

For a shooter whose enemies fight in squads: they take cover, suppress,
flank, reload behind something solid, and do not all rush the player at
once. The starter brain and the token pattern below work on `main`; squad
tokens, roles and target hysteresis inside the brain are **coming in PR
#85** (`squad-coordination`).

Fatelock picks the verb, the target and the waypoint for every soldier in one
batch call. The game nominates cover spots and flank routes (as waypoints
with costs), runs the animation and the shooting, and decides who may
attack.

## The features that matter

1. **Verb x target scoring** ([designer guide §5](../designer-guide.md#5-targets-and-waypoints)).
   Every legal verb is scored against every nominated target (up to 32),
   and each verb keeps its own best target: `attack` shoots the enemy
   standing in the open (`target exposure 2.0`), `suppress` pins down the
   one in cover (`target exposure -1.0`), `flank` goes for the one with an
   open route (`target flank_open 2.0`).
2. **Cover as features and waypoints.** The game knows its cover; it sends
   `cover_near` and `exposed` per soldier and nominates up to 8 cover spots
   as waypoints with a cost (distance, danger on the way). `keep_bonus` on
   `take_cover` keeps a settled soldier there; `reload` weighs `exposed`
   negatively so magazines are changed behind something.
3. **Commitment timing.** `min_commit 4` on `flank` and `cooldown 6` after
   it: a flank is carried through and not restarted at once. `min_commit 2`
   on `attack` and `reload`: a burst or a reload is not cut short. These
   read the verb clock the game sends (`verb_age_pulses`, `prev_verb_id`).
4. **Attack tokens: only N attack at once.** On `main` the game owns the
   pool: it lists `attack` as legal only for soldiers holding a token, so
   no score can get round it. **Coming in PR #85**: `token attack_player
   max 2`, `needs_token attack_player` and `token_priority` in the brain,
   decided inside one `ekt_thinker_think_squad` batch: holders keep their
   token while they still want it, the rest go by score, and a soldier
   denied a token re-picks its next-best verb in the same call.
5. **Roles and target hysteresis.** On `main`: a role is a style (`styles =
   disciplined, reckless`) or a narrower legal list, and target hysteresis
   is a small bonus the game adds to the `target_scores` entry of last
   pulse's target. **Coming in PR #85**: `role leader max 1 prefer
   leadership`, `only_role`, `role_bias`, `role_switch_cost`, and
   `target_switch_cost` / `target_keep_bonus` / `target_min_commit` so a
   soldier stops ping-ponging between two equally good enemies.
6. **Interrupts.** When a soldier is hit, the game raises `interrupt` and
   the supervisor forces `survive_action` (`retreat`), falling back to
   `safe_action` (`take_cover`) if that is not legal.

## Starter brain (main)

`examples/genres/squad-shooter.brain` (adapter
`examples/genres/squad-shooter.adapter`):

```text
# Ekit Brain - starter squad member for a cover shooter
# (docs/genres/squad-shooter.md).
#
# Works on main today. Attack tokens are the game's: it keeps a pool per
# player (say 2) and lists 'attack' as legal only for the soldiers holding
# one, so at most two soldiers ever attack at once; the others suppress,
# flank or hold cover. Target hysteresis is the game's too: it adds a small
# bonus to the target_scores entry of the target a soldier aimed at last
# pulse. (PR #85 moves both into the brain: see
# examples/genres/pending/squad-shooter-tokens.brain.)
#
# Features (0..1 unless noted):
#   hp_ratio      own health
#   ammo_ratio    rounds left in the magazine
#   cover_near    1 = good cover within a few steps, 0 = none
#   exposed       how much of the soldier the enemy can see
#   threat        incoming fire on this soldier
#   cohesion      0 = the squad is spread out, 1 = together
# Per target:
#   distance      0 = point blank, 1 = edge of range
#   exposure      how much of that enemy is out of cover
#   flank_open    1 = an open route to that enemy's side

brain_version = 1
schema_version = 1
min_format = 13
waypoint_slots = 8
confidence_threshold = 0.22
switch_cost = 0.8
safe_action = take_cover
survive_action = retreat
features = hp_ratio, ammo_ratio, cover_near, exposed, threat, cohesion
range hp_ratio 0 1
range ammo_ratio 0 1
range cover_near 0 1
range exposed 0 1
range threat 0 1
range cohesion 0 1
target_features = distance, exposure, flank_open
target_range distance 0 1
target_range exposure 0 1
target_range flank_open 0 1
styles = disciplined, reckless

action take_cover
  bias 0.4
  feature cover_near 1.0
  feature exposed 1.5
  feature threat 1.0
  keep_bonus 0.4                                # settled in cover: stay a little

action attack
  bias 0.5
  feature hp_ratio 1.0
  feature ammo_ratio 1.0
  feature threat -1.0
  target exposure 2.0                           # the one standing in the open
  target distance -1.0
  consider ammo_ratio curve step at=0.1         # empty magazine: never
  min_commit 2                                  # a burst is not cut short

action suppress
  bias 0.3
  feature ammo_ratio 1.5
  feature threat 0.8
  target exposure -1.0                          # pin down the one in cover
  target distance -0.3
  consider ammo_ratio curve step at=0.15

action flank
  bias -0.3
  feature hp_ratio 0.8
  feature cover_near 0.6
  target flank_open 2.0
  target exposure -0.5
  min_commit 4                                  # a flank is carried through
  cooldown 6                                    # and not restarted at once

action regroup
  feature cohesion 3.0 curve points 0:1 0.35:0 1:0   # only when spread out
  feature threat -0.5

action reload
  feature ammo_ratio 4.0 curve points 0:1 0.2:1 0.5:0
  feature exposed -1.5                          # reload behind cover
  min_commit 2

action retreat
  feature hp_ratio -3.0 curve clamp lo=0 hi=0.6
  feature threat 1.0
  switch_cost 0.1                               # cheap to start running

style reckless
  attack bias 1.1
  flank bias 0.4
  take_cover bias -0.3
```

`gallery/squad_soldier/` is a second, tested soldier with `regroup`,
`advance` and an objective feature.

## With PR #85: tokens, roles and hysteresis in the brain

**Coming in PR #85.** `examples/genres/pending/squad-shooter-tokens.brain`
loads and lints on the `squad-coordination` branch (the only lint note is
`squad-only`: the squad lines are read by `ekt_thinker_think_squad` alone).
It does not load on `main`.

```text
# Ekit Brain - the squad member of examples/genres/squad-shooter.brain with
# squad coordination in the brain. NEEDS PR #85 (squad-coordination, brain
# format 16); it does not load on main yet, so tests/genres.rs skips the
# pending/ folder.
#
# Decided with ekt_thinker_think_squad (one EktSquadRow per soldier, kept
# by the game beside its decision). Every other think call ignores the
# token, role and target_* lines.
#
#   token attack_player max 2   at most two soldiers attack at once; holders
#                               keep their token while they still want it
#   role ...                    one leader, two flankers, the rest support,
#                               seated by the prefer feature, sticky by
#                               role_switch_cost
#   target_*                    target hysteresis: last pulse's target ranks
#                               higher and is kept target_min_commit pulses
#
# Extra per-soldier features (0..1): aggression, leadership, agility; the
# game sends them from its character sheet.

brain_version = 1
schema_version = 1
min_format = 16
waypoint_slots = 8
confidence_threshold = 0.10
switch_cost = 0.5
safe_action = take_cover
survive_action = retreat
features = hp_ratio, ammo_ratio, cover_near, exposed, threat, aggression, leadership, agility
target_features = distance, exposure, flank_open
role_switch_cost = 0.3
target_switch_cost = 0.2
target_keep_bonus = 0.3
target_min_commit = 3

token attack_player max 2

role leader max 1 prefer leadership
role flanker max 2 prefer agility
role support

action take_cover
  bias 0.4
  feature cover_near 1.0
  feature exposed 1.5
  feature threat 1.0
  keep_bonus 0.4

action attack
  bias 0.5
  feature hp_ratio 1.0
  feature ammo_ratio 1.0
  feature aggression 1.0
  feature threat -1.0
  target exposure 2.0
  target distance -1.0
  consider ammo_ratio curve step at=0.1
  needs_token attack_player
  token_priority aggression
  min_commit 2

action suppress
  feature ammo_ratio 1.5
  feature threat 0.8
  target exposure -1.0
  target distance -0.3
  consider ammo_ratio curve step at=0.15
  role_bias support 0.6

action flank
  bias -0.3
  feature hp_ratio 0.8
  feature agility 0.8
  target flank_open 2.0
  only_role flanker leader
  role_bias flanker 1.0
  min_commit 4
  cooldown 6

action call_orders
  feature leadership 1.0
  feature threat 0.5
  only_role leader
  role_bias leader 0.5
  cooldown 8

action reload
  feature ammo_ratio 4.0 curve points 0:1 0.2:1 0.5:0
  feature exposed -1.5
  min_commit 2

action retreat
  feature hp_ratio -3.0 curve clamp lo=0 hi=0.6
  feature threat 1.0
  switch_cost 0.1
```

## The loop, per pulse

On `main`, with game-side tokens and hysteresis:

```c
/* At load */
ekt_brain_load_file("squad-shooter.brain", &brain);
ekt_adapter_load_file("squad-shooter.adapter", brain, &adapter);
ekt_brain_verb_id(brain, "attack", &ATTACK);
ekt_thinker_create(brain, MAX_SOLDIERS, 32, 1, &thinker);
ekt_replay_create(brain, adapter, 64u << 20, MAX_SOLDIERS, &log);

/* Every pulse, soldiers in a fixed order (by id) */
/* 1. Tokens: release the ones whose holder stopped attacking or died,
      then grant free ones in a deterministic order (your rule: line of
      sight first, then distance, then id). */
release_tokens_not_attacking(live, MAX_ATTACKERS);
grant_tokens(soldiers, n, MAX_ATTACKERS);

for (i = 0; i < n; i++) {
    Soldier *s = &soldiers[i];
    fill_raw_row(&raw[i * STRIDE], s);            /* health, rounds, cover, ... */
    c = &cands[i];  memset(c, 0, sizeof *c);
    c->npc_id = s->id;
    c->legal_count = 0;
    for (v = 0; v < VERBS; v++)
        if (s->can_do[v] && (v != ATTACK || s->has_token))
            c->legal_verbs[c->legal_count++] = v;
    for (t = 0; t < s->enemy_count && t < 32; t++) {    /* nominated enemies */
        c->target_ids[t] = s->enemies[t].id;
        c->target_scores[t] = (s->enemies[t].id == live[i].target_id) ? 0.3f : 0.0f; /* hysteresis */
        c->target_features[t * EKT_MAX_TARGET_FEATURES + 0] = s->enemies[t].distance;
        c->target_features[t * EKT_MAX_TARGET_FEATURES + 1] = s->enemies[t].exposure;
        c->target_features[t * EKT_MAX_TARGET_FEATURES + 2] = s->enemies[t].flank_open;
        c->target_mask |= 1u << t;
    }
    for (w = 0; w < s->cover_count && w < 8; w++) {     /* cover spots */
        c->waypoint_ids[w] = s->cover[w].id;
        c->waypoint_costs[w] = s->cover[w].cost;
        c->waypoint_mask |= 1u << w;
    }
    c->last_verb_id = live[i].action_id;
    c->verb_age_pulses = s->verb_age;  c->prev_verb_id = s->prev_verb;
    c->style_id = s->reckless ? RECKLESS : DISCIPLINED;
    c->interrupt = s->hit_this_pulse;
    c->variety_seed = 0;                          /* best verb; see open-world-crowds.md for variety */
}
ekt_thinker_think_cpu(thinker, brain, pulse, adapter, view(raw, n * STRIDE), STRIDE,
                      cands, n, fresh, NULL, 0, &report);
ekt_replay_record(log, pulse, view(raw, n * STRIDE), STRIDE, cands, n, live, fresh, &report);
ekt_decisions_apply(&report, pulse, fresh, live, n);
for (i = 0; i < n; i++) perform(&soldiers[i], &live[i]);
```

The target bonus goes into `target_scores`, which adds to the score of
every verb aimed at that target, so keep it small (here 0.3).

**Coming in PR #85**: drop the token and hysteresis code. Keep one
`EktSquadRow` per soldier beside its decision (start it with
`ekt_squad_row_default(squad_id, &row)`; a zeroed row is not the default),
leave `attack` legal for everyone, and call

```c
ekt_thinker_think_squad(thinker, brain, pulse, adapter, view(raw, n * STRIDE), STRIDE,
                        cands, squad_rows, n, fresh, NULL, 0, &report);
ekt_replay_record_squad(log, pulse, view(raw, n * STRIDE), STRIDE, cands, n,
                        live, fresh, squad_before, squad_rows, &report);
```

Put a whole squad, and every soldier competing for the same pool, in one
call: tokens and roles are shared out within the batch. Row order does not
matter; `npc_id`s must be distinct in a batch. Read back `role_id`,
`token_id` and `target_id` from each squad row.

**Fire teams.** Soldiers who should simply mirror their team leader can be
followers: `ekt_squads_set_leader(squads, follower, leader)` once, and
`ekt_squads_apply` after the leaders decided copies verb, target, waypoint
and score into each follower (only a verb in the follower's own legal
list). Followers take no row of thinking.

## Checks to write

```text
# A badly hurt soldier does not attack.
check hurt_soldiers_do_not_attack
  where hp_ratio < 0.25
  expect attack <= 5%

# A soldier who was hit gets safe within 2 pulses.
check hit_soldiers_get_safe
  within 2 pulses after interrupt expect take_cover or retreat

# A flank is carried through.
check flanks_are_carried_through
  stays flank for at least 4 pulses once entered

# No target ping-pong.
check targets_are_stable
  at most 3 times in 20 pulses: target changes

# Every soldier allowed to attack gets a turn.
check every_soldier_gets_a_turn
  every npc where legal = attack gets attack within 40 pulses
```

"Never more than two attackers at once" is a count across soldiers in one
pulse, which a `.checks` rule does not express (a rule judges rows and each
NPC's timeline). On `main` it holds by construction (the legal list); with
PR #85 the squad test asserts it (`crates/ekit-core/tests/squad.rs` on that
branch). The last rule is the fairness side. On `main`, where `attack` is
legal only while a soldier holds a token, it checks that a token is used;
whether your grant rotates the tokens fairly is the grant's own test. With
PR #85, `attack` is legal for every soldier, so the same rule checks that
nobody is starved of attack turns.

## Record and replay a bug

- Record each think call with `ekt_replay_record` (with PR #85,
  `ekt_replay_record_squad`, which also stores every squad row before and
  after, so tokens, roles and targets re-decide too).
- Write the ring when a tester reports "they all charged at once" or "he
  reloaded in the open", and open it with `ekit-view`. The NPC timeline
  shows each soldier's verbs pulse by pulse; click a pulse for the weight x
  value table behind it.
- A tuning change: `ekit-view --diff battle.ekreplay old.brain new.brain`
  lists every decision that moved (`flank -> attack x40`) and the terms
  that moved it. With a baseline, `ekit-check --baseline` fails a pull
  request that moves decisions nobody approved.

## Pitfalls

- **Grant game-side tokens before the think call, from last pulse's
  decisions.** A soldier granted a token may still pick another verb that
  pulse; release it next pulse. The token is then idle for one pulse; PR
  #85 removes that gap by re-picking inside the batch.
- **Order matters for your grant, not for Fatelock.** Fatelock decides each row
  the same in any order, but a grant that walks a hash map does not.
  Grant in id order with an explicit tie-break.
- **`consider` vetoes beat the supervisor.** A verb vetoed by a `consider`
  line is not legal for that row, not even as `safe_action`. Do not veto
  your safe action.
- **`target_scores` is not only for targets.** It adds to the verb's score
  through its best target. A large hysteresis bonus can make a verb win
  only because its target is sticky.
- **The GPU path ignores targets.** The experimental GPU graph uses only
  features and the legal mask: no target features, `consider`, timing or
  switch costs. A shooter brain belongs on the CPU thinker.

## Performance

From [MEASUREMENTS.md](../../MEASUREMENTS.md): on the owner's Windows PC,
the preliminary Bannerlord II mod (300-500 soldiers in 7-8 formations,
128-512 decision rows per frame) spent 0.3-0.6 ms per frame in the engine;
the frame-rate gap in that run came from the mod's own work (gathering
agent positions, about 3 ms per frame, and scripted movement), not from
the decisions. Only the set bits of `target_mask` are visited, so a row
with 3 targets costs what it did before the 32-target limit; this brain's
own cost is not measured, so read `EktThinkReport.measured_cpu_ns`.
