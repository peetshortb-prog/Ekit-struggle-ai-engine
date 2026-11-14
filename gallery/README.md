# Fatelock brain gallery

Ready-to-use role brains. Each folder is one NPC role: a brain, the adapter
that maps a game's fields onto it, and a short README with the verbs, the
fields and what to tune first. Copy a folder into your game, rename the
adapter's game fields to yours, and you have a role that decides the same way
on every machine.

The table of roles, verbs, features and the language features each one shows
is in [`index.md`](index.md).

## What every gallery brain promises

`crates/ekit-core/tests/gallery.rs` checks each of these on every CI run:

- **Loads with its adapter.** `<role>/<role>.brain` and `<role>/<role>.adapter`
  load as they are, and only from their own folder (no `include` outside it).
- **Lints clean.** `ekt_brain_lint` reports nothing, apart from the
  `life-only` note on the roles that use goals or memory (they say so in
  their README and in `index.md`).
- **Supervisor safety.** A `safe_action` (where low confidence lands) and a
  `survive_action` (what the interrupt forces), two different verbs.
- **No dead verbs.** Over a seeded sweep of 12,288 rows (every feature drawn
  in 0..1, random targets and styles, a tenth of the rows interrupted) every
  verb wins at least once. The test prints how often each verb won.
- **Deterministic.** A seeded batch with random legal lists, verb history and
  rows with nothing legal decides bit for bit the same on one thread and on
  four.
- **Features a game has.** Every feature is something a game can compute
  cheaply (health, ammo, distance to a thing, a flag), scaled to 0..1 by the
  adapter.

## Using one

```c
EktBrain *brain; EktAdapter *adapter;
ekt_brain_load_file("gallery/town_guard/town_guard.brain", &brain);
ekt_adapter_load_file("gallery/town_guard/town_guard.adapter", brain, &adapter);
/* plain roles: ekt_thinker_think_cpu / _compact / _budget
   life roles (goals, memory): ekt_thinker_think_life with ekt_life_create */
```

Look verbs up by name (`ekt_brain_verb_id`) to build each row's legal list,
styles with `ekt_brain_style_id`, events with `ekt_brain_event_id`. The brain
language is in the main README, "Brain file and CPU thinker".

## Submitting a brain

A good gallery brain is a role many games have, written so a designer can
read it without the engine's source.

1. **One folder, three files.** `gallery/<role>/<role>.brain`,
   `<role>.adapter`, `README.md`. Lowercase `snake_case` for the folder.
   No `include` of files outside the folder.
2. **Header comment.** What the role is, one line per verb, which call path
   it needs (plain, or life for goals and `remember`), and any per-NPC
   parameter (`times`) or style the game is expected to send.
3. **Features a game can supply.** Name them for what they mean
   (`hp_ratio`, `enemy_close`), keep them 0..1 through the adapter, and give
   every adapter `map` a sensible `default=`. No feature the brain never reads.
4. **Supervisor safety.** A harmless `safe_action` and a `survive_action`
   the game's interrupt can force. Use `consider` gates for hard "never"
   rules rather than very large negative weights.
5. **Comment the numbers that matter.** A short `#` note on each curve,
   gate and commitment line: what a designer would change it for.
6. **README.** The verbs table, the game fields table (field, feature,
   units), the targets, and what to tune first. Name every verb.
7. **Add a row to `index.md`.**
8. **Run the gate:**

   ```sh
   cargo test -p ekit-core --test gallery -- --nocapture
   ```

   It lints the brain, sweeps it, and fails naming any verb that never wins.
   A dead verb usually means its bias is too low against the others, or a
   `consider` gate shuts it for most inputs.

Open a pull request with the folder and the `index.md` row. By submitting
you agree to license the brain under the gallery's licence (below).

## Licence

The gallery brains, adapters and their READMEs are under the same licence as
the engine: **MIT OR Apache-2.0**, at your option (see `LICENSE-MIT` and
`LICENSE-APACHE` at the repository root). Use them in commercial games,
change them, ship them; no attribution in the game is required.
