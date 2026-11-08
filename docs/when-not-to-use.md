# When not to use Ekit

Ekit is good at one thing: **scoring the next verb, target and waypoint for
many NPCs of a role, every pulse, the same way on every machine**, from a
file a designer can read and a build can test. It is not a complete AI
framework, and for some characters it is the wrong tool. This page says
where.

## Use something else when

**A hero, companion or boss with authored behaviour.** A companion who
banters, follows story beats, reacts to the player's choices and plays
specific animations at specific moments is mostly authored sequencing, not
scoring. A behaviour tree, Unreal's StateTree, or your engine's scripting
gives the author direct control over "do this, then this, unless that".
Ekit's scores can choose *which* combat move the companion makes, but the
character as a whole belongs in a tree.

**Stealth and immersive-sim AI.** Perception (vision cones, hearing,
light), suspicion meters, search patterns, investigation of a noise, and
memory of where the player was last seen are the heart of these games.
Basic perception helpers exist ([perception.md](perception.md)): vision
(from the game's raycasts and light), hearing, a suspicion meter and the
last-known position, plus how much of the area around it was searched,
computed the same way on every machine as plain features, and modes give a
guard alert levels. Full search behaviour and navigation stay in the game:
Ekit does no raycasting or pathfinding and searches only among the spots the
game nominates, and an authored investigation sequence still belongs in a
tree.
Ekit's optional perception helpers ([perception.md](perception.md)) turn
the game's raycasts, light and noises into suspicion, last-known-position
and searched-area features the same way on every machine, and modes give a
guard alert levels ([genres/stealth.md](genres/stealth.md)). It does no
raycasting or pathfinding and searches only among the spots the game
nominates: the game still owns the world, and an authored investigation
sequence still belongs in a tree.

**Heavy sequencing, animation or timing logic.** Multi-step choreography
(vault, land, turn, aim), cover-to-cover traversal, synchronised takedowns,
cinematic set pieces and anything driven by animation events want a state
machine, a behaviour tree or a StateTree. Ekit decides on whole pulses: it
has `min_commit` and `cooldown`, but no sub-pulse timing, no waiting on an
animation, no parallel branches.

**Long or open-ended planning.** Ekit's goals carry a fixed plan, or with
`plan auto` a plan its bounded planner finds over up to 64 boolean facts:
at most 8 steps and a fixed node cap, so "open the door, fetch the medkit,
come back, heal" works and stays bit-identical. It has no numeric state, no
variables over objects ("any key that fits any door"), no hierarchy and no
long horizons. If your NPCs plan dozens of steps, reason over many objects
or need HTN-style methods, use a full GOAP or HTN planner in the game and
feed its next step to Ekit as a legal verb or a feature.

**Pathfinding and movement.** Ekit picks one of up to 8 waypoints the game
nominates; it does not build paths, steer or avoid obstacles.

**A handful of NPCs and no need for replays.** If you have five enemies and
no lockstep, replay or regression-test needs, a small script per NPC is
simpler. On one core, a minimal per-NPC script doing only Ekit's arithmetic
is faster than Ekit's batch (see `MEASUREMENTS.md` section 3). Ekit's case is
the frame budget, determinism, replays and testable tuning, not raw speed on
one NPC.

## Use it under them

These tools combine well. A common shape:

- **The tree or StateTree owns the character**: which mode it is in (combat,
  patrol, scripted scene), the sequencing inside an action, the animation.
- **Ekit owns the choice** inside a mode: in a "Combat" state, one task asks
  Ekit for the next verb, target and waypoint; the tree runs the chosen verb
  as a subtree. The tree decides which verbs are legal this pulse (Ekit never
  picks a verb the game did not list) and raises the interrupt flag when the
  character must react now.

That gives designers a tunable, testable decision layer, recorded in a
replay and identical on every client, without asking Ekit to do what a tree
does better. A strategy game's daily pulse (rulers, cities, armies) is the
same idea at a different scale: the game lists the legal moves, Ekit scores
them, the game performs the chosen one (see `examples/diplomat.brain`).

## Use it when

- Many NPCs of a role decide every pulse (squads, armies, crowds, factions).
- Designers should tune behaviour as numbers in a file, without code.
- You need replays of player bugs, lockstep multiplayer, or decisions as
  regression tests in CI.
- The decision must fit a frame budget you set, with no allocation per call.
