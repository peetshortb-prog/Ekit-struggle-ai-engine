# When not to use Ekit

Ekit scores the next verb, target and waypoint for many NPCs of a role,
every pulse, the same way on every machine, from a text file a designer can
read and a build can test. It also ships perception helpers, modes (alert
levels) and gallery brains for companions and bosses. It is not a complete
AI framework. This page says which parts of a character belong elsewhere.

## Use something else for

**Authored story behaviour.** A companion who banters, follows story beats
and plays specific animations at specific moments is authored sequencing,
not scoring. Use a behaviour tree, Unreal's StateTree or your scripting for
that. Ekit's companion and boss brains (`gallery/companion`,
`gallery/boss`) cover the moment-to-moment choice (follow, assist, heal;
slam, sweep, summon), and the tree owns the story and the cutscenes.

**Raycasts, navigation and search routes.** The perception helpers
([perception.md](perception.md)) turn the game's raycast results, noises
and damage into suspicion, last-known position and searched-area features,
the same on every machine. They do not cast rays, build paths or invent
search spots: the game nominates up to 8 waypoints or search spots and Ekit
picks among them. A scripted investigation sequence (walk to the noise,
look left, look right, radio in) belongs in a tree.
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

**Sub-pulse timing and animation.** Choreography (vault, land, turn, aim),
synchronised takedowns, set pieces and anything driven by animation events
want a state machine or a tree. Ekit decides on whole pulses: it has
`min_commit`, `cooldown` and modes with `min_stay`, but no waiting on an
animation and no parallel branches.

**Real planning.** A goal carries a fixed plan of up to 8 verbs written in
the brain file. There is no search, no preconditions or effects, no
re-planning. For "to open the door I need the key in the other room", use a
GOAP or HTN planner and feed its next step to Ekit as a feature or a legal
verb.
**Long or open-ended planning.** Ekit's goals carry a fixed plan, or with
`plan auto` a plan its bounded planner finds over up to 64 boolean facts:
at most 8 steps and a fixed node cap, so "open the door, fetch the medkit,
come back, heal" works and stays bit-identical. It has no numeric state, no
variables over objects ("any key that fits any door"), no hierarchy and no
long horizons. If your NPCs plan dozens of steps, reason over many objects
or need HTN-style methods, use a full GOAP or HTN planner in the game and
feed its next step to Ekit as a legal verb or a feature.

**Simulation state.** Needs, economies, relationships and world rules live
in your simulation. Ekit reads them as features each pulse and keeps only a
small per-NPC memory (recent events, goals, perception).

**A handful of NPCs and no replays.** With five enemies and no lockstep,
replay or regression-test needs, a small script per NPC is simpler, and on
one core it is faster than Ekit's batch (`MEASUREMENTS.md` section 3).

## Use it under them

- **The tree owns the character**: which state it is in (combat, patrol,
  scripted scene), the sequencing inside an action, the animation.
- **Ekit owns the choice** inside a state: in a "Combat" state, one task
  asks Ekit for the next verb, target and waypoint, and the tree runs the
  chosen verb as a subtree. The tree passes the legal verbs (Ekit never
  picks one the game did not list) and raises the interrupt flag when the
  character must react now.

A strategy game's daily pulse is the same idea at a different scale: the
game lists the legal moves, Ekit scores them, the game performs the chosen
one (`examples/diplomat.brain`).

## Use it when

- Many NPCs of a role decide every pulse (squads, armies, crowds, guards).
- Designers should tune behaviour as numbers in a file, without code.
- You need replays of player bugs, lockstep multiplayer, or decisions as
  regression tests in CI.
- The decision must fit a frame budget you set, with no allocation per call.
