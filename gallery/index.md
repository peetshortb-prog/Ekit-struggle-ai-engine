# Gallery index

Every feature is 0..1 after the role's adapter. "Path" says which think call
the role needs: **plain** works with `ekt_thinker_think_cpu`, `_compact` and
the budgeted crowd; **life** uses goals or memory and needs
`ekt_thinker_think_life` with a resident table.

| role | verbs (safe / survive in bold) | features | path | notable language features |
|---|---|---|---|---|
| [RTS worker](rts_worker/) | gather, return_cargo, build, **idle**, **flee** | cargo, node_near, build_order, threat, hp_ratio, dropoff_near | plain | `consider` veto (full bag), logistic and step curves, curve on a target line, `keep_bonus`, `min_commit`, per-verb `switch_cost` |
| [Squad soldier](squad_soldier/) | suppress, advance, flank, regroup, reload, **take_cover**, **retreat** | hp_ratio, ammo_ratio, cover_near, threat, cohesion, objective | plain | two styles (`disciplined`, `reckless`), `const`, `consider` vetoes, `min_commit` + `cooldown`, `points` and `clamp` curves, waypoints |
| [Ranged archer](archer/) | volley, aimed_shot, kite, reposition, dagger, **hold**, **retreat** | hp_ratio, arrows, enemy_close, high_ground, screened | plain | sweet-spot `points` curve on a target line, step curve on line of sight, stacked `consider` gates, `cooldown` |
| [Cavalry](cavalry/) | charge, flank_ride, skirmish, wheel_away, **hold_formation**, **rout** | hp_ratio, stamina, lane_clear, spears_ahead, flank_open, in_melee | plain | `const CHARGE`, two `consider` gates on one verb, `min_commit` + `cooldown` charge rhythm, U-shaped target curve |
| [Town guard](town_guard/) | investigate, chase, return_to_post, raise_alarm, **patrol**, **call_for_help** | suspicion, intruder_seen, off_post, hp_ratio, alarm, vigilance | life | `events` + `remember ... fade`, per-NPC parameter (`times vigilance`), `min_commit`, long `cooldown`, waypoints |
| [Villager / shopkeeper](villager/) | open_shop, serve_customer, restock, eat, walk_home, sleep, chat, **idle**, **hide** | daylight, hunger, fatigue, customers, stock, shop_open | life | goals with plans (`plan_len = 6`), `interrupt_goal`, `consider` vetoes, `keep_bonus`, `cooldown` |
| [Faction ruler](faction_ruler/) | expand, fortify, muster, open_trade, send_envoy, sign_alliance, **wait**, **sue_for_peace** | treasury, army, threat, free_land, partners, stability | life | strategy goals with plans and goal `target` lines, `interrupt_goal`, bell-shaped `points` target curve, `consider` vetoes |
| [Companion follower](companion/) | assist_attack, guard_player, heal_player, loot, wait_here, **follow**, **retreat** | player_far, player_hp, own_hp, in_combat, loot_near, told_to_wait, loyalty | plain | three player-picked stances (styles), `times loyalty`, `consider` vetoes (no healing a healthy player, no looting in combat), `cooldown` |
| [Wildlife (herd prey)](wildlife/) | graze, drink, wander, herd_up, **rest**, **flee** | hunger, thirst, scent, herd_far, fatigue, skittish | plain | `variety = 2` (seeded, replayable variation), `times skittish` on a logistic curve, `keep_bonus` |
| [Boss with phases](boss/) | slam, sweep, charge, barrage, summon_adds, roar, **stalk**, **recover** | hp_ratio, adds_alive, melee_crowd, spread, enrage | plain | phases as styles + `interrupt_style`, `cooldown` rhythm on every big move, `min_commit` wind-ups, `consider` veto (no summon with minions up) |
| [Personalities](personalities/) | attack, charge, flank, take_cover, guard_leader, heal_ally, **hold**, **flee** | hp_ratio, ammo_ratio, threat, enemy_near, in_cover, ally_hurt, leader_threat, bravery, caution, aggression, loyalty, compassion | plain | six personalities from one file: five per-NPC parameters (`times bravery`, `times caution`, ...) and four styles; a test measures each personality in the same battle and writes the README's table |

How each role is checked: [`README.md`](README.md#what-every-gallery-brain-promises).
