//! Squad coordination: tokens, roles and target hysteresis (brain format 16).
//!
//! These brain lines decide something *between* the NPCs of one batch, so
//! they take effect only in [`crate::CpuThinker::think_squad`] (C
//! `ekt_thinker_think_squad`), which carries one [`SquadRow`] per NPC beside
//! its candidates and decision. Every other think call decides each row on
//! its own and ignores them, exactly as before.
//!
//! * **Tokens** (attack tickets): `token attack_player max 2 [per_target]`
//!   declares a pool; `needs_token attack_player` in an action block makes
//!   the verb need one of its tokens. After every row of the batch has
//!   picked its verb, each pool hands out at most `max` tokens (per target
//!   with `per_target`). An NPC that held the pool's token last pulse (and,
//!   per target, still aims at the same target) keeps it first; the others
//!   are ranked by score, then by their verb's `token_priority <feature>`,
//!   then by `npc_id`. A row that gets no token loses that verb for this
//!   pulse and takes its next-best legal verb, the usual supervisor rules
//!   included.
//! * **Roles**: `role leader max 1 prefer leadership` (in declaration order;
//!   a role without `max` takes everyone left). Rows with the same
//!   [`SquadRow::squad_id`] form a squad; each pulse, role by role, the
//!   members not yet placed with the highest `prefer` feature take the
//!   role's seats, the holder of last pulse counting `role_switch_cost`
//!   extra so roles do not churn. An action's `role_bias <role> <number>`
//!   adds to its score for that role's holders; `only_role <role> ...`
//!   makes it legal only for them.
//! * **Target hysteresis**: `target_switch_cost`, `target_keep_bonus` and
//!   `target_min_commit` keep an NPC on the target it aimed at last pulse
//!   ([`SquadRow::target_id`]) unless another one is clearly better.
//!
//! Everything is ranked by values and `npc_id`, never by row position, so a
//! batch decides the same bits in any row order (give every NPC of a batch
//! its own `npc_id`).

use crate::brain::{MAX_UTILITY_WEIGHT, NO_ID};
use crate::error::{CoreError, Result};

/// Most `token` pools one brain may declare.
pub const MAX_TOKEN_POOLS: usize = 16;
/// Most `role` lines one brain may declare.
pub const MAX_ROLES: usize = 16;
/// Largest `max` of a token pool or a role.
pub const MAX_SEATS: u32 = 1_000_000;

/// A `token <name> max <n> [per_target]` line.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TokenPool {
    /// Pool name, looked up with [`crate::Brain::token_id`].
    pub name: String,
    /// Most tokens handed out per batch (per target with `per_target`), `>= 1`.
    pub max: u32,
    /// `max` counts per target id instead of per batch.
    pub per_target: bool,
}

/// A `role <name> [max <n>] [prefer <feature>]` line.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RoleDef {
    /// Role name, looked up with [`crate::Brain::role_id`].
    pub name: String,
    /// Seats per squad, or [`NO_ID`] for no limit (the role takes every
    /// member left when its turn comes).
    pub max: u32,
    /// Feature id that ranks the members for this role (highest first), or
    /// [`NO_ID`] to rank by `npc_id` alone.
    pub prefer: u32,
}

/// A `role_bias <role> <number>` line of an action.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RoleBias {
    /// Action id the line belongs to.
    pub action: u32,
    /// Role id.
    pub role: u32,
    /// Added to the action's score for the role's holders.
    pub bias: f32,
}

/// A brain's coordination lines (all empty / zero for a brain without them).
#[derive(Clone, Debug, PartialEq)]
pub struct Coordination {
    /// `token` lines, id = index.
    pub tokens: Vec<TokenPool>,
    /// Per action: the pool its `needs_token` names, or [`NO_ID`].
    pub needs_token: Vec<u32>,
    /// Per action: the feature its `token_priority` names, or [`NO_ID`].
    pub token_priority: Vec<u32>,
    /// `role` lines, id = index, in assignment order.
    pub roles: Vec<RoleDef>,
    /// `role_switch_cost = x`: extra rank of last pulse's holder of a role.
    pub role_switch_cost: f32,
    /// `role_bias` lines, in file order.
    pub role_biases: Vec<RoleBias>,
    /// Per action: bit `r` set = role `r` may do it (`only_role`); `0` =
    /// every NPC may.
    pub only_roles: Vec<u32>,
    /// `target_switch_cost = x`: every target but last pulse's ranks `x` lower.
    pub target_switch_cost: f32,
    /// `target_keep_bonus = x`: last pulse's target ranks `x` higher.
    pub target_keep_bonus: f32,
    /// `target_min_commit = n`: pulses an NPC stays on its target while it
    /// is still nominated and legal.
    pub target_min_commit: u32,
}

impl Coordination {
    /// No coordination lines, for a brain of `actions` actions.
    pub fn empty(actions: usize) -> Self {
        Self {
            tokens: Vec::new(),
            needs_token: vec![NO_ID; actions],
            token_priority: vec![NO_ID; actions],
            roles: Vec::new(),
            role_switch_cost: 0.0,
            role_biases: Vec::new(),
            only_roles: vec![0; actions],
            target_switch_cost: 0.0,
            target_keep_bonus: 0.0,
            target_min_commit: 0,
        }
    }

    /// `true` if the brain declares any token pool.
    pub fn has_tokens(&self) -> bool {
        !self.tokens.is_empty()
    }

    /// `true` if the brain declares any role.
    pub fn has_roles(&self) -> bool {
        !self.roles.is_empty()
    }

    /// `true` if any target hysteresis setting is non-zero.
    pub fn has_target_hysteresis(&self) -> bool {
        self.target_switch_cost != 0.0
            || self.target_keep_bonus != 0.0
            || self.target_min_commit != 0
    }

    /// `true` if any line here changes a decision (read by `think_squad` only).
    pub fn is_active(&self) -> bool {
        self.has_tokens() || self.has_roles() || self.has_target_hysteresis()
    }

    /// Check every id and value against a brain of `features` features and
    /// `actions` actions.
    pub fn validate(&self, features: u32, actions: usize) -> Result<()> {
        let bad = |m: &'static str| Err(CoreError::InvalidBrain(m));
        let num_ok = |v: f32| v.is_finite() && (0.0..=MAX_UTILITY_WEIGHT).contains(&v);
        if self.tokens.len() > MAX_TOKEN_POOLS || self.roles.len() > MAX_ROLES {
            return bad("too many token pools or roles");
        }
        if self.needs_token.len() != actions
            || self.token_priority.len() != actions
            || self.only_roles.len() != actions
        {
            return bad("coordination lines do not match the actions");
        }
        let names_ok = |names: &mut dyn Iterator<Item = &String>| {
            let v: Vec<&String> = names.collect();
            v.iter().enumerate().all(|(i, n)| {
                crate::brain::plain_name(n)
                    && n.len() <= crate::brain::MAX_NAME_BYTES
                    && !v[..i].contains(n)
            })
        };
        if !names_ok(&mut self.tokens.iter().map(|t| &t.name))
            || !names_ok(&mut self.roles.iter().map(|r| &r.name))
        {
            return bad("invalid or repeated token or role name");
        }
        if self.tokens.iter().any(|t| t.max == 0 || t.max > MAX_SEATS) {
            return bad("a token pool's max must be 1 to 1000000");
        }
        for r in &self.roles {
            if (r.max != NO_ID && (r.max == 0 || r.max > MAX_SEATS))
                || (r.prefer != NO_ID && r.prefer >= features)
            {
                return bad("a role's max or prefer feature is out of range");
            }
        }
        for v in 0..actions {
            let p = self.needs_token[v];
            if p != NO_ID && p as usize >= self.tokens.len() {
                return bad("needs_token names a pool the brain lacks");
            }
            let f = self.token_priority[v];
            if f != NO_ID && (f >= features || p == NO_ID) {
                return bad("token_priority needs a feature and a needs_token line");
            }
            if u64::from(self.only_roles[v]) >> self.roles.len() != 0 {
                return bad("only_role names a role the brain lacks");
            }
        }
        for b in &self.role_biases {
            if b.action as usize >= actions
                || b.role as usize >= self.roles.len()
                || !b.bias.is_finite()
                || b.bias.abs() > MAX_UTILITY_WEIGHT
            {
                return bad("a role_bias line is out of range");
            }
        }
        if self.role_biases.len() > actions.saturating_mul(MAX_ROLES) {
            return bad("too many role_bias lines");
        }
        if !num_ok(self.role_switch_cost)
            || !num_ok(self.target_switch_cost)
            || !num_ok(self.target_keep_bonus)
            || self.target_min_commit > crate::brain::MAX_TIMING_PULSES
        {
            return bad("a squad setting is out of range");
        }
        Ok(())
    }

    /// Append the binary form (brain format 16) to `out`.
    pub(crate) fn encode(&self, out: &mut Vec<u8>) {
        let put = |out: &mut Vec<u8>, v: u32| out.extend_from_slice(&v.to_le_bytes());
        let name = |out: &mut Vec<u8>, s: &str| {
            out.extend_from_slice(&(s.len() as u16).to_le_bytes());
            out.extend_from_slice(s.as_bytes());
        };
        put(out, self.tokens.len() as u32);
        for t in &self.tokens {
            name(out, &t.name);
            put(out, t.max);
            put(out, u32::from(t.per_target));
        }
        for (&p, &f) in self.needs_token.iter().zip(&self.token_priority) {
            put(out, p);
            put(out, f);
        }
        put(out, self.roles.len() as u32);
        for r in &self.roles {
            name(out, &r.name);
            put(out, r.max);
            put(out, r.prefer);
        }
        put(out, self.role_switch_cost.to_bits());
        put(out, self.role_biases.len() as u32);
        for b in &self.role_biases {
            put(out, b.action);
            put(out, b.role);
            put(out, b.bias.to_bits());
        }
        for &m in &self.only_roles {
            put(out, m);
        }
        put(out, self.target_switch_cost.to_bits());
        put(out, self.target_keep_bonus.to_bits());
        put(out, self.target_min_commit);
    }

    /// Read the binary form written by [`Self::encode`] (not validated here).
    pub(crate) fn decode(r: &mut crate::brain::ByteReader<'_>, actions: usize) -> Result<Self> {
        let mut c = Self::empty(actions);
        let n = r.read_u32()? as usize;
        if n > MAX_TOKEN_POOLS {
            return Err(CoreError::InvalidBrain("too many token pools"));
        }
        for _ in 0..n {
            let name = r.read_name()?;
            let max = r.read_u32()?;
            let per_target = match r.read_u32()? {
                0 => false,
                1 => true,
                _ => return Err(CoreError::InvalidBrain("bad per_target flag")),
            };
            c.tokens.push(TokenPool {
                name,
                max,
                per_target,
            });
        }
        for v in 0..actions {
            c.needs_token[v] = r.read_u32()?;
            c.token_priority[v] = r.read_u32()?;
        }
        let n = r.read_u32()? as usize;
        if n > MAX_ROLES {
            return Err(CoreError::InvalidBrain("too many roles"));
        }
        for _ in 0..n {
            let name = r.read_name()?;
            let max = r.read_u32()?;
            let prefer = r.read_u32()?;
            c.roles.push(RoleDef { name, max, prefer });
        }
        c.role_switch_cost = f32::from_bits(r.read_u32()?);
        let n = r.read_u32()? as usize;
        if n > actions.saturating_mul(MAX_ROLES) {
            return Err(CoreError::InvalidBrain("too many role_bias lines"));
        }
        for _ in 0..n {
            c.role_biases.push(RoleBias {
                action: r.read_u32()?,
                role: r.read_u32()?,
                bias: f32::from_bits(r.read_u32()?),
            });
        }
        for m in &mut c.only_roles[..actions] {
            *m = r.read_u32()?;
        }
        c.target_switch_cost = f32::from_bits(r.read_u32()?);
        c.target_keep_bonus = f32::from_bits(r.read_u32()?);
        c.target_min_commit = r.read_u32()?;
        Ok(c)
    }
}

/// One NPC's squad state for [`crate::CpuThinker::think_squad`]: the game
/// keeps one per NPC, beside its [`crate::Decision`], and passes it back
/// every pulse. `#[repr(C)]`, the same layout as the C ABI's `EktSquadRow`.
///
/// Start every NPC with [`SquadRow::default`] (C: every id `EKT_NO_ID`,
/// every age 0) and its `squad_id`; after that the engine writes every
/// field but `squad_id`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SquadRow {
    /// Input: the squad this NPC belongs to this pulse (any game number).
    /// Rows of one batch with the same `squad_id` share out the brain's
    /// roles. [`NO_ID`]: no squad, so no role.
    pub squad_id: u32,
    /// In/out: the role this NPC holds (index of the brain's `role` lines),
    /// or [`NO_ID`].
    pub role_id: u32,
    /// In/out: pulses it has held `role_id` (`0` = it got it this pulse).
    pub role_age_pulses: u32,
    /// In/out: the token pool this NPC holds a token of (index of the
    /// brain's `token` lines), or [`NO_ID`]. A row that holds one keeps it
    /// next pulse first, while it still wants the pool (per target: at the
    /// same target).
    pub token_id: u32,
    /// In/out: the target this NPC aims at (its decision's `target_id`), or
    /// [`NO_ID`]; what the brain's target hysteresis keeps it on.
    pub target_id: u32,
    /// In/out: pulses it has aimed at `target_id` (`0` = since this pulse).
    pub target_age_pulses: u32,
    /// Reserved, must be 0: a row with a non-zero word fails (it keeps its
    /// decision and squad state), so a game built for a later version is
    /// never silently misread.
    pub reserved: [u32; 2],
}

impl Default for SquadRow {
    fn default() -> Self {
        Self {
            squad_id: NO_ID,
            role_id: NO_ID,
            role_age_pulses: 0,
            token_id: NO_ID,
            target_id: NO_ID,
            target_age_pulses: 0,
            reserved: [0; 2],
        }
    }
}

/// `f32` ranking key without NaN (NaN ranks last), totally ordered.
fn key(v: f32) -> f32 {
    if v.is_nan() {
        f32::NEG_INFINITY
    } else {
        v
    }
}

/// Deterministic FNV-1a 64-bit hash of a token pool name, used by [`SharedTokenBoard`]
/// so multiple role brains can share a token pool with zero heap allocations.
pub(crate) fn pool_name_hash(name: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in name.as_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// Cross-brain token ledger shared across multiple [`crate::CpuThinker::think_squad_shared`]
/// calls in the same simulation pulse.
///
/// Pre-allocate with [`SharedTokenBoard::with_capacity`] once at startup and call
/// [`SharedTokenBoard::clear`] at the start of each pulse; `record` does not allocate
/// while capacity remains.
#[derive(Clone, Debug, Default)]
pub struct SharedTokenBoard {
    claims: Vec<(u64, u32, u32)>, // (pool_hash, target_id, count)
}

impl SharedTokenBoard {
    /// Create a board pre-allocated for `cap` distinct `(pool, target)` pairs.
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            claims: Vec::with_capacity(cap),
        }
    }

    /// Clear all claims for the next pulse while keeping allocated capacity.
    pub fn clear(&mut self) {
        self.claims.clear();
    }

    /// All `(pool_hash, target_id, count)` claims currently held on the board.
    pub fn claims(&self) -> &[(u64, u32, u32)] {
        &self.claims
    }

    /// Construct a board pre-populated with recorded `(pool_hash, target_id, count)` claims.
    pub(crate) fn from_claims(claims: Vec<(u64, u32, u32)>) -> Self {
        Self { claims }
    }

    /// Number of tokens already claimed for `(pool_name, target_id)` this pulse.
    pub fn count(&self, pool_name: &str, target_id: u32) -> u32 {
        self.count_hash(pool_name_hash(pool_name), target_id)
    }

    pub(crate) fn count_hash(&self, pool_hash: u64, target_id: u32) -> u32 {
        self.claims
            .iter()
            .find(|&&(p, t, _)| p == pool_hash && t == target_id)
            .map_or(0, |&(_, _, c)| c)
    }

    pub(crate) fn record_hash(&mut self, pool_hash: u64, target_id: u32) {
        if let Some(entry) = self
            .claims
            .iter_mut()
            .find(|&&mut (p, t, _)| p == pool_hash && t == target_id)
        {
            entry.2 = entry.2.saturating_add(1);
        } else {
            self.claims.push((pool_hash, target_id, 1));
        }
    }
}

/// Assign every squad member of the batch a role, deterministically.
///
/// `members` is scratch of at least `rows.len()` entries; `prefer(r, f)`
/// returns feature `f` of row `r`; `valid[r]` says the row is decided this
/// call. `out_role[r]` gets each valid squad row's role ([`NO_ID`] for a row
/// left without one, or not in a squad); an invalid row keeps its old one.
pub(crate) fn assign_roles(
    c: &Coordination,
    rows: &[SquadRow],
    npc_ids: impl Fn(usize) -> u32,
    prefer: impl Fn(usize, u32) -> f32,
    valid: &[bool],
    members: &mut [u32],
    out_role: &mut [u32],
) {
    let mut n = 0usize;
    for (r, s) in rows.iter().enumerate() {
        if !valid[r] {
            out_role[r] = s.role_id;
            continue;
        }
        out_role[r] = NO_ID;
        if s.squad_id != NO_ID && !c.roles.is_empty() {
            members[n] = r as u32;
            n += 1;
        }
    }
    let members = &mut members[..n];
    // Squads in id order, members in npc order: independent of row order.
    members.sort_unstable_by_key(|&r| (rows[r as usize].squad_id, npc_ids(r as usize), r));
    let mut s = 0usize;
    while s < members.len() {
        let sid = rows[members[s] as usize].squad_id;
        let mut e = s + 1;
        while e < members.len() && rows[members[e] as usize].squad_id == sid {
            e += 1;
        }
        let group = &mut members[s..e];
        let mut left = group.len();
        for (ri, role) in c.roles.iter().enumerate() {
            if left == 0 {
                break;
            }
            if role.max == NO_ID {
                for &r in group.iter() {
                    if out_role[r as usize] == NO_ID {
                        out_role[r as usize] = ri as u32;
                    }
                }
                left = 0;
                break;
            }
            let rank = |r: u32| -> f32 {
                let r = r as usize;
                let base = if role.prefer == NO_ID {
                    0.0
                } else {
                    key(prefer(r, role.prefer))
                };
                if rows[r].role_id == ri as u32 && c.role_switch_cost > 0.0 {
                    base + c.role_switch_cost
                } else {
                    base
                }
            };
            // Unplaced members first, best rank first, then lowest npc_id.
            group.sort_unstable_by(|&x, &y| {
                let px = out_role[x as usize] != NO_ID;
                let py = out_role[y as usize] != NO_ID;
                px.cmp(&py)
                    .then_with(|| rank(y).total_cmp(&rank(x)))
                    .then_with(|| npc_ids(x as usize).cmp(&npc_ids(y as usize)))
                    .then_with(|| x.cmp(&y))
            });
            let take = (role.max as usize).min(left);
            for &r in &group[..take] {
                out_role[r as usize] = ri as u32;
            }
            left -= take;
        }
        s = e;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn roles(defs: &[(&str, u32, u32)]) -> Coordination {
        let mut c = Coordination::empty(1);
        c.roles = defs
            .iter()
            .map(|&(n, max, prefer)| RoleDef {
                name: n.to_owned(),
                max,
                prefer,
            })
            .collect();
        c
    }

    fn run(c: &Coordination, rows: &[SquadRow], feat: &[f32]) -> Vec<u32> {
        let mut scratch = vec![0u32; rows.len()];
        let mut out = vec![0u32; rows.len()];
        let valid = vec![true; rows.len()];
        assign_roles(
            c,
            rows,
            |r| 100 + r as u32,
            |r, _| feat[r],
            &valid,
            &mut scratch,
            &mut out,
        );
        out
    }

    #[test]
    fn roles_fill_in_order_and_the_open_role_takes_the_rest() {
        let c = roles(&[
            ("leader", 1, 0),
            ("flanker", 2, 0),
            ("support", NO_ID, NO_ID),
        ]);
        let rows = vec![
            SquadRow {
                squad_id: 7,
                ..SquadRow::default()
            };
            6
        ];
        let out = run(&c, &rows, &[0.1, 0.9, 0.5, 0.7, 0.2, 0.3]);
        assert_eq!(out, vec![2, 0, 1, 1, 2, 2]);
    }

    #[test]
    fn the_holder_keeps_a_role_against_a_small_lead() {
        let mut c = roles(&[("leader", 1, 0), ("rest", NO_ID, NO_ID)]);
        c.role_switch_cost = 0.5;
        let mut rows = vec![
            SquadRow {
                squad_id: 1,
                ..SquadRow::default()
            };
            2
        ];
        rows[0].role_id = 0;
        assert_eq!(run(&c, &rows, &[0.5, 0.8]), vec![0, 1]);
        assert_eq!(run(&c, &rows, &[0.5, 1.2]), vec![1, 0]);
    }

    #[test]
    fn no_squad_no_role_and_no_open_role_leaves_members_out() {
        let c = roles(&[("leader", 1, NO_ID)]);
        let mut rows = vec![
            SquadRow {
                squad_id: 3,
                ..SquadRow::default()
            };
            3
        ];
        rows[2].squad_id = NO_ID;
        // Lowest npc_id wins without a prefer feature.
        assert_eq!(run(&c, &rows, &[0.0; 3]), vec![0, NO_ID, NO_ID]);
    }
}
