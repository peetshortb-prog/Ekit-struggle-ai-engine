//! Hot-swap through the helper process: [`RemoteSlots`].
//!
//! The in-process [`BrainSlots`] holds two brain + adapter pairs and flips
//! between them at a pulse boundary after a checked stage (compatibility,
//! held-out replay). Through the host the same pair is loaded twice: once
//! here, for the stage check (the client parses the texts anyway), and once
//! in the host, where the thinker runs. [`RemoteSlots`] keeps both in step:
//! `stage_text` checks locally and loads the new pair into a second host
//! brain slot; `flip` swaps which slot [`RemoteSlots::live`] names. Nothing
//! is sent at the flip, so it is as cheap as in-process; the game keeps
//! calling [`RemoteEngine::think`] (or the budget / life variants) on
//! `live()`. A respawn re-loads both slots, so the live brain survives a
//! host loss.

use zephyr_ai_core::{BrainSlots, NpcCandidates, StageReport};

use crate::client::{RemoteBrain, RemoteBrainOptions, RemoteEngine, RemoteError, Result};

/// Two host brain slots with a checked, boundary-only flip. See the module docs.
pub struct RemoteSlots {
    check: BrainSlots,
    opts: RemoteBrainOptions,
    /// Host slots: `[live, inactive]` after every flip; `inactive` is `None`
    /// until the first stage.
    live: RemoteBrain,
    inactive: Option<RemoteBrain>,
    staged: bool,
}

impl RemoteSlots {
    /// Load the live pair into the host and keep a copy here with the
    /// held-out replay rows (see [`BrainSlots::new`] for the row rules).
    /// `opts` sizes both host slots (threads, batch, traces).
    pub fn new(
        engine: &mut RemoteEngine,
        brain_text: &str,
        adapter_text: &str,
        replay_raw: &[f32],
        row_stride: usize,
        replay: &[NpcCandidates],
        opts: &RemoteBrainOptions,
    ) -> Result<Self> {
        let brain = zephyr_ai_core::Brain::from_text(brain_text).map_err(core_err)?;
        let adapter = zephyr_ai_core::ObservationAdapter::from_text(adapter_text, &brain)
            .map_err(core_err)?;
        let check =
            BrainSlots::new(brain, adapter, replay_raw, row_stride, replay).map_err(core_err)?;
        let live = engine.load_brain_with(brain_text, Some(adapter_text), opts)?;
        Ok(Self {
            check,
            opts: *opts,
            live,
            inactive: None,
            staged: false,
        })
    }

    /// The host slot the game thinks with.
    pub fn live(&self) -> RemoteBrain {
        self.live
    }

    /// Flips so far (`BrainSlots::generation`).
    pub fn generation(&self) -> u64 {
        self.check.generation()
    }

    /// Whether a pair is staged for the next [`Self::flip`].
    pub fn has_staged(&self) -> bool {
        self.staged
    }

    /// The local copy of the pairs (live brain, adapter, slot queries).
    pub fn slots(&self) -> &BrainSlots {
        &self.check
    }

    /// Check a new pair against the live one ([`BrainSlots::stage`]) and, if
    /// it passes, load it into the host's inactive slot. Off the tick and
    /// off the pulse: it parses, replays and waits for the host's answer. On
    /// any error nothing is staged and the live slot is untouched.
    pub fn stage_text(
        &mut self,
        engine: &mut RemoteEngine,
        brain_text: &str,
        adapter_text: &str,
    ) -> Result<StageReport> {
        self.staged = false;
        let rep = self
            .check
            .stage_text(brain_text, adapter_text)
            .map_err(core_err)?;
        // Free the inactive slot (a pair staged earlier, or the pair before
        // the last flip), then load the new one.
        if let Some(old) = self.inactive {
            if let Err(e) = engine.unload_brain(old) {
                self.check.discard_staged();
                return Err(e);
            }
            self.inactive = None;
        }
        match engine.load_brain_with(brain_text, Some(adapter_text), &self.opts) {
            Ok(b) => {
                self.inactive = Some(b);
                self.staged = true;
                Ok(rep)
            }
            Err(e) => {
                self.check.discard_staged();
                Err(e)
            }
        }
    }

    /// Drop a staged pair without flipping (the host slot is kept and
    /// overwritten by the next stage).
    pub fn discard_staged(&mut self) {
        self.staged = false;
        self.check.discard_staged();
    }

    /// At a pulse boundary: make the staged pair live. Returns whether it
    /// flipped. Sends nothing; allocates nothing.
    pub fn flip(&mut self) -> bool {
        if !self.staged {
            return false;
        }
        let Some(new_live) = self.inactive else {
            return false;
        };
        self.check.flip();
        self.inactive = Some(self.live);
        self.live = new_live;
        self.staged = false;
        true
    }

    /// Unload both host slots.
    pub fn unload(self, engine: &mut RemoteEngine) -> Result<()> {
        let first = engine.unload_brain(self.live);
        let second = match self.inactive {
            Some(b) => engine.unload_brain(b),
            None => Ok(()),
        };
        first.and(second)
    }
}

fn core_err(e: zephyr_ai_core::CoreError) -> RemoteError {
    RemoteError::Host {
        code: crate::proto::code::INVALID_ARGUMENT,
        message: e.to_string(),
    }
}
