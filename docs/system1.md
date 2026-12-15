# System 1 Decision Engine (`System1Engine`)

**Fatelock** is a domain-agnostic, deterministic **System 1** fast reflex, utility, and bounded-planning runtime designed to run every tick inside a caller-controlled time budget while paired asynchronously with a slow **System 2** planner (an LLM, cloud optimizer, game director, or human operator).

```text
Slow Loop (System 2: LLM / Optimizer / Operator)
  ├─ sets 64-bit world facts:      engine.set_facts(slot, facts_mask)
  ├─ appends discrete event ids:   engine.push_event(slot, event_id)
  └─ hot-swaps updated policies:   engine.stage_policy(...) -> engine.commit_policy_swap()
           │
           ▼
Fast Loop (System 1: sub-millisecond, zero heap allocation per pulse)
  └─ engine.pulse(pulse, &telemetry, &units, &slots, ...)
       ├── 1. ObservationAdapter: normalizes raw telemetry; isolates +/-Inf & short rows
       ├── 2. LifeTable + plan auto: bounded A* (<= 8 steps, <= 64 facts) tracks goal plan
       ├── 3. CpuThinker: evaluates named utility curves + hysteresis (switch_cost)
       └── 4. Safety Supervisor: closed legal_verbs, confidence safe_action, interrupt -> survive_action
```

## Why This Beats Cloud/LLM Calls (Like JEV) for Real-Time Control

| Guarantee | Hosted / LLM Call | `System1Engine` |
|---|---|---|
| **Latency** | Hundreds of milliseconds over network | **Sub-millisecond local batch** (`ekt-core`), zero allocation per pulse |
| **Determinism** | Probabilistic | **Bit-identical** across x86_64, ARM64, and WASM (`snapshot` / `decisions_hash`) |
| **Action Safety** | Must be validated after roundtrip | **Closed legal action list** (`legal_verbs`), `confidence_threshold`, microsecond `interrupt` override |
| **Stale World Guard** | Ad-hoc request IDs | Built-in monotonic `state_version` echo (`apply_if_current`) |
| **Offline Training** | Cloud fine-tuning | Zero-allocation `TrainLog` ring + deterministic least-squares `train_policy` back to readable `.brain` text |

## C ABI Compatibility

`System1Engine` composes Fatelock's frozen 1.0 core (`include/ekt_core.h`: `ekt_brain_*`, `ekt_adapter_*`, `ekt_think`, `ekt_life_*`, `ekt_snapshot`, `ekt_restore`, `ekt_decisions_hash`, `ekt_replay_*`, `ekt_sync_*`) without breaking any C struct layout, signature, or `DECISION_MATH_VERSION` golden invariant. See `crates/ekit-core/tests/system1.rs` for an end-to-end autonomic controller workflow.
