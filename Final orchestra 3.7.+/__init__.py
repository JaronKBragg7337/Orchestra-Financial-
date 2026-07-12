"""Reading 2: Orchestra v3.7 Behavioral Simulation

A complete deterministic simulation of Keth's social and economic ecosystem.
"""

__version__ = "1.0.0"

# --------------------------------------------------------------------------- #
#  Constants (always safe to import)
# --------------------------------------------------------------------------- #
try:
    from reading2.constants import (
        RINGS,
        AI_DEFINITIONS,
        NPC_TYPE_DISTRIBUTION,
        RING_NPC_DISTRIBUTION,
        VIBRANCY_DECAY_RATE,
        SATURATION_VIEWER_HOURS,
        BASE_AMPLITUDE_FACTOR,
        TICKS_PER_DAY,
        HOURS_PER_TICK,
        SIM_DAYS_PER_SEASON,
        SEASONS_PER_CHAPTER,
        ENTROPY_FREQUENCY,
        RED_QUEEN_THRESHOLD,
        PULSE_STORM_BASE_PROB,
        DISCOVERY_BOUNTY_BASE,
        SPECIALIZATION_BONUS_CAP,
        SPECIALIZATION_BONUS_PER_DAY,
        DEFAULT_DIMENSIONS,
    )
except ImportError:  # pragma: no cover – sibling module not yet written
    pass  # type: ignore[misc]

# --------------------------------------------------------------------------- #
#  Data structures
# --------------------------------------------------------------------------- #
try:
    from reading2.world_state import RingState, NPC, SimAI, WorldState
except ImportError:  # pragma: no cover
    pass  # type: ignore[misc]

# --------------------------------------------------------------------------- #
#  Configuration
# --------------------------------------------------------------------------- #
try:
    from reading2.config_engine import ConfigurationEngine, validate_config
except ImportError:  # pragma: no cover
    pass  # type: ignore[misc]

# --------------------------------------------------------------------------- #
#  Economy engine
# --------------------------------------------------------------------------- #
try:
    from reading2.economy import (
        apply_decay,
        compute_pulse_amplitude,
        distribute_harvest,
        update_price_anchors,
        update_pressure_scores,
        resolve_trades,
        compute_cli,
        apply_treasury_changes,
        check_inflation_deflation,
    )
except ImportError:  # pragma: no cover
    pass  # type: ignore[misc]

# --------------------------------------------------------------------------- #
#  NPC substrate
# --------------------------------------------------------------------------- #
try:
    from reading2.npc import (
        create_npcs,
        npc_tick,
        compute_utility,
        evaluate_migration,
        apply_subsistence_cost,
        process_lifecycle,
        compute_aggregate_metrics,
    )
except ImportError:  # pragma: no cover
    pass  # type: ignore[misc]

# --------------------------------------------------------------------------- #
#  AI layer
# --------------------------------------------------------------------------- #
try:
    from reading2.ai import (
        create_ais,
        ai_turn,
        select_action,
        compute_goal_weights,
        update_relationships,
        get_available_actions,
        apply_action_cost,
    )
except ImportError:  # pragma: no cover
    pass  # type: ignore[misc]

# --------------------------------------------------------------------------- #
#  Simulation engine
# --------------------------------------------------------------------------- #
try:
    from reading2.sim_engine import (
        initialize_world,
        run_tick,
        run_sim_day,
        run_simulation,
        check_season_boundary,
        check_covenant,
    )
except ImportError:  # pragma: no cover
    pass  # type: ignore[misc]

# --------------------------------------------------------------------------- #
#  Event system
# --------------------------------------------------------------------------- #
try:
    from reading2.events import (
        check_events,
        trigger_pulse_storm,
        trigger_engine_flare,
        trigger_discovery,
        trigger_market_collapse,
        trigger_syzygy,
        entropy_engine,
        compute_event_significance,
    )
except ImportError:  # pragma: no cover
    pass  # type: ignore[misc]

# --------------------------------------------------------------------------- #
#  Viewer / output layer  (this module is guaranteed to exist)
# --------------------------------------------------------------------------- #
from reading2.viewer import (
    log_tick,
    log_event,
    log_ai_action,
    generate_snapshot,
    finalize_logs,
)
