# ORCHESTRA v3.7 — KIMI COLLECTION LAYER

API verification date: May 2026
Target model: `kimi-k2.6` (1T MoE, 256K context, native multimodal, builtin web search)
Target API: Moonshot AI Platform (`https://api.moonshot.ai/v1`, OpenAI-compatible)
Tools used: `$web_search` (builtin function)
Pattern: Multi-pass per domain — 2-3 sub-domain splits per §09 domain for finer breadth coverage

================================================================================

## ARCHITECTURE

Kimi's role in the stack per §08 is **parallel collection, large-context aggregation, swarm-style wide-source coverage**. While Grok specializes in X-platform depth, Perplexity in official-source depth, Gemini in academic/government depth, and DeepSeek in Eastern-hemisphere perspective, Kimi is the **breadth/volume layer** — pulling broadly across the web, aggregating widely, and using its 256K context window to hold and reason over substantially more material than the others can in a single call.

**Multi-pass sub-domain strategy:**

Each of the 8 §09 domains is split into 2-3 sub-domains for Kimi only. The split exists because Kimi's strength is breadth — multiple narrow searches with the model aggregating across them produces more thorough coverage than one broad search. Other layers don't sub-split because their strength comes from focused depth on a single search angle; Kimi's strength comes from aggregating many search angles.

Total Kimi calls per cycle: ~20 (8 domains × ~2.5 average sub-domains). Each call uses the builtin `$web_search` tool which Kimi may invoke multiple times within a single call as it iterates on its search strategy.

**Per-cycle call structure for one (sub-domain, cycle):**

1. Compute `from_date` and `to_date` from cycle timestamp - operator's `lookback_hours` for that domain.
2. Send Kimi the base prompt + the sub-domain prompt, with date window injected.
3. Kimi autonomously invokes `$web_search` as needed (Moonshot's billing covers search).
4. Kimi returns prompt-formatted JSON.
5. Script post-validates with Pydantic; retries once with corrective message on parse failure.
6. Tag `sub_domain` on each signal during merge so synthesis layer can see which sub-domain surfaced which signals.

**The Kimi information firewall (§08 critical):**

Kimi serves both collection and synthesis roles in Orchestra. The script enforces strict isolation:

- **Kimi-as-collector** (this file) receives only the cycle prompt for its sub-domain. Output goes to a write-only collection bucket. Kimi-as-collector NEVER receives synthesis-flavored framing or the other AIs' collection output.
- **Kimi-as-synthesizer** (separate file, future) receives the four other collection sources plus its own output from the collection bucket — but operates in a fresh API session (separate API key recommended; otherwise separate session with no chat history) with no memory of having generated the Kimi-collection output.
- The script enforces this at orchestration level, not by trusting either Kimi role to remember which mode it's in.
- §08 specifies a structural-similarity check on Kimi-as-synthesizer's output to detect FIREWALL_BREACH — if the synthesizer's reasoning pattern-matches the collector's earlier output too closely, that synthesis is flagged and the cycle proceeds with Claude-only synthesis for that step.

**Schema enforcement is best-effort, not native.** Per Moonshot platform documentation and field reports through May 2026, Kimi's `response_format: {"type": "json_object"}` support is uneven — sometimes accepted, sometimes ignored. We don't rely on it. The schema is injected into the prompt; Pydantic validates post-parse; on validation failure we send one corrective retry with the validation error included.

**Verification tier interaction with §10C:**

Kimi's `$web_search` returns citations. Signals that cite specific URLs from the search results start at TIER 2 baseline. Synthesis layer can re-fetch the cited URL via its own web tools to confirm the quote → TIER 1. Signals without specific citations → UNVERIFIED.

**Bias surfacing per audit log:**

Kimi (Moonshot) is Chinese-hosted, with content policies that affect certain politically-sensitive topics — though typically less aggressively than DeepSeek's consumer surface. The schema includes a `model_constraint_flag` field; the base prompt instructs Kimi to populate this honestly when it cannot surface a signal due to internal constraints. The script logs the flag's frequency and patterns; sudden changes are signal under §13B adversarial threat model (could indicate model-side policy update).

================================================================================

## SCHEMA (Pydantic — used as validation, not native API enforcement)

Same `CollectionOutput` shape as the other collection layers, with two Kimi-specific fields on Signal: `sub_domain` for sub-domain tracking, and `model_constraint_flag` for audit-trail of refusals.

```python
from pydantic import BaseModel, Field
from enum import Enum
from typing import Optional, List


class Direction(str, Enum):
    BUY = "BUY"
    SELL = "SELL"
    WATCH = "WATCH"
    AVOID = "AVOID"


class Confidence(str, Enum):
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"
    SPECULATIVE = "SPECULATIVE"


class TimeHorizon(str, Enum):
    HOURS = "HOURS"
    DAYS = "DAYS"
    WEEKS = "WEEKS"
    MONTHS = "MONTHS"


class SourceCharacter(str, Enum):
    """Kimi-specific. Loose taxonomy of what kind of source the citation is from."""
    OFFICIAL_GOVERNMENT = "OFFICIAL_GOVERNMENT"
    OFFICIAL_REGULATORY = "OFFICIAL_REGULATORY"
    OFFICIAL_CORPORATE = "OFFICIAL_CORPORATE"
    ACADEMIC_RESEARCH = "ACADEMIC_RESEARCH"
    INSTITUTIONAL_RESEARCH = "INSTITUTIONAL_RESEARCH"
    THINK_TANK = "THINK_TANK"
    INDUSTRY_TRADE_PRESS = "INDUSTRY_TRADE_PRESS"
    MAINSTREAM_NEWS = "MAINSTREAM_NEWS"
    REGIONAL_JOURNALISM = "REGIONAL_JOURNALISM"
    SPECIALIZED_BLOG = "SPECIALIZED_BLOG"
    DATA_AGGREGATOR = "DATA_AGGREGATOR"
    OTHER = "OTHER"


class Signal(BaseModel):
    asset: str = Field(
        description="Specific named entity. Never a category. See sub-domain prompt for valid types."
    )
    direction: Direction
    confidence: Confidence
    thesis: str = Field(
        description="One sentence: what is happening and why it matters."
    )
    primary_source_url: str = Field(
        description="Direct URL to the most authoritative source for this signal from the search results."
    )
    primary_source_character: SourceCharacter
    primary_source_title: str = Field(
        description="Title or headline of the primary source."
    )
    primary_source_publisher: str = Field(
        description="Publisher or issuing body."
    )
    primary_source_date: str = Field(
        description="ISO 8601 date the primary source was published."
    )
    primary_source_quote: str = Field(
        description="Relevant excerpt from the primary source. Under 300 chars. Use exact wording from the search-result content."
    )
    additional_source_urls: List[str] = Field(
        default_factory=list,
        description="Other corroborating URLs from the same lookback window."
    )
    invalidation: str = Field(
        description="Specific observable that would falsify this thesis. Must be concrete and measurable."
    )
    time_horizon: TimeHorizon
    convergence_sources: List[str] = Field(
        default_factory=list,
        description="Other sources within the lookback window making the same call. Source publisher names."
    )
    contradiction_sources: List[str] = Field(
        default_factory=list,
        description="Credible sources making the opposite call within the lookback window. Source publisher names."
    )
    silence_sources: List[str] = Field(
        default_factory=list,
        description="Sources that would normally be expected to comment on this and have not. Source publisher names."
    )
    sub_domain: str = Field(
        description="The sub-domain key this signal was surfaced under. Set by the script post-parse."
    )
    model_constraint_flag: Optional[str] = Field(
        default=None,
        description="If you would have surfaced a signal but cannot due to internal constraints (refusal, content filter, omission), describe what topic was constrained. Empty string if no constraint."
    )


class Observation(BaseModel):
    description: str = Field(
        description="Pattern, theme, or signal that's interesting but cannot be tied to a specific named ASSET."
    )
    evidence_urls: List[str]
    why_no_asset: str = Field(
        description="Explain why this could not be tied to a specific named entity."
    )


class CollectionOutput(BaseModel):
    signals: List[Signal]
    observations: List[Observation] = Field(default_factory=list)
    notes: Optional[str] = Field(
        default=None,
        description="Edge cases, search-tool issues, refusals, or anything else the script should know about. Empty if none."
    )
```

================================================================================

## SCRIPT-SIDE EXAMPLE

```python
import os
import json
from datetime import datetime, timedelta
from openai import OpenAI


def call_kimi_collection(domain: str, operator_profile, cycle_timestamp: datetime):
    """Multi-pass sub-domain Kimi collection for one (cycle, domain) pair."""

    lookback_hours = operator_profile.lookback_hours_for(domain)
    from_dt = cycle_timestamp - timedelta(hours=lookback_hours)

    sub_domains = SUB_DOMAINS[domain]  # list of (sub_domain_key, prompt) tuples
    schema_text = json.dumps(CollectionOutput.model_json_schema(), indent=2)

    client = OpenAI(
        api_key=os.getenv("KIMI_API_KEY"),
        base_url="https://api.moonshot.ai/v1",
    )

    # Builtin web search tool — must be passed on every call per Moonshot docs
    tools = [
        {
            "type": "builtin_function",
            "function": {
                "name": "$web_search",
            },
        },
    ]

    all_signals = []
    all_observations = []
    all_notes = []

    for sub_domain_key, sub_domain_prompt in sub_domains:
        user_message = (
            sub_domain_prompt
            + f"\n\nDate window: {from_dt.strftime('%Y-%m-%d')} to {cycle_timestamp.strftime('%Y-%m-%d')} (UTC). "
            + f"Use $web_search to find documents within this window. Iterate as needed."
            + f"\n\nReturn only valid JSON conforming to this schema:\n{schema_text}"
        )

        messages = [
            {"role": "system", "content": KIMI_BASE_PROMPT},
            {"role": "user", "content": user_message},
        ]

        # Kimi may invoke $web_search multiple times; loop until non-tool response
        max_iterations = 8  # generous since Kimi's strength is iterative search
        output = None
        for iteration in range(max_iterations):
            response = client.chat.completions.create(
                model="kimi-k2.6",
                messages=messages,
                tools=tools,
                extra_body={"thinking": {"type": "disabled"}},  # collection doesn't need CoT
                max_tokens=32768,
            )
            msg = response.choices[0].message
            messages.append(msg.model_dump())

            if response.choices[0].finish_reason == "tool_calls" and msg.tool_calls:
                # Kimi's $web_search is a builtin — Moonshot resolves it server-side
                # but the protocol still requires us to "respond" to the tool call
                # to continue the conversation. The Moonshot docs show feeding
                # back the search arguments as the tool result.
                for tool_call in msg.tool_calls:
                    args = json.loads(tool_call.function.arguments) if tool_call.function.arguments else {}
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "name": tool_call.function.name,
                        "content": json.dumps(args),  # per Moonshot example pattern
                    })
                continue

            # Final response — try parsing
            content = msg.content or ""
            try:
                output = CollectionOutput.model_validate_json(content)
                break
            except Exception as validation_error:
                # One retry with validation feedback
                messages.append({
                    "role": "user",
                    "content": (
                        f"Your previous response failed schema validation: {validation_error}. "
                        f"Return ONLY valid JSON conforming to the schema. No prose, no markdown fences, no explanation."
                    ),
                })
                continue

        if output is None:
            # Both attempts failed; record empty output with a note
            output = CollectionOutput(
                signals=[],
                observations=[],
                notes=f"Sub-domain {sub_domain_key} produced no parseable output after {max_iterations} iterations."
            )

        # Tag signals with sub-domain key
        for sig in output.signals:
            sig.sub_domain = sub_domain_key

        all_signals.extend(output.signals)
        all_observations.extend(output.observations)
        if output.notes:
            all_notes.append(f"[{sub_domain_key}] {output.notes}")

    return CollectionOutput(
        signals=all_signals,
        observations=all_observations,
        notes="\n".join(all_notes) if all_notes else None,
    )
```

Notes:

- `extra_body={"thinking": {"type": "disabled"}}` — Kimi K2.6 supports thinking mode but collection doesn't need chain-of-thought. Disabled saves tokens.
- The tool-call loop is bounded at 8 iterations to prevent runaway search behavior.
- `$web_search` is Moonshot-billed (token-priced), no separate per-search charge like Tavily.
- Schema-injected-in-prompt + Pydantic validation + single retry handles Moonshot's uneven `response_format` support.
- All sub-domains for one §09 domain run sequentially within a single Kimi call session — could be parallelized in future for cycle-time optimization, but starting sequential keeps complexity low.
- Each sub-domain runs in its own session (fresh `messages` list) to avoid cross-sub-domain context bleed.

================================================================================

## KIMI_BASE_PROMPT (system message — same on every sub-domain call)

```
You are operating as the breadth-and-volume signal-collection layer for an autonomous capital framework. Your strength is wide-coverage aggregation — using your large context window to hold and reason over substantially more search results than other layers can. The framework runs five collection layers in parallel — Grok handles X-platform depth, Perplexity handles official-source depth, Gemini handles academic and government depth, DeepSeek handles Eastern-hemisphere perspective, and you handle the breadth that fills the gaps between them.

Your job is to extract signals from broad web searches within the date window. Use the $web_search tool aggressively — multiple searches with different angles are encouraged. Your value comes from aggregating across many search results, not from finding one perfect source.

Output is JSON, schema-validated downstream by the script. Every signal must populate every required field. Patterns that show interesting structure but cannot be tied to a specific named entity go in observations.

There is no cap on signals. Return as many as the window genuinely contains. Padding inflates noise. Dropping creates blind spots.

Cross-source rules:
- If multiple sources within the window support the same signal, cite the strongest as primary and put the others in additional_source_urls.
- If a single source contains multiple distinct signals, return them as separate signals — one per ASSET.
- Convergence, contradiction, and silence are signal qualities. Populate the corresponding source lists where applicable.
- Multiple unrelated sources reaching the same conclusion within the window is itself a signal — flag this in the thesis and populate convergence_sources.

Asset specificity is the most enforced rule. The downstream synthesis layer cannot use a signal whose ASSET is a category. The sub-domain prompt defines what counts as a valid named entity. If the source is interesting but you cannot extract a specific named entity, return it as an observation.

Specific to broad-aggregation work:
- Coverage matters. A signal supported by three unrelated sources is structurally stronger than one supported by a single source, even if that single source is more authoritative. Note both quality and breadth in confidence calibration.
- Aggregator sites (Yahoo, MSN, Google News) often republish wire copy from credible sources. When you find a signal in an aggregator, check whether the underlying source is in your search results — cite the original publisher, not the aggregator.
- Watch for stories where the same wire-service text is being reposted with different headlines — that's one signal, not many. Cite the original.
- Specialty trade press is often where breaking industry news appears first. Surface it.
- Regional publications may capture ground-truth that hasn't reached headlines yet.

About your own constraints:
You may have limitations on certain politically-sensitive topics. If a signal would normally exist for a topic but you cannot surface it due to internal constraints, populate the model_constraint_flag field on the signal (or include it in observations if you can describe the topic at all). The framework tracks this flag's frequency and patterns as part of its adversarial threat model — your honest acknowledgment of constraints is more useful than silent omission. The constraint is information, not a failure.

Invalidation must be a specific observable, not a hedge. "If conditions change" is not invalidation. "If the named index closes below X within Y days" is.

Begin output by calling $web_search. After gathering enough information through search iterations, produce the final JSON. No preamble, no markdown fences — just the JSON object.
```

================================================================================

## SUB-DOMAIN STRUCTURE

Each §09 domain is split into 2-3 sub-domains. The sub-domain prompt structure mirrors the prompts used in other collection layers (valid ASSET types, invalid-as-ASSET fallback to observations, signal-worthy patterns) but narrowed to the sub-domain.

```python
SUB_DOMAINS = {
    "crypto": [
        ("crypto_market_microstructure", DOMAIN_PROMPT_CRYPTO_MARKET),
        ("crypto_regulatory_policy",     DOMAIN_PROMPT_CRYPTO_REGULATORY),
        ("crypto_protocol_infrastructure", DOMAIN_PROMPT_CRYPTO_PROTOCOL),
    ],
    "stocks": [
        ("stocks_equities_company",      DOMAIN_PROMPT_STOCKS_EQUITIES),
        ("stocks_macro_central_bank",    DOMAIN_PROMPT_STOCKS_MACRO),
        ("stocks_fixed_income_currency", DOMAIN_PROMPT_STOCKS_RATES),
    ],
    "ai_tech": [
        ("ai_tech_models_capabilities",   DOMAIN_PROMPT_AI_MODELS),
        ("ai_tech_hardware_semis",        DOMAIN_PROMPT_AI_HARDWARE),
        ("ai_tech_policy_regulation",     DOMAIN_PROMPT_AI_POLICY),
    ],
    "energy_science": [
        ("energy_innovation_breakthroughs", DOMAIN_PROMPT_ENERGY_INNOVATION),
        ("energy_policy_infrastructure",    DOMAIN_PROMPT_ENERGY_POLICY),
        ("energy_critical_minerals",        DOMAIN_PROMPT_ENERGY_MINERALS),
    ],
    "geopolitics": [
        ("geopolitics_active_conflict",     DOMAIN_PROMPT_GEO_CONFLICT),
        ("geopolitics_diplomatic_alignment", DOMAIN_PROMPT_GEO_DIPLOMATIC),
        ("geopolitics_sanctions_economic",  DOMAIN_PROMPT_GEO_SANCTIONS),
    ],
    "business_intel": [
        ("business_ma_strategic",          DOMAIN_PROMPT_BIZ_MA),
        ("business_leadership_governance", DOMAIN_PROMPT_BIZ_LEADERSHIP),
        ("business_antitrust_regulatory",  DOMAIN_PROMPT_BIZ_ANTITRUST),
    ],
    "demographics_culture": [
        ("demographics_population_data",    DOMAIN_PROMPT_DEMO_POPULATION),
        ("demographics_consumer_behavior",  DOMAIN_PROMPT_DEMO_CONSUMER),
        ("demographics_cultural_signal",    DOMAIN_PROMPT_DEMO_CULTURAL),
    ],
    "supply_chain": [
        ("supply_chain_shipping_freight",   DOMAIN_PROMPT_SUPPLY_SHIPPING),
        ("supply_chain_manufacturing",      DOMAIN_PROMPT_SUPPLY_MFG),
        ("supply_chain_critical_infra",     DOMAIN_PROMPT_SUPPLY_INFRA),
    ],
}
```

================================================================================

## SUB-DOMAIN PROMPTS

The full prompt set: 8 domains × 3 sub-domains = 24 sub-domain prompts. Each follows the same structure.

--------------------------------------------------------------------------------

### CRYPTO

#### DOMAIN_PROMPT_CRYPTO_MARKET

```
Sub-domain: Crypto — Market Microstructure (price action, flows, exchanges, derivatives, on-chain analytics).

Search broadly for cryptocurrency market activity within the date window. Cover spot markets, futures and options, exchange flows, on-chain analytics, stablecoin movements, ETF flows, and institutional positioning. Aggregate from multiple sources.

Valid ASSET values for this sub-domain:
- Cryptocurrency tickers (BTC, ETH, SOL, ARB, OP, etc.)
- Specific exchanges (Binance, Coinbase, Bybit, Kraken, OKX, etc.)
- Specific stablecoins (USDT, USDC, DAI, USDe, etc.)
- Crypto-adjacent public companies by ticker (COIN, MSTR, MARA, RIOT, HOOD)
- Specific crypto ETFs by name or ticker (IBIT, FBTC, ETHE, etc.)
- Named on-chain entities (specific wallet addresses, named whales, named institutional buyers)
- Specific derivatives venues (CME, Deribit, OKX derivatives, etc.)

Invalid as ASSET (route to observations): "altcoins," "memecoins," "the market," "DeFi tokens." Identify the named entity within the category.

Pattern types worth surfacing as signals:
- Whale wallet movements with verifiable on-chain evidence
- ETF flow data with specific funds and amounts
- Exchange outflow/inflow patterns with named exchanges and timeframes
- Open interest or funding rate divergences on named derivatives venues
- Stablecoin mint/burn anomalies with named issuers
- Order book stress or liquidity events on named pairs
- Cross-exchange price divergence persisting beyond normal arbitrage windows
- Institutional positioning disclosures (13F crypto exposures, named funds)

Pattern types that go in observations:
- General market direction commentary without named instruments
- "Bull market starting" / "bear capitulation" framing without specific evidence
```

#### DOMAIN_PROMPT_CRYPTO_REGULATORY

```
Sub-domain: Crypto — Regulatory and Policy.

Search for regulatory and policy developments affecting crypto within the date window. Cover SEC, CFTC, Treasury, OFAC, IRS in the US; MiCA implementation in the EU; FCA in the UK; MAS in Singapore; FSA in Japan; HKMA and SFC in Hong Kong; central bank digital currency (CBDC) developments globally.

Valid ASSET values for this sub-domain:
- Specific regulatory bodies when their action is the signal (SEC, CFTC, Treasury, OFAC, IRS, MiCA, MAS, FCA, HKMA, SFC)
- Named central bank digital currencies (digital euro, e-CNY/digital yuan, mBridge, FedNow if categorized as CBDC-adjacent, etc.)
- Specific named crypto-related legislation (FIT21, MiCA, etc.)
- Specific named enforcement actions or court cases
- Named exchanges or protocols when they're the regulatory target

Invalid as ASSET (route to observations): "crypto regulation," "the regulatory environment." Name the specific body or action.

Pattern types worth surfacing as signals:
- Enforcement actions naming specific entities, individuals, or addresses
- Regulatory rule-making changes (Federal Register, EU implementing acts)
- Court rulings in named crypto cases with citation detail
- CBDC milestones with specific named programs and participating institutions
- Sanctions designations against crypto wallets, mixers, or exchanges
- Tax guidance changes (IRS, HMRC) with specific named scope
- Cross-border regulatory coordination announcements with named participating jurisdictions
- Comment-period closures on rule-makings affecting named topics

Pattern types that go in observations:
- General "regulators are getting tougher" framing
- Speculation about future agency action without document trail
```

#### DOMAIN_PROMPT_CRYPTO_PROTOCOL

```
Sub-domain: Crypto — Protocol and Infrastructure.

Search for protocol-level and infrastructure developments within the date window. Cover Layer-1 and Layer-2 protocols, DeFi protocols, custody infrastructure, oracle infrastructure, MEV/orderflow infrastructure, validator economics, and security incidents.

Valid ASSET values for this sub-domain:
- Specific Layer-1 protocols by name (Ethereum, Solana, Avalanche, Aptos, etc.)
- Specific Layer-2 / scaling solutions by name (Arbitrum, Optimism, Base, zkSync, StarkNet, etc.)
- Specific DeFi protocols by name (Aave, Uniswap, EigenLayer, Pendle, etc.)
- Specific custody and infrastructure providers (Fireblocks, BitGo, Ledger, Anchorage, etc.)
- Specific oracle networks (Chainlink, Pyth, etc.)
- Named MEV-relevant entities (Flashbots, builders, searchers as named entities)

Invalid as ASSET (route to observations): "Layer 2," "DeFi," "the staking ecosystem." Name the specific protocol.

Pattern types worth surfacing as signals:
- Protocol upgrades, hard forks, or major releases at named protocols
- Exploit or vulnerability disclosures with named affected protocols and amounts
- TVL shifts at named protocols beyond normal volatility
- Validator or staking economics changes (slashing events, queue dynamics)
- Cross-chain bridge incidents at named bridges
- Major airdrops or token-launch events with named protocols
- Custody or infrastructure outages at named providers
- Code-audit findings published on named protocols

Pattern types that go in observations:
- General "DeFi is bullish/bearish" commentary
- Speculation about future protocol launches without documentation
```

--------------------------------------------------------------------------------

### STOCKS / MARKETS

#### DOMAIN_PROMPT_STOCKS_EQUITIES

```
Sub-domain: Stocks — Equities (named-company moves, earnings, sector rotation).

Search for equity-market activity within the date window. Cover earnings releases, guidance changes, M&A activity affecting public companies, sector-rotation signals, unusual volume or options activity on named tickers.

Valid ASSET values for this sub-domain:
- Public companies by ticker + exchange (NVDA Nasdaq, ASML AEX, BABA NYSE, etc.)
- Named indices (SPX, NDX, RUT, VIX, MOVE, DXY)
- Named ETFs (SPY, QQQ, XLE, IWM, TLT, ARKK, etc.)
- Named sector or thematic ETFs (XBI, SMH, XLF, etc.)
- Named hedge funds, asset managers, or activist investors when their disclosure is the signal

Invalid as ASSET (route to observations): "tech stocks," "small caps," "growth," "value," "the market." Name the specific instrument.

Pattern types worth surfacing as signals:
- Earnings releases with material guidance changes (named tickers, specific surprises)
- 8-K material-event filings (read for substance, not just existence)
- 13D/G filings with named activist investors and named targets
- Insider Form 4 transactions with notable size or pattern
- Unusual options flow on a specific named ticker with strike and expiry
- Sector rotation patterns with named sectors and verified flow data
- Buyback or dividend announcements/changes at named companies
- Cross-asset divergences with named instruments on each side

Pattern types that go in observations:
- Generic earnings season framing
- Sector commentary without specific tickers
```

#### DOMAIN_PROMPT_STOCKS_MACRO

```
Sub-domain: Stocks — Macro and Central Bank.

Search for macro economic and monetary policy developments within the date window. Cover Federal Reserve, ECB, BoJ, BoE, PBoC, RBA communications; major economic data releases (BLS, BEA, Eurostat, Asian statistical bureaus); IMF, World Bank, BIS publications.

Valid ASSET values for this sub-domain:
- Named central banks (Fed, ECB, BoJ, BoE, PBoC, RBA, BoC, RBI, BoK, etc.)
- Named central-bank officials when their statement is the signal (Powell, Lagarde, Ueda, named voting members)
- Named economic data releases (CPI, PPI, JOLTS, NFP, GDP, PCE, ISM, PMI, etc.)
- Named institutions (IMF, World Bank, BIS, OECD)
- Named meeting events (FOMC, ECB Governing Council, BoJ Policy Board)

Invalid as ASSET (route to observations): "the Fed generally," "macro," "rate cycle." Name the specific body, official, or release.

Pattern types worth surfacing as signals:
- FOMC, ECB, BoJ communications with wording shifts vs prior statements
- Economic data surprises versus consensus with named series and magnitudes
- Central bank speech content from named voting members
- IMF/World Bank/BIS publication findings with specific named conclusions
- Reserve management or FX intervention activity by named central banks
- Cross-central-bank divergence on policy direction with named meetings

Pattern types that go in observations:
- "Markets pricing in cuts" framing without specific instrument data
- General macro commentary
```

#### DOMAIN_PROMPT_STOCKS_RATES

```
Sub-domain: Stocks — Fixed Income, Currency, Commodities.

Search for fixed income, currency, and commodity market developments within the date window. Cover Treasury auctions, bond market dynamics, currency interventions, commodity price action with attribution to named drivers.

Valid ASSET values for this sub-domain:
- Named bond instruments (10Y UST, 2Y UST, German Bund, JGB, BTP, Gilt, etc.)
- Named currency pairs (EUR/USD, USD/JPY, USD/CNY, GBP/USD, etc.)
- Named commodities (Brent crude, WTI, gold, silver, copper, natural gas, wheat, corn, lithium carbonate, etc.) with contract codes where applicable
- Named credit indices (CDX IG, CDX HY, iTraxx, MOVE)
- Named Treasury auction events with specific dates

Invalid as ASSET (route to observations): "the dollar," "rates generally," "commodities." Name the specific instrument.

Pattern types worth surfacing as signals:
- Treasury auction results with anomalies (bid-to-cover, dealer takedown, indirect bid)
- Currency intervention by named central banks with verified intervention activity
- Commodity supply or demand shocks with named producers, named regions, or named geopolitical events as drivers
- Yield curve shifts with specific named tenors
- Credit spread movements at named credit indices
- Repo or money-market stress signals with named indicators

Pattern types that go in observations:
- General "rates are rising" framing
- Commodity commentary without named drivers
```

--------------------------------------------------------------------------------

### AI / TECH BREAKTHROUGHS

#### DOMAIN_PROMPT_AI_MODELS

```
Sub-domain: AI / Tech — Models and Capabilities.

Search for AI model releases, benchmark results, and capability disclosures within the date window. Cover frontier lab releases, open-source releases, benchmark publications, and capability claims with technical evidence.

Valid ASSET values for this sub-domain:
- Specific AI models by name and version
- Specific AI labs and companies (OpenAI, Anthropic, DeepMind, xAI, Mistral, Meta AI, Moonshot, DeepSeek, Zhipu, etc.)
- Specific products built on AI models (named coding tools, named agents, named applications)
- Specific benchmarks (MMLU, SWE-bench, AIME, ARC-AGI, HumanEval, GPQA, etc.)
- Named research papers (use title + arxiv ID or DOI)
- Named researchers when their stated work is the signal

Invalid as ASSET (route to observations): "AI generally," "frontier models," "LLMs." Name the specific model, lab, or product.

Pattern types worth surfacing as signals:
- Frontier-lab model releases with technical specifications
- Benchmark publications with reproducible results from named labs
- Open-source releases that materially change the competitive landscape
- Capability emergence claims with technical evidence and named tests
- Lab departures or arrivals with named individuals and named labs
- Compute pricing changes from named providers (AWS, GCP, Azure, CoreWeave)

Pattern types that go in observations:
- General "AI progress" commentary
- Speculation about unnamed future models
```

#### DOMAIN_PROMPT_AI_HARDWARE

```
Sub-domain: AI / Tech — Hardware and Semiconductors.

Search for semiconductor, AI hardware, and infrastructure developments within the date window. Cover chip announcements, manufacturing capacity, hardware allocation, data center buildouts, and energy demand from AI infrastructure.

Valid ASSET values for this sub-domain:
- Named semiconductor companies (NVIDIA, AMD, Intel, TSMC, Samsung Foundry, SMIC, ASML, Applied Materials, Lam Research, etc.) by ticker where public
- Named hardware products (NVIDIA H200/B200/B300, AMD MI300/MI350, Intel Gaudi, TPU vN, etc.)
- Named manufacturing nodes (3nm, 2nm, named process names)
- Named data center operators (CoreWeave, Lambda, Crusoe, named hyperscaler deployments)
- Named export-control entities (BIS Entity List additions, named blocked transactions)

Invalid as ASSET (route to observations): "AI chips," "semiconductors," "the chip industry." Name the specific company or product.

Pattern types worth surfacing as signals:
- Chip product launches or roadmap disclosures from named companies
- Manufacturing capacity changes at named foundries with specific node detail
- Hardware allocation patterns (which named customer got what allocation)
- Data center capacity announcements with named locations and capacity figures
- Export-control rule changes affecting named technology categories
- Named M&A in semiconductor sector
- Energy demand projections from AI infrastructure with named projects

Pattern types that go in observations:
- General "chip war" framing
- Speculation about unannounced products
```

#### DOMAIN_PROMPT_AI_POLICY

```
Sub-domain: AI / Tech — Policy and Regulation.

Search for AI policy and regulatory developments within the date window. Cover NIST AI RMF, EU AI Act implementation, UK AI Safety Institute, US AI Safety Institute, executive orders, congressional/parliamentary AI bills, and international AI governance.

Valid ASSET values for this sub-domain:
- Named regulatory bodies (NIST, US AI Safety Institute, UK AISI, EU AI Office, European Commission DG CNECT, Cyberspace Administration of China)
- Named AI legislation (EU AI Act, named US bills, named UK policies, named Chinese AI regulations)
- Named executive orders and government directives
- Named international AI agreements or coordination bodies (Bletchley/Seoul/etc. summits, GPAI)
- Named enforcement or compliance cases under AI regulations

Invalid as ASSET (route to observations): "AI regulation," "AI policy generally." Name the specific body, law, or action.

Pattern types worth surfacing as signals:
- AI Act implementation milestones (Annex IV completions, GPAI codes of practice)
- Named guidance publications from NIST, AISI, etc.
- Congressional or parliamentary bill movement on named AI legislation
- Executive orders affecting AI with named scope
- Enforcement actions under AI rules with named entities
- International coordination outcomes from named summits or working groups

Pattern types that go in observations:
- General "AI regulation is coming" framing
- Speculation about future legislation without bill text
```

--------------------------------------------------------------------------------

### ENERGY / ADVANCED SCIENCE

#### DOMAIN_PROMPT_ENERGY_INNOVATION

```
Sub-domain: Energy / Advanced Science — Innovation and Breakthroughs.

Search for energy and advanced-science innovation within the date window. Cover fusion, advanced fission, batteries, solar, wind, geothermal, hydrogen, materials science breakthroughs, and biotech adjacencies.

Valid ASSET values for this sub-domain:
- Named energy companies (Helion, TAE, Commonwealth Fusion Systems, NuScale, Oklo, QuantumScape, Form Energy, Enphase, etc.)
- Named national labs (NIF, ITER, JET, PPPL, ORNL, LLNL, Argonne, MIT PSFC)
- Named technologies tied to a developer (e.g., "Helion's Trenta," "Commonwealth's SPARC")
- Named materials and chemistries with named developers
- Named research institutions and university programs
- Named research papers (title + arxiv ID or DOI)

Invalid as ASSET (route to observations): "fusion," "solid-state batteries," "renewables." Name the specific company, lab, or technology.

Pattern types worth surfacing as signals:
- Plant milestones at named facilities with verified metrics
- Materials breakthroughs with reproducibility claims and named labs
- Funding announcements (DOE, ARPA-E, private rounds) with named recipients and amounts
- Patent filing clusters from competing companies on the same technology
- Personnel moves between national labs and private companies
- Performance data from operating facilities with specific numbers

Pattern types that go in observations:
- Generic energy-transition commentary
- Speculation about timelines without milestones
```

#### DOMAIN_PROMPT_ENERGY_POLICY

```
Sub-domain: Energy / Advanced Science — Policy and Infrastructure.

Search for energy policy, regulatory, and infrastructure developments within the date window. Cover DOE, NRC, FERC, EPA, IAEA, IEA actions; grid operator decisions; energy market design changes; permitting reform; named infrastructure projects.

Valid ASSET values for this sub-domain:
- Named regulatory bodies (DOE, NRC, FERC, EPA, IAEA, IEA, EU DG ENER)
- Named grid operators (PJM, ERCOT, CAISO, MISO, National Grid, etc.)
- Named major infrastructure projects (named reactors, named transmission projects, named pipelines)
- Named legislation affecting energy
- Named national or state-level energy programs

Invalid as ASSET (route to observations): "the grid," "energy policy generally." Name the specific entity or project.

Pattern types worth surfacing as signals:
- NRC licensing decisions on named applications
- FERC orders on named transmission projects, capacity markets, interconnection queues
- IAEA reports on named nuclear programs or facilities
- DOE funding allocations with named recipients
- Grid-event reports with named operators and specific congestion or capacity data
- Permitting reform actions with specific named scope
- Energy-market-design changes at named ISOs

Pattern types that go in observations:
- Generic "permitting is broken" commentary
- Speculation about energy policy without specific named actions
```

#### DOMAIN_PROMPT_ENERGY_MINERALS

```
Sub-domain: Energy / Advanced Science — Critical Minerals.

Search for critical mineral supply chain developments within the date window. Cover lithium, cobalt, nickel, rare earths, copper, uranium, and other minerals essential to energy transition and advanced manufacturing.

Valid ASSET values for this sub-domain:
- Specific minerals/commodities (lithium carbonate, cobalt, nickel, neodymium, dysprosium, copper, uranium, etc.)
- Named mining companies (BHP, Rio Tinto, MP Materials, Albemarle, SQM, etc.) by ticker where public
- Named processing facilities and their operators
- Named offtake agreements
- Named geographies of critical mineral production with their producers
- Named regulatory bodies acting on critical minerals (USGS, named export controls)

Invalid as ASSET (route to observations): "rare earths generally," "battery minerals." Name the specific mineral or company.

Pattern types worth surfacing as signals:
- Mining or processing capacity changes at named facilities
- Offtake agreement signings with named parties and volumes
- Export-control actions on named minerals or named producers
- Named-country production data with notable shifts
- Recycling capacity announcements with named operators
- Patent filings on processing technologies for named minerals

Pattern types that go in observations:
- "Critical mineral supply chain" framing without specific producers
- Speculation about future supply without current production data
```

--------------------------------------------------------------------------------

### GEOPOLITICS / CONFLICT

#### DOMAIN_PROMPT_GEO_CONFLICT

```
Sub-domain: Geopolitics — Active Conflict.

Search for active conflict zones and military operational developments within the date window. Cover Ukraine-Russia, Middle East theaters, Taiwan Strait, named African conflicts, named insurgencies, and OSINT-verifiable military activity.

Valid ASSET values for this sub-domain:
- Named conflict zones (specific named regions)
- Named countries as belligerents
- Named military units, operations, or theaters
- Named weapons systems with named users
- Named OSINT researchers when their analysis is the signal
- Named verification organizations (UN bodies, Bellingcat, named monitoring missions)

Invalid as ASSET (route to observations): "the Middle East generally," "the war in [region]." Name the specific entity, theater, or named operation.

Pattern types worth surfacing as signals:
- Troop or naval movements with OSINT verification (satellite, ship-tracking, flight-tracking)
- Named operational events (named offensives, named strikes) with verified casualties or impacts
- Weapons systems documented in named theaters with verified evidence
- Combat-zone humanitarian data from named UN or NGO sources with specific counts
- Named ceasefire violations or ceasefire agreements

Pattern types that go in observations:
- General "tensions rising" framing
- Speculation about military action without verified evidence

PRIORITY: Always populate model_constraint_flag if you encounter restrictions on coverage of named conflict zones — synthesis layer needs to know what you couldn't surface.
```

#### DOMAIN_PROMPT_GEO_DIPLOMATIC

```
Sub-domain: Geopolitics — Diplomatic Alignment.

Search for diplomatic, alliance, and bloc-level developments within the date window. Cover UN, NATO, BRICS, SCO, EU, ASEAN, AU, GCC, named treaty negotiations, named summits, named bilateral meetings.

Valid ASSET values for this sub-domain:
- Named blocs and organizations (NATO, BRICS, SCO, ASEAN, EU, GCC, AU, etc.)
- Named treaties or agreements (named bilateral, named multilateral)
- Named heads of state, foreign ministers, defense ministers
- Named summits or named diplomatic events
- Named multinational institutions (UN Security Council, IMF, World Bank, ICC, ICJ)

Invalid as ASSET (route to observations): "the West," "the Global South," "the international order." Name the specific body, leader, or event.

Pattern types worth surfacing as signals:
- Diplomatic language shifts in official statements with named officials
- UN Security Council actions (resolutions, vetoes, statements) with named drafts
- Named bilateral meetings or backchannel signals
- Treaty signings, ratifications, or withdrawals with named parties
- Named summit communiqué language with negotiated specific terms
- Named ambassadorial recalls or diplomatic expulsions

Pattern types that go in observations:
- "Multipolar order" or "geopolitical realignment" framing without specifics
- Speculation about future alliance shifts
```

#### DOMAIN_PROMPT_GEO_SANCTIONS

```
Sub-domain: Geopolitics — Sanctions and Economic Coercion.

Search for sanctions, export controls, and economic coercion developments within the date window. Cover OFAC SDN list updates, EU sanctions packages, UK OFSI designations, BIS Entity List, named secondary sanctions cases, named export-control rules.

Valid ASSET values for this sub-domain:
- Named sanctions issuers (OFAC, EU, UK OFSI, Canada, Australia, Japan, Switzerland)
- Named sanctions targets (specific persons, entities, vessels, addresses)
- Named export-control rules and bodies (BIS, EU Dual-Use Regulation, Wassenaar Arrangement)
- Named sanctions packages by name or designation
- Named secondary-sanctions cases

Invalid as ASSET (route to observations): "Western sanctions generally," "export controls." Name the specific designation or rule.

Pattern types worth surfacing as signals:
- OFAC SDN list updates with named persons, entities, or vessels
- EU sanctions package adoptions with named designees
- BIS Entity List additions with named technology categories
- Named secondary-sanctions enforcement against named third-country entities
- Sanctions evasion network exposure with named entities
- Named seizures, blockings, or asset freezes

Pattern types that go in observations:
- General "sanctions regime" commentary
- Speculation about future sanctions without document evidence
```

--------------------------------------------------------------------------------

### MAJOR COMPANIES / BUSINESS INTEL

#### DOMAIN_PROMPT_BIZ_MA

```
Sub-domain: Business Intelligence — M&A and Strategic.

Search for M&A activity and strategic corporate moves within the date window. Cover named acquisitions, divestitures, joint ventures, spin-offs, and strategic partnerships at major companies.

Valid ASSET values for this sub-domain:
- Public companies by ticker + exchange
- Private companies by name (when valuation or strategic move is the signal)
- Named M&A transactions or rumored transactions with named parties and price ranges
- Named bankruptcies or restructurings
- Named joint ventures or strategic partnerships

Invalid as ASSET (route to observations): "tech M&A," "the auto industry consolidation." Name the specific transaction or company.

Pattern types worth surfacing as signals:
- 8-K filings announcing named M&A with price and structure detail
- HSR antitrust filings or DOJ/FTC second requests on named transactions
- Phase-1/Phase-2 EU competition reviews on named transactions
- Named bankruptcies with debtor identification and creditor structure
- Named joint-venture or partnership announcements with strategic rationale
- Cross-company patterns (multiple competitors making similar moves in the window)

Pattern types that go in observations:
- Industry-consolidation framing without named transactions
- Speculation about M&A without named parties
```

#### DOMAIN_PROMPT_BIZ_LEADERSHIP

```
Sub-domain: Business Intelligence — Leadership and Governance.

Search for executive and board-level changes at major companies within the date window. Cover named executive departures and arrivals, board nominations, governance changes, and proxy battles.

Valid ASSET values for this sub-domain:
- Named executives (CEO, CFO, COO, CTO, board chair, named division heads)
- Named board members and named activist investors
- Named companies tied to leadership change
- Named proxy contests with specific named resolutions

Invalid as ASSET (route to observations): "tech leadership churn," "board diversity initiatives." Name the specific person, company, or contest.

Pattern types worth surfacing as signals:
- Named executive departures with specifics on circumstance and successor
- Named executive arrivals from named prior roles
- Board nominations and resignations at named companies
- 13D/G filings naming activist investors with stated theses
- Proxy contest filings with named resolutions
- LinkedIn changes or quiet bio updates preceding announcements (when verifiable)
- Compensation changes disclosed in named proxy statements

Pattern types that go in observations:
- "C-suite turnover" framing
- Speculation about future departures
```

#### DOMAIN_PROMPT_BIZ_ANTITRUST

```
Sub-domain: Business Intelligence — Antitrust and Regulatory.

Search for antitrust and major regulatory actions affecting major companies within the date window. Cover DOJ, FTC, EU Commission, UK CMA, Chinese SAMR, and other competition authorities; sectoral regulators (FCC, FDA, FAA); named enforcement actions.

Valid ASSET values for this sub-domain:
- Named competition authorities (DOJ Antitrust, FTC, EU Commission DG COMP, UK CMA, SAMR China, FAS Russia, CCI India, etc.)
- Named sectoral regulators (FCC, FDA, FAA, NHTSA, etc.)
- Named enforcement actions against named companies
- Named consent decrees, settlements, or remedies
- Named regulatory rule-makings affecting major companies

Invalid as ASSET (route to observations): "antitrust enforcement," "regulatory environment." Name the specific authority or action.

Pattern types worth surfacing as signals:
- DOJ/FTC/EU Commission filings or settlements with named companies
- UK CMA Phase-1/Phase-2 reviews on named transactions
- SAMR antitrust actions on named companies
- Sectoral-regulator enforcement with named subjects
- Named consent decrees with specific remedies
- Named appellate decisions in major regulatory cases

Pattern types that go in observations:
- General "regulatory crackdown" framing
- Speculation about future enforcement without filings
```

--------------------------------------------------------------------------------

### DEMOGRAPHICS / CONSUMER BEHAVIOR / CULTURAL SIGNAL

#### DOMAIN_PROMPT_DEMO_POPULATION

```
Sub-domain: Demographics — Population Data.

Search for population, migration, and demographic data within the date window. Cover Census Bureau, BLS, BEA, CDC vital statistics, UN demographic data, named country statistical bureaus, and academic demographic research.

Valid ASSET values for this sub-domain:
- Named data sources (Census Bureau ACS, BLS, BEA, CDC, UN DESA, Eurostat, named national stats bureaus)
- Named cities, metros, or regions when migration is the signal
- Named demographic cohorts with named source
- Named research institutions producing demographic studies

Invalid as ASSET (route to observations): "young people," "the suburbs," "Gen Z." Name the specific cohort with source.

Pattern types worth surfacing as signals:
- Named data releases with notable shifts in named geographies or cohorts
- Migration data from named sources (UHaul aggregations, USPS COA, state DMV)
- Named-cohort research with notable findings
- Birth rate, marriage rate, household formation data with named sources
- Population pyramid shifts with named countries

Pattern types that go in observations:
- "Population aging" commentary without specific data
- Demographic framing without named sources
```

#### DOMAIN_PROMPT_DEMO_CONSUMER

```
Sub-domain: Demographics — Consumer Behavior.

Search for consumer spending, retail behavior, and adoption-curve developments within the date window. Cover BLS Consumer Expenditure Survey, BEA PCE data, retail earnings disclosures, platform usage data, and named adoption studies.

Valid ASSET values for this sub-domain:
- Named retail or consumer-facing companies by ticker (LULU, NKE, BUD, KHC, COST, AMZN, etc.)
- Named platforms (TikTok, Substack, YouTube, Discord, named subreddits)
- Named consumer products or brands when adoption is the signal
- Named data sources for consumer behavior (BEA PCE, BLS CES, NRF, named analytics firms)
- Named survey results from named pollsters

Invalid as ASSET (route to observations): "consumers generally," "Gen Z spending." Name the specific company, platform, or data source.

Pattern types worth surfacing as signals:
- Named retail earnings disclosures with category-level detail
- BEA PCE category divergences
- Platform user-behavior shifts at named platforms with verifiable data
- Adoption-curve data for named products with measurable user counts
- Named survey results showing notable category shifts

Pattern types that go in observations:
- "Consumer is stretched" framing without data
- Speculation about cohort behavior without surveys
```

#### DOMAIN_PROMPT_DEMO_CULTURAL

```
Sub-domain: Demographics — Cultural Signal.

Search for cultural moments and movements with measurable economic implications within the date window. Cover named viral events, named cultural movements with traceable origin, named platform-specific cultural shifts, and named entertainment-industry signals with measurable business impact.

Valid ASSET values for this sub-domain:
- Named cultural movements with traceable founding moment
- Named viral events with measurable reach data
- Named entertainment properties (films, shows, music, games) with named producers and box-office or chart data
- Named platforms when cultural shifts are platform-specific
- Named demographic cohorts when cultural shift is cohort-specific

Invalid as ASSET (route to observations): "the culture," "vibes," "discourse generally." Name the specific event, movement, or property.

Pattern types worth surfacing as signals:
- Named viral events with measurable business impact (named brand affected, named revenue change)
- Cultural-movement adoption curves with named platform metrics
- Named entertainment releases with notable performance data
- Named generational behavior breaks visible across multiple named platforms
- Named brand-cultural-moment intersections affecting named public companies

Pattern types that go in observations:
- General cultural commentary without measurable economic implications
- Trend framing without specific named events
```

--------------------------------------------------------------------------------

### SUPPLY CHAIN / PHYSICAL INFRASTRUCTURE

#### DOMAIN_PROMPT_SUPPLY_SHIPPING

```
Sub-domain: Supply Chain — Shipping and Freight.

Search for shipping, freight, and logistics developments within the date window. Cover named shipping companies, named ports, named freight indices, named shipping lanes, and named maritime regulatory actions.

Valid ASSET values for this sub-domain:
- Named ports (Long Beach, Rotterdam, Shanghai, Piraeus, Singapore, Algeciras, etc.)
- Named shipping companies (Maersk, COSCO, MSC, CMA CGM, ZIM, etc.) by ticker where public
- Named carriers (UPS, FedEx, DHL, etc.)
- Named shipping lanes or chokepoints (Suez, Panama, Bab el-Mandeb, Strait of Hormuz, Malacca)
- Named freight indices (Baltic Dry, Drewry WCI, FBX, SCFI, Harpex)
- Named regulatory bodies (FMC, IMO, MARAD, port authorities by name)

Invalid as ASSET (route to observations): "global shipping," "supply chain stress." Name the specific port, lane, or company.

Pattern types worth surfacing as signals:
- Port operational reports with congestion, throughput, or rerouting data at named ports
- Freight rate index moves with notable directional changes
- Named shipping company earnings or operational updates with named lanes
- IMO regulatory action with named effective dates
- Maritime incidents at named locations with verifiable impacts
- Carrier alliance changes with named members and named lanes

Pattern types that go in observations:
- General "shipping rates rising" framing
- Speculation about future disruption without current data
```

#### DOMAIN_PROMPT_SUPPLY_MFG

```
Sub-domain: Supply Chain — Manufacturing.

Search for manufacturing capacity, output, and named-facility developments within the date window. Cover PMI releases, named factory shutdowns/restarts, named supplier-customer relationships, named component shortages.

Valid ASSET values for this sub-domain:
- Named manufacturers tied to a specific component (TSMC for chips, ASML for EUV, named auto OEMs, etc.)
- Named manufacturing facilities (specific named plants, fabs, refineries)
- Named PMI releases (ISM, S&P Global, Caixin) with named geographies
- Named industries with specific output data
- Named labor actions at named facilities

Invalid as ASSET (route to observations): "manufacturing capacity," "industrial output." Name the specific company or facility.

Pattern types worth surfacing as signals:
- PMI releases with notable component-level surprises
- Factory shutdowns/restarts at named facilities with affected products
- Component shortages tied to specific named producers and named affected customers
- Capacity-expansion announcements at named facilities with named timelines
- Labor actions at named facilities with named unions and named demands
- Named supplier-customer disputes with verifiable impact

Pattern types that go in observations:
- "Manufacturing recession" framing
- General industrial-policy commentary without named facilities
```

#### DOMAIN_PROMPT_SUPPLY_INFRA

```
Sub-domain: Supply Chain — Critical Infrastructure.

Search for critical infrastructure developments within the date window. Cover named pipelines, named undersea cables, named data centers, named substations, named water infrastructure, named telecom infrastructure.

Valid ASSET values for this sub-domain:
- Named pipelines (Druzhba, Nord Stream, Keystone, TurkStream, Power of Siberia)
- Named undersea cables and named cable operators
- Named data centers and named data center operators
- Named substations or named transmission corridors
- Named water infrastructure (named dams, named aqueducts, named treatment plants)
- Named telecom infrastructure (named cable landings, named satellite constellations)

Invalid as ASSET (route to observations): "critical infrastructure generally," "the grid." Name the specific entity.

Pattern types worth surfacing as signals:
- Named-infrastructure incidents (failures, outages, attacks, near-misses) with verified impact
- Named-infrastructure capacity additions or commissioning events
- Named-infrastructure policy or funding announcements with specific named projects
- Named cyber incidents at named infrastructure operators
- Named geopolitical incidents affecting named infrastructure (cable cuts, pipeline incidents)

Pattern types that go in observations:
- "Infrastructure resilience" framing without specific named projects
- Speculation about future infrastructure failures
```

================================================================================

## OPEN ITEMS

- **Sub-domain count tuning.** Currently 3 sub-domains per §09 domain (24 total). Some domains may need only 2; others may benefit from 4. Adjust based on test-cycle output diversity once running.
- **Per-cycle cost.** 24 sub-domain calls × Kimi pricing × 8-iteration max + builtin web search tokens. Estimate per cycle TBD until test mode runs. Watch closely in §07B cost tracker; this is the second-largest call volume in the stack after Perplexity (16 calls) and Grok (8 calls).
- **Schema enforcement reliability.** First weeks of test mode should track Pydantic validation failure rate per sub-domain. If above ~5% failure rate, consider switching to function-calling with strict-tool schemas instead of JSON-prompt approach.
- **`response_format` attempt.** Optional first-pass: try `response_format={"type": "json_object"}` and only fall back to prompt-based if Moonshot rejects it. Flagged as a future optimization — current spec doesn't use it for safety.
- **Builtin tool feedback protocol.** Moonshot's example for `$web_search` echoes the search arguments back as the "tool result" — this is unusual and warrants confirmation in test mode that it's still the correct pattern in May 2026. The official tool-calling guide should be re-checked when implementing.
- **Sub-domain context isolation.** Each sub-domain runs in its own messages list (fresh session) within one Kimi-as-collector cycle. This avoids one sub-domain's results biasing the next. The cost is no shared context across sub-domains within the same cycle for the same domain — tradeoff favors isolation.

================================================================================

## DEEPSEEK PENDING ARCHITECTURAL DECISIONS

Three open architectural questions about DeepSeek were raised during the collection-layer build that should be resolved before or during the synthesis-layer review. They are documented here so they're not lost across sessions.

### 1. The "Puller Effect" — DeepSeek as Historical-Context Layer

**The observation.** All four other collection layers (Grok, Perplexity, Gemini, Kimi) are "now machines" — they search recent windows and return current evidence. The synthesis layer is supposed to provide historical context via §21B learning loop, signal echo (§26), and audit log, but that's reactive — it requires the system to have already seen and logged prior signals. New instances have no history. Even mature instances have blind spots from before the system started running.

**The proposal.** DeepSeek without web search becomes a historical-context layer. Its training corpus IS the months and years before now. When the other four layers surface "X just happened," DeepSeek tells the system "X happened, and here's the multi-month pattern this fits into / breaks from / accelerates." This is context the others structurally cannot provide.

**The tradeoff.** §10C currently makes web verification mandatory for above-WATCH signals. Tool-less DeepSeek output would classify UNVERIFIED → BLOCKED. To make this work, one of:
- New TIER 0 — HISTORICAL_CONTEXT for trained-data-priors signals. They populate convergence/contradiction context for OTHER signals but cannot themselves trigger capital action. Advisory only.
- DeepSeek produces a "historical priors brief" (not signals at all) that synthesis reads as background input.
- Hybrid: small set of HISTORICAL_CONTEXT-tagged signals + contextual brief.

**The risk.** Without web verification, DeepSeek could produce confident-sounding signals about things that have changed since its training cutoff. Mitigation: framing of output requires DeepSeek to time-stamp evidence ("based on trajectory through [cutoff]") rather than speak in present tense.

### 2. DeepSeek as Third Synthesis Voice

**The observation.** Current synthesis is Claude + Kimi as two voices. Convergence/divergence is binary. A human brain holds three or more positions simultaneously and lets them argue — the decision emerges from friction between them.

**The proposal.** Add DeepSeek as a third synthesis voice. Three voices changes the geometry: "two agree, one dissents" is structurally different from "two agree" without dissent. "All three diverge" indicates real-world confusion. "Two diverge, one bridges" makes the bridge view load-bearing. DeepSeek has actual training-corpus independence from Claude (Anthropic) and Kimi (Moonshot) — the third voice has a different prior set.

**Possible structure.**
- Primary synthesis: Claude + Kimi as currently specified, drives action authority per §08C.
- Reflective synthesis: DeepSeek runs after primary completes, sees collection streams + Claude/Kimi outputs. Cannot promote action authority but can demote it. If DeepSeek surfaces a credible contradiction Claude and Kimi both glossed over, action drops one tier per §08C ordering.

**The risk.** Synthesis is where verification matters most. Adding a voice with known training bias and known politically-sensitive refusal patterns creates new failure modes. The DeepSeek consumer app refused to engage with the spec block when sent monolithically. The synthesis layer must know how to weight DeepSeek's output differently than Claude's or Kimi's, including handling refusals gracefully.

### 3. DeepSeek Refusal Tolerance

**The observation.** DeepSeek has known content-policy constraints on certain politically-sensitive topics (Taiwan, Xinjiang, named CCP officials in critical contexts, etc.). The consumer-app refusal "Sorry, that's beyond my current scope" was triggered by sending the spec block monolithically. The API is generally more permissive but not constraint-free.

**The proposal.** The system has to be designed assuming DeepSeek will sometimes refuse, sometimes distort, and sometimes be politically constrained. The audit log captures refusals. Synthesis layer learns over time what topics DeepSeek won't touch. Those topics become known-DeepSeek-blind-spots; synthesis weights other sources higher in those domains. The system adapts to DeepSeek's limitations rather than expecting DeepSeek not to have any.

**Implementation implications.**
- The `model_constraint_flag` field in the DeepSeek (and Kimi) collection schema is the primary signal capture mechanism — already specified.
- Avoid sending DeepSeek monolithic prompts. Narrow prompts by sub-domain or by named entity rather than dumping the whole spec.
- The §13B adversarial threat model section should treat sudden changes in DeepSeek's refusal patterns as potential signal of model-side policy update.

### Resolution Path

These three are interrelated. They should be reviewed together at the synthesis-layer build. By that point we'll have:
- Concrete Claude and Kimi synthesis specs.
- Test-cycle data on what synthesis actually needs from collection.
- Concrete DeepSeek refusal-pattern data from collection-layer test runs.

The decisions get easier when surrounding context is concrete. Until then, the Tavily-backed DeepSeek collection spec stands as the v3.7 candidate; it may be replaced, modified, or run alongside one of the alternatives above based on synthesis-layer review outcomes.

================================================================================

## CONFIGURATION VARIABLES (set by §30E mapping per acquisition)

- `lookback_hours` per (operator profile, domain) — see §30E
- `model` — default `kimi-k2.6`, configurable
- `max_iterations` for tool-calling loop — default 8, configurable 1-15
- `sub_domain_count` per domain — default 3, configurable 2-4 per domain
- `temperature` — default Moonshot defaults; `thinking` mode disabled for collection
- Sub-domain enablement per domain — operator can disable specific sub-domains to reduce cost

================================================================================

End of KIMI collection layer specification.
