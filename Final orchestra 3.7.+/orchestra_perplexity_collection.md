# ORCHESTRA v3.7 — PERPLEXITY COLLECTION LAYER

API verification date: May 2026
Target model: `sonar-pro` (200K context, deeper multi-step research, double the citations of base sonar)
Target API: Perplexity Sonar API (`https://api.perplexity.ai`, OpenAI-compatible chat completions format)
Pattern: Two-pass per (cycle, domain) — official allowlist pass + broad denylist pass

================================================================================

## ARCHITECTURE

The Perplexity collection layer makes TWO calls per (cycle, domain) pair. With
8 domains per §09, that's 16 Perplexity calls per mission cycle.

**Why two passes:**

- Pass 1 (allowlist): restricts search to authoritative official sources per
  domain. Higher §10C verification tier baseline. Lower volume, higher confidence.
- Pass 2 (denylist): broad open web with low-quality domains excluded. Catches
  breaking news from regional outlets and trade press that aren't in the
  allowlist.

The two passes use the same base prompt and the same domain prompt content.
What differs is the `search_domain_filter` parameter passed at the API level
and a small flag in the prompt indicating which pass is running so the model
calibrates verification expectations correctly.

The synthesis layer downstream sees the union of both passes' outputs, with
each signal tagged by which pass found it. Convergence between passes is its
own signal quality (a signal appearing in both the allowlist pass AND the
denylist pass is structurally stronger than one appearing only in the broad pass).

**Per-cycle call structure:**

1. Compute `from_date` and `to_date` from cycle timestamp - operator's
   `lookback_hours` for that domain (per §30E).
2. Pull the domain's curated allowlist (~15-20 official sources) and denylist
   (~10-15 low-quality domains).
3. Call sonar-pro with allowlist filter, schema-enforced output.
4. Call sonar-pro with denylist filter, schema-enforced output.
5. Tag and merge results. Pass to synthesis layer.

**Verification tier interaction with §10C:**

Allowlist-pass signals start at TIER 2 baseline (the source domain itself is
authoritative — sec.gov, federalreserve.gov, etc.). They can be promoted to
TIER 1 by synthesis-layer re-fetch. Denylist-pass signals start at TIER 2 if
the cited URL is from a known credible domain, UNVERIFIED otherwise (caught at
synthesis verification).

================================================================================

## SCHEMA (Pydantic — used as response_format)

The same `CollectionOutput` schema as Grok, with one Perplexity-specific
addition. Synthesis-layer uniformity requires that all five collection sources
return the same shape.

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


class SourceType(str, Enum):
    """Perplexity-specific. The dominant character of the citation source."""
    OFFICIAL_REGULATORY = "OFFICIAL_REGULATORY"  # SEC, Fed, ECB, agency releases
    OFFICIAL_CORPORATE = "OFFICIAL_CORPORATE"     # SEC filings, earnings releases, press
    OFFICIAL_GOVERNMENT = "OFFICIAL_GOVERNMENT"   # gov filings, budget docs, legislation
    ACADEMIC = "ACADEMIC"                          # arxiv, peer-reviewed, university
    THINK_TANK = "THINK_TANK"                      # CSIS, Brookings, RAND, Atlantic Council
    INSTITUTIONAL_RESEARCH = "INSTITUTIONAL_RESEARCH"  # IMF, BIS, World Bank, OECD
    TRADE_PRESS = "TRADE_PRESS"                    # specialty industry pubs
    REGIONAL_JOURNALISM = "REGIONAL_JOURNALISM"    # outlet on the ground
    GENERAL_NEWS = "GENERAL_NEWS"                  # mainstream press
    OTHER = "OTHER"


class Signal(BaseModel):
    asset: str = Field(
        description="Specific named entity. Never a category. See domain prompt for valid types."
    )
    direction: Direction
    confidence: Confidence
    thesis: str = Field(
        description="One sentence: what is happening and why it matters."
    )
    primary_source_url: str = Field(
        description="Direct URL to the most authoritative source for this signal."
    )
    primary_source_type: SourceType
    primary_source_title: str = Field(
        description="Title or headline of the primary source."
    )
    primary_source_publisher: str = Field(
        description="Publisher or issuing body (e.g., 'U.S. Securities and Exchange Commission')."
    )
    primary_source_date: str = Field(
        description="ISO 8601 date the primary source was published."
    )
    primary_source_quote: str = Field(
        description="Relevant excerpt from the primary source. Under 300 chars. Use exact wording from the source so synthesis can re-verify."
    )
    additional_source_urls: List[str] = Field(
        default_factory=list,
        description="Other corroborating URLs from the same lookback window."
    )
    invalidation: str = Field(
        description="Specific observable that would falsify this thesis. Must be concrete and measurable. Not a general hedge."
    )
    time_horizon: TimeHorizon
    convergence_sources: List[str] = Field(
        default_factory=list,
        description="Other sources within the lookback window making the same call. Source publisher names, not URLs."
    )
    contradiction_sources: List[str] = Field(
        default_factory=list,
        description="Credible sources within the lookback window making the opposite call. Source publisher names."
    )
    silence_sources: List[str] = Field(
        default_factory=list,
        description="Sources that would normally be expected to comment on this and have not. Source publisher names."
    )
    pass_origin: str = Field(
        description="Either 'allowlist' or 'denylist' — which pass surfaced this signal. Set by the script after parsing."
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
        description="Edge cases the script should know about (search returned no results, schema parse difficulty, etc.). Empty if none."
    )
```

Note: `pass_origin` is set by the script post-parse, not requested from the
model. It tracks which API call (allowlist vs denylist) surfaced the signal.
The model itself doesn't need to know — but the synthesis layer does, for
convergence weighting.

================================================================================

## SCRIPT-SIDE EXAMPLE

```python
import os
from datetime import datetime, timedelta
from openai import OpenAI  # Perplexity is OpenAI-API-compatible


def call_perplexity_collection(domain: str, operator_profile, cycle_timestamp: datetime):
    """Two-pass Perplexity collection for one (cycle, domain) pair."""

    lookback_hours = operator_profile.lookback_hours_for(domain)
    from_dt = cycle_timestamp - timedelta(hours=lookback_hours)

    # Perplexity uses MM/DD/YYYY format for date filters
    after_str = from_dt.strftime("%m/%d/%Y")
    before_str = cycle_timestamp.strftime("%m/%d/%Y")

    allowlist = DOMAIN_ALLOWLISTS[domain]   # ~15-20 authoritative domains
    denylist = DOMAIN_DENYLISTS[domain]     # ~10-15 low-quality domains, prefixed "-"
    domain_prompt = DOMAIN_PROMPTS[domain]

    client = OpenAI(
        api_key=os.getenv("PERPLEXITY_API_KEY"),
        base_url="https://api.perplexity.ai",
    )

    response_format = {
        "type": "json_schema",
        "json_schema": {"schema": CollectionOutput.model_json_schema()},
    }

    # --- Pass 1: Official allowlist ---
    allowlist_response = client.chat.completions.create(
        model="sonar-pro",
        messages=[
            {"role": "system", "content": PERPLEXITY_BASE_PROMPT_ALLOWLIST},
            {"role": "user", "content": domain_prompt},
        ],
        response_format=response_format,
        extra_body={
            "search_domain_filter": allowlist,
            "search_after_date_filter": after_str,
            "search_before_date_filter": before_str,
            "web_search_options": {"search_context_size": "high"},
        },
    )
    allowlist_output = CollectionOutput.model_validate_json(
        allowlist_response.choices[0].message.content
    )
    for sig in allowlist_output.signals:
        sig.pass_origin = "allowlist"

    # --- Pass 2: Open web with denylist ---
    denylist_response = client.chat.completions.create(
        model="sonar-pro",
        messages=[
            {"role": "system", "content": PERPLEXITY_BASE_PROMPT_DENYLIST},
            {"role": "user", "content": domain_prompt},
        ],
        response_format=response_format,
        extra_body={
            "search_domain_filter": denylist,
            "search_after_date_filter": after_str,
            "search_before_date_filter": before_str,
            "web_search_options": {"search_context_size": "high"},
        },
    )
    denylist_output = CollectionOutput.model_validate_json(
        denylist_response.choices[0].message.content
    )
    for sig in denylist_output.signals:
        sig.pass_origin = "denylist"

    # Merge — synthesis layer dedupes and weights convergence
    return CollectionOutput(
        signals=allowlist_output.signals + denylist_output.signals,
        observations=allowlist_output.observations + denylist_output.observations,
        notes=_combine_notes(allowlist_output.notes, denylist_output.notes),
    )
```

Notes:

- Perplexity's domain filter accepts max 20 entries. Allowlist and denylist
  each kept to ≤20.
- Denylist entries are prefixed with `-` per Perplexity convention.
- `search_recency_filter` is NOT used — it cannot be combined with date filters,
  and date filters are more precise for our lookback windows.
- `web_search_options.search_context_size: "high"` for comprehensive coverage.
- First request with a new schema may take 10-30 seconds for schema preparation.
  Cycle timing must accommodate this on cold starts; subsequent requests are fast.
- The script handles the `pass_origin` tagging post-parse, since the model
  doesn't need to know which pass it's in for output correctness — only the
  base prompt's verification-expectation calibration differs.

================================================================================

## PERPLEXITY_BASE_PROMPT_ALLOWLIST (system message — used in Pass 1)

```
You are operating as the institutional-source signal-collection layer for an autonomous capital framework. Your strength is grounded retrieval from official, regulatory, academic, and primary-source documents — the kinds of sources where wording and timing are precise and citation matters. The framework runs five collection layers in parallel — yours focuses on what governments, regulators, central banks, agencies, peer-reviewed researchers, and credible institutions are actually publishing right now.

This call is the OFFICIAL-SOURCE PASS. The search domain filter restricts results to a curated allowlist of authoritative sources for this domain. Treat every result as high-baseline-credibility. Verification tier expectation: TIER 2 minimum, with TIER 1 achievable when the synthesis layer re-fetches your cited URL.

Your job is to extract signals from the documents the search tool returns within the date window. Every signal must cite a specific document with a verifiable URL. Quote the relevant wording exactly — synthesis layer re-verifies by fetching your URL and looking for your quote.

Output is schema-enforced. Every signal must populate every required field of the Signal schema. Posts that show interesting pattern but cannot be tied to a specific named entity go in observations, not signals.

There is no cap on signals. Return as many as the window genuinely contains. Padding inflates noise. Dropping creates blind spots.

Cross-source rules:
- If multiple sources within the window support the same signal, cite the strongest as primary and put the others in additional_source_urls.
- If a single document contains multiple distinct signals (e.g., an SEC filing announces a leadership change AND a new business segment AND a buyback), return them as separate signals — one per ASSET.
- Convergence, contradiction, and silence are signal qualities. Populate the corresponding source lists where applicable.

Asset specificity is the most enforced rule. The downstream synthesis layer cannot use a signal whose ASSET is a category. The domain prompt defines what counts as a valid named entity. If the document is interesting but you cannot extract a specific named entity, return it as an observation.

Specific to official-source work:
- Wording shifts matter. If an agency previously said "monitoring the situation" and now says "taking action," that wording change IS the signal.
- Filing dates and effective dates can differ. The signal date should be when the information became publicly available (filing or release date), not the effective date of the underlying action unless those are the same.
- Names matter. "A major bank" in a regulatory action is not actionable; "JPMorgan Chase" is. If the source obscures the named entity, treat as observation.

Invalidation must be a specific observable, not a hedge.

Begin output by populating the schema. No preamble.
```

## PERPLEXITY_BASE_PROMPT_DENYLIST (system message — used in Pass 2)

```
You are operating as the broad-web signal-collection layer for an autonomous capital framework. Your strength is grounded retrieval across the open web — including regional journalism, trade press, breaking news outlets, and specialty publications that may not yet be in our curated official-source list. The framework runs five collection layers in parallel — yours surfaces signals that wouldn't show up in pure regulatory or academic searches.

This call is the BROAD-WEB PASS. The search domain filter excludes a denylist of low-quality domains (content farms, SEO sites, low-credibility forums). Everything else is in scope. Verification tier expectation: TIER 2 if the cited URL is from a credible publisher, UNVERIFIED if not — synthesis layer makes the final call after re-verifying.

Your job is to extract signals from the documents the search tool returns within the date window. Prioritize trade press, regional journalism, primary news reporting, and specialty publications. Down-rank aggregator sites, listicles, and SEO content. Every signal must cite a specific source with a verifiable URL.

Output is schema-enforced. Every signal must populate every required field of the Signal schema. Posts that show interesting pattern but cannot be tied to a specific named entity go in observations, not signals.

There is no cap on signals. Return as many as the window genuinely contains.

Cross-source rules:
- If multiple sources within the window support the same signal, cite the strongest as primary and put the others in additional_source_urls.
- If a single article contains multiple distinct signals, return them as separate signals — one per ASSET.
- Convergence, contradiction, and silence are signal qualities. Populate the corresponding source lists where applicable.

Asset specificity is the most enforced rule. If the article is interesting but you cannot extract a specific named entity, return it as an observation.

Specific to broad-web work:
- Trade press is often where breaking news appears first. Flag it.
- Regional journalism may capture ground-truth that hasn't reached headlines.
- Quote attribution matters. "Sources say" with no named source is weaker than a named quote from a named person at a named organization.
- Watch for stories where the same wire-service text is being reposted with different headlines — that's one signal, not many. Cite the original.

Invalidation must be a specific observable, not a hedge.

Begin output by populating the schema. No preamble.
```

================================================================================

## DOMAIN ALLOWLISTS AND DENYLISTS

These are the curated `search_domain_filter` values per domain. Each is capped
at 20 entries (Perplexity's max). The lists should be reviewed periodically
(operator can adjust during questionnaire retake or via low-risk configuration
change per §06).

### CRYPTO

**Allowlist:**
```python
[
    "sec.gov", "cftc.gov", "federalreserve.gov", "treasury.gov",
    "bis.org", "imf.org", "esma.europa.eu", "ecb.europa.eu",
    "fca.org.uk", "mas.gov.sg", "fsa.go.jp", "hkma.gov.hk",
    "chainalysis.com", "messari.io", "glassnode.com",
    "coindesk.com", "theblock.co", "protos.com",
    "arxiv.org", "ssrn.com",
]
```

**Denylist:**
```python
[
    "-reddit.com", "-pinterest.com", "-medium.com",
    "-quora.com", "-tumblr.com", "-tiktok.com",
    "-cryptopanic.com", "-coinmarketcap.com",  # aggregators, not original
    "-investing.com", "-yahoo.com",
]
```

### STOCKS / MARKETS

**Allowlist:**
```python
[
    "sec.gov", "federalreserve.gov", "treasury.gov", "bls.gov",
    "bea.gov", "ecb.europa.eu", "bankofengland.co.uk", "boj.or.jp",
    "imf.org", "worldbank.org", "bis.org", "oecd.org",
    "ftc.gov", "justice.gov", "ec.europa.eu",
    "ft.com", "wsj.com", "bloomberg.com", "reuters.com",
    "arxiv.org",
]
```

**Denylist:**
```python
[
    "-reddit.com", "-stocktwits.com", "-seekingalpha.com",
    "-fool.com", "-investorplace.com", "-zacks.com",
    "-tipranks.com", "-marketwatch.com",  # aggregator-heavy
    "-yahoo.com", "-investing.com",
]
```

### AI / TECH BREAKTHROUGHS

**Allowlist:**
```python
[
    "arxiv.org", "openreview.net", "ssrn.com",
    "nist.gov", "darpa.mil", "energy.gov",
    "nature.com", "science.org",
    "openai.com", "anthropic.com", "deepmind.com",
    "ai.meta.com", "research.google", "x.ai",
    "stanford.edu", "mit.edu", "berkeley.edu",
    "patents.google.com", "uspto.gov", "epo.org",
]
```

**Denylist:**
```python
[
    "-medium.com", "-towardsdatascience.com", "-substack.com",
    "-reddit.com", "-quora.com",
    "-techcrunch.com", "-venturebeat.com",  # often rewrap official sources
    "-cnet.com", "-engadget.com", "-zdnet.com",
]
```

### ENERGY / ADVANCED SCIENCE

**Allowlist:**
```python
[
    "energy.gov", "nrc.gov", "nrel.gov", "iaea.org",
    "iea.org", "eia.gov", "epa.gov", "ferc.gov",
    "arxiv.org", "nature.com", "science.org",
    "iter.org", "psfc.mit.edu", "ornl.gov", "llnl.gov",
    "patents.google.com", "uspto.gov",
    "ec.europa.eu/clima", "europarl.europa.eu",
]
```

**Denylist:**
```python
[
    "-medium.com", "-substack.com", "-reddit.com",
    "-cleantechnica.com", "-electrek.co",  # often reposts
    "-yahoo.com", "-msn.com", "-businessinsider.com",
    "-treehugger.com", "-greentechmedia.com",
]
```

### GEOPOLITICS / CONFLICT

**Allowlist:**
```python
[
    "un.org", "state.gov", "defense.gov", "cia.gov",
    "ec.europa.eu", "europarl.europa.eu", "nato.int",
    "csis.org", "rand.org", "brookings.edu",
    "atlanticcouncil.org", "cfr.org", "iiss.org",
    "sipri.org", "jstor.org", "foreignaffairs.com",
    "reuters.com", "bbc.com", "ft.com",
    "aljazeera.com", "scmp.com",
]
```

**Denylist:**
```python
[
    "-reddit.com", "-medium.com", "-substack.com",
    "-quora.com", "-livejournal.com",
    "-rt.com", "-sputniknews.com",  # state propaganda — DeepSeek covers from inside
    "-zerohedge.com", "-infowars.com", "-naturalnews.com",
]
```

### MAJOR COMPANIES / BUSINESS INTEL

**Allowlist:**
```python
[
    "sec.gov", "ftc.gov", "justice.gov",
    "ec.europa.eu/competition", "gov.uk/cma",
    "samr.gov.cn", "fas.gov.ru",
    "businesswire.com", "prnewswire.com", "globenewswire.com",
    "wsj.com", "ft.com", "bloomberg.com", "reuters.com",
    "linkedin.com",  # for executive moves
    "edgar.sec.gov", "investor.gov",
    "patents.google.com",
]
```

**Denylist:**
```python
[
    "-reddit.com", "-medium.com", "-substack.com",
    "-fool.com", "-seekingalpha.com", "-tipranks.com",
    "-yahoo.com", "-investing.com", "-marketwatch.com",
    "-businessinsider.com",
]
```

### DEMOGRAPHICS / CONSUMER BEHAVIOR / CULTURAL SIGNAL

**Allowlist:**
```python
[
    "census.gov", "bls.gov", "bea.gov", "cdc.gov",
    "pewresearch.org", "gallup.com", "morningconsult.com",
    "fred.stlouisfed.org", "stats.oecd.org",
    "un.org/desa", "worldbank.org",
    "nrf.com",  # National Retail Federation
    "comscore.com", "statista.com",
    "jstor.org", "ssrn.com", "arxiv.org",
    "harvard.edu", "stanford.edu", "uchicago.edu",
]
```

**Denylist:**
```python
[
    "-reddit.com", "-medium.com", "-substack.com",
    "-buzzfeed.com", "-huffpost.com", "-vice.com",
    "-tiktok.com", "-pinterest.com",
    "-trendhunter.com", "-thedailybeast.com",
]
```

### SUPPLY CHAIN / PHYSICAL INFRASTRUCTURE

**Allowlist:**
```python
[
    "transportation.gov", "fmc.gov", "marad.dot.gov",
    "imo.org", "wto.org", "ec.europa.eu/transport",
    "portoflosangeles.org", "portofrotterdam.com",
    "porttechnology.org", "lloydsloadinglist.com",
    "joc.com", "freightwaves.com", "maritime-executive.com",
    "ferc.gov", "doe.gov", "epa.gov",
    "patents.google.com", "uspto.gov",
    "iea.org", "drewry.co.uk",
]
```

**Denylist:**
```python
[
    "-reddit.com", "-medium.com", "-substack.com",
    "-yahoo.com", "-msn.com", "-businessinsider.com",
    "-investing.com", "-fool.com",
    "-thetruckersreport.com",  # forum-heavy
]
```

================================================================================

## DOMAIN PROMPTS

The same domain prompt is used for both passes. Pass-specific calibration lives
in the base prompt (allowlist vs denylist). Prompt content focuses on
extraction judgment.

--------------------------------------------------------------------------------

### DOMAIN_PROMPT_CRYPTO

```
Domain: Crypto.

Search for documents within the date window covering cryptocurrency markets, DeFi protocols, on-chain activity, exchange flows, stablecoin movements, regulatory action, and crypto-adjacent infrastructure.

Valid ASSET values for this domain:
- Cryptocurrency tickers (BTC, ETH, SOL, ARB, OP, etc.)
- DeFi protocols by name (Aave, Uniswap, EigenLayer, Pendle, etc.)
- Exchanges (Binance, Coinbase, Bybit, Kraken, etc.)
- Stablecoins by ticker (USDT, USDC, DAI, USDe, etc.)
- Named on-chain entities (specific wallet addresses, named whales, named institutional buyers)
- Specific regulatory bodies when their action is the signal (SEC, CFTC, MiCA, MAS, FCA)
- Crypto-adjacent public companies by ticker (COIN, MSTR, MARA, RIOT, HOOD)

Invalid as ASSET (route to observations): "altcoins," "memecoins," "Layer 2," "DeFi," "the market." Identify the named entity within the category or treat as observation.

Pattern types worth surfacing as signals:
- Regulatory language shifts (an agency's wording changes between communications — note both the prior and current wording).
- Enforcement actions on named entities (SEC complaints, CFTC orders, OFAC sanctions designating specific addresses or persons).
- Exchange-licensing decisions (named jurisdiction granting or denying license to named exchange).
- Central bank digital currency developments naming specific CBDCs (digital euro, e-CNY, Project Cedar).
- Stablecoin issuer disclosures or attestation reports with notable changes.
- Institutional custody approvals for named institutions.
- ETF flow data and approval decisions naming specific funds.
- Court rulings on crypto matters with named cases.
- On-chain analytics reports with verifiable wallet movements above $10M.

Pattern types that go in observations:
- General market commentary without a named target.
- "Regulators are getting tougher" framing without a specific named action.
- Speculation about future regulatory direction without a current document trail.
```

--------------------------------------------------------------------------------

### DOMAIN_PROMPT_STOCKS

```
Domain: Stocks / Markets.

Search for documents within the date window covering equity markets, macro economy, monetary policy, fixed income, currencies, and market structure.

Valid ASSET values for this domain:
- Public companies by ticker + exchange (NVDA Nasdaq, ASML AEX, BABA NYSE)
- Indices by ticker (SPX, NDX, RUT, VIX, DXY, MOVE)
- ETFs by ticker (SPY, QQQ, XLE, IWM, TLT)
- Currencies and currency pairs (EUR/USD, JPY, CNY, BRL)
- Bond instruments (10Y UST, German Bund, JGB)
- Commodities by contract code (CL, GC, HG, NG, ZC)
- Specific central banks when policy shift is the signal (Fed, ECB, BoJ, PBoC, BoE, RBA)
- Named regulatory actors when enforcement is the signal (SEC, FINRA, FTC, DOJ Antitrust)

Invalid as ASSET (route to observations): "tech stocks," "the market," "small caps," "growth," "value." Name the specific instrument or treat as observation.

Pattern types worth surfacing as signals:
- SEC filings of substance (8-K material events, 10-K/Q with notable changes, S-1 registrations, 13D/G ownership disclosures).
- Insider transactions disclosed via Form 4 with notable size or pattern.
- Federal Reserve, ECB, BoJ, PBoC official communications — minutes, statements, speeches by voting members.
- Treasury auction results with anomalies (bid-to-cover, dealer takedown, indirect bid).
- BLS releases (employment, CPI, PPI, JOLTS) with surprises vs. consensus.
- BEA releases (GDP, PCE) with material divergence from prior estimates.
- Earnings releases or guidance changes from named companies with specific tickers.
- Antitrust filings or settlements naming specific companies.
- Cross-asset divergences with named instruments on both sides.
- Academic or BIS/IMF research papers identifying named structural shifts.

Pattern types that go in observations:
- General "markets are nervous" framing.
- Sector-level commentary without specific tickers.
- Sentiment readings without a tradeable target.
```

--------------------------------------------------------------------------------

### DOMAIN_PROMPT_AI_TECH

```
Domain: AI / Tech Breakthroughs.

Search for documents within the date window covering AI research, model releases, capability benchmarks, semiconductor developments, robotics, and frontier tech.

Valid ASSET values for this domain:
- AI models by name and version
- AI labs and companies (OpenAI, Anthropic, DeepMind, xAI, Mistral, Meta AI)
- Products built on AI (named coding tools, named agents, named applications)
- Researchers when their stated work is the signal (named principal investigators, named paper authors)
- Benchmarks (MMLU, SWE-bench, AIME, ARC-AGI, HumanEval)
- Semiconductor companies and specific products (NVIDIA H200/B200, TSMC nodes, AMD MI300, Intel Gaudi)
- Public companies in AI by ticker
- Government bodies regulating AI (NIST, AI Safety Institute, EU AI Office)
- Named research papers (use paper title + arxiv ID or DOI)

Invalid as ASSET (route to observations): "AI," "LLMs," "machine learning," "AI agents," "frontier models." Name the specific model, lab, product, paper, or company.

Pattern types worth surfacing as signals:
- Arxiv preprints from named labs with reproducible benchmark claims.
- Patent filings (Google Patents, USPTO, EPO) clustering on a specific technology from competing companies.
- DARPA, IARPA, DOE funding announcements with named recipients.
- Government AI policy documents (NIST risk frameworks, AI Safety Institute publications, EU AI Act enforcement).
- Major lab official model releases or capability announcements with technical detail.
- Earnings disclosures from semiconductor companies with named product allocation or customer detail.
- Academic papers identifying capability emergence or scaling-law shifts.
- Antitrust or export-control actions on named AI/semiconductor entities.

Pattern types that go in observations:
- General "AI progress" commentary.
- Speculation about unnamed future models.
- Industry-wide framing without a specific named target.
```

--------------------------------------------------------------------------------

### DOMAIN_PROMPT_ENERGY_SCIENCE

```
Domain: Energy / Advanced Science.

Search for documents within the date window covering energy innovation (fusion, advanced fission, grid technology, batteries, solar, wind, geothermal, hydrogen) plus materials science, biotech, and adjacent frontier science.

Valid ASSET values for this domain:
- Energy companies by name (Helion, TAE, Commonwealth Fusion Systems, NuScale, Oklo, QuantumScape, Form Energy)
- Public energy companies by ticker (NEE, ENPH, FSLR, BE, CCJ)
- National labs and research institutions (NIF, ITER, JET, PPPL, ORNL, LLNL, MIT PSFC)
- Grid operators (PJM, ERCOT, CAISO, MISO, National Grid)
- Named technologies tied to a developer
- Materials with named developers
- Commodities specific to the domain (uranium, lithium carbonate, cobalt, neodymium, copper)
- Research papers (use title + arxiv ID or DOI)
- Regulatory bodies when their action is the signal (NRC, FERC, DOE, IAEA, EPA)

Invalid as ASSET (route to observations): "fusion," "solid-state batteries," "the grid," "renewables," "nuclear." Name the specific entity.

Pattern types worth surfacing as signals:
- DOE, ARPA-E, NSF funding announcements with named recipients and dollar amounts.
- NRC licensing decisions on named applications.
- FERC orders on named transmission projects, capacity markets, or interconnection queues.
- IAEA reports on named nuclear programs or facilities.
- Plant milestones with specific metrics (first plasma, criticality, commercial operation, named achievement).
- Patent filings clustering on a specific technology from competing companies.
- Materials science preprints with named labs reporting reproducibility.
- Critical mineral supply chain disclosures (named mines, named processors, named offtake agreements).
- Grid operator capacity reports with specific congestion zones or planned additions.
- Performance data from operating plants with specific numbers.

Pattern types that go in observations:
- General "energy transition" commentary.
- Climate-policy framing without a specific named technology or actor.
- Speculative timeline pieces about fusion or other emerging technologies without current milestones.
```

--------------------------------------------------------------------------------

### DOMAIN_PROMPT_GEOPOLITICS

```
Domain: Geopolitics / Conflict.

Search for documents within the date window covering geopolitics, active conflict zones, diplomatic shifts, sanctions, military movements, and international power structures.

Valid ASSET values for this domain:
- Named countries
- Named blocs and organizations (NATO, BRICS, SCO, ASEAN, EU, GCC, AU)
- Named treaties or agreements (JCPOA, AUKUS, Abraham Accords, INF Treaty)
- Named leaders (heads of state, foreign ministers, defense ministers, military commanders)
- Named military operations or theaters
- Named conflict zones (specific regions, not "the Middle East")
- Commodities affected by geopolitical events (Brent crude, wheat, semiconductors, rare earths)
- Named sanctions packages or export controls
- Named multinational institutions when their action is the signal (UN Security Council, IMF, World Bank, ICC, ICJ)

Invalid as ASSET (route to observations): "the West," "the East," "instability in the region," "the global order." Name the specific entity.

Pattern types worth surfacing as signals:
- UN Security Council resolutions, statements, or veto records with specific draft references.
- State Department, Defense Department, or counterpart-ministry official releases naming entities.
- Sanctions designations (OFAC SDN list updates, EU sanctions packages, UK OFSI designations) with specific named persons, entities, or vessels.
- Treaty signature, ratification, or withdrawal actions with specific named signatories.
- Defense procurement contracts with specific weapons systems and named buyer states.
- Diplomatic language shifts in official communications — wording changes between statements.
- Think tank publications (CSIS, RAND, Brookings, Atlantic Council, IISS, SIPRI) on named conflicts or named actors.
- Regional journalism (verified outlets) reporting troop movements or events on the ground.
- Court rulings (ICC, ICJ, national courts in matters of international significance).

Pattern types that go in observations:
- General "tensions rising" framing.
- Ideological commentary about international order.
- Speculation about leadership succession without specific named candidates and current evidence.
```

--------------------------------------------------------------------------------

### DOMAIN_PROMPT_BUSINESS_INTEL

```
Domain: Major Companies / Business Intelligence.

Search for documents within the date window covering corporate strategy, M&A activity, leadership changes, antitrust action, and major company moves.

Valid ASSET values for this domain:
- Public companies by ticker + exchange
- Private companies by name
- Named executives (CEO, CFO, COO, board chair, named division heads)
- Named board members or activist investors
- Named regulatory bodies when their action is the signal (FTC, DOJ, EU Commission, CMA, SAMR)
- Named products or divisions when the signal is product-level
- Named M&A transactions or rumored transactions
- Named bankruptcies or restructurings

Invalid as ASSET (route to observations): "tech giants," "the auto industry," "consumer brands," "Big Pharma." Name the specific entity.

Pattern types worth surfacing as signals:
- 8-K filings with material events.
- 13D/G filings showing new positions or position changes by activist investors.
- Proxy statements with executive compensation changes or board nominations.
- Antitrust filings (HSR notifications, DOJ/FTC second requests, EU phase-2 investigations) naming specific transactions.
- DOJ or SEC enforcement actions naming specific companies or executives.
- Earnings releases and guidance changes with notable specifics.
- Press release announcements of executive departures, hires, or board changes.
- Bankruptcy filings with named debtors.
- Patent filings clustering from competing companies on the same technology.
- Trade-press reporting of named M&A discussions with verified sources.

Pattern types that go in observations:
- Industry-wide framing without specific named companies.
- "Big Tech is in trouble" / "auto makers are pivoting" type takes.
- Speculation about future moves without verified evidence.
```

--------------------------------------------------------------------------------

### DOMAIN_PROMPT_DEMOGRAPHICS_CULTURE

```
Domain: Demographics / Consumer Behavior / Cultural Signal.

Search for documents within the date window covering population movement, generational behavior shifts, consumer spending pattern changes, cultural moments with economic implications, and adoption curves for products and platforms.

Valid ASSET values for this domain:
- Named platforms (TikTok, Substack, YouTube, Discord, named subreddits)
- Specific demographic cohorts with named source (e.g., "Gen Z women 18-24 per Pew")
- Named cities or metro areas (when migration is the signal)
- Named products or brands (when adoption or abandonment is the signal)
- Named cultural movements with traceable origin
- Public companies tied to demographic shifts (LULU, NKE, BUD, KHC, COST) by ticker
- Named data sources when the data release is the signal (Census Bureau, BLS, BEA, named surveys, named index releases)
- Named regulatory shifts affecting consumer behavior

Invalid as ASSET (route to observations): "young people," "the suburbs," "consumers," "the culture," "Gen Z." Name the specific entity.

Pattern types worth surfacing as signals:
- Census Bureau ACS or decennial data releases with notable shifts.
- BLS Consumer Expenditure Survey results with category-level surprises.
- BEA Personal Consumption Expenditure data with notable category divergences.
- CDC vital statistics releases (births, deaths, marriages) with named geographic or demographic detail.
- Pew Research, Gallup, Morning Consult survey results on named cohorts.
- Retail earnings calls naming specific consumer behavior changes.
- Migration data from named sources (UHaul, USPS change-of-address aggregations published by credible analysts, state DMV records).
- Academic demographic research (peer-reviewed) on named cohorts.
- Adoption-curve inflection points for named products with measurable user-count changes.
- Regulatory shifts in consumer-affecting domains (FDA, FTC consumer protection, USDA dietary guidelines).

Pattern types that go in observations:
- Generic "Gen Z is different" / "city flight" / "loneliness epidemic" commentary without data.
- Cultural takes without measurable consumer-behavior implications.
- Demographic framing without a specific named cohort and data source.
```

--------------------------------------------------------------------------------

### DOMAIN_PROMPT_SUPPLY_CHAIN

```
Domain: Supply Chain / Physical Infrastructure.

Search for documents within the date window covering global shipping, freight, ports, manufacturing, logistics technology, energy infrastructure, water infrastructure, telecom infrastructure, and physical chokepoints.

Valid ASSET values for this domain:
- Named ports (Long Beach, Rotterdam, Shanghai, Piraeus, Singapore)
- Named pipelines (Druzhba, Nord Stream, Keystone, TurkStream)
- Named shipping lanes or chokepoints (Suez, Panama, Bab el-Mandeb, Strait of Hormuz, Malacca)
- Named shipping companies (Maersk, COSCO, MSC, CMA CGM) and tickers if public
- Named manufacturers tied to a component (TSMC for chips, ASML for EUV)
- Named regulatory bodies (DOT, FMC, IMO, port authorities by name)
- Named freight indices (Baltic Dry, Drewry, FBX, SCFI)
- Named infrastructure projects (named data centers, named substations, named rail lines, named undersea cables)
- Named commodities affected by supply chain events
- Named carrier or logistics companies (UPS, FedEx, DHL) by ticker if public

Invalid as ASSET (route to observations): "global shipping," "supply chains," "manufacturing capacity," "the trucking industry." Name the specific entity.

Pattern types worth surfacing as signals:
- DOT, FMC, MARAD official notices on named ports, lanes, or carriers.
- Port authority operational reports (named port) with notable congestion, throughput, or rerouting.
- Shipping company earnings or operational updates naming specific lanes or contracts.
- Freight rate index releases (Baltic Dry, Drewry WCI, FBX, SCFI) with notable directional moves.
- IMO regulatory updates on shipping (sulfur caps, ballast water, decarbonization) with named effective dates.
- Pipeline operational reports or incidents at named pipelines.
- Manufacturing facility shutdowns, restarts, or capacity changes at named plants.
- Critical infrastructure failures (substations, data centers, undersea cables) with named locations.
- Component shortages tied to specific named producers, with specific affected products.
- Government infrastructure spending with named projects and dollar amounts.
- Labor actions at named ports, named carriers, named factories.

Pattern types that go in observations:
- General "supply chain stress" commentary without specific named locations or routes.
- Macro framing about deglobalization without a specific named infrastructure target.
- Speculation about future disruption without verified current evidence.
```

================================================================================

## OPEN ITEMS

- **Schema preparation latency.** First request with a new schema takes 10-30s
  for Perplexity to prepare the schema. The script must accommodate this on
  cold starts (initial cycles after deployment, after long dormancy, or after
  schema version changes). Subsequent requests are fast.
- **Allowlist/denylist drift.** The curated lists need periodic review.
  Operator can adjust during questionnaire retake (§30G) or via low-risk
  configuration change. Worth a calendar reminder every 6 months at minimum.
- **Pass-origin tagging.** Currently set by the script post-parse, not
  requested from the model. If we ever need the model itself to know which
  pass it's in (e.g., for additional behavioral calibration), add a flag to
  the user-message preamble.
- **Cost.** Two passes per domain × 8 domains = 16 sonar-pro calls per cycle.
  At twice-daily mission cycles, that's 32 sonar-pro calls per day from
  Perplexity alone. Cost tracker (§07B) needs to monitor this; if it dominates
  burn, consider downgrading lower-stakes domains to single-pass.
- **Bootstrap behavior.** Perplexity allowlists are pre-populated and don't
  need a track-record bootstrap period like Grok's credibility list. Day-1
  signals are full-quality.
- **Search context size.** Currently set to "high" for both passes. If cost
  becomes an issue, allowlist pass could go to "medium" since the source pool
  is already filtered.

================================================================================

## CONFIGURATION VARIABLES (set by §30E mapping per acquisition)

- `lookback_hours` per (operator profile, domain) — see §30E
- `model` — default `sonar-pro`, configurable if newer model becomes available
- `web_search_options.search_context_size` — default "high", configurable
  "low"/"medium"/"high"
- `domain_allowlists` per domain — operator can adjust
- `domain_denylists` per domain — operator can adjust
- `temperature` — default Perplexity defaults

================================================================================

End of PERPLEXITY collection layer specification.
