# Soccer Analytics ML + AI Copilot Proposal

## Evolving Harding Men's Soccer from RAG App to Predictive Intelligence Platform

**Prepared by Claudio** | February 17, 2026 | For Daniel @ ed-insights.ai

---

## 1. Executive Summary

Daniel's two projects — the Harding Soccer RAG app and the DS4B 301-P BI Copilot — are two halves of a powerful whole. The soccer project already has a clean data pipeline (web scraping → structured data models → DuckDB + Chroma → RAG chatbot), while P2 demonstrates the full ML-to-AI-agent workflow (H2O AutoML → scored database → SQL agent → LangGraph routing → Plotly charting → Streamlit). The natural next step is to fuse them: train ML models on soccer data, load predictions into the existing DuckDB/SQL layer, and wire up a LangGraph-powered Soccer Intelligence Copilot that can answer both semantic questions ("Tell me about the Rogers State game") and predictive ones ("What's our win probability against Fort Hays if Grudis starts?").

This isn't just a course project — it's a portfolio piece and a potential product. College coaches, athletic directors, and sports analytics programs are starving for accessible, AI-powered tools that don't require a data science degree to use. A Streamlit app where you ask questions in plain English and get predictions, charts, and scouting reports back? That's a real product. And Daniel already has 80% of the infrastructure built.

The vision: **ed-insights.ai becomes the platform where college athletics meets AI** — starting with Harding soccer, expanding to other sports, other schools, and eventually offering a self-service analytics copilot for any college program that can provide a box score URL.

---

## 2. What P2 Teaches Us — Patterns That Map to Soccer

The BI Copilot project is essentially a blueprint. Here's how each component maps:

| P2 Component | What It Does | Soccer Equivalent |
|---|---|---|
| **H2O AutoML Lead Scoring** | Predicts purchase probability from lead features (member_rating, country, optin_days, email_provider) | Predicts game outcome from team/player features (shots, possession, home/away, opponent strength) |
| **Scored Database (SQLite)** | Stores leads + their ML predictions (`p1` column) in a queryable SQL table | Stores games + predicted win probability, player ratings, expected goals in DuckDB |
| **SQL Agent (LangChain)** | Translates natural language → SQL → executes → returns results | Same — "Which players have the highest predicted goals next season?" → SQL |
| **Routing Preprocessor** | Determines if user wants a chart or table | Same — "Show me a chart of our win probability by opponent" vs "List the top scorers" |
| **Chart Generator (Plotly)** | AI writes Plotly code from instructions + data | Same — generates heatmaps, shot maps, performance trend lines |
| **LangGraph DAG** | Orchestrates the full pipeline with conditional routing | Same architecture, extended with RAG retrieval node for narrative questions |
| **Streamlit UI** | Chat interface with persistent plots and dataframes | Soccer Copilot with game summaries, predictions, and visualizations |

### Key Architectural Insight from P2

The most important pattern is the **scored database as the bridge between ML and AI**. In P2, H2O scores every lead, those scores go into SQLite, and the SQL agent queries them. This decoupling is powerful because:

1. Models can be retrained independently of the app
2. The agent doesn't need to understand ML — just SQL
3. New predictions just become new columns in existing tables

For soccer, this means: train your models offline, score every game/player/matchup, dump results into DuckDB, and let the copilot query them naturally.

---

## 3. Prediction Opportunities — Ranked by Feasibility × Value

### Tier 1: Build Now (Data Exists, High Value)

#### 🏆 1. Game Outcome Prediction (Win / Draw / Loss)

- **What**: Predict the result of upcoming games based on historical team and player stats
- **Target**: Multiclass (Win/Draw/Loss) or binary (Win vs Not-Win)
- **Features**: team_shots, team_sog, team_corners, team_saves, opponent_same_features, home/away, rolling averages (last 3, last 5 games)
- **Data**: ✅ All 18 games with full team_game_stats + player_game_stats
- **Feasibility**: HIGH — straightforward classification, 18 games is small but can be augmented with opponent data
- **Value**: VERY HIGH — coaches love win probability. "We have a 65% chance against Newman if we maintain our shot accuracy."
- **Model**: XGBoost or LightGBM (H2O AutoML handles this). With 18 games, consider leave-one-out cross-validation.

#### ⚽ 2. Expected Goals (xG) Model

- **What**: Predict the probability that each shot results in a goal, based on shot context
- **Target**: Binary (goal / no goal) per shot
- **Features**: player_position, is_starter, shots_on_goal_ratio, game_minute (from events), home/away
- **Data**: ✅ Player-level shots + goals per game exist. Events have goal timestamps.
- **Feasibility**: MEDIUM-HIGH — need to derive shot-level features from aggregate data
- **Value**: VERY HIGH — xG is the gold standard metric in modern soccer analytics. "Grudis is outperforming his xG by 1.5 goals — he's clinical."

#### 📊 3. Player Performance Rating

- **What**: Composite rating per player per game (like a match rating)
- **Target**: Continuous score (0-10) derived from weighted contributions
- **Features**: goals, assists, shots, shots_on_goal, minutes, starter_bonus, win_contribution
- **Data**: ✅ Complete player_game_stats for all 18 games
- **Feasibility**: HIGH — can start with a weighted formula, evolve to ML
- **Value**: HIGH — "Grudis averaged 7.8 this season. Halpin is at 6.2 but trending up."

### Tier 2: Build Next (Some Data Engineering Needed)

#### 🔄 4. Momentum / Form Index

- **What**: Rolling performance metric showing team trajectory
- **Target**: Continuous (team form score)
- **Features**: Rolling goals scored, goals conceded, shots differential, results (last 3-5 games)
- **Data**: ✅ Derivable from existing game data with time-series engineering
- **Feasibility**: HIGH — feature engineering exercise, not complex modeling
- **Value**: MEDIUM-HIGH — "Our form index is 7.2, highest since week 4"

#### 🏥 5. Fatigue / Workload Indicator

- **What**: Flag players at risk of performance decline based on playing time patterns
- **Target**: Binary (fatigued / fresh) or continuous load score
- **Features**: cumulative_minutes, games_started_streak, minutes_per_game_rolling, rest_days_between_games
- **Data**: ✅ Minutes per game exist. Game dates exist. Rest days derivable.
- **Feasibility**: MEDIUM — need to derive rest days from game dates, define fatigue thresholds
- **Value**: MEDIUM-HIGH — "Grudis has played 90 min in 5 straight games. Consider rest."

#### 🎯 6. Key Player Impact Score

- **What**: Which players most influence game outcomes? (like WAR in baseball)
- **Target**: Continuous (win contribution metric)
- **Features**: Per-player stats correlated with team wins/losses, minutes played in wins vs losses
- **Data**: ✅ Player stats + game outcomes both available
- **Feasibility**: MEDIUM — requires careful statistical design (correlation ≠ causation)
- **Value**: HIGH — "When Akpanudo starts, our win rate is 60% vs 30% without him"

### Tier 3: Build Later (Data Augmentation Required)

#### 🔍 7. Opponent Scouting Report Generator

- **What**: AI-generated scouting report for upcoming opponents
- **Target**: Text generation grounded in data (RAG + structured)
- **Features**: Opponent historical stats from games.csv + scraped opponent data
- **Data**: ⚠️ Need to scrape opponent team pages (same format as Harding's)
- **Feasibility**: MEDIUM — scraping infrastructure exists, just needs more targets
- **Value**: VERY HIGH — "Rogers State's weakness: they concede from corners. We should focus set pieces."

#### 📈 8. Season Trajectory Forecasting

- **What**: Project final season record from current performance
- **Target**: Simulated season outcomes (Monte Carlo)
- **Features**: Current form, remaining schedule difficulty, historical performance
- **Data**: ⚠️ Need conference schedule data + more seasons for training
- **Feasibility**: LOW-MEDIUM — Monte Carlo simulation, not ML per se
- **Value**: MEDIUM — "Based on current form, we project 10-5-3 final record"

#### 🏟️ 9. Optimal Lineup Recommendation

- **What**: Suggest starting XI based on opponent, player form, and fatigue
- **Target**: Lineup configuration → predicted outcome
- **Features**: All player metrics + opponent profile + fatigue indicators
- **Data**: ⚠️ Need multiple seasons to have enough lineup variations
- **Feasibility**: LOW — combinatorial problem, needs more data
- **Value**: VERY HIGH — the holy grail for coaches

---

## 4. Recommended Architecture

### Current State (Soccer RAG App)

```
┌─────────────┐    ┌──────────────┐    ┌─────────────┐    ┌──────────┐
│  Web Scraper │───▶│ Data Modeler  │───▶│  DuckDB +   │───▶│ Streamlit│
│  (Notebook 1)│    │ (Notebook 2)  │    │  Chroma     │    │ RAG Chat │
└─────────────┘    └──────────────┘    └─────────────┘    └──────────┘
```

### Proposed State (Soccer Intelligence Copilot)

```
┌──────────────────────────────────────────────────────────────────────┐
│                        DATA LAYER                                     │
│                                                                       │
│  ┌───────────┐   ┌──────────────┐   ┌────────────────┐              │
│  │Web Scraper│──▶│Data Modeler  │──▶│  DuckDB        │              │
│  │(existing) │   │(existing)    │   │  + NEW tables: │              │
│  └───────────┘   └──────────────┘   │  predictions   │              │
│                                      │  player_ratings│              │
│  ┌───────────┐   ┌──────────────┐   │  xg_scores     │              │
│  │ H2O AutoML│──▶│Score Pipeline│──▶│  form_index    │              │
│  │ (NEW)     │   │(NEW)         │   └────────────────┘              │
│  └───────────┘   └──────────────┘          │                         │
│                                             │                         │
│  ┌───────────────────────┐                  │                         │
│  │ Chroma Vector Store   │◀─────────────────┘                         │
│  │ (existing + enriched) │    game reports + prediction narratives    │
│  └───────────────────────┘                                            │
└──────────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌──────────────────────────────────────────────────────────────────────┐
│                     INTELLIGENCE LAYER (LangGraph)                    │
│                                                                       │
│  ┌─────────────────┐                                                 │
│  │Routing Preproc. │ ── "What kind of question is this?"             │
│  └────────┬────────┘                                                 │
│           │                                                           │
│     ┌─────┼──────────────┐                                           │
│     ▼     ▼              ▼                                           │
│  ┌──────┐ ┌────────┐ ┌────────────┐                                 │
│  │SQL   │ │RAG     │ │Prediction  │                                 │
│  │Agent │ │Agent   │ │Agent (NEW) │                                 │
│  └──┬───┘ └───┬────┘ └─────┬──────┘                                 │
│     │         │             │                                         │
│     ▼         ▼             ▼                                         │
│  ┌──────────────────────────────┐                                    │
│  │  Chart / Table / Narrative   │                                    │
│  │  Decision + Generation       │                                    │
│  └──────────────────────────────┘                                    │
└──────────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌──────────────────────────────────────────────────────────────────────┐
│                     PRESENTATION LAYER                                │
│                                                                       │
│  ┌─────────────────────────────────────┐                             │
│  │  Streamlit Soccer Intelligence      │                             │
│  │  Copilot                            │                             │
│  │                                     │                             │
│  │  ┌─────────┐ ┌──────┐ ┌─────────┐ │                             │
│  │  │Chat Tab │ │Stats │ │Predict  │ │                             │
│  │  │(RAG)    │ │Dash  │ │Dashboard│ │                             │
│  │  └─────────┘ └──────┘ └─────────┘ │                             │
│  └─────────────────────────────────────┘                             │
└──────────────────────────────────────────────────────────────────────┘
```

### Three-Agent Router (Extended from P2)

The P2 BI Copilot uses a two-path router (chart vs table). The soccer copilot extends this to three paths:

```
User Question
      │
      ▼
┌─────────────┐
│   Router    │
│ (3-way)    │
└─────┬───────┘
      │
  ┌───┼───────────────┐
  ▼   ▼               ▼
┌───┐ ┌────┐  ┌──────────┐
│SQL│ │RAG │  │Prediction│
│   │ │    │  │          │
└─┬─┘ └─┬──┘  └────┬─────┘
  │     │          │
  ▼     ▼          ▼
  ┌────────────────────┐
  │ Output Formatter   │
  │ (table/chart/text) │
  └────────────────────┘
```

**Routing logic:**
- "Who scored against Rogers State?" → **RAG** (semantic retrieval from game reports)
- "Show me a chart of shots by game" → **SQL** + **Chart** (structured query + visualization)
- "What's our predicted win probability against Fort Hays?" → **Prediction Agent** (ML model inference)
- "Generate a scouting report for Newman" → **RAG + SQL + Prediction** (hybrid — pull opponent data, run predictions, generate narrative)

---

## 5. Implementation Roadmap

### Phase 1: ML Foundation (2-3 weeks)

**Goal**: Train first models, create scored database tables

1. **Feature Engineering Script** (`05_feature_engineering.py`)
   - Load structured data from DuckDB/Parquet
   - Create per-game feature vectors: rolling averages, differentials, home/away encoding
   - Create player-level feature vectors: per-game stats, cumulative stats, form metrics
   - Output: `features_games.parquet`, `features_players.parquet`

2. **Model Training** (`06_machine_learning.py`)
   - H2O AutoML for game outcome prediction (Win/Draw/Loss)
   - Simple weighted formula for player ratings (evolve to ML later)
   - xG model using shot-level data
   - Output: saved H2O models in `models/`

3. **Score Pipeline** (`07_score_pipeline.py`)
   - Load models, score all historical games and players
   - Create new DuckDB tables: `game_predictions`, `player_ratings`, `xg_scores`
   - Generate prediction narrative documents for Chroma
   - Output: enriched DuckDB + Chroma stores

### Phase 2: Intelligence Layer (2-3 weeks)

**Goal**: Build the LangGraph-powered copilot

4. **SQL + Prediction Agent** (`08_soccer_sql_agent.py`)
   - Extend P2's SQL agent to work with DuckDB (instead of SQLite)
   - Add database context for soccer-specific tables
   - Create prediction agent node that can run models on-demand

5. **Three-Way Router** (`09_soccer_langgraph.py`)
   - Routing preprocessor with soccer-aware classification
   - Conditional edges for SQL / RAG / Prediction paths
   - Chart generator with soccer-themed styling (team colors, pitch diagrams)

6. **Agent Module** (`soccer_intelligence_agent/`)
   - `agent.py` — `make_soccer_intelligence_agent()` function (mirrors P2's pattern)
   - `utils.py` — SQL/Python parsers, soccer-specific helpers
   - `prompts.py` — All prompt templates (routing, chart instructions, scouting reports)

### Phase 3: Streamlit App (1-2 weeks)

**Goal**: Ship the Soccer Intelligence Copilot

7. **Streamlit App** (`10_soccer_copilot_app.py`)
   - Three-tab layout: Chat (RAG), Stats Dashboard, Predictions
   - Persistent plots and dataframes (from P2 pattern)
   - Model selection sidebar
   - Example questions for each category

8. **Data Refresh Pipeline** (`refresh_data.py`)
   - Automated script to re-scrape, re-model, re-score
   - Can be scheduled for new games during season

### Phase 4: Polish & Expand (Ongoing)

9. **Multi-Season Support** — Scrape additional seasons for more training data
10. **Opponent Scraping** — Extend scraper to opponent team pages
11. **Scouting Report Generator** — RAG + SQL + Prediction hybrid agent
12. **API Layer** — FastAPI wrapper for the agent (headless deployment)

---

## 6. Technical Stack

| Component | Tool | Why |
|---|---|---|
| **ML Training** | H2O AutoML | Course alignment, automatic model selection, handles small datasets well |
| **Feature Engineering** | Pandas + pytimetk | Already in Daniel's toolkit, great for time-series features |
| **Database** | DuckDB | Already used in soccer project, faster than SQLite for analytics |
| **Vector Store** | Chroma | Already used, works well for RAG |
| **LLM** | OpenAI (gpt-4.1-mini default) | Course standard, excellent for SQL generation |
| **Agent Framework** | LangGraph + LangChain | Course standard, proven in P2, good for multi-agent routing |
| **Charting** | Plotly | Course standard, interactive, works in Streamlit |
| **Web UI** | Streamlit | Course standard, fast prototyping, chat interface built-in |
| **Embeddings** | OpenAI text-embedding-ada-002 | Already used in soccer project |
| **Scraping** | requests + pd.read_html | Already proven in soccer project, robust for sports HTML |

### Why Not Upgrade Stack?

Tempting to switch to newer tools, but **strategic alignment with the course** is more important right now. The architecture is sound — it's the same pattern used in production data apps. The tools can be swapped later (DuckDB → Postgres, Streamlit → Next.js, etc.) without changing the architecture.

---

## 7. Data Strategy

### What Data Exists ✅

| Dataset | Records | Source | Format |
|---|---|---|---|
| Games | 18 games (1 season) | Harding Sports website | CSV + scraped HTML |
| Player Game Stats | ~500+ player-game records | Scraped from box scores | Parquet/DuckDB |
| Game Events | ~200+ events (goals, cards, subs) | Scraped from play-by-play | Parquet/DuckDB |
| Team Game Stats | 36 records (2 per game) | Scraped from period summary tables | Parquet/DuckDB |
| Player Season Stats | 28 players | players.csv (checked in) | CSV |

### What Data Is Needed 📋

| Dataset | Why | How to Get It | Priority |
|---|---|---|---|
| **Previous Seasons** (2022-2024) | More training data for ML models | Same scraper, different URLs (hardingsports.com archives) | HIGH |
| **Opponent Team Stats** | Better prediction features, scouting reports | Extend scraper to opponent pages (same HTML format) | HIGH |
| **Conference Standings** | Season context, strength-of-schedule | Scrape from GAC conference website | MEDIUM |
| **Weather Data** | Outdoor games affected by conditions | Free API (OpenWeatherMap historical) | LOW |
| **Referee Data** | Card tendencies per referee | Manual collection or specialized scrapers | LOW |

### Data Augmentation Strategy

With only 18 games, ML models will be data-hungry. Strategies:

1. **Multi-Season Scraping** — The Harding Sports website has archives going back several years. Same HTML format means the existing scraper works with minimal changes. Target: 4 seasons × 18 games = 72 games.

2. **Opponent Mirroring** — Each game has TWO teams. By scraping opponent pages, you double your data and get features for both sides of every matchup.

3. **Feature Engineering Over Data Collection** — Rolling averages, differentials, and derived features (xG, form index) multiply the signal in existing data without needing new sources.

4. **Simulation for Lineup Optimization** — With player ratings and team stats, Monte Carlo simulation can generate thousands of synthetic matchups for lineup optimization without needing real game data.

---

## 8. The Vision — Where ed-insights.ai Goes From Here

### Near Term (This Semester)

A fully functional **Harding Soccer Intelligence Copilot** that Daniel can demo to:
- His professor (for the course project)
- Harding's coaching staff (real-world value)
- His portfolio (job interviews)

### Medium Term (Next 6 Months)

**Multi-Sport Expansion**: The scraper architecture is sport-agnostic. If another sport at Harding uses similar HTML box scores (basketball, baseball, volleyball), the same pipeline works with different parsers. The LangGraph agent is already database-agnostic.

### Long Term (ed-insights.ai as a Product)

```
┌──────────────────────────────────────────────┐
│          ed-insights.ai Platform             │
│                                               │
│  ┌─────────┐  ┌─────────┐  ┌─────────────┐ │
│  │ Soccer  │  │ Basket- │  │  Baseball   │ │
│  │ Copilot │  │  ball   │  │  Copilot    │ │
│  └─────────┘  └─────────┘  └─────────────┘ │
│                                               │
│  ┌───────────────────────────────────────┐   │
│  │  Shared Intelligence Engine           │   │
│  │  (LangGraph + ML + RAG)              │   │
│  └───────────────────────────────────────┘   │
│                                               │
│  ┌───────────────────────────────────────┐   │
│  │  Universal Sports Scraper             │   │
│  │  (Plug in a URL format, get data)    │   │
│  └───────────────────────────────────────┘   │
└──────────────────────────────────────────────┘
```

The killer insight: **every college sports program has the same problem** — data is on a website, coaches want insights, and nobody has the tools to bridge the gap. A platform that says "give me your box score URLs and I'll give you an AI copilot" is genuinely valuable.

Daniel's unique edge: he's not just building AI tools — he's building them at the intersection of **education + sports + GenAI**, which is a wide-open market.

### The Dream Feature: Pre-Game Briefing

Imagine the night before a game, the coach opens the app and says:

> "Give me a pre-game briefing for tomorrow's match against Newman."

The copilot responds with:

> **Pre-Game Intelligence Brief: Harding vs Newman (Oct 30)**
>
> **Win Probability**: 58% (based on current form and historical matchups)
>
> **Key Matchup**: Newman's defense is weakest against corner kicks (conceded 3 goals from corners this season). Our corner conversion rate is 12%, above conference average.
>
> **Player to Watch**: Grudis has scored in 3 of his last 4 games (xG: 0.45/game). He's in peak form.
>
> **Fatigue Alert**: Akpanudo has played 90 minutes in 4 straight games. Consider 60-minute substitution plan.
>
> **Recommended Focus**: High-press early (Newman concedes early goals), exploit set pieces, manage Akpanudo's minutes.

That's the vision. And it's buildable with the architecture described in this proposal.

---

## Appendix: File Structure (Proposed)

```
genai-datascience-soccer/
├── 01_web_scraping_soccer.ipynb          # Existing
├── 02_vector_database_soccer.ipynb       # Existing
├── 03_retriever_and_agent_soccer.ipynb   # Existing
├── 04_soccer_expert_app.py               # Existing RAG app
├── 05_feature_engineering.py             # NEW: Feature engineering
├── 06_machine_learning.py                # NEW: H2O AutoML training
├── 07_score_pipeline.py                  # NEW: Score all data
├── 08_soccer_sql_agent.py                # NEW: SQL + prediction agents
├── 09_soccer_langgraph.py                # NEW: LangGraph workflow
├── 10_soccer_copilot_app.py              # NEW: Streamlit copilot
├── soccer_intelligence_agent/
│   ├── __init__.py
│   ├── agent.py                          # make_soccer_intelligence_agent()
│   ├── utils.py                          # Parsers and helpers
│   └── prompts.py                        # All prompt templates
├── models/
│   ├── game_outcome_model/               # H2O saved model
│   ├── xg_model/                         # H2O saved model
│   └── player_rating_weights.json        # Weighted formula config
├── data/
│   ├── games.csv                         # Existing
│   ├── players.csv                       # Existing
│   ├── features_games.parquet            # NEW
│   ├── features_players.parquet          # NEW
│   ├── soccer_stats.duckdb              # Existing + new prediction tables
│   └── soccer_vectorstore.db/           # Existing + enriched
├── reference/
│   └── 100_soccer_stats_sample.py        # Existing
└── docs/
    └── ARCHITECTURE.md                    # Updated
```

---

*Built with passion for the beautiful game. — Claudio*
