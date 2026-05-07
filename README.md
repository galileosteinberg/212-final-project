# Legislative Constraint Explorer

Interactive analysis of U.S. House roll-call voting in the 118th Congress
(2023–2025). Each vote is decomposed into a **preference** component
(legislator's policy alignment), a **constraint** component (party-pressure
deviation), and a **context** component, then explained interactively through a
trained logistic regression whose weights the user can override with sliders.

Built for COSI-212B (Interactive Machine Learning Systems) at Brandeis.
Authors: Galileo Steinberg & Nathan Subrahmanian.

## Run it

Requires Python 3.10+.

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run app.py
```

Open the URL it prints (default `http://localhost:8501`). First launch
downloads ~14 MB of Voteview CSVs into `data/` and trains the LR — both are
cached, so subsequent launches are instant.

## What's in it

Four top-level views:

- **Overview** — a hero stats strip, then the chamber laid out as a 2D
  ideological scatter (DW-NOMINATE dim 1 × dim 2). Type a name, state, or
  party in the highlight box to outline matching members in green
  (Connect 2 Congress's filter+highlight pattern). Below that, a polarization
  histogram of preference scores by party.
- **Map** — state-level choropleth colored by party balance. Click a state to
  filter the table beneath; click off any state to clear the filter.
- **Representatives** — sortable list with name/state search and a
  party-color legend. Below: a Preference × Constraint scatter showing which
  members vote with their party most reliably for any given ideological
  position.
- **Bills** — every roll call, filterable by topic / vote type / search.
  Clicking a row opens that bill's detail page.

Drilldown views:

- **Rep detail** — profile metrics, "Where they sit in the chamber," top 6
  most-aligned and most-opposed colleagues, a vote explorer for the bills
  the trained model can score, and the **3-slider what-if** for the LR
  weights. Clicking any vote row opens the bill detail.
- **Bill detail** — party-split bar, a "Where each member's vote came from"
  scatter (Yea = green, Nay = red, party = symbol shape), and a sortable
  member-by-member table. Clicking a member opens their detail.

## The model

`constraint_test_predictions.csv` provides three precomputed features per
(legislator × bill) pair: `preference_score`, `constraint_score`,
`linear_context_score`, plus the actual `label` (1 = Yea, 0 = Nay). Existing
predictions in the CSV are ignored.

`model.py` retrains a `sklearn.linear_model.LogisticRegression` from scratch
on those three features and the label, then exposes the four learned
parameters (`preference`, `constraint`, `context`, `bias`).

The dashboard does **not** call sklearn at inference time. The 3 sliders in
the rep detail what-if override `β_preference`, `β_constraint`, `β_context`,
and the app computes:

```
z = w_pref · pref + w_cstr · constraint + w_ctx · context + b
P(Yea) = 1 / (1 + exp(−z))
```

manually, so a slider move is reflected instantly with no retraining or model
call. Bias is held at its trained value. A *Reset to trained weights* button
restores the four learned values.

The CSV's coverage is a 174-roll-call test split, so the rep-detail vote
explorer is restricted to those bills (~100 per active member).

## Data sources

- **Voteview** (`voteview.com/static/data/out/.../H118_*.csv`) for member
  metadata, DW-NOMINATE scores, every roll call, and every cast vote.
  Auto-downloaded on first run.
- **`data/constraint_test_predictions.csv`** (provided) for the three
  precomputed model features and the binary vote label.
- 118th Congress only (Jan 3 2023 – Jan 3 2025). H119 is also available on
  Voteview and would require swapping the URL constants in `data_loader.py`.

## File layout

```
app.py                          Streamlit dashboard (all views + routing)
data_loader.py                  Downloads Voteview CSVs; derives the
                                preference / constraint / party-line metrics;
                                returns legislators / bills / votes DataFrames
model.py                        Trains the LR and exposes manual_predict
theme.py                        Palette, CSS, plotly defaults
requirements.txt
data/                           Voteview CSVs + the predictions CSV (cached)
```

## Design references

- Kinnaird, Romero, Abowd. *Connect 2 Congress: Visual Analytics for Civic
  Oversight* (CHI 2010). The DW-NOMINATE 2D scatter, the filter+highlight
  pattern, and "overview first → details on demand" navigation are all
  borrowed from this paper.
- The New York Times's *Upshot* coverage of Congress: serif headlines,
  annotated chart titles, dense sortable tables, segmented party-split bars,
  and the muted red/blue palette.
- Lewis, Poole, Rosenthal, et al. *Voteview: Congressional Roll-Call Votes
  Database*, UCLA. The DW-NOMINATE scores, all member metadata, and every
  vote in the dashboard come from Voteview's public CSVs.
