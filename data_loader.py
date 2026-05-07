"""
Real data loader for the Legislative Constraint Explorer.

Pulls 118th Congress House data from Voteview:
  - members  (DW-NOMINATE scores, party, state, district)
  - rollcalls (date, vote question, bill number, result)
  - votes    (member x rollcall cast codes)

Derives the legislators / bills / votes DataFrames the dashboard expects, with:
  - preference_score  = nominate_dim1
  - constraint_score  = how reliably this member tracks party majority on contested votes
  - party_line_rate   = % of votes matching party majority
  - per-vote decomposition: preference_component + constraint_component (logit space)
"""

from __future__ import annotations

import os
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(exist_ok=True)

VOTEVIEW_FILES = {
    "H118_members.csv":   "https://voteview.com/static/data/out/members/H118_members.csv",
    "H118_rollcalls.csv": "https://voteview.com/static/data/out/rollcalls/H118_rollcalls.csv",
    "H118_votes.csv":     "https://voteview.com/static/data/out/votes/H118_votes.csv",
}

PARTY_CODE = {100: "D", 200: "R", 328: "I"}

STATE_NAMES = {
    'AL': 'Alabama', 'AK': 'Alaska', 'AZ': 'Arizona', 'AR': 'Arkansas',
    'CA': 'California', 'CO': 'Colorado', 'CT': 'Connecticut', 'DE': 'Delaware',
    'FL': 'Florida', 'GA': 'Georgia', 'HI': 'Hawaii', 'ID': 'Idaho',
    'IL': 'Illinois', 'IN': 'Indiana', 'IA': 'Iowa', 'KS': 'Kansas',
    'KY': 'Kentucky', 'LA': 'Louisiana', 'ME': 'Maine', 'MD': 'Maryland',
    'MA': 'Massachusetts', 'MI': 'Michigan', 'MN': 'Minnesota', 'MS': 'Mississippi',
    'MO': 'Missouri', 'MT': 'Montana', 'NE': 'Nebraska', 'NV': 'Nevada',
    'NH': 'New Hampshire', 'NJ': 'New Jersey', 'NM': 'New Mexico', 'NY': 'New York',
    'NC': 'North Carolina', 'ND': 'North Dakota', 'OH': 'Ohio', 'OK': 'Oklahoma',
    'OR': 'Oregon', 'PA': 'Pennsylvania', 'RI': 'Rhode Island', 'SC': 'South Carolina',
    'SD': 'South Dakota', 'TN': 'Tennessee', 'TX': 'Texas', 'UT': 'Utah',
    'VT': 'Vermont', 'VA': 'Virginia', 'WA': 'Washington', 'WV': 'West Virginia',
    'WI': 'Wisconsin', 'WY': 'Wyoming',
}

# Substantive (non-procedural) vote questions — used as default filter for the
# bill drilldown. We still load every roll call.
SUBSTANTIVE_QUESTIONS = {
    "On Passage",
    "On Motion to Suspend the Rules and Pass",
    "On Motion to Suspend the Rules and Pass, as Amended",
    "On Agreeing to the Resolution",
    "On Motion to Suspend the Rules and Agree",
    "On Motion to Suspend the Rules and Agree, as Amended",
    "On Concurring in the Senate Amendment",
    "On Motion to Concur in the Senate Amendment",
}

# Light keyword-based topic classifier over rollcall description text.
TOPIC_KEYWORDS = [
    ("Healthcare",   ["health", "medicare", "medicaid", "drug", "hospital", "mental", "abortion"]),
    ("Defense",      ["defense", "military", "armed forces", "veteran", "navy", "army", "national guard", "pentagon"]),
    ("Foreign",      ["foreign", "ukraine", "israel", "iran", "china", "taiwan", "russia", "embass", "treaty", "sanction"]),
    ("Immigration",  ["immigra", "border", "asylum", "alien", "visa", "refugee", "citizens"]),
    ("Economy",      ["tax", "budget", "appropriat", "spending", "fiscal", "debt", "deficit", "wage", "inflation", "trade"]),
    ("Environment",  ["climate", "energy", "pollut", "environment", "clean air", "clean water", "emission", "epa", "petroleum"]),
    ("Education",    ["education", "school", "student", "teacher", "college", "univers"]),
    ("Justice",      ["crim", "police", "law enforcement", "justice", "prison", "court", "firearm", "gun"]),
    ("Elections",    ["election", "voting rights", "ballot", "campaign finance", "redistricting"]),
    ("Tech",         ["cybersecur", "internet", "broadband", "artificial intelligence", "tiktok", "data privacy"]),
    ("Government",   ["rules of the house", "previous question", "speaker", "committee on"]),
]


# ──────────────────────────────────────────────────────────────────────
# Download
# ──────────────────────────────────────────────────────────────────────
def _ensure_downloaded() -> None:
    for fname, url in VOTEVIEW_FILES.items():
        path = DATA_DIR / fname
        if path.exists() and path.stat().st_size > 1024:
            continue
        urllib.request.urlretrieve(url, path)


# ──────────────────────────────────────────────────────────────────────
# Topic inference
# ──────────────────────────────────────────────────────────────────────
def _infer_topic(text: str) -> str:
    if not isinstance(text, str):
        return "Other"
    t = text.lower()
    for topic, keywords in TOPIC_KEYWORDS:
        for kw in keywords:
            if kw in t:
                return topic
    return "Other"


# ──────────────────────────────────────────────────────────────────────
# Main loader
# ──────────────────────────────────────────────────────────────────────
def load_real_data():
    """Return (legislators_df, bills_df, votes_df) from real 118th House data.

    Schemas (kept compatible with the existing app):
      legislators: id, icpsr, bioguide_id, name, party, state, state_name,
                   district, preference_score, constraint_score, party_line_rate,
                   nominate_dim1, nominate_dim2
      bills:       bill_id, rollnumber, date, title, topic, partisan_lean,
                   summary, vote_question, vote_result, yea_count, nay_count,
                   bill_number, is_substantive
      votes:       legislator_id, bill_id, vote (1=Yea, 0=Nay, NaN otherwise),
                   cast_code, preference_component, constraint_component, prob_yea
    """
    _ensure_downloaded()

    members   = pd.read_csv(DATA_DIR / "H118_members.csv")
    rollcalls = pd.read_csv(DATA_DIR / "H118_rollcalls.csv")
    votes_raw = pd.read_csv(DATA_DIR / "H118_votes.csv")

    # ── Legislators ─────────────────────────────────────────────────────
    # Drop non-voting delegates (district 0) and any unmapped party.
    leg = members[members["district_code"] > 0].copy()
    leg["party"] = leg["party_code"].map(PARTY_CODE)
    leg = leg[leg["party"].isin(["D", "R", "I"])].copy()

    # Pretty-print "LAST, First Middle" -> "First Last"
    def _pretty(name: str) -> str:
        if not isinstance(name, str) or "," not in name:
            return name or ""
        last, rest = name.split(",", 1)
        first = rest.strip().split()[0] if rest.strip() else ""
        return f"{first.title()} {last.title()}".strip()

    leg["name"]       = leg["bioname"].map(_pretty)
    leg["state"]      = leg["state_abbrev"]
    leg["state_name"] = leg["state"].map(STATE_NAMES).fillna(leg["state"])
    leg["district"]   = leg["district_code"].astype(int)

    leg["preference_score"] = leg["nominate_dim1"].astype(float)

    # Stable per-row id (icpsr is the canonical voteview member id)
    leg = leg.reset_index(drop=True)
    leg["id"] = leg.index.astype(int)

    # ── Rollcalls / "bills" ─────────────────────────────────────────────
    rc = rollcalls.copy().reset_index(drop=True)
    rc["bill_id"] = rc.index.astype(int)

    # Title — prefer vote_desc, fall back to vote_question / bill number
    def _title(row):
        if isinstance(row.vote_desc, str) and row.vote_desc.strip():
            return row.vote_desc.strip()
        bn = row.bill_number if isinstance(row.bill_number, str) else None
        return f"{bn or 'Roll Call'} — {row.vote_question}".strip(" —")
    rc["title"] = rc.apply(_title, axis=1)

    # Topic from concatenated description text
    rc["_text_for_topic"] = (
        rc["vote_desc"].fillna("").astype(str) + " "
        + rc["vote_question"].fillna("").astype(str) + " "
        + rc["dtl_desc"].fillna("").astype(str)
    )
    rc["topic"] = rc["_text_for_topic"].map(_infer_topic)
    rc.drop(columns=["_text_for_topic"], inplace=True)

    rc["is_substantive"] = rc["vote_question"].isin(SUBSTANTIVE_QUESTIONS)
    rc["summary"] = rc.apply(
        lambda r: (r.dtl_desc if isinstance(r.dtl_desc, str) and r.dtl_desc.strip()
                   else (r.vote_desc if isinstance(r.vote_desc, str) and r.vote_desc.strip()
                         else r.vote_question)),
        axis=1,
    )

    # ── Votes (legislator x rollcall) ────────────────────────────────────
    icpsr_to_id = dict(zip(leg["icpsr"], leg["id"]))
    rcnum_to_id = dict(zip(rc["rollnumber"], rc["bill_id"]))

    v = votes_raw.copy()
    v = v[v["icpsr"].isin(icpsr_to_id)]            # drop delegates
    v["legislator_id"] = v["icpsr"].map(icpsr_to_id).astype(int)
    v["bill_id"]       = v["rollnumber"].map(rcnum_to_id).astype("Int64")

    # cast_code → vote (binary). 1=Yea, 6=Nay; 7=Present, 9=Not Voting → NaN.
    v["vote"] = v["cast_code"].map({1: 1, 2: 1, 3: 1, 4: 0, 5: 0, 6: 0})

    # ── Bill partisan lean ───────────────────────────────────────────────
    # lean = rep_yea_rate - dem_yea_rate, in [-1, 1].
    party_map = leg.set_index("id")["party"].to_dict()
    v["party"] = v["legislator_id"].map(party_map)
    cast = v.dropna(subset=["vote"])
    lean = (
        cast.groupby(["bill_id", "party"])["vote"].mean()
            .unstack("party").fillna(0.0)
    )
    if "R" not in lean.columns: lean["R"] = 0.0
    if "D" not in lean.columns: lean["D"] = 0.0
    rc = rc.merge(
        (lean["R"] - lean["D"]).rename("partisan_lean"),
        left_on="bill_id", right_index=True, how="left",
    )
    rc["partisan_lean"] = rc["partisan_lean"].fillna(0.0).round(3)

    # ── Per-member metrics: party-line rate, constraint strength ─────────
    # Party majority on each contested rollcall:
    contested = cast.merge(
        rc[["bill_id", "partisan_lean"]], on="bill_id", how="left"
    )
    contested = contested[contested["partisan_lean"].abs() > 0.10]   # skip lopsided/unanimous
    party_majority = (
        contested.groupby(["bill_id", "party"])["vote"].mean()
                 .unstack("party")
    )
    # Boolean: does Yea constitute the majority position for that party on that bill?
    party_yea_majority = (party_majority >= 0.5)
    # For each cast vote, did the member match their party's majority?
    pm_long = party_yea_majority.stack().rename("party_yea").reset_index()
    matched = contested.merge(pm_long, on=["bill_id", "party"], how="inner")
    matched["with_party"] = (matched["vote"] == matched["party_yea"].astype(int))

    pl_rate = matched.groupby("legislator_id")["with_party"].mean()
    leg = leg.merge(pl_rate.rename("party_line_rate"), left_on="id", right_index=True, how="left")
    leg["party_line_rate"] = leg["party_line_rate"].fillna(0.5).astype(float)

    # Constraint strength: how strongly (and consistently) the member tracks party
    # majority above what their nominate position would predict. Practical proxy:
    # rescale party_line_rate into [0, 1] above the 0.5 baseline.
    leg["constraint_score"] = ((leg["party_line_rate"] - 0.5) * 2).clip(0.0, 1.0).round(3)
    leg["preference_score"] = leg["preference_score"].round(3)
    leg["party_line_rate"]  = leg["party_line_rate"].round(3)

    # ── Per-vote decomposition (preference vs constraint, logit space) ────
    # preference_component = preference_score * partisan_lean * scale_p
    # constraint_component = party_sign      * partisan_lean * constraint_score * scale_c
    SCALE_P, SCALE_C = 3.0, 2.5
    party_sign = leg.set_index("id")["party"].map({"R": 1.0, "D": -1.0, "I": 0.0}).to_dict()
    pref_score = leg.set_index("id")["preference_score"].to_dict()
    cstr_score = leg.set_index("id")["constraint_score"].to_dict()

    v = v.merge(rc[["bill_id", "partisan_lean"]], on="bill_id", how="left")
    v["_pref"]  = v["legislator_id"].map(pref_score)
    v["_sign"]  = v["legislator_id"].map(party_sign)
    v["_cstr"]  = v["legislator_id"].map(cstr_score)
    v["preference_component"] = (v["_pref"] * v["partisan_lean"] * SCALE_P).round(3)
    v["constraint_component"] = (v["_sign"] * v["partisan_lean"] * v["_cstr"] * SCALE_C).round(3)
    logit = v["preference_component"] + v["constraint_component"]
    v["prob_yea"] = (1.0 / (1.0 + np.exp(-logit))).round(3)
    v.drop(columns=["_pref", "_sign", "_cstr", "party", "partisan_lean"], inplace=True)

    # ── Final tidy DataFrames ───────────────────────────────────────────
    legislators_df = leg[[
        "id", "icpsr", "bioguide_id", "name", "party", "state", "state_name",
        "district", "preference_score", "constraint_score", "party_line_rate",
        "nominate_dim1", "nominate_dim2",
    ]].copy()

    bills_df = rc[[
        "bill_id", "rollnumber", "session", "date", "title", "topic", "partisan_lean",
        "summary", "vote_question", "vote_result", "yea_count", "nay_count",
        "bill_number", "is_substantive",
    ]].copy()

    votes_df = v[[
        "legislator_id", "bill_id", "vote", "cast_code",
        "preference_component", "constraint_component", "prob_yea",
    ]].copy()

    return legislators_df, bills_df, votes_df


if __name__ == "__main__":
    legs, bills, votes = load_real_data()
    print("legislators:", legs.shape, list(legs.columns))
    print("bills:      ", bills.shape, list(bills.columns))
    print("votes:      ", votes.shape, list(votes.columns))
    print()
    print("party split:", legs["party"].value_counts().to_dict())
    print("topics:     ", bills["topic"].value_counts().to_dict())
    print()
    print("sample legislator:")
    print(legs.iloc[0].to_dict())
    print()
    print("sample bill:")
    print(bills[bills["is_substantive"]].iloc[0].to_dict())
