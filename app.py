"""
Legislative Constraint Explorer
Interactive analysis of U.S. House roll-call voting — 118th Congress.

Uses real Voteview data (DW-NOMINATE, every roll call, every cast vote).
Design draws on Connect 2 Congress (Kinnaird et al., CHI 2010) for the
ideological-spectrum view + filter/highlight pattern, and on NYT Upshot
voting pieces for typography, annotated chart titles, and dense tables.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from data_loader import load_real_data, STATE_NAMES
from model import (
    load_features as _load_model_features,
    train as _train_model,
    feature_lookup as _feature_lookup,
    manual_predict,
)
from theme import (
    DEM_BLUE, DEM_BLUE_LIGHT, REP_RED, REP_RED_LIGHT, NEUTRAL_TAN,
    HIGHLIGHT_GREEN, BG_COLOR, RULE_COLOR, TEXT_PRIMARY, TEXT_SECONDARY,
    GLOBAL_CSS, PARTY_COLOR, PARTY_LABEL, party_badge, party_color, upshot_layout,
)

# ──────────────────────────────────────────────────────────────────────
# Page config + global CSS
# ──────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Legislative Constraint Explorer",
    layout="wide",
    initial_sidebar_state="collapsed",
)
st.markdown(GLOBAL_CSS, unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────────────
# Data loading (cached)
# ──────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Loading 118th Congress data from Voteview…")
def _load():
    return load_real_data()


@st.cache_data
def _vote_matrix(votes: pd.DataFrame) -> pd.DataFrame:
    """legislator_id × bill_id matrix of votes (1, 0, NaN). Cached."""
    return votes.pivot(index="legislator_id", columns="bill_id", values="vote")


@st.cache_data
def _agreement_for(leg_id: int, votes: pd.DataFrame, n: int = 5):
    """Return (top_with, top_against) DataFrames of co-voting reps."""
    mat = _vote_matrix(votes)
    if leg_id not in mat.index:
        empty = pd.DataFrame(columns=["legislator_id", "agreement", "shared"])
        return empty, empty
    me = mat.loc[leg_id]
    others = mat.drop(index=leg_id)
    same = (others.eq(me)).sum(axis=1)
    shared = (others.notna() & me.notna()).sum(axis=1)
    rate = (same / shared.replace(0, np.nan)).rename("agreement")
    df = pd.DataFrame({"agreement": rate, "shared": shared})
    df = df[df["shared"] >= 50].dropna()
    df.index.name = "legislator_id"
    df = df.reset_index()
    top_with    = df.sort_values("agreement", ascending=False).head(n)
    top_against = df.sort_values("agreement", ascending=True).head(n)
    return top_with, top_against


legislators, bills, votes = _load()


# ──────────────────────────────────────────────────────────────────────
# Trained LR model setup (cached). Trains once per session on the
# (preference, constraint, context) features in constraint_test_predictions.csv
# and exposes the learned weights + a fast (bioguide_id, rollnumber) → features
# lookup. Inference is done manually with sigmoid so the user can override
# each weight via slider.
# ──────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Training preference + constraint + context model…")
def _model_setup():
    df = _load_model_features()
    weights = _train_model(df)
    lookup = _feature_lookup(df)
    # (session, rollnumber) tuples — needed because the rollnumber resets each session
    covered = set(zip(df["session"].astype(int), df["rollnumber"].astype(int)))
    return weights, lookup, covered

TRAINED_WEIGHTS, FEATURE_LOOKUP, MODEL_VOTES = _model_setup()


# ──────────────────────────────────────────────────────────────────────
# Session state
# ──────────────────────────────────────────────────────────────────────
_DEFAULTS = {
    "selected_legislator_id": None,
    "selected_bill_id": None,
    "highlight_query": "",
    "scatter_party_filter": "All",
    "bills_topic": "All",
    "bills_question_filter": "Substantive only",
    # 3 weight sliders default to the trained values
    "w_pref": TRAINED_WEIGHTS["preference"],
    "w_cstr": TRAINED_WEIGHTS["constraint"],
    "w_ctx":  TRAINED_WEIGHTS["context"],
}
for k, v in _DEFAULTS.items():
    st.session_state.setdefault(k, v)


def _open_legislator(leg_id: int) -> None:
    st.session_state.selected_legislator_id = int(leg_id)
    st.session_state.selected_bill_id = None


def _open_bill(bill_id: int) -> None:
    st.session_state.selected_bill_id = int(bill_id)
    st.session_state.selected_legislator_id = None


def _back_to_overview() -> None:
    st.session_state.selected_legislator_id = None
    st.session_state.selected_bill_id = None


# ──────────────────────────────────────────────────────────────────────
# Reusable section: ideology scatter (Connect 2 Congress signature view)
# ──────────────────────────────────────────────────────────────────────
def render_ideology_scatter(legs: pd.DataFrame, *,
                            highlight_ids: set[int] | None = None,
                            key: str = "scatter",
                            height: int = 460) -> None:
    """DW-NOMINATE 2D scatter, party-colored, with optional highlight overlay.

    Liberal–Conservative on x (dim1), Cultural / second dimension on y (dim2).
    """
    df = legs.copy()
    df["highlighted"] = (
        df["id"].isin(highlight_ids) if highlight_ids else False
    )

    fig = go.Figure()
    for party, label in [("D", "Democrat"), ("R", "Republican"), ("I", "Independent")]:
        sub = df[df["party"] == party]
        if sub.empty:
            continue
        fig.add_trace(go.Scatter(
            x=sub["nominate_dim1"], y=sub["nominate_dim2"],
            mode="markers", name=label,
            marker=dict(
                color=PARTY_COLOR[party],
                size=9,
                opacity=np.where(
                    df["highlighted"].any(),
                    np.where(sub["highlighted"], 1.0, 0.18),
                    0.6,
                ),
                line=dict(color="white", width=0.5),
            ),
            customdata=np.stack([
                sub["name"], sub["state"], sub["district"].astype(str),
                sub["party_line_rate"], sub["constraint_score"],
            ], axis=1),
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "%{customdata[1]}-%{customdata[2]}  ·  " + label + "<br>"
                "Liberal–Conservative: %{x:+.2f}<br>"
                "Second dim.: %{y:+.2f}<br>"
                "Party-line rate: %{customdata[3]:.0%}<br>"
                "Constraint: %{customdata[4]:.2f}<extra></extra>"
            ),
        ))

    if highlight_ids:
        hi = df[df["highlighted"]]
        if not hi.empty:
            fig.add_trace(go.Scatter(
                x=hi["nominate_dim1"], y=hi["nominate_dim2"],
                mode="markers", name="Highlighted",
                marker=dict(
                    color="rgba(0,0,0,0)",
                    size=14,
                    line=dict(color=HIGHLIGHT_GREEN, width=2.5),
                ),
                hoverinfo="skip", showlegend=True,
            ))

    fig.add_vline(x=0, line=dict(color=RULE_COLOR, width=1, dash="dot"))
    fig.add_hline(y=0, line=dict(color=RULE_COLOR, width=1, dash="dot"))

    fig.update_layout(**upshot_layout(height=height))
    fig.update_xaxes(title_text="Liberal  ←  DW-NOMINATE dim 1  →  Conservative", range=[-1, 1])
    fig.update_yaxes(title_text="Second dimension (cultural / regional)", range=[-1, 1])
    st.plotly_chart(fig, width='stretch', key=key)


# ──────────────────────────────────────────────────────────────────────
# Header (always shown)
# ──────────────────────────────────────────────────────────────────────
st.markdown(
    "<div class='kicker'>118th Congress · House of Representatives</div>",
    unsafe_allow_html=True,
)
st.markdown("# Legislative Constraint Explorer")
st.caption(
    "Every roll call, every member, decomposed into preference and party-pressure "
    "components. Real data from Voteview.com · DW-NOMINATE scores by Lewis, Poole, "
    "Rosenthal et al."
)


# ──────────────────────────────────────────────────────────────────────
# ROUTING — three top-level modes
# ──────────────────────────────────────────────────────────────────────

# ============================================================
# REP DETAIL VIEW
# ============================================================
if st.session_state.selected_legislator_id is not None:
    leg_id = st.session_state.selected_legislator_id
    leg = legislators[legislators["id"] == leg_id].iloc[0]
    leg_votes = votes[votes["legislator_id"] == leg_id].merge(bills, on="bill_id")

    if st.button("← Back to overview"):
        _back_to_overview()
        st.rerun()

    st.markdown("<div class='rule'></div>", unsafe_allow_html=True)

    # ── Profile header ──
    head_l, head_r = st.columns([5, 3])
    with head_l:
        st.markdown(f"## {leg['name']}")
        st.markdown(
            f"{party_badge(leg['party'])} &nbsp; {leg['state_name']} — District {leg['district']}",
            unsafe_allow_html=True,
        )
    with head_r:
        st.markdown(
            f"<div class='kicker' style='text-align:right'>ICPSR {leg['icpsr']} · {leg['bioguide_id']}</div>",
            unsafe_allow_html=True,
        )

    # ── Static metric strip ──
    cast_votes = leg_votes.dropna(subset=["vote"])
    yea_count = int((cast_votes["vote"] == 1).sum())
    nay_count = int((cast_votes["vote"] == 0).sum())

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("DW-NOMINATE", f"{leg['preference_score']:+.2f}",
              help="Liberal–Conservative score in [-1, +1] (Voteview).")
    c2.metric("Constraint", f"{leg['constraint_score']:.2f}",
              help="How reliably this rep tracks party majority on contested votes.")
    c3.metric("Party-line rate", f"{leg['party_line_rate']:.0%}")
    c4.metric("Yea / Nay", f"{yea_count} / {nay_count}")
    topic_agg = leg_votes.groupby("topic")["preference_component"].apply(lambda s: s.abs().mean())
    top_topic = topic_agg.idxmax() if not topic_agg.empty else "—"
    c5.metric("Strongest topic", top_topic)

    st.markdown("<div class='rule'></div>", unsafe_allow_html=True)

    # ── Where they sit + Co-voting panel ──
    where_col, agree_col = st.columns([3, 2])

    with where_col:
        st.markdown("### Where they sit in the chamber")
        st.caption(
            "Each dot is one of the 445 voting members, placed by their two "
            "DW-NOMINATE coordinates. The selected representative is circled."
        )
        render_ideology_scatter(
            legislators,
            highlight_ids={leg_id},
            key="rep_scatter",
            height=380,
        )

    with agree_col:
        st.markdown("### Votes most often with…")
        top_with, top_against = _agreement_for(leg_id, votes, n=6)
        if not top_with.empty:
            tw = top_with.merge(legislators[["id", "name", "party", "state", "district"]],
                                left_on="legislator_id", right_on="id")
            for _, r in tw.iterrows():
                col_a, col_b, col_c = st.columns([4, 2, 2])
                col_a.markdown(
                    f"**{r['name']}** &nbsp; "
                    f"<span style='color:{party_color(r['party'])}'>{r['party']}</span>"
                    f"-{r['state']}{r['district']}",
                    unsafe_allow_html=True,
                )
                col_b.markdown(f"**{r['agreement']:.0%}**")
                col_c.caption(f"{int(r['shared'])} shared")
        st.markdown("<div class='thin-rule'></div>", unsafe_allow_html=True)
        st.markdown("### …and most often against")
        if not top_against.empty:
            ta = top_against.merge(legislators[["id", "name", "party", "state", "district"]],
                                   left_on="legislator_id", right_on="id")
            for _, r in ta.iterrows():
                col_a, col_b, col_c = st.columns([4, 2, 2])
                col_a.markdown(
                    f"**{r['name']}** &nbsp; "
                    f"<span style='color:{party_color(r['party'])}'>{r['party']}</span>"
                    f"-{r['state']}{r['district']}",
                    unsafe_allow_html=True,
                )
                col_b.markdown(f"**{r['agreement']:.0%}**")
                col_c.caption(f"{int(r['shared'])} shared")

    st.markdown("<div class='rule'></div>", unsafe_allow_html=True)

    # ── Vote drilldown + what-if ──
    st.markdown("### Vote explorer  ·  preference vs. constraint")
    st.caption(
        "Pick a roll call to see how this rep's vote decomposes. Default list "
        "shows substantive votes (passage, resolutions, suspensions)."
    )

    sub_only = st.toggle("Substantive votes only", value=True, key="rep_sub_only")
    # Restrict to bills the trained model can score (those in the predictions CSV).
    # Match on (session, rollnumber) because rollnumbers reset each session.
    bill_pool = leg_votes.copy()
    bill_pool = bill_pool[
        bill_pool[["session", "rollnumber"]].apply(
            lambda r: (int(r["session"]), int(r["rollnumber"])) in MODEL_VOTES,
            axis=1,
        )
    ]
    if sub_only:
        bill_pool = bill_pool[bill_pool["is_substantive"]]
    bill_pool = bill_pool.sort_values("date")
    if bill_pool.empty:
        st.info("No model-scored votes available for this filter.")
    else:
        st.caption(
            f"{len(bill_pool)} of {leg['name']}'s votes are in the trained model's test set."
        )
        bill_pool = bill_pool.assign(
            label=lambda d: d["date"].astype(str) + "  ·  " +
                            d["bill_number"].fillna("").astype(str) + "  ·  " +
                            d["title"].str.slice(0, 90)
        )
        chosen_label = st.selectbox(
            "Choose a roll call", bill_pool["label"].tolist(),
            index=min(len(bill_pool) - 1, len(bill_pool) // 2),
            key="rep_bill_select",
        )
        sel_row = bill_pool[bill_pool["label"] == chosen_label].iloc[0]

        # Bill metadata strip
        st.markdown(f"**{sel_row['title']}**")
        bid_l, bid_m, bid_r = st.columns(3)
        bid_l.caption(f"📅 {sel_row['date']}  ·  {sel_row['bill_number'] or '—'}")
        bid_m.caption(f"🗂  {sel_row['topic']}  ·  {sel_row['vote_question']}")
        bid_r.caption(f"Result: **{sel_row['vote_result']}**  ·  "
                      f"{sel_row['yea_count']} – {sel_row['nay_count']}")

        # Open this bill in the bill drilldown
        if st.button("Open this bill →", key="open_bill_from_rep"):
            _open_bill(int(sel_row["bill_id"]))
            st.rerun()

        # ── What-if: adjust the LR's feature weights ────────────────────
        st.markdown("#### What-if: adjust the model's feature weights")
        st.caption(
            "Each slider overrides the trained weight for one feature in the "
            "logistic regression. Move them to see how the predicted probability "
            "of a Yea vote would change if preference, constraint, or context "
            "mattered more or less. The bias is held at its trained value."
        )

        sl_a, sl_b, sl_c = st.columns(3)
        with sl_a:
            w_pref = st.slider("Preference weight", -2.0, 2.0,
                               step=0.05, key="w_pref")
            st.caption(f"Trained: {TRAINED_WEIGHTS['preference']:+.3f}")
        with sl_b:
            w_cstr = st.slider("Constraint weight", -2.0, 2.0,
                               step=0.05, key="w_cstr")
            st.caption(f"Trained: {TRAINED_WEIGHTS['constraint']:+.3f}")
        with sl_c:
            w_ctx = st.slider("Context weight", -2.0, 2.0,
                              step=0.05, key="w_ctx")
            st.caption(f"Trained: {TRAINED_WEIGHTS['context']:+.3f}")

        def _reset_weights():
            st.session_state.w_pref = TRAINED_WEIGHTS["preference"]
            st.session_state.w_cstr = TRAINED_WEIGHTS["constraint"]
            st.session_state.w_ctx  = TRAINED_WEIGHTS["context"]

        st.button("Reset to trained weights", on_click=_reset_weights,
                  key="reset_weights_btn")

        # ── Per-vote feature lookup + manual sigmoid ────────────────────
        feat = FEATURE_LOOKUP.get(
            (leg["bioguide_id"], int(sel_row["session"]), int(sel_row["rollnumber"]))
        )
        if feat is None:
            st.info(
                "This roll call's features aren't available for this rep in the "
                "trained-model test set."
            )
        else:
            pref_v = feat["preference_score"]
            cstr_v = feat["constraint_score"]
            ctx_v  = feat["linear_context_score"]
            actual_label = feat["label"]

            slider_w = {"preference": w_pref, "constraint": w_cstr,
                        "context": w_ctx, "bias": TRAINED_WEIGHTS["bias"]}
            z_orig, p_orig = manual_predict(pref_v, cstr_v, ctx_v, TRAINED_WEIGHTS)
            z_new,  p_new  = manual_predict(pref_v, cstr_v, ctx_v, slider_w)

            # Per-component contributions (β · x) for the stacked-bar viz
            comp_orig = {
                "Preference": TRAINED_WEIGHTS["preference"] * pref_v,
                "Constraint": TRAINED_WEIGHTS["constraint"] * cstr_v,
                "Context":    TRAINED_WEIGHTS["context"]    * ctx_v,
                "Bias":       TRAINED_WEIGHTS["bias"],
            }
            comp_new = {
                "Preference": w_pref * pref_v,
                "Constraint": w_cstr * cstr_v,
                "Context":    w_ctx  * ctx_v,
                "Bias":       TRAINED_WEIGHTS["bias"],
            }

            viz_l, viz_r = st.columns([3, 2])
            with viz_l:
                colors = {
                    "Preference": DEM_BLUE,
                    "Constraint": NEUTRAL_TAN,
                    "Context":    "#9B59B6",
                    "Bias":       "#888",
                }
                fig = go.Figure()
                for label, color in colors.items():
                    fig.add_trace(go.Bar(
                        y=["Trained", "Adjusted"],
                        x=[comp_orig[label], comp_new[label]],
                        name=label, orientation="h",
                        marker_color=color,
                        text=[f"{comp_orig[label]:+.2f}",
                              f"{comp_new[label]:+.2f}"],
                        textposition="inside",
                        hovertemplate=f"{label} (β·x): %{{x:+.3f}}<extra></extra>",
                    ))
                fig.update_layout(
                    **upshot_layout(
                        title="Logit decomposition: feature × weight",
                        subtitle="Top: trained weights · Bottom: your sliders",
                        height=240,
                    ),
                    barmode="stack",
                )
                fig.update_xaxes(title_text="Logit (positive → more likely to vote Yea)")
                fig.update_yaxes(title_text="")
                st.plotly_chart(fig, width='stretch', key="lr_decomp_chart")

            with viz_r:
                vote_label = "Yea" if actual_label == 1 else "Nay"
                st.markdown("#### Predicted P(Yea)")
                st.caption(f"Actual vote: **{vote_label}**")
                st.metric("P(Yea) — trained weights", f"{p_orig:.1%}")
                st.metric(
                    "P(Yea) — adjusted weights", f"{p_new:.1%}",
                    delta=f"{p_new - p_orig:+.1%}",
                )
                orig_pred = "Yea" if p_orig >= 0.5 else "Nay"
                new_pred  = "Yea" if p_new  >= 0.5 else "Nay"
                if orig_pred != new_pred:
                    st.warning(f"Predicted vote **flips** from {orig_pred} to {new_pred}.")
                st.markdown(
                    "<div class='thin-rule'></div>",
                    unsafe_allow_html=True,
                )
                st.markdown("##### Feature values (this bill)")
                st.caption(
                    f"Preference: **{pref_v:+.3f}**  ·  "
                    f"Constraint: **{cstr_v:+.3f}**  ·  "
                    f"Context: **{ctx_v:+.3f}**"
                )

    st.markdown("<div class='rule'></div>", unsafe_allow_html=True)

    # ── Full voting record ──
    st.markdown("### Full voting record")
    st.caption(f"All {len(leg_votes)} roll calls cast by {leg['name']}.")

    rec = leg_votes[[
        "bill_id", "date", "bill_number", "title", "topic", "vote",
        "prob_yea", "preference_component", "constraint_component", "is_substantive",
    ]].copy()
    rec["vote"] = rec["vote"].map({1.0: "Yea", 0.0: "Nay"}).fillna("—")
    show_sub_only = st.toggle("Show substantive votes only", value=True, key="rec_sub")
    if show_sub_only:
        rec = rec[rec["is_substantive"]]
    rec = rec.drop(columns=["is_substantive"]).sort_values("date", ascending=False)
    rec.columns = ["bill_id", "Date", "Bill #", "Title", "Topic", "Vote",
                   "P(Yea)", "Preference", "Constraint"]

    event_rec = st.dataframe(
        rec.style.format({
            "P(Yea)": "{:.0%}",
            "Preference": "{:+.2f}",
            "Constraint": "{:+.2f}",
        }).map(
            lambda v: f"color: {REP_RED}; font-weight: 600" if v == "Yea"
            else (f"color: {DEM_BLUE}; font-weight: 600" if v == "Nay" else f"color: {TEXT_SECONDARY}"),
            subset=["Vote"],
        ),
        on_select="rerun", selection_mode="single-row",
        column_config={"bill_id": None},  # hide
        width='stretch', height=460, hide_index=True, key="rec_table",
    )
    if event_rec and event_rec.selection and event_rec.selection.rows:
        row_idx = event_rec.selection.rows[0]
        _open_bill(int(rec.iloc[row_idx]["bill_id"]))
        st.rerun()


# ============================================================
# BILL DETAIL VIEW
# ============================================================
elif st.session_state.selected_bill_id is not None:
    bill = bills[bills["bill_id"] == st.session_state.selected_bill_id].iloc[0]
    bill_votes = votes[votes["bill_id"] == bill["bill_id"]].merge(
        legislators[["id", "name", "party", "state", "district",
                     "preference_score", "constraint_score"]],
        left_on="legislator_id", right_on="id",
    )

    if st.button("← Back to overview"):
        _back_to_overview()
        st.rerun()

    st.markdown("<div class='rule'></div>", unsafe_allow_html=True)

    # Header
    st.markdown(
        f"<div class='kicker'>{bill['date']} · {bill['bill_number'] or 'Roll call'}"
        f" · {bill['vote_question']}</div>",
        unsafe_allow_html=True,
    )
    st.markdown(f"## {bill['title']}")
    if isinstance(bill["summary"], str) and bill["summary"] != bill["title"]:
        st.caption(bill["summary"])

    # Stats strip
    cast = bill_votes.dropna(subset=["vote"])
    yea = cast[cast["vote"] == 1]
    nay = cast[cast["vote"] == 0]
    s1, s2, s3, s4, s5 = st.columns(5)
    s1.metric("Result", str(bill["vote_result"]))
    s2.metric("Yea", int(bill["yea_count"]))
    s3.metric("Nay", int(bill["nay_count"]))
    pct_dem_yea = (yea[yea["party"] == "D"].shape[0] / max(cast[cast["party"] == "D"].shape[0], 1))
    pct_rep_yea = (yea[yea["party"] == "R"].shape[0] / max(cast[cast["party"] == "R"].shape[0], 1))
    s4.metric("Democrats Yea", f"{pct_dem_yea:.0%}")
    s5.metric("Republicans Yea", f"{pct_rep_yea:.0%}")

    st.markdown("<div class='rule'></div>", unsafe_allow_html=True)

    # ── Party-split bar (NYT-style horizontal segmented bar) ──
    st.markdown("### How each party voted")
    counts = {
        "Dem Yea": int(yea[yea["party"] == "D"].shape[0]),
        "Dem Nay": int(nay[nay["party"] == "D"].shape[0]),
        "Rep Yea": int(yea[yea["party"] == "R"].shape[0]),
        "Rep Nay": int(nay[nay["party"] == "R"].shape[0]),
    }
    fig_split = go.Figure()
    fig_split.add_trace(go.Bar(
        x=[counts["Dem Yea"]], y=["Democrats"], name="Yea", orientation="h",
        marker_color=DEM_BLUE, text=[counts["Dem Yea"]], textposition="inside",
    ))
    fig_split.add_trace(go.Bar(
        x=[counts["Dem Nay"]], y=["Democrats"], name="Nay", orientation="h",
        marker_color=DEM_BLUE_LIGHT, text=[counts["Dem Nay"]], textposition="inside",
    ))
    fig_split.add_trace(go.Bar(
        x=[counts["Rep Yea"]], y=["Republicans"], name="Yea", orientation="h",
        marker_color=REP_RED, text=[counts["Rep Yea"]], textposition="inside",
        showlegend=False,
    ))
    fig_split.add_trace(go.Bar(
        x=[counts["Rep Nay"]], y=["Republicans"], name="Nay", orientation="h",
        marker_color=REP_RED_LIGHT, text=[counts["Rep Nay"]], textposition="inside",
        showlegend=False,
    ))
    fig_split.update_layout(
        **upshot_layout(height=200),
        barmode="stack",
    )
    fig_split.update_xaxes(title_text="Members")
    fig_split.update_yaxes(title_text="")
    st.plotly_chart(fig_split, width='stretch', key="bill_party_split")

    # ── Preference vs constraint scatter for this bill ──
    st.markdown("### Where each member's vote came from")
    st.caption(
        "Each dot is one representative. Horizontal: their DW-NOMINATE position. "
        "Vertical: how strongly party pressure pushed them on this bill. "
        "Dot color shows how they actually voted."
    )
    plot_df = bill_votes.copy()
    plot_df["vote_label"] = plot_df["vote"].map({1.0: "Yea", 0.0: "Nay"}).fillna("—")
    fig_b = px.scatter(
        plot_df,
        x="preference_score",
        y="constraint_component",
        color="vote_label",
        symbol="party",
        color_discrete_map={"Yea": "#2E8B57", "Nay": "#C0392B", "—": "#999"},
        symbol_map={"R": "circle", "D": "circle", "I": "diamond"},
        hover_name="name",
        hover_data={
            "state": True, "district": True, "party": True,
            "prob_yea": ":.0%",
            "preference_score": ":+.2f",
            "constraint_component": ":+.2f",
            "vote_label": False,
        },
        labels={
            "preference_score": "DW-NOMINATE (liberal ↔ conservative)",
            "constraint_component": "Party-pressure component on this bill",
        },
    )
    fig_b.update_traces(marker=dict(size=8, opacity=0.75, line=dict(color="white", width=0.5)))
    # Hide "—, R" / "—, D" (did-not-vote) entries from the legend; keep dots visible
    fig_b.for_each_trace(
        lambda t: t.update(showlegend=False) if t.name and t.name.startswith("—") else None
    )
    fig_b.update_layout(**upshot_layout(height=420))
    fig_b.add_vline(x=0, line=dict(color=RULE_COLOR, width=1, dash="dot"))
    fig_b.add_hline(y=0, line=dict(color=RULE_COLOR, width=1, dash="dot"))
    st.plotly_chart(fig_b, width='stretch', key="bill_scatter")

    # ── Member table for this bill ──
    st.markdown("### Member-by-member")
    table = bill_votes[[
        "id", "name", "party", "state", "district", "vote",
        "prob_yea", "preference_component", "constraint_component", "preference_score",
    ]].copy()
    table["vote"] = table["vote"].map({1.0: "Yea", 0.0: "Nay"}).fillna("—")
    table.columns = ["id", "Name", "Party", "State", "District", "Vote",
                     "P(Yea)", "Preference", "Constraint", "DW-NOMINATE"]

    # Filter controls
    f1, f2 = st.columns([1, 3])
    with f1:
        party_filter = st.radio("Party", ["All", "Dem", "Rep"], horizontal=True, key="bill_party_f")
    with f2:
        vote_filter = st.radio("Vote", ["All", "Yea", "Nay", "Did not vote"], horizontal=True, key="bill_vote_f")
    if party_filter == "Dem":
        table = table[table["Party"] == "D"]
    elif party_filter == "Rep":
        table = table[table["Party"] == "R"]
    if vote_filter == "Yea":
        table = table[table["Vote"] == "Yea"]
    elif vote_filter == "Nay":
        table = table[table["Vote"] == "Nay"]
    elif vote_filter == "Did not vote":
        table = table[table["Vote"] == "—"]

    event_b = st.dataframe(
        table.style.format({
            "P(Yea)": "{:.0%}",
            "Preference": "{:+.2f}",
            "Constraint": "{:+.2f}",
            "DW-NOMINATE": "{:+.2f}",
        }).map(
            lambda v: f"color: {REP_RED}; font-weight: 600" if v == "Yea"
            else (f"color: {DEM_BLUE}; font-weight: 600" if v == "Nay" else f"color: {TEXT_SECONDARY}"),
            subset=["Vote"],
        ),
        on_select="rerun", selection_mode="single-row",
        column_config={"id": None},
        width='stretch', height=440, hide_index=True, key="bill_member_table",
    )
    if event_b and event_b.selection and event_b.selection.rows:
        row_idx = event_b.selection.rows[0]
        _open_legislator(int(table.iloc[row_idx]["id"]))
        st.rerun()


# ============================================================
# OVERVIEW (default route)
# ============================================================
else:
    overview_tab, map_tab, reps_tab, bills_tab = st.tabs(
        ["Overview", "Map", "Representatives", "Bills"]
    )

    # ── OVERVIEW ──────────────────────────────────────────────
    with overview_tab:
        # Hero stats strip
        cast_all = votes.dropna(subset=["vote"])
        h1, h2, h3, h4, h5 = st.columns(5)
        h1.metric("Members", f"{len(legislators):,}")
        h2.metric("Democrats", f"{(legislators['party']=='D').sum():,}")
        h3.metric("Republicans", f"{(legislators['party']=='R').sum():,}")
        h4.metric("Roll calls", f"{len(bills):,}")
        h5.metric("Cast votes", f"{len(cast_all):,}")

        st.markdown("<div class='rule'></div>", unsafe_allow_html=True)

        # Connect 2 Congress signature view: ideological scatter + filter/highlight
        st.markdown("### The chamber as an ideological map")
        st.caption(
            "Each dot is one representative, placed by the two DW-NOMINATE "
            "dimensions inferred from their voting record. Horizontal axis is "
            "the familiar liberal–conservative spectrum; vertical is a second "
            "dimension that historically tracks regional and cultural cleavages."
        )

        f_l, f_r = st.columns([3, 2])
        with f_l:
            highlight_q = st.text_input(
                "Highlight: name, state, or party",
                placeholder="e.g. Pelosi, California, NY, Republican",
                key="overview_highlight",
            )
        with f_r:
            party_filter = st.radio(
                "Show",
                ["All", "Democrats only", "Republicans only"],
                horizontal=True, key="overview_party",
            )

        view_df = legislators.copy()
        if party_filter == "Democrats only":
            view_df = view_df[view_df["party"] == "D"]
        elif party_filter == "Republicans only":
            view_df = view_df[view_df["party"] == "R"]

        highlight_ids: set[int] = set()
        if highlight_q.strip():
            q = highlight_q.strip().lower()
            mask = (
                view_df["name"].str.lower().str.contains(q, na=False)
                | view_df["state"].str.lower().str.contains(q, na=False)
                | view_df["state_name"].str.lower().str.contains(q, na=False)
                | view_df["party"].map({"D": "democrat", "R": "republican", "I": "independent"})
                                .str.contains(q, na=False)
            )
            highlight_ids = set(view_df[mask]["id"].tolist())
            st.caption(f"{len(highlight_ids)} representative(s) highlighted in green.")

        render_ideology_scatter(view_df, highlight_ids=highlight_ids,
                                key="overview_scatter", height=520)

        st.markdown("<div class='rule'></div>", unsafe_allow_html=True)

        # Polarization snapshot
        st.markdown("### Polarization at a glance")
        st.caption(
            "Most members cluster near their party's pole. The middle of the "
            "histogram — true moderates — is nearly empty."
        )
        fig_hist = px.histogram(
            legislators, x="preference_score", color="party",
            color_discrete_map={"R": REP_RED, "D": DEM_BLUE, "I": "#D6A33A"},
            nbins=40, barmode="overlay", opacity=0.75,
            labels={"preference_score": "DW-NOMINATE (liberal ↔ conservative)",
                    "party": "Party"},
        )
        fig_hist.update_layout(**upshot_layout(height=300))
        st.plotly_chart(fig_hist, width='stretch', key="overview_hist")

    # ── MAP ───────────────────────────────────────────────────
    with map_tab:
        state_agg = legislators.groupby("state").agg(
            total=("id", "count"),
            dem=("party", lambda x: (x == "D").sum()),
            rep=("party", lambda x: (x == "R").sum()),
            avg_constraint=("constraint_score", "mean"),
            avg_pref=("preference_score", "mean"),
        ).reset_index()
        state_agg["balance"] = (state_agg["rep"] - state_agg["dem"]) / state_agg["total"]
        state_agg["state_name"] = state_agg["state"].map(STATE_NAMES).fillna(state_agg["state"])
        # restrict to mappable states (USA-states locationmode)
        state_agg = state_agg[state_agg["state"].isin(STATE_NAMES.keys())]

        fig_map = px.choropleth(
            state_agg, locations="state", locationmode="USA-states",
            color="balance",
            color_continuous_scale=[[0, DEM_BLUE], [0.5, "#F3EFE6"], [1, REP_RED]],
            range_color=[-1, 1], scope="usa",
            custom_data=["state_name", "dem", "rep", "total", "avg_pref", "avg_constraint"],
        )
        fig_map.update_traces(hovertemplate=(
            "<b>%{customdata[0]}</b><br>"
            "Democrat: %{customdata[1]}<br>"
            "Republican: %{customdata[2]}<br>"
            "Avg DW-NOMINATE: %{customdata[4]:+.2f}<br>"
            "Avg constraint: %{customdata[5]:.2f}<extra></extra>"
        ))
        fig_map.update_layout(
            geo=dict(bgcolor="rgba(0,0,0,0)", lakecolor="#E8E8E8", showlakes=True),
            paper_bgcolor=BG_COLOR,
            margin=dict(l=0, r=0, t=10, b=0),
            coloraxis_colorbar=dict(
                title="Party balance",
                tickvals=[-1, 0, 1], ticktext=["All D", "Even", "All R"],
                len=0.5,
            ),
            height=440,
        )

        st.markdown("### House delegations by state")
        st.caption("Click a state on the map to filter the table below. Click again or pick \"All states\" to clear.")
        event = st.plotly_chart(fig_map, width='stretch',
                                on_select="rerun", key="state_map")

        # ── Map click → selectbox value (single source of truth) ──────
        # st.plotly_chart returns the chart's *current* selection state, which
        # persists across reruns until the user clicks again. We sync the
        # filter to the map only when that selection has *changed* since the
        # last rerun: a fresh state-click filters, an empty selection (the user
        # clicked off any state) clears the filter, and a selectbox edit isn't
        # overwritten by stale map-state on the next rerun.
        all_states = sorted([s for s in legislators["state"].unique() if s in STATE_NAMES])
        opts = ["All states"] + [f"{s} — {STATE_NAMES[s]}" for s in all_states]

        st.session_state.setdefault("map_state_filter", "All states")

        clicked_state = None
        if event and event.selection and event.selection.points:
            loc = event.selection.points[0].get("location")
            if loc in STATE_NAMES:
                clicked_state = loc

        last_seen = st.session_state.get("_map_last_seen")
        if clicked_state != last_seen:
            if clicked_state:
                st.session_state.map_state_filter = f"{clicked_state} — {STATE_NAMES[clicked_state]}"
            else:
                st.session_state.map_state_filter = "All states"
        st.session_state._map_last_seen = clicked_state

        chosen = st.selectbox("Filter by state", opts, key="map_state_filter")
        selected_state = None if chosen == "All states" else chosen.split(" — ")[0]

        filtered = legislators
        if selected_state:
            filtered = filtered[filtered["state"] == selected_state]
            st.markdown(f"### {STATE_NAMES.get(selected_state, selected_state)} delegation")
        else:
            st.markdown("### All representatives")
        st.caption(f"{len(filtered)} representative(s). Click a row to view detail.")

        show = filtered[["id", "name", "party", "state", "district",
                         "preference_score", "constraint_score", "party_line_rate"]].copy()
        show.columns = ["id", "Name", "Party", "State", "District",
                        "Preference", "Constraint", "Party-line %"]

        ev = st.dataframe(
            show.style.format({
                "Preference": "{:+.2f}", "Constraint": "{:.2f}", "Party-line %": "{:.0%}",
            }),
            on_select="rerun", selection_mode="single-row",
            column_config={"id": None},
            width='stretch', height=420, hide_index=True, key="map_table",
        )
        if ev and ev.selection and ev.selection.rows:
            _open_legislator(int(show.iloc[ev.selection.rows[0]]["id"]))
            st.rerun()

    # ── REPRESENTATIVES ───────────────────────────────────────
    with reps_tab:
        st.markdown("### Find a representative")
        sl, sr = st.columns([3, 1])
        with sl:
            q = st.text_input("Search by name, state, or state code",
                              placeholder="e.g. Pelosi, Texas, NY", key="reps_q")
        with sr:
            pf = st.radio("Party", ["All", "Democrat", "Republican"],
                          horizontal=True, key="reps_party")

        df = legislators.copy()
        if q.strip():
            ql = q.strip().lower()
            df = df[
                df["name"].str.lower().str.contains(ql, na=False)
                | df["state"].str.lower().str.contains(ql, na=False)
                | df["state_name"].str.lower().str.contains(ql, na=False)
            ]
        if pf == "Democrat":
            df = df[df["party"] == "D"]
        elif pf == "Republican":
            df = df[df["party"] == "R"]

        st.caption(f"{len(df)} representative(s) match.")
        show = df[["id", "name", "party", "state_name", "district",
                   "preference_score", "constraint_score", "party_line_rate"]].copy()
        show.columns = ["id", "Name", "Party", "State", "District",
                        "Preference", "Constraint", "Party-line %"]
        ev = st.dataframe(
            show.style.format({
                "Preference": "{:+.2f}", "Constraint": "{:.2f}", "Party-line %": "{:.0%}",
            }),
            on_select="rerun", selection_mode="single-row",
            column_config={"id": None},
            width='stretch', height=520, hide_index=True, key="reps_table",
        )
        if ev and ev.selection and ev.selection.rows:
            _open_legislator(int(show.iloc[ev.selection.rows[0]]["id"]))
            st.rerun()

        st.markdown("<div class='rule'></div>", unsafe_allow_html=True)
        st.markdown("### Preference × Constraint")
        st.caption(
            "High-constraint members vote with their party regardless of where "
            "they sit ideologically. The cluster on the right and left edges of the "
            "horizontal axis with high vertical values are the most disciplined "
            "partisans; the cluster near zero on the y-axis are members whose votes "
            "are best explained by ideology alone."
        )
        fig = px.scatter(
            legislators, x="preference_score", y="constraint_score",
            color="party",
            color_discrete_map={"R": REP_RED, "D": DEM_BLUE, "I": "#D6A33A"},
            hover_name="name",
            hover_data={"state_name": True, "district": True, "party_line_rate": ":.0%"},
            labels={"preference_score": "DW-NOMINATE (liberal ↔ conservative)",
                    "constraint_score": "Constraint strength"},
            opacity=0.7,
        )
        fig.update_traces(marker=dict(size=7))
        fig.update_layout(**upshot_layout(height=420))
        st.plotly_chart(fig, width='stretch', key="reps_scatter")

    # ── BILLS ─────────────────────────────────────────────────
    with bills_tab:
        st.markdown("### Roll calls of the 118th House")
        st.caption(
            "Click any row to drill into who voted how, with each member's "
            "vote decomposed into preference and party-pressure components."
        )

        ctl1, ctl2, ctl3 = st.columns([2, 2, 2])
        with ctl1:
            topics = ["All"] + sorted(bills["topic"].unique().tolist())
            topic = st.selectbox("Topic", topics, key="bills_topic_sel")
        with ctl2:
            qfilter = st.selectbox(
                "Vote type",
                ["Substantive only", "Passage only", "All roll calls"],
                key="bills_q_sel",
            )
        with ctl3:
            search = st.text_input("Search title or bill #",
                                   placeholder="e.g. HR1, infrastructure",
                                   key="bills_search")

        bdf = bills.copy()
        if topic != "All":
            bdf = bdf[bdf["topic"] == topic]
        if qfilter == "Substantive only":
            bdf = bdf[bdf["is_substantive"]]
        elif qfilter == "Passage only":
            bdf = bdf[bdf["vote_question"].str.contains("Passage", na=False)]
        if search.strip():
            sl = search.strip().lower()
            bdf = bdf[
                bdf["title"].str.lower().str.contains(sl, na=False)
                | bdf["bill_number"].fillna("").str.lower().str.contains(sl, na=False)
            ]

        bdf = bdf.sort_values("date", ascending=False)
        st.caption(f"{len(bdf)} roll call(s) match.")

        show = bdf[["bill_id", "date", "bill_number", "title", "topic",
                    "vote_question", "vote_result", "yea_count", "nay_count",
                    "partisan_lean"]].copy()
        show.columns = ["bill_id", "Date", "Bill #", "Title", "Topic",
                        "Question", "Result", "Yea", "Nay", "Partisan lean"]

        ev = st.dataframe(
            show.style.format({"Partisan lean": "{:+.2f}"}),
            on_select="rerun", selection_mode="single-row",
            column_config={"bill_id": None},
            width='stretch', height=560, hide_index=True, key="bills_table",
        )
        if ev and ev.selection and ev.selection.rows:
            _open_bill(int(show.iloc[ev.selection.rows[0]]["bill_id"]))
            st.rerun()
