"""FIFA Explorer — Tournament Overview."""

from __future__ import annotations

import os
import re
import logging
from pathlib import Path

import altair as alt
import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv
from google import genai

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
TOURNAMENTS_FILE = DATA_DIR / "tournaments.csv"
WINNER_SUMMARY_FILE = DATA_DIR / "winner_summary.csv"
TOP_SCORERS_FILE = DATA_DIR / "tournament_top_scorers.csv"
COUNTRY_PERFORMANCE_FILE = DATA_DIR / "country_performance.csv"
COUNTRIES_FILE = DATA_DIR / "countries.csv"
#TROPHY_ASSET = PROJECT_DIR / "assets" / "fifa_world_cup_trophy_cutout.png"
# This alias resolves to the current Gemini Flash text model available to the API key.
GEMINI_MODEL = "gemini-flash-latest"
LOGGER = logging.getLogger(__name__)

TOURNAMENT_COLUMNS = {
    "year",
    "tournament_id",
    "tournament_name",
    "start_date",
    "end_date",
    "host_country",
    "host_continent",
    "count_teams",
    "matches_played",
    "winner",
    "runner_up",
    "third_place",
    "fourth_place",
}

# Supports common, descriptive header variants while still validating the data.
WINNER_SUMMARY_ALIASES = {
    "country": ("country", "winner", "team", "country_name"),
    "titles": ("titles", "title_count", "world_cup_titles", "wins", "count"),
}

TOP_SCORER_COLUMNS = {"year", "rank", "player", "team_name", "goals"}
COUNTRY_PERFORMANCE_COLUMNS = {"year", "country_name", "finish", "appearance", "title", "runner_up"}
COUNTRY_COLUMNS = {"country_name"}


class DataValidationError(Exception):
    """Raised when required application data is unavailable or malformed."""


@st.cache_data(show_spinner="Loading FIFA tournament data...")
def load_csv(path: str) -> pd.DataFrame:
    """Read a CSV after confirming that it exists and can be parsed."""
    file_path = Path(path)
    if not file_path.is_file():
        raise DataValidationError(f"Required data file was not found: `{file_path}`")
    try:
        return pd.read_csv(file_path)
    except (OSError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise DataValidationError(f"Could not read `{file_path.name}`: {exc}") from exc


def validate_tournaments(frame: pd.DataFrame) -> pd.DataFrame:
    """Ensure tournament records contain every field required by the dashboard."""
    missing = sorted(TOURNAMENT_COLUMNS.difference(frame.columns))
    if missing:
        raise DataValidationError(
            "`tournaments.csv` is missing required columns: " + ", ".join(f"`{column}`" for column in missing)
        )
    return frame


def validate_winner_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalise supported winner-summary headers to country and titles."""
    normalised = {str(column).strip().lower(): column for column in frame.columns}
    selected: dict[str, str] = {}
    for target, accepted_names in WINNER_SUMMARY_ALIASES.items():
        source = next((normalised[name] for name in accepted_names if name in normalised), None)
        if source is None:
            expected = " or ".join(f"`{name}`" for name in accepted_names)
            raise DataValidationError(f"`winner_summary.csv` needs a {target} column ({expected}).")
        selected[target] = source

    summary = frame[[selected["country"], selected["titles"]]].copy()
    summary.columns = ["country", "titles"]
    flag_column = normalised.get("flag")
    if flag_column is not None:
        summary["flag"] = frame[flag_column]
    summary["titles"] = pd.to_numeric(summary["titles"], errors="coerce")
    if summary["country"].isna().any() or summary["titles"].isna().any():
        raise DataValidationError("`winner_summary.csv` contains blank country values or non-numeric title counts.")
    if (summary["titles"] < 0).any():
        raise DataValidationError("`winner_summary.csv` contains a negative title count.")
    return summary.sort_values("titles", ascending=False)


def load_dashboard_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load and validate all data needed for the Tournament Overview tab."""
    try:
        tournaments_df = pd.read_csv("data/tournaments.csv")
    except (OSError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise DataValidationError(f"Could not read `{TOURNAMENTS_FILE.name}`: {exc}") from exc
    tournaments = validate_tournaments(tournaments_df)
    winners = validate_winner_summary(load_csv(str(WINNER_SUMMARY_FILE)))
    return tournaments, winners


def validate_top_scorers(frame: pd.DataFrame) -> pd.DataFrame:
    """Ensure the tournament scorer data has the fields used by Tab 2."""
    missing = sorted(TOP_SCORER_COLUMNS.difference(frame.columns))
    if missing:
        raise DataValidationError(
            "`tournament_top_scorers.csv` is missing required columns: "
            + ", ".join(f"`{column}`" for column in missing)
        )
    return frame


def validate_country_performance(frame: pd.DataFrame) -> pd.DataFrame:
    """Ensure country participation data supports the Country Explorer."""
    missing = sorted(COUNTRY_PERFORMANCE_COLUMNS.difference(frame.columns))
    if missing:
        raise DataValidationError(
            "`country_performance.csv` is missing required columns: "
            + ", ".join(f"`{column}`" for column in missing)
        )
    return frame


def validate_countries(frame: pd.DataFrame) -> pd.DataFrame:
    """Ensure the country reference data includes country names."""
    missing = sorted(COUNTRY_COLUMNS.difference(frame.columns))
    if missing:
        raise DataValidationError("`countries.csv` is missing required column `country_name`.")
    return frame


@st.cache_data(show_spinner="Loading tournament explorer data...")
def load_tournament_explorer_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the tournament and top-scorer records used exclusively by Tab 2."""
    try:
        tournaments_df = pd.read_csv("data/tournaments.csv")
        top_scorers_df = pd.read_csv("data/tournament_top_scorers.csv")
    except (OSError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise DataValidationError(f"Could not load Tournament Explorer data: {exc}") from exc
    return validate_tournaments(tournaments_df), validate_top_scorers(top_scorers_df)


@st.cache_data(show_spinner="Loading country performance data...")
def load_country_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load the existing records used exclusively by the Country Explorer."""
    try:
        performance_df = pd.read_csv(COUNTRY_PERFORMANCE_FILE)
        countries_df = pd.read_csv(COUNTRIES_FILE)
        tournaments_df = pd.read_csv(TOURNAMENTS_FILE)
    except (OSError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise DataValidationError(f"Could not load Country Explorer data: {exc}") from exc
    return (
        validate_country_performance(performance_df),
        validate_countries(countries_df),
        validate_tournaments(tournaments_df),
    )


@st.cache_data(show_spinner="Loading Ask FIFA data...")
def load_ask_fifa_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load only the validated source data that Ask FIFA can ground answers in."""
    try:
        tournaments = validate_tournaments(load_csv(str(TOURNAMENTS_FILE)))
        winners = validate_winner_summary(load_csv(str(WINNER_SUMMARY_FILE)))
        scorers = validate_top_scorers(load_csv(str(TOP_SCORERS_FILE)))
        performance = validate_country_performance(load_csv(str(COUNTRY_PERFORMANCE_FILE)))
    except DataValidationError:
        raise
    return tournaments, winners, scorers, performance


@st.cache_resource
def get_gemini_client(api_key: str) -> genai.Client:
    """Create one shared Gemini client without exposing its credential to the UI."""
    return genai.Client(api_key=api_key)


def find_country_in_question(question: str, countries: pd.Series) -> str | None:
    """Return a known dataset country explicitly mentioned in the question."""
    normalised_question = question.casefold()
    for country in sorted(countries.dropna().unique(), key=len, reverse=True):
        if re.search(rf"(?<!\w){re.escape(str(country).casefold())}(?!\w)", normalised_question):
            return str(country)
    return None


def get_relevant_fifa_data(
    question: str,
    tournaments: pd.DataFrame,
    winners: pd.DataFrame,
    scorers: pd.DataFrame,
    performance: pd.DataFrame,
) -> tuple[str, pd.DataFrame, list[str]] | None:
    """Retrieve a compact, calculated answer context from the FIFA CSV source data."""
    normalised_question = question.casefold()
    years = [int(year) for year in re.findall(r"\b(?:19|20)\d{2}\b", normalised_question)]
    year = years[0] if years else None
    country = find_country_in_question(question, pd.concat([winners["country"], performance["country_name"]]))

    if ("most" in normalised_question or "ranking" in normalised_question) and any(
        term in normalised_question for term in ("won", "winner", "title", "world cup")
    ):
        supporting = winners[["country", "titles"]].rename(columns={"country": "Country", "titles": "Titles"}).head(8)
        return (
            "World Cup title ranking calculated from the winner summary:\n"
            + supporting.to_csv(index=False),
            supporting,
            ["Winner summary (winner_summary.csv)"],
        )

    if country and any(term in normalised_question for term in ("how many", "title", "titles", "won", "win")):
        matching_country = winners.loc[winners["country"].str.casefold() == country.casefold(), ["country", "titles"]]
        if not matching_country.empty:
            supporting = matching_country.rename(columns={"country": "Country", "titles": "Titles"})
            return (
                "World Cup titles for the requested country:\n" + supporting.to_csv(index=False),
                supporting,
                ["Winner summary (winner_summary.csv)"],
            )

    if year is not None and any(term in normalised_question for term in ("host", "hosted")):
        matching_tournament = tournaments.loc[tournaments["year"] == year, ["year", "tournament_name", "host_country"]]
        if not matching_tournament.empty:
            supporting = matching_tournament.rename(
                columns={"year": "Year", "tournament_name": "Tournament", "host_country": "Host country"}
            )
            return (
                "Host information for the requested tournament:\n" + supporting.to_csv(index=False),
                supporting,
                ["Tournament data (tournaments.csv)"],
            )

    if year is not None and any(term in normalised_question for term in ("won", "winner", "champion")):
        matching_tournament = tournaments.loc[tournaments["year"] == year, ["year", "tournament_name", "winner"]]
        if not matching_tournament.empty:
            supporting = matching_tournament.rename(
                columns={"year": "Year", "tournament_name": "Tournament", "winner": "Winner"}
            )
            return (
                "Winner information for the requested tournament:\n" + supporting.to_csv(index=False),
                supporting,
                ["Tournament data (tournaments.csv)"],
            )

    if year is not None and any(term in normalised_question for term in ("scorer", "scorers", "goals", "goal scorer")):
        tournament_scorers = scorers.loc[scorers["year"] == year].sort_values(["rank", "goals"], ascending=[True, False])
        if not tournament_scorers.empty:
            supporting = tournament_scorers[["rank", "player", "team_name", "goals"]].head(5).rename(
                columns={"rank": "Rank", "player": "Player", "team_name": "Country", "goals": "Goals"}
            )
            return (
                "Top scorer records for the requested tournament:\n" + supporting.to_csv(index=False),
                supporting,
                ["Player scoring data (tournament_top_scorers.csv)"],
            )

    if country and any(term in normalised_question for term in ("appearance", "appearances", "runner-up", "runner up")):
        country_records = performance.loc[performance["country_name"].str.casefold() == country.casefold()]
        if not country_records.empty:
            supporting = pd.DataFrame(
                [{
                    "Country": country,
                    "Appearances": int(country_records["appearance"].fillna(0).sum()),
                    "Runner-up finishes": int(country_records["runner_up"].fillna(0).sum()),
                }]
            )
            return (
                "Country performance totals calculated from tournament records:\n" + supporting.to_csv(index=False),
                supporting,
                ["Country performance (country_performance.csv)"],
            )

    return None


def ask_gemini(question: str, fifa_context: str, api_key: str) -> str:
    """Ask Gemini to explain data already retrieved from the local source files."""
    prompt = f"""You are Ask FIFA, the assistant for the FIFA Explorer application.

Answer the user's question using only the FIFA data provided below. The data is the source of truth. Do not invent statistics, results, players, dates, countries, records, or rankings. Do not use outside knowledge. If the supplied data is insufficient, say that the information is not available in the FIFA Explorer dataset. Keep the answer concise, clear, and useful.

User question: {question}

FIFA data:
{fifa_context}
"""
    response = get_gemini_client(api_key).models.generate_content(model=GEMINI_MODEL, contents=prompt)
    answer = getattr(response, "text", None)
    if not answer:
        raise RuntimeError("Gemini returned no answer text.")
    return answer.strip()


def get_gemini_error_message(error: Exception) -> str:
    """Log a safe Gemini diagnostic and map known failures to friendly UI text."""
    status_code = getattr(error, "code", None) or getattr(error, "status_code", None)
    status_text = str(status_code) if status_code is not None else "unavailable"
    error_message = " ".join(str(error).split())[:300]
    LOGGER.warning(
        "Ask FIFA Gemini request failed: status=%s type=%s message=%s",
        status_text,
        type(error).__name__,
        error_message,
    )

    if status_text == "429":
        return "FIFA AI is temporarily rate-limited. Please wait a moment and try again."
    if status_text in {"408", "500", "502", "503", "504"} or type(error).__name__ in {
        "ConnectError",
        "ConnectTimeout",
        "ReadTimeout",
        "TimeoutException",
    }:
        return "FIFA AI is temporarily unavailable. Please try again in a moment."
    return "Something went wrong while connecting to FIFA AI."


def render_application_header() -> None:
    """Render the shared FIFA Explorer brand header above navigation."""
    st.html(
        """
        <style>
        .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] { background: #0E4774; }
        [data-testid="stMainBlockContainer"] { max-width: 1440px; padding-top: 2.25rem; padding-bottom: 3rem; }
        [data-testid="stMetric"] { background: #1A5E8D; border: 1px solid #4D83A9; border-top: 3px solid #E4B84D; border-radius: 0.85rem; padding: 1.1rem 1.25rem; }
        [data-testid="stMetricLabel"] { color: #D4E5F1; font-size: 0.75rem; font-weight: 750; letter-spacing: 0.08em; }
        [data-testid="stMetricValue"] { color: #F3CA65; font-weight: 750; }
        [data-testid="stMetricDelta"] { color: #D4E5F1; }
        [data-testid="stVerticalBlockBorderWrapper"] { background: #185B88; border-color: #4D83A9; border-radius: 0.85rem; }
        .stMain h2 { color: #F3CA65; margin-top: 2rem; }
        .stMain h3 { color: #F7FBFF; }
        </style>
        """
    )
    with st.container(key="app_branding", gap="small"):
        st.html(
            """
            <style>
            .st-key-app_branding {
                padding: 0.5rem 0 1rem;
            }
            .st-key-app_branding [data-testid="stHorizontalBlock"] {
                align-items: center;
            }
                .st-key-app_branding h1 {
                margin: 0;
                color: #F7FBFF;
                font-size: clamp(2.4rem, 5vw, 4.15rem);
                font-weight: 800;
                letter-spacing: 0.08em;
                line-height: 1.05;
            }
            .st-key-app_branding [data-testid="stCaptionContainer"] p {
                max-width: 46rem;
                color: #D4E5F1;
                font-size: 1.05rem;
                line-height: 1.55;
            }
            @media (max-width: 680px) {
                .st-key-app_branding [data-testid="stHorizontalBlock"] {
                    flex-direction: column;
                    gap: 1rem;
                }
                .st-key-app_branding [data-testid="stColumn"]:last-child [data-testid="stImage"] {
                    margin-left: auto;
                    margin-right: auto;
                }
            }
            </style>
            """
        )
       # hero_copy, hero_trophy = st.columns([3, 1], gap="large", vertical_alignment="center")
        #with hero_copy:
         #   st.title("FIFA EXPLORER")
          #  st.caption("Explore the history, champions, tournaments, countries and players of the FIFA World Cup.")
        #with hero_trophy:
         #   st.image(TROPHY_ASSET, width=300)
        st.title("FIFA EXPLORER")
        st.caption("Explore the history, champions, tournaments, countries and players of the FIFA World Cup.")
        # with st.container():
                     

def render_primary_navigation() -> tuple[object, object, object, object]:
    """Render the existing tab navigation with a dashboard-style treatment."""
    with st.container(key="app_navigation", gap="xsmall"):
        st.html(
            """
            <style>
            .st-key-app_navigation [data-baseweb="tab-list"] {
                gap: 0.75rem;
                padding: 0.8rem;
                border: 1px solid #4D83A9;
                border-radius: 1rem;
                background: #164F7A;
            }
            .st-key-app_navigation [data-baseweb="tab"],
            .st-key-app_navigation button[role="tab"] {
                flex: 1 1 0;
                min-height: 5.2rem !important;
                justify-content: center;
                padding: 1.1rem 1.65rem !important;
                border: 1px solid #4D83A9 !important;
                border-radius: 0.75rem;
                background: #1A5E8D;
                color: #F7FBFF;
                font-size: 1.16rem !important;
                font-weight: 750;
                line-height: 1.25;
                text-align: center;
                transition: background-color 160ms ease, border-color 160ms ease, color 160ms ease;
            }
            .st-key-app_navigation [data-baseweb="tab"]:hover,
            .st-key-app_navigation button[role="tab"]:hover {
                background: #246E9B;
                border-color: #8FC5E3 !important;
                color: #FFFFFF;
            }
            .st-key-app_navigation [data-baseweb="tab"][aria-selected="true"],
            .st-key-app_navigation button[role="tab"][aria-selected="true"] {
                background: #2B719D;
                border-color: #E4B84D !important;
                color: #FFFFFF;
                box-shadow: inset 0 -4px 0 #E4B84D;
            }
            .st-key-app_navigation [data-baseweb="tab-highlight"] {
                display: none;
            }
            </style>
            """
        )
        return st.tabs(
            ["🏆 Tournament Overview", "🌎 Tournament Explorer", "🌐 Country Explorer", "🤖 Ask FIFA"]
        )


def render_page_title(title: str, subtitle: str) -> None:
    """Render a page-level heading distinct from the application brand."""
    st.title(title)
    st.caption(subtitle)


def render_title_chart(winners: pd.DataFrame) -> None:
    """Render country title counts as an accessible interactive pie chart."""
    if winners.empty or winners["titles"].sum() == 0:
        st.info("No World Cup title totals are available to chart yet.")
        return

    chart = px.pie(
        winners,
        names="country",
        values="titles",
        title="🏆 World Cup Titles by Country",
        color_discrete_sequence=["#E4B84D", "#6CB5E0", "#3D93C5", "#A8D5EC", "#2A76AB", "#80A9C4", "#245D8B", "#C2DBE8"],
    )
    chart.update_traces(
        sort=False,
        textinfo="label+value",
        hovertemplate="<b>%{label}</b><br>Titles: %{value}<br>Share: %{percent}<extra></extra>",
    )
    chart.update_layout(
        margin=dict(t=24, b=20, l=20, r=20),
        legend_title_text="Country",
        paper_bgcolor="#185B88",
        plot_bgcolor="#185B88",
        font=dict(color="#F7FBFF"),
        title=dict(text=""),
    )
    st.plotly_chart(chart, width="stretch")


def build_key_insight(winners: pd.DataFrame) -> str:
    """Summarise the leading title holders from the winner summary data."""
    leader = winners.iloc[0]
    challengers = winners[winners["titles"] < leader["titles"]]
    if challengers.empty:
        return f"{leader['country']} is the most successful World Cup nation with {leader['titles']} titles."

    next_total = challengers.iloc[0]["titles"]
    next_countries = challengers.loc[challengers["titles"] == next_total, "country"].head(2).tolist()
    names = " and ".join(next_countries)
    title_word = "title" if next_total == 1 else "titles"
    return (
        f"{leader['country']} is the most successful World Cup nation with {leader['titles']} titles, "
        f"followed by {names} with {next_total} {title_word} each."
    )


def format_tournament_dates(tournament: pd.Series) -> str:
    """Format the selected tournament's available start and end dates."""
    start = pd.to_datetime(tournament.get("start_date"), errors="coerce")
    end = pd.to_datetime(tournament.get("end_date"), errors="coerce")
    if pd.isna(start) or pd.isna(end):
        return "Dates not available"
    if start.year == end.year:
        return f"{start:%d %b} → {end:%d %b %Y}"
    return f"{start:%d %b %Y} → {end:%d %b %Y}"


def build_tournament_insight(tournament: pd.Series) -> str:
    """Create a concise, data-backed summary for the selected World Cup."""
    winner = tournament.get("winner")
    year = tournament.get("year")
    tournament_name = tournament.get("tournament_name")
    host = tournament.get("host_country")
    if pd.notna(winner) and pd.notna(tournament_name):
        insight = f"{winner} won the {year} {tournament_name}."
    elif pd.notna(winner):
        insight = f"{winner} won the {year} World Cup."
    else:
        insight = f"Winner information is not available for the {year} tournament."
    if pd.notna(host):
        insight += f" The tournament was hosted by {host}."
    return insight


def render_tournament_explorer() -> None:
    """Render the data-driven Tournament Explorer in Tab 2."""
    render_page_title(
        "🌎 Tournament Explorer",
        "Explore FIFA World Cup tournaments, champions, hosts and player statistics.",
    )

    try:
        tournaments_df, top_scorers_df = load_tournament_explorer_data()
    except DataValidationError as exc:
        st.error(f"Tournament Explorer cannot load its application data. {exc}")
        return

    years = sorted(tournaments_df["year"].dropna().unique(), reverse=True)
    if not years:
        st.warning("Tournament data does not contain any selectable years.")
        return

    tournament_by_year = tournaments_df.set_index("year")

    def tournament_label(year: int) -> str:
        record = tournament_by_year.loc[year]
        if isinstance(record, pd.DataFrame):
            record = record.iloc[0]
        host = record.get("host_country")
        return f"{year} — {host}" if pd.notna(host) else str(year)

    selected_year = st.selectbox(
        "Select World Cup",
        years,
        index=years.index(tournaments_df["year"].max()),
        format_func=tournament_label,
    )
    selected_tournament = tournaments_df.loc[tournaments_df["year"] == selected_year].iloc[0]

    with st.container(border=True):
        host = selected_tournament.get("host_country")
        host_heading = f"{str(host).upper()} {selected_year}" if pd.notna(host) else str(selected_year)
        st.subheader(host_heading)
        if pd.notna(selected_tournament.get("tournament_name")):
            st.write(selected_tournament["tournament_name"])
        st.caption(format_tournament_dates(selected_tournament))
        if pd.notna(selected_tournament.get("host_continent")):
            st.caption(selected_tournament["host_continent"])

    with st.container(horizontal=True):
        st.metric("🏆 Winner", selected_tournament.get("winner", "N/A"), border=True)
        st.metric("🥈 Runner-up", selected_tournament.get("runner_up", "N/A"), border=True)
        st.metric("🥉 Third place", selected_tournament.get("third_place", "N/A"), border=True)

    with st.container(horizontal=True):
        teams_played = selected_tournament.get("count_teams", "N/A")
        matches_played = selected_tournament.get("matches_played", "N/A")
        st.metric("Teams played", teams_played if pd.notna(teams_played) else "N/A", border=True)
        st.metric("Matches played", matches_played if pd.notna(matches_played) else "N/A", border=True)

    st.subheader("⭐ Top 5 Goal Scorers")
    selected_scorers = top_scorers_df.loc[top_scorers_df["year"] == selected_year].copy()
    if selected_scorers.empty:
        st.info("Player statistics are not available for this tournament.")
    else:
        selected_scorers = selected_scorers.sort_values(["goals", "rank"], ascending=[False, True]).head(5)
        scorer_table = selected_scorers[["rank", "player", "team_name", "goals"]].rename(
            columns={"rank": "Rank", "player": "Player", "team_name": "Country", "goals": "Goals"}
        )
        styled_scorer_table = scorer_table.style.apply(
            lambda row: ["background-color: #2A6E98" if row["Rank"] == 1 else "" for _ in row], axis=1
        )
        st.dataframe(
            styled_scorer_table,
            column_config={
                "Rank": st.column_config.NumberColumn(format="%d"),
                "Player": st.column_config.TextColumn(pinned=True),
                "Country": st.column_config.TextColumn(),
                "Goals": st.column_config.NumberColumn(format="%d"),
            },
            hide_index=True,
            width="stretch",
        )

    st.subheader("💡 Tournament Insight")
    st.write(build_tournament_insight(selected_tournament))


def get_country_summary(performance: pd.DataFrame) -> dict[str, int]:
    """Aggregate the selected country's actual performance records."""
    return {
        "appearances": int(performance["appearance"].fillna(0).sum()),
        "titles": int(performance["title"].fillna(0).sum()),
        "runner_up": int(performance["runner_up"].fillna(0).sum()),
        "third_place": int(performance["finish"].eq("Third place").sum()),
    }


def get_country_performance(
    country: str, performance_df: pd.DataFrame, tournaments_df: pd.DataFrame
) -> pd.DataFrame:
    """Return one chronological performance record per participated tournament."""
    history = performance_df.loc[performance_df["country_name"] == country, ["year", "finish"]].copy()
    history = history.merge(tournaments_df[["year", "host_country"]], on="year", how="left")
    return history.sort_values("year")


def render_country_explorer() -> None:
    """Render the data-driven Country Explorer in Tab 3."""
    render_page_title("🌐 Country Explorer", "Explore World Cup history and performance by country.")

    try:
        performance_df, countries_df, tournaments_df = load_country_data()
    except DataValidationError as exc:
        st.error(f"Country Explorer cannot load its application data. {exc}")
        return

    countries = sorted(performance_df["country_name"].dropna().unique())
    if not countries:
        st.warning("No countries are available in the performance data.")
        return

    flag_by_country: dict[str, str] = {}
    if "flag" in countries_df.columns:
        flag_by_country = (
            countries_df.dropna(subset=["country_name", "flag"])
            .drop_duplicates("country_name")
            .set_index("country_name")["flag"]
            .to_dict()
        )

    default_country = "Argentina" if "Argentina" in countries else countries[0]

    def country_label(country: str) -> str:
        flag = flag_by_country.get(country)
        return f"{flag} {country}" if flag else country

    selected_country = st.selectbox(
        "Select Country",
        countries,
        index=countries.index(default_country),
        format_func=country_label,
    )
    country_performance = performance_df.loc[performance_df["country_name"] == selected_country].copy()
    if country_performance.empty:
        st.info("No World Cup performance data is available for this country.")
        return

    summary = get_country_summary(country_performance)
    with st.container(horizontal=True):
        st.metric("World Cup Appearances", summary["appearances"], border=True)
        st.metric("World Cup Titles", summary["titles"], border=True)
        st.metric("Runner-up Finishes", summary["runner_up"], border=True)
        st.metric("Third-place Finishes", summary["third_place"], border=True)

    flag = flag_by_country.get(selected_country, "")
    with st.container(border=True):
        st.subheader(f"{flag} {selected_country.upper()}".strip())
        st.caption("FIFA World Cup Performance")

    history = get_country_performance(selected_country, performance_df, tournaments_df)
    st.subheader("📈 Performance Over Time")
    performance_order = ["Champion", "Runner-up", "Third place", "Fourth place", "Participated"]
    timeline = (
        alt.Chart(history)
        .mark_circle(size=150)
        .encode(
            x=alt.X("year:O", title="World Cup Year", sort=history["year"].tolist()),
            y=alt.Y("finish:N", title="Result", sort=performance_order),
            color=alt.Color(
                "finish:N",
                title="Result",
                scale=alt.Scale(
                    domain=performance_order,
                    range=["#E4B84D", "#83BFE0", "#5EA3CC", "#3D7FA9", "#285E85"],
                ),
            ),
            tooltip=[alt.Tooltip("year:O", title="Year"), alt.Tooltip("finish:N", title="Result")],
        )
        .properties(height=260)
    )
    st.altair_chart(timeline, width="stretch")

    st.subheader("📋 Tournament History")
    history_table = history.rename(columns={"year": "Year", "host_country": "Host", "finish": "Result"})
    st.dataframe(history_table[["Year", "Host", "Result"]], hide_index=True, width="stretch")


def render_ask_fifa() -> None:
    """Render the data-grounded Gemini question-and-answer experience."""
    render_page_title(
        "🤖 Ask FIFA",
        "Ask questions about FIFA World Cup history, tournaments, countries and players.",
    )

    with st.form("ask_fifa_form", border=False):
        question = st.text_input(
            "Ask FIFA anything...",
            placeholder="Example: Which country has won the most World Cups?",
            key="ask_fifa_question",
        )
        submitted = st.form_submit_button("Ask FIFA", icon=":material/sports_soccer:", type="primary")

    st.caption("💡 Try asking")
    st.session_state.setdefault("ask_fifa_last_example", None)
    example_question = st.pills(
        "Example FIFA questions",
        [
            "Which country has won the most World Cups?",
            "How many World Cups has Argentina won?",
            "Who won the 2022 World Cup?",
            "Who hosted the 2022 World Cup?",
            "Who were the top scorers in the 2022 World Cup?",
        ],
        selection_mode="single",
        label_visibility="collapsed",
        key="ask_fifa_examples",
    )

    is_new_example = (
        example_question is not None and example_question != st.session_state["ask_fifa_last_example"]
    )
    if example_question is None:
        st.session_state["ask_fifa_last_example"] = None
    elif is_new_example:
        st.session_state["ask_fifa_last_example"] = example_question

    question_to_answer = question.strip() if submitted else (example_question if is_new_example else None)
    if not submitted and not is_new_example:
        return
    if not question_to_answer:
        st.info("Please enter a FIFA question to get started.")
        return

    try:
        tournaments, winners, scorers, performance = load_ask_fifa_data()
    except DataValidationError as exc:
        st.error(f"Ask FIFA cannot load its application data. {exc}")
        return

    retrieved = get_relevant_fifa_data(question_to_answer, tournaments, winners, scorers, performance)
    if retrieved is None:
        st.info("I don't have enough information in the FIFA Explorer dataset to answer that reliably.")
        return

    fifa_context, supporting_data, datasets_used = retrieved
    load_dotenv(PROJECT_DIR / ".env")
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        st.warning("Gemini API key is not configured. Please check the .env file.")
        return

    st.subheader("🤖 FIFA answer")
    try:
        with st.spinner("Ask FIFA is reviewing the FIFA Explorer data..."):
            answer = ask_gemini(question_to_answer, fifa_context, api_key)
    except Exception as exc:
        st.error(get_gemini_error_message(exc))
        return
    st.write(answer)

    st.caption("📊 Data used: " + " • ".join(datasets_used))
    with st.expander("🔎 View supporting FIFA data"):
        st.dataframe(supporting_data, hide_index=True, width="stretch")


def main() -> None:
    st.set_page_config(page_title="FIFA Explorer", page_icon="🏆", layout="wide")
    render_application_header()
    st.space("small")
    overview_tab, explorer_tab, country_tab, ask_fifa_tab = render_primary_navigation()
    st.space("small")
    with overview_tab:
        render_page_title(
            "🏆 FIFA Tournament Overview",
            "Explore FIFA World Cup history, champions and title records.",
        )

        try:
            tournaments_df, winners = load_dashboard_data()
        except DataValidationError as exc:
            st.error(f"FIFA Explorer cannot load its application data. {exc}")
            st.stop()

        number_of_world_cups = len(tournaments_df)
        number_of_champion_countries = tournaments_df["winner"].dropna().nunique()
        most_successful_country = winners.iloc[0]
        country_label = str(most_successful_country["country"])
        if "flag" in winners.columns and pd.notna(most_successful_country["flag"]):
            country_label = f"{country_label} {most_successful_country['flag']}"

        with st.container(horizontal=True):
            st.metric("WORLD CUPS", number_of_world_cups, "1930 → 2026", border=True)
            st.metric("CHAMPION COUNTRIES", number_of_champion_countries, "Unique winners", border=True)
            st.metric("MOST SUCCESSFUL COUNTRY", country_label, f"{most_successful_country['titles']} titles", border=True)

        st.subheader("🏆 World Cup Titles — All-Time")
        with st.container(border=True):
            render_title_chart(winners)

        st.subheader("Key insight")
        st.write(build_key_insight(winners))

    with explorer_tab:
        render_tournament_explorer()

    with country_tab:
        render_country_explorer()

    with ask_fifa_tab:
        render_ask_fifa()


if __name__ == "__main__":
    main()
