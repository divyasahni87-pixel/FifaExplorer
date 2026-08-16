# FIFA Explorer

An interactive FIFA World Cup data explorer built with Python, Streamlit, Pandas, Plotly, and Gemini, using an AI-assisted / vibe-coding development approach.

FIFA Explorer makes World Cup history easier and more fun to explore through tournaments, countries, teams, historical performance, and natural-language questions.


## Setup with uv

Clone the repository
git clone YOUR_GITHUB_REPOSITORY_URL
cd fifa-explorer

This project uses [uv](https://docs.astral.sh/uv/) exclusively for dependency and virtual-environment management.

```powershell
uv sync

uv run streamlit run app.py
```

Add `GEMINI_API_KEY` to `.env` to use the data-grounded **Ask FIFA** tab. The key is read locally and is never displayed in the application.

## Required data

The app loads application data automatically; it does not have a file uploader. Place the supplied CSV files in `data/`:

```text
data/
  tournaments.csv
  winner_summary.csv
  countries.csv
  tournament_teams.csv
  country_performance.csv
  tournament_top_scorers.csv
```

`tournaments.csv` must include:

`year, tournament_id, tournament_name, start_date, end_date, host_country, host_continent, count_teams, matches_played, winner, runner_up, third_place, fourth_place`

`winner_summary.csv` must have country and title-count fields. Recognised headers are `country` (or `winner`, `team`, `country_name`) and `titles` (or `title_count`, `world_cup_titles`, `wins`, `count`).

If either required file or field is missing, FIFA Explorer shows a clear error instead of generating placeholder data.

## Ask FIFA

Ask FIFA uses Gemini directly with a compact context retrieved from the local CSV files. Python/Pandas calculates title rankings and country totals before Gemini writes the answer. Supported V1 questions cover World Cup title totals, tournament winners and hosts, top scorers, and country appearances or runner-up finishes. Questions outside those records return a clear dataset-not-available response.
