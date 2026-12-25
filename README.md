# 🌴 CrewAI Vacation Planner

An AI-assisted trip-planning app built with **Streamlit**, **CrewAI**, and **OpenAI**. It generates a destination-specific travel plan with an itinerary, research links, flight information, an itemized local-currency budget, and money-saving suggestions.

> **Important:** This app provides planning estimates, not booking, financial, or travel-advisory guarantees. Verify fares, opening hours, entry requirements, and prices with providers before making plans.

## What it does

- Accepts departure and destination cities, travel dates, group composition, and preferences.
- Checks that a stated number of children matches the number of listed ages and asks for correction before planning when they disagree.
- Validates the destination before starting the more expensive planning workflow.
- Researches current travel options using Tavily (optional) and Google Flights page data where available.
- Detects the destination currency and extracts quoted amounts from search results with an OpenAI model.
- Produces a day-by-day itinerary and destination-specific attractions.
- Prompts research to check attraction seasonality and date-specific/public-holiday opening hours; unconfirmed hours should be marked for verification.
- If the generated budget contains fewer than 10 attraction costs, makes one targeted completion request for the missing distinct entries and validates the response before using it.
- Reuses completed attraction entries from a local cache only when destination, dates, currency, and adult/child counts match; this avoids repeating the completion request without carrying estimates across different trip contexts.
- Derives the activities total from itemized attraction costs and renders budget totals from Python calculations, not redundant model totals.
- Includes the underlying per-person/per-night input amounts with the calculated budget totals so the itemized budget renders consistently.
- Calculates flight, lodging, food, activity, transport, optional miscellaneous costs, subtotal, contingency, and per-person estimates in code.
- Converts the calculated grand total to common currencies such as INR, USD, EUR, and GBP using the latest available exchange-rate API data, with a manual refresh option.
- Separates inclusive itinerary days from hotel nights. The departure date is not counted as a hotel night; this app uses a minimum of one hotel night.
- Recomputes budget totals from the exported cost inputs and includes a flight-fare verification flag when a live fare was found.
- Shows tracked web sources, a Google Flights search link, and a Markdown download.
- Uses bounded retries and configurable timeouts for external services; repeated destination-validation failures do not silently pass as valid.
- Caches generated plans as JSON locally for a configurable time period.

## AI workflow and concepts

This repository uses AI for planning and extraction, while keeping deterministic calculations in Python:

1. **Destination validation:** a direct OpenAI chat-model call returns one of `VALID`, `INVALID_COUNTRY`, or `NEEDS_CITY`. Unexpected responses are retried and ultimately treated as needing clarification.
2. **Pre-flight enrichment:** an OpenAI call refines the trip goal and detects destination currency.
3. **Live-data extraction:** Tavily search results (when configured) and Google Flights page data provide travel information. The model extracts stated prices and currencies; Python performs conversions and budget arithmetic. The optional grand-total currency converter fetches exchange rates directly from a public API, without an LLM or Tavily call.
4. **Multi-agent orchestration:** CrewAI coordinates four specialist roles:
   - **Research Specialist** — flights, lodging, transport, attractions, and source findings.
   - **Itinerary Planner** — a paced day-by-day schedule.
   - **Financial Coordinator** — chooses cost inputs and uses the budget calculator.
   - **Trip Director** — assembles the final traveler-facing plan.
5. **Programmatic verification:** Python parses the final JSON export, normalizes numeric inputs, applies a live flight fare when found, and recomputes totals. If fewer than 10 attraction-cost entries were returned, a single targeted LLM request attempts to fill the missing distinct entries; the response is validated before inclusion. If completion fails, the partial list and warning are retained rather than inventing a cost.

AI output and search snippets can be incomplete or incorrect. A “verified” flight fare means a fare was obtained by the configured live lookup; it is not a booking guarantee or a promise that the fare remains available.

## Project files

- [app.py](app.py) — Streamlit interface, input validation, session handling, and safe rendering of generated Markdown.
- [crew_planner.py](crew_planner.py) — CrewAI agents/tasks, OpenAI calls, Tavily integration, retries, budget calculations, cache, and output parsing.
- [utils.py](utils.py) — date handling, defaults, and currency-symbol helpers.
- [tests/](tests/) — focused unit tests for date handling, budget calculations/rendering, traveler composition validation, parsing, and cache freshness.
- [.streamlit/config.toml](.streamlit/config.toml) — Streamlit server and browser settings.

## Requirements and local setup

Use Python **3.10 or later**.

1. Clone or download this repository.
2. Create and activate a virtual environment.
3. Install dependencies:

   ```bash
   python -m pip install -r requirements.txt
   ```

4. Create a `.env` file in the project directory:

   ```env
   OPENAI_API_KEY=your_openai_api_key
   TAVILY_API_KEY=your_tavily_api_key
   ```

   `TAVILY_API_KEY` is optional; without it, live Tavily research is unavailable and some prices may be unverified estimates.

5. Start the app:

   ```bash
   streamlit run app.py
   ```

6. Run tests:

   ```bash
   python -m unittest discover -s tests -v
   ```

## Deploy and share with Streamlit Community Cloud

1. Push the project to a GitHub repository.
2. In [Streamlit Community Cloud](https://share.streamlit.io/), create a new app and select this repository, branch, and `app.py` as the entry point.
3. Under **App settings → Secrets**, add:

   ```toml
   OPENAI_API_KEY = "your_openai_api_key"
   TAVILY_API_KEY = "your_tavily_api_key"
   ```

   Tavily is optional. Do not commit credentials or upload `.env`.
4. Deploy the app and share the generated Streamlit URL. Reboot the app after changing secrets or dependencies.

The app's `.vacation_cache/` is local file-based storage. Streamlit Cloud instances can restart or be replaced, so this cache should be treated as temporary and not as persistent user data.

## Configuration

These settings can be placed in `.env` locally or configured as environment variables in the deployment environment. Defaults are the values used by the app.

| Variable | Default | Description |
|---|---:|---|
| `OPENAI_API_KEY` | — | Required OpenAI API key; read from `.env` or Streamlit Secrets. |
| `TAVILY_API_KEY` | — | Optional Tavily key for search and source citations. |
| `PLANNER_MODEL` | `gpt-4o-mini` | OpenAI chat model used by the planner. |
| `PLANNER_TEMPERATURE` | `0.0` | Model sampling temperature. |
| `PLANNER_MAX_ITER` | `15` | Maximum CrewAI agent iterations. |
| `PLANNER_MAX_EXEC_TIME` | `300` | Maximum execution seconds per agent. |
| `OPENAI_REQUEST_TIMEOUT_SECONDS` | `60` | Timeout for each OpenAI request. |
| `DESTINATION_VALIDATION_ATTEMPTS` | `2` | Attempts to obtain a recognized destination-validation result. |
| `RETRY_MAX_ATTEMPTS` | `3` | Maximum attempts for retry-enabled external operations. |
| `RETRY_DELAY_SECONDS` | `1` | Base retry delay; retries use an increasing delay. |
| `GOOGLE_FLIGHTS_TIMEOUT_SECONDS` | `20` | Timeout for the Google Flights page lookup. |
| `EXCHANGE_RATE_TIMEOUT_SECONDS` | `10` | Timeout for exchange-rate requests. |
| `TAVILY_MAX_RESULTS` | `3` | Maximum general Tavily search results requested. |
| `VACATION_CACHE_TTL_HOURS` | `24` | Lifetime of cached plans and attraction-completion data; set below zero to disable cache reuse. |

## Budget and date conventions

- Trip duration is the inclusive count of itinerary dates. For example, June 1 through June 7 is 7 itinerary days.
- Hotel nights are calculated separately as the number of nights between check-in and departure; a minimum of one hotel night is used.
- Food estimates use itinerary days; accommodation estimates use hotel nights.
- The planner applies a fixed 12% contingency to the subtotal.
- Flight prices are per person, round trip. A live fare, when found, supersedes the fare in the model's JSON output.
- The displayed budget includes flight cost per traveler, hotel cost per night, and food cost per traveler per day, alongside recomputed totals.
- The optional currency converter converts the calculated grand total using the latest available rate; rates are cached for five minutes and can be refreshed manually.
- Flight lookups require a destination city and country or an airport code. A web result for other dates is shown as an estimate, not an exact-date verification; confirm availability with the carrier.
- Cost values are normalized and totals are calculated by `calculate_trip_budget()`; treat the result as an estimate.

## Caching and troubleshooting

- Plan JSON and validated attraction-completion data are stored under `.vacation_cache/` in the current working directory. Completion data is reused only for matching destination, dates, currency, and traveler composition. Delete the cache files to force new planning and completion.
- A cached plan may contain older research until its TTL expires. Lower `VACATION_CACHE_TTL_HOURS` or remove the cache when you need refreshed results.
- If an agent reaches its iteration or execution limit, the run is reported as failed and an incomplete plan is not cached.
- OpenAI key/configuration errors are shown in the app. Tavily is optional; without it, some search-based estimates and citations will be unavailable.
- Google Flights page parsing and public exchange-rate services are best-effort external lookups and can fail or change format. The app uses bounded timeouts and retries where supported.
- Search results are indicative snippets. Always confirm important travel and price information directly with the source.
