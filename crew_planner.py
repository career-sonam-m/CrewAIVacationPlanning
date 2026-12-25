"""
CrewAI Planner Orchestrator - CrewAI Vacation Planner

This module defines the CrewAI multi-agent system including:
- 4 specialized agents (Research Specialist, Itinerary Planner, Financial Coordinator, Trip Director)
- 4 workflow tasks (Research, Itinerary [async], Budget [async], Coordination)
- Custom TrackedTavilySearchTool with URL capture
- Pre-flight destination validation (direct LLM call for speed)
- Orchestrator function `run_vacation_planner(...)`
"""

import os
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Type
from datetime import datetime
import streamlit as st
from langchain_openai import ChatOpenAI

# CrewAI multi-agent framework
from crewai import Agent, Task, Crew, Process, LLM

# CrewAI custom tool support
try:
    from crewai.tools import BaseTool
except ImportError:
    try:
        from crewai_tools import BaseTool
    except ImportError:
        # langchain_core.tools.BaseTool is what CrewAgentExecutor actually validates tools against.
        from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field

# Helper utilities & calculation tools
from utils import get_currency_symbol, validate_and_adjust_dates
import re


def retry_call(operation, *, attempts=None, delay_seconds=None, description="operation"):
    """Run a bounded retry for transient network/model failures."""
    attempts = attempts if attempts is not None else int(os.getenv("RETRY_MAX_ATTEMPTS", "3"))
    delay_seconds = delay_seconds if delay_seconds is not None else float(os.getenv("RETRY_DELAY_SECONDS", "1"))
    last_error = None
    for attempt in range(1, max(1, attempts) + 1):
        try:
            return operation()
        except Exception as exc:
            last_error = exc
            if attempt >= attempts:
                break
            time.sleep(delay_seconds * attempt)
    raise RuntimeError(f"{description} failed after {attempts} attempts: {last_error}")


def retry_llm_invoke(llm, prompt: str, description: str = "OpenAI request"):
    """Invoke an OpenAI chat model with bounded retries."""
    return retry_call(
        lambda: llm.invoke(prompt),
        description=description,
    )

# ---------------------------------------------------------------------------
# Core Calculation Engine (for agent and fallback tools)
# ---------------------------------------------------------------------------

PLANNER_CONTINGENCY_PCT = 12.0


def calculate_trip_budget(
    num_adults: int,
    num_children: int,
    num_days: int,
    flight_pp: float,
    hotel_pn: float,
    food_ppd: float,
    hotel_nights: int | None = None,
    activities: float = 0.0,
    transport: float = 0.0,
    misc: float = 0.0,
    contingency_pct: float = PLANNER_CONTINGENCY_PCT,
    currency_symbol: str = "₹"
) -> dict:
    """Core mathematical engine for calculating itemized trip budgets."""
    total_travelers = max(1, num_adults + num_children)
    num_days = max(1, int(num_days))
    hotel_nights = num_days if hotel_nights is None else max(1, int(hotel_nights))
    flights_total = flight_pp * total_travelers
    hotel_total = hotel_pn * hotel_nights
    food_total = food_ppd * total_travelers * num_days
    subtotal = flights_total + hotel_total + food_total + activities + transport + misc
    contingency_amt = subtotal * (contingency_pct / 100.0)
    grand_total = subtotal + contingency_amt
    per_person = grand_total / total_travelers if total_travelers > 0 else 0.0

    return {
        "total_travelers": total_travelers,
        "num_adults": num_adults,
        "num_children": num_children,
        "num_days": num_days,
        "hotel_nights": hotel_nights,
        "flight_pp": flight_pp,
        "hotel_pn": hotel_pn,
        "food_ppd": food_ppd,
        "flights_total": flights_total,
        "hotel_total": hotel_total,
        "food_total": food_total,
        "activities": activities,
        "transport": transport,
        "misc": misc,
        "subtotal": subtotal,
        "contingency_amt": contingency_amt,
        "contingency_pct": contingency_pct,
        "grand_total": grand_total,
        "per_person": per_person,
        "currency_symbol": currency_symbol
    }


def parse_travel_party(family_size: str) -> tuple[int, int]:
    """Parse adult and child counts from common travel-party text."""
    text = (family_size or "").lower()
    adult_match = re.search(r"(\d+)\s*(?:adult|person|people|traveler|travellers)", text)
    child_match = re.search(r"(\d+)\s*(?:child|children|kid|kids)", text)
    adults = int(adult_match.group(1)) if adult_match else 0
    children = int(child_match.group(1)) if child_match else 0
    if adults == 0 and children == 0:
        solo_match = re.search(r"\b(single|solo|1)\b", text)
        adults = 1 if solo_match else 2
    return max(0, adults), max(0, children)


def validate_travel_party_composition(family_size: str) -> str | None:
    """Report when an explicit child count conflicts with listed child ages."""
    text = (family_size or "").lower()
    child_count_match = re.search(r"(\d+)\s*(?:children|child|kids?)\b", text)
    ages_match = re.search(r"\bages?\s*[:=]?\s*([\d\s,&and-]+)", text)
    if not child_count_match or not ages_match:
        return None

    child_count = int(child_count_match.group(1))
    ages = re.findall(r"\d+", ages_match.group(1))
    if not ages or child_count == len(ages):
        return None

    count_label = "child" if child_count == 1 else "children"
    age_label = "age" if len(ages) == 1 else "ages"
    return (
        f"You specified {child_count} {count_label} but listed {len(ages)} "
        f"{age_label} ({' and '.join(ages)}). Please correct the child count or ages."
    )


def has_explicit_flight_destination(destination: str) -> bool:
    """Require a city-country entry or explicit airport code for fare lookups."""
    destination = (destination or "").strip()
    return bool("," in destination or re.search(r"\([A-Za-z]{3}\)", destination))


def destination_from_flight_route(flight_route: str) -> str:
    """Extract the destination half of a generated flight route."""
    parts = re.split(r"\s*(?:→|->|\bto\b)\s*", flight_route or "", maxsplit=1, flags=re.IGNORECASE)
    if len(parts) != 2:
        return ""
    return parts[1].strip()


def normalize_extracted_budget(
    extracted_budget: dict,
    num_adults: int,
    num_children: int,
    num_days: int,
    hotel_nights: int | None = None,
) -> dict:
    """Coerce exported budget fields to a usable, internally consistent shape."""
    numeric_fields = (
        "flight_pp",
        "hotel_pn",
        "food_ppd",
        "activities",
        "transport",
        "misc",
    )
    normalized = dict(extracted_budget)

    for field in numeric_fields:
        try:
            value = float(normalized.get(field, 0.0))
            normalized[field] = round(max(0.0, value), 2)
        except (TypeError, ValueError, OverflowError):
            normalized[field] = 0.0

    normalized["num_adults"] = max(0, int(num_adults))
    normalized["num_children"] = max(0, int(num_children))
    normalized["num_days"] = max(1, int(num_days))
    normalized["hotel_nights"] = max(1, int(hotel_nights if hotel_nights is not None else num_days - 1))
    normalized["contingency_pct"] = PLANNER_CONTINGENCY_PCT

    normalized["airline_name"] = str(normalized.get("airline_name") or "").strip()
    normalized["flight_route"] = str(normalized.get("flight_route") or "").strip()
    if not isinstance(normalized.get("budget_consistency_warnings"), list):
        normalized["budget_consistency_warnings"] = []
    attraction_costs = normalized.get("attraction_costs")
    if isinstance(attraction_costs, list) and attraction_costs:
        normalized_costs = []
        for item in attraction_costs:
            try:
                if not isinstance(item, dict) or not item.get("name") or "total_cost" not in item:
                    raise ValueError("Attraction entry must include a name and total_cost.")
                name = str(item["name"]).strip()
                amount = float(item["total_cost"])
                if not name or not math.isfinite(amount) or amount < 0:
                    raise ValueError("Attraction entry has an invalid name or total_cost.")
                normalized_costs.append({
                    "name": name,
                    "description": str(item.get("description") or "").strip(),
                    "opening_note": str(item.get("opening_note") or "Opening hours not verified; confirm before visiting."),
                    "total_cost": round(amount, 2),
                })
            except (TypeError, ValueError, OverflowError):
                normalized_costs = []
                break
        normalized["attraction_costs"] = normalized_costs
        if normalized_costs:
            attraction_total = round(sum(item["total_cost"] for item in normalized_costs), 2)
            normalized["activities"] = attraction_total
            normalized["attraction_costs"] = normalized_costs
            if len(normalized_costs) != 10:
                normalized.setdefault("budget_consistency_warnings", []).append(
                    f"Expected costs for 10 attractions, received {len(normalized_costs)}."
                )
        else:
            normalized.setdefault("budget_consistency_warnings", []).append(
                "Attraction costs could not be reconciled because the exported cost list is invalid."
            )
    else:
        normalized.setdefault("budget_consistency_warnings", []).append(
            "Attraction costs were not itemized; the activity total could not be reconciled."
        )
    return normalized


def validate_and_recompute_budget(
    extracted_budget: dict,
    num_adults: int,
    num_children: int,
    trip_num_days: int,
    hotel_nights: int,
    currency_symbol: str,
    live_fare_pp: float | None = None,
) -> tuple[dict, dict]:
    """Normalize and recompute exported budget fields with the authoritative local engine."""
    normalized = normalize_extracted_budget(
        extracted_budget,
        num_adults,
        num_children,
        trip_num_days,
        hotel_nights,
    )
    if live_fare_pp is not None:
        live_fare_pp = round(max(0.0, float(live_fare_pp)), 2)
        if normalized["flight_pp"] != live_fare_pp:
            normalized.setdefault("budget_consistency_warnings", []).append(
                "The exported flight fare was replaced by the programmatically verified live fare."
            )
        normalized["flight_pp"] = live_fare_pp

    calculated = calculate_trip_budget(
        num_adults=normalized["num_adults"],
        num_children=normalized["num_children"],
        num_days=normalized["num_days"],
        hotel_nights=normalized["hotel_nights"],
        flight_pp=normalized["flight_pp"],
        hotel_pn=normalized["hotel_pn"],
        food_ppd=normalized["food_ppd"],
        activities=normalized["activities"],
        transport=normalized["transport"],
        misc=normalized["misc"],
        contingency_pct=normalized["contingency_pct"],
        currency_symbol=currency_symbol,
    )
    normalized["programmatic_budget"] = calculated
    normalized["budget_verified"] = True
    normalized["grand_total"] = calculated["grand_total"]
    normalized["per_person"] = calculated["per_person"]
    normalized["subtotal"] = calculated["subtotal"]
    normalized["contingency_amt"] = calculated["contingency_amt"]
    normalized.setdefault("budget_consistency_warnings", [])
    return normalized, calculated


def render_authoritative_budget(budget: dict, attraction_costs: list[dict], currency: str) -> str:
    """Render a budget section using only programmatically calculated totals."""
    symbol = budget["currency_symbol"]
    lines = [
        f"## Programmatically Recalculated Budget ({currency})",
        "",
        f"- **Flights:** {symbol}{budget['flights_total']:,.2f} "
        f"({symbol}{budget['flight_pp']:,.2f} × {budget['total_travelers']} travelers)",
        f"- **Accommodation:** {symbol}{budget['hotel_total']:,.2f} "
        f"({symbol}{budget['hotel_pn']:,.2f} per night × {budget['hotel_nights']} nights)",
        f"- **Food:** {symbol}{budget['food_total']:,.2f} "
        f"({symbol}{budget['food_ppd']:,.2f} per person/day × {budget['total_travelers']} travelers "
        f"× {budget['num_days']} days)",
    ]
    if attraction_costs:
        lines.extend(["- **Attractions:**", *[
            f"  - {item['name']}: {symbol}{item['total_cost']:,.2f}"
            for item in attraction_costs
        ]])
    lines.extend([
        f"- **Activities total:** {symbol}{budget['activities']:,.2f}",
        f"- **Local transport:** {symbol}{budget['transport']:,.2f}",
        f"- **Miscellaneous:** {symbol}{budget['misc']:,.2f}",
        f"- **Subtotal:** {symbol}{budget['subtotal']:,.2f}",
        f"- **Contingency ({budget['contingency_pct']:g}%):** {symbol}{budget['contingency_amt']:,.2f}",
        f"### Final estimated budget: **{symbol}{budget['grand_total']:,.2f}**",
        f"- **Per person:** {symbol}{budget['per_person']:,.2f}",
    ])
    return "\n".join(lines)


def render_authoritative_attractions(attraction_costs: list[dict], currency_symbol: str) -> str:
    """Render the attraction list from the same structured costs used in the budget."""
    heading = (
        "## Top 10 Must-Visit Attractions"
        if len(attraction_costs) == 10
        else f"## Must-Visit Attractions ({len(attraction_costs)} of 10 found)"
    )
    lines = [heading, ""]
    for index, item in enumerate(attraction_costs, start=1):
        lines.append(f"{index}. **{item['name']}**")
        if item["description"]:
            lines.append(f"   - {item['description']}")
        lines.append(f"   - **Cost for the travel party:** {currency_symbol}{item['total_cost']:,.2f}")
        lines.append(f"   - **Opening hours:** {item['opening_note']}")
    return "\n".join(lines)


def replace_attractions_section(text: str, replacement: str) -> str:
    """Replace the model-written attraction list with reconciled structured entries."""
    heading = re.compile(
        r"(?ims)^#{1,6}\s+[^\n]*(?:top\s*)?(?:10\s*)?must-visit attractions[^\n]*\n.*?(?=^#{1,6}\s|\Z)"
    )
    if heading.search(text):
        return heading.sub(replacement + "\n\n", text, count=1).strip()
    return text


def replace_budget_section(text: str, replacement: str) -> str:
    """Replace a generated budget section, or insert one before money-saving tips."""
    budget_heading = re.compile(
        r"(?ims)^#{1,6}\s+[^\n]*budget breakdown[^\n]*\n.*?(?=^#{1,6}\s|\Z)"
    )
    if budget_heading.search(text):
        return budget_heading.sub(replacement + "\n\n", text, count=1).strip()
    tips_heading = re.search(r"(?im)^#{1,6}\s+money saving tips\b", text)
    if tips_heading:
        return (text[:tips_heading.start()].rstrip() + "\n\n" + replacement + "\n\n" + text[tips_heading.start():]).strip()
    return (text.rstrip() + "\n\n" + replacement).strip()


def replace_final_total_section(text: str, budget: dict) -> str:
    """Keep a separately rendered final-total section consistent with calculated totals."""
    heading = re.compile(
        r"(?ims)^#{1,6}\s+[^\n]*(?:final total estimated cost|final estimated budget)[^\n]*\n.*?(?=^#{1,6}\s|\Z)"
    )
    replacement = (
        "## Final Total Estimated Cost\n\n"
        f"### **Final Estimated Budget: {budget['currency_symbol']}{budget['grand_total']:,.2f}**"
    )
    if heading.search(text):
        return heading.sub(replacement + "\n\n", text, count=1).strip()
    return text


def extract_exported_budget(text: str) -> tuple[dict | None, str]:
    """Extract the strict JSON export and remove it from rendered Markdown."""
    match = re.search(r'```json\s*(\{.*?\})\s*```', text or "", re.DOTALL)
    if not match:
        return None, text or ""
    try:
        payload = json.loads(match.group(1))
    except (json.JSONDecodeError, TypeError):
        return None, text or ""
    if not isinstance(payload, dict):
        return None, text or ""
    cleaned = (text or "").replace(match.group(0), "").strip()
    return payload, cleaned


def complete_missing_attraction_costs(
    llm,
    exported_budget: dict,
    destination: str,
    dates: str,
    currency: str,
    num_adults: int,
    num_children: int,
    cache_dir: Path | None = None,
) -> dict:
    """Reuse or make one targeted request for missing, distinct attraction costs."""
    budget = dict(exported_budget)
    raw_costs = budget.get("attraction_costs")
    if not isinstance(raw_costs, list):
        raw_costs = []

    def normalize_entries(entries: list, excluded_names: set[str]) -> list[dict] | None:
        normalized = []
        seen_names = set(excluded_names)
        try:
            for item in entries:
                if not isinstance(item, dict) or not item.get("name") or "total_cost" not in item:
                    return None
                name = str(item["name"]).strip()
                name_key = " ".join(name.casefold().split())
                amount = float(item["total_cost"])
                if not name or name_key in seen_names or not math.isfinite(amount) or amount < 0:
                    return None
                seen_names.add(name_key)
                normalized.append({
                    "name": name,
                    "description": str(item.get("description") or "").strip(),
                    "opening_note": str(
                        item.get("opening_note")
                        or "Opening hours not verified; confirm before visiting."
                    ),
                    "total_cost": round(amount, 2),
                })
        except (TypeError, ValueError, OverflowError):
            return None
        return normalized

    existing = normalize_entries(raw_costs, set())
    warnings = budget.get("budget_consistency_warnings")
    if not isinstance(warnings, list):
        warnings = []
    if existing is None:
        warnings.append("Attraction completion was skipped because existing entries are invalid or duplicated.")
        budget["budget_consistency_warnings"] = warnings
        return budget
    if len(existing) >= 10:
        return budget

    existing_names = {" ".join(item["name"].casefold().split()) for item in existing}
    cache_identity = {
        "destination": " ".join((destination or "").casefold().split()),
        "dates": " ".join((dates or "").casefold().split()),
        "currency": " ".join((currency or "").casefold().split()),
        "num_adults": max(0, int(num_adults)),
        "num_children": max(0, int(num_children)),
    }
    cached_additions = []
    cache_file = None
    if cache_dir is not None:
        identity = json.dumps(cache_identity, sort_keys=True, ensure_ascii=False)
        cache_key = hashlib.sha256(identity.encode("utf-8")).hexdigest()
        cache_file = cache_dir / f"attraction-completion-v1-{cache_key}.json"
        try:
            ttl_hours = float(os.getenv("VACATION_CACHE_TTL_HOURS", "24"))
            if cache_file.exists() and cache_file_is_fresh(cache_file, ttl_hours):
                with open(cache_file, "r", encoding="utf-8") as fh:
                    cached_data = json.load(fh)
                if not isinstance(cached_data, dict) or cached_data.get("identity") != cache_identity:
                    raise ValueError("The cached trip context did not match.")
                cached_additions = normalize_entries(
                    cached_data.get("attraction_costs", []),
                    existing_names,
                )
                if cached_additions is None:
                    raise ValueError("The cached attraction entries were invalid.")
        except (OSError, ValueError, TypeError, AttributeError) as exc:
            warnings.append(f"Saved attraction completion data could not be reused: {exc}")
            cached_additions = []

    missing_count = 10 - len(existing)
    if len(cached_additions) >= missing_count:
        budget["attraction_costs"] = existing + cached_additions[:missing_count]
        if warnings:
            budget["budget_consistency_warnings"] = warnings
        return budget

    names_to_avoid = existing + cached_additions
    needed_from_llm = missing_count - len(cached_additions)
    traveler_count = max(1, int(num_adults) + int(num_children))
    prompt = (
        "Complete a travel plan's itemized attraction-cost list. Return only a JSON array, "
        f"with exactly {needed_from_llm} new, distinct attraction objects.\n"
        f"Destination: {destination}\n"
        f"Travel dates: {dates}\n"
        f"Travel party: {traveler_count} people "
        f"({max(0, int(num_adults))} adults, {max(0, int(num_children))} children)\n"
        f"Currency: {currency}\n"
        f"Do not repeat these existing attractions: "
        f"{json.dumps([item['name'] for item in names_to_avoid], ensure_ascii=False)}\n"
        "Each object must have exactly these fields: name, description, opening_note, total_cost. "
        "The total_cost must be a non-negative numeric estimate for the entire travel party in the "
        "specified currency. Do not invent verified opening hours; mark them unverified unless "
        "confirmed for these dates. Do not return or revise any existing attraction."
    )
    try:
        response = retry_llm_invoke(llm, prompt, "Attraction list completion").content
        if not isinstance(response, str):
            raise ValueError("The completion response was not text.")
        fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", response.strip(), re.DOTALL)
        additions = json.loads(fenced.group(1) if fenced else response.strip())
        if not isinstance(additions, list) or len(additions) != needed_from_llm:
            raise ValueError(f"Expected {needed_from_llm} new attraction entries.")
        normalized_additions = normalize_entries(
            additions,
            {" ".join(item["name"].casefold().split()) for item in names_to_avoid},
        )
        if normalized_additions is None:
            raise ValueError("A new attraction had a duplicate name or invalid cost.")

        all_additions = cached_additions + normalized_additions
        budget["attraction_costs"] = existing + all_additions
        if cache_file is not None:
            try:
                with open(cache_file, "w", encoding="utf-8") as fh:
                    json.dump(
                        {"identity": cache_identity, "attraction_costs": all_additions},
                        fh,
                        ensure_ascii=False,
                        indent=2,
                    )
            except (OSError, TypeError, ValueError) as exc:
                warnings.append(f"Completed attraction data could not be cached: {exc}")
    except (RuntimeError, ValueError, TypeError, OverflowError) as exc:
        budget["attraction_costs"] = existing + cached_additions
        warnings.append(
            f"Attraction completion failed; only {len(existing) + len(cached_additions)} of 10 "
            f"attraction costs are available. {exc}"
        )

    if warnings:
        budget["budget_consistency_warnings"] = warnings
    return budget


def cache_file_is_fresh(cache_file: Path, ttl_hours: float) -> bool:
    """Return whether a cache file is within the configured TTL."""
    if ttl_hours < 0:
        return False
    try:
        age_hours = (datetime.now().timestamp() - cache_file.stat().st_mtime) / 3600
        return age_hours <= ttl_hours
    except (FileNotFoundError, OSError):
        return False


# ---------------------------------------------------------------------------
# CrewAI BaseTool Wrappers
# ---------------------------------------------------------------------------

class TripCostInput(BaseModel):
    """Input parameters for calculating itemized trip budget."""
    num_days: int = Field(..., description="Duration of the trip in days")
    flight_pp: float = Field(default=0.0, description="Round-trip flight fare per person in local currency")
    hotel_pn: float = Field(default=0.0, description="Total room cost per night for all rooms in local currency")
    food_ppd: float = Field(default=0.0, description="Average daily food spend per person in local currency")
    hotel_nights: int = Field(default=1, description="Number of hotel nights; normally trip days minus 1")
    num_adults: int = Field(default=2, description="Number of adult travelers")
    num_children: int = Field(default=0, description="Number of child travelers")
    activities: float = Field(default=0.0, description="Total cost for all tickets, tours, and activities")
    transport: float = Field(default=0.0, description="Total local transport cost (taxi, train, transit) for entire trip")
    misc: float = Field(default=0.0, description="Optional extra or shopping budget")
    contingency_pct: float = Field(
        default=PLANNER_CONTINGENCY_PCT,
        description="Planner contingency buffer percentage (fixed at 12%)",
    )
    currency_symbol: str = Field(default="₹", description="Currency symbol (e.g. $, €, ¥, ₹)")
    flights: float = Field(default=0.0, description="Deprecated. Alias for flight_pp. Do not use.")
    flight_route: str = Field(default="", description="Deprecated. Do not use.")
    accommodation: float = Field(default=0.0, description="Deprecated. Alias for hotel_pn. Do not use.")
    lodging: float = Field(default=0.0, description="Deprecated. Alias for hotel_pn. Do not use.")

    class Config:
        extra = "allow"


class TripCostCalculatorTool(BaseTool):
    """CrewAI-compatible tool for calculating precise itemized trip budgets using cost_calculator math engine."""
    name: str = "Trip Budget Calculator"
    description: str = (
        "Calculates exact itemized travel budgets including flights, lodging, dining, "
        "activities, local transit, subtotal, contingency, grand total, and per-person cost."
    )
    args_schema: Type[BaseModel] = TripCostInput

    def _run(
        self,
        num_days: int,
        flight_pp: float = 0.0,
        hotel_pn: float = 0.0,
        food_ppd: float = 0.0,
        hotel_nights: int = 1,
        num_adults: int = 2,
        num_children: int = 0,
        activities: float = 0.0,
        transport: float = 0.0,
        misc: float = 0.0,
        contingency_pct: float = 12.0,
        currency_symbol: str = "₹",
        flights: float = 0.0,
        flight_route: str = "",
        accommodation: float = 0.0,
        lodging: float = 0.0,
        **kwargs
    ) -> str:
        # Gracefully handle older model calls that pass flight totals into the wrong parameter name
        f_pp = flight_pp if flight_pp > 0 else flights
        h_pn = hotel_pn if hotel_pn > 0 else (accommodation if accommodation > 0 else lodging)
        res = calculate_trip_budget(
            num_adults=num_adults,
            num_children=num_children,
            num_days=num_days,
            flight_pp=f_pp,
            hotel_pn=h_pn,
            food_ppd=food_ppd,
            hotel_nights=hotel_nights,
            activities=activities,
            transport=transport,
            misc=misc,
            contingency_pct=contingency_pct,
            currency_symbol=currency_symbol
        )
        sym = res["currency_symbol"]
        return (
            f"=== Trip Budget Calculation Result ===\n"
            f"Travelers: {res['total_travelers']} ({res['num_adults']} adults, {res['num_children']} children)\n"
            f"Duration: {res['num_days']} days\n"
            f"Flights: {sym}{res['flights_total']:,.2f} ({sym}{f_pp:,.2f} x {res['total_travelers']} travelers)\n"
            f"Accommodation: {sym}{res['hotel_total']:,.2f} ({sym}{h_pn:,.2f} x {res['hotel_nights']} nights)\n"
            f"Food & Dining: {sym}{res['food_total']:,.2f} ({sym}{food_ppd:,.2f} x {res['total_travelers']}p x {res['num_days']}d)\n"
            f"Activities: {sym}{res['activities']:,.2f}\n"
            f"Transport: {sym}{res['transport']:,.2f}\n"
            f"Miscellaneous: {sym}{res['misc']:,.2f}\n"
            f"Subtotal: {sym}{res['subtotal']:,.2f}\n"
            f"Contingency ({res['contingency_pct']}%): {sym}{res['contingency_amt']:,.2f}\n"
            f"GRAND TOTAL: {sym}{res['grand_total']:,.2f}\n"
            f"Per Person: {sym}{res['per_person']:,.2f}"
        )


# Global mutable list that captures URLs fetched by Tavily during a planning run.
# Cleared before each run so sources are always fresh for the current plan.
_active_search_sources = []


# ---------------------------------------------------------------------------
# Custom Tavily Search Tool for CrewAI (with URL tracking)
# ---------------------------------------------------------------------------

class TavilySearchInput(BaseModel):
    """Input schema for the Tavily web search tool."""
    query: str = Field(..., description="The search query to look up on the web.")


class TrackedTavilySearchTool(BaseTool):
    """CrewAI-compatible Tavily search tool that records every URL into _active_search_sources."""
    name: str = "Web Search"
    description: str = (
        "Search the web for current travel information including flight prices, "
        "hotel rates, attraction tickets, transport options, and travel advisories. "
        "Use this tool to find real-time data for vacation planning."
    )
    args_schema: Type[BaseModel] = TavilySearchInput

    def _run(self, query: str) -> str:
        """Perform a Tavily search and capture source URLs before returning results."""
        try:
            from tavily import TavilyClient
            api_key = os.environ.get("TAVILY_API_KEY", "")
            if not api_key:
                return "No Tavily API key available. Using general knowledge only."

            client = TavilyClient(api_key=api_key)
            max_results = int(os.getenv("TAVILY_MAX_RESULTS", "3"))
            # If the query appears to be flight-related, prioritize MakeMyTrip results
            is_flight_query = False
            ql = query.lower()
            if any(x in ql for x in ("flight", "round trip", "round-trip", "fare", "airline", "cheap flight", "flight options")):
                is_flight_query = True

            # Run a site-specific search for MakeMyTrip first when flight queries are detected
            response = None
            if is_flight_query:
                try:
                    site_query = f"{query} site:makemytrip.com"
                    site_resp = retry_call(
                        lambda: client.search(
                            query=site_query,
                            max_results=min(2, max_results),
                            search_depth="basic",
                            include_answer=True,
                            include_raw_content=False,
                        ),
                        description="Tavily site-specific search",
                    )
                    # Prepend site-specific results into the returned results if available
                    response = site_resp
                except Exception:
                    response = None

            # Fallback to the general search (or supplement it)
            general_resp = retry_call(
                lambda: client.search(
                    query=query,
                    max_results=max_results,
                    search_depth="basic",
                    include_answer=True,
                    include_raw_content=False,
                ),
                description="Tavily general search",
            )
            # Merge site-specific results (if any) with general results, preferring site results
            if response and isinstance(response, dict):
                # Combine results with de-duplication by URL
                site_results = response.get("results", [])
                gen_results = general_resp.get("results", []) if isinstance(general_resp, dict) else []
                merged = []
                seen_urls = set()
                for r in site_results + gen_results:
                    url = r.get("url", "")
                    if url and url not in seen_urls:
                        merged.append(r)
                        seen_urls.add(url)
                # Build a combined response dict similar to Tavily's shape
                response = {"results": merged, "answer": (response.get("answer", "") or general_resp.get("answer", ""))}
            else:
                response = general_resp

            # Track URLs for source citation in the UI
            results = response.get("results", [])
            for r in results:
                url = r.get("url", "")
                title = r.get("title", "") or url
                if url and not any(s["url"] == url for s in _active_search_sources):
                    _active_search_sources.append({
                        "url": url,
                        "title": title,
                        "query": query
                    })

            # Format results for the agent
            output = ""
            answer = response.get("answer", "")
            if answer:
                output += f"Summary: {answer}\n\n"
            for r in results:
                output += f"Source: {r.get('title', '')} ({r.get('url', '')})\n"
                output += f"Content: {r.get('content', '')}\n\n"
            return output if output else "No results found."

        except Exception as e:
            return f"Search failed: {str(e)}. Falling back to general knowledge."


def create_web_search_tool(tavily_api_key):
    """Creates a tracked Tavily web search tool for CrewAI agents if an API key is provided.
    Returns None if no key is available so agents fall back to LLM knowledge."""
    if not tavily_api_key:
        return None
    try:
        os.environ["TAVILY_API_KEY"] = tavily_api_key
        return TrackedTavilySearchTool()
    except Exception as e:
        print(f"[Warning] Could not initialize Tavily search tool: {e}")
        return None


# ---------------------------------------------------------------------------
# Pre-flight Destination Validation (fast direct LLM call — no Crew needed)
# ---------------------------------------------------------------------------

def validate_destination_quick(vacation_goal, api_key):
    """Lightweight pre-flight validation using a single direct LLM call.
    Uses ChatOpenAI.invoke() for speed — spinning up a full CrewAI Crew for a
    single yes/no question would add ~5s of unnecessary overhead.

    Returns a tuple: (status, message)
    - status: 'VALID' | 'INVALID_COUNTRY' | 'NEEDS_CITY'
    - message: human-readable explanation to show the user"""
    os.environ["OPENAI_API_KEY"] = api_key
    model_name = os.getenv("PLANNER_MODEL", "gpt-4o-mini")
    temperature = float(os.getenv("PLANNER_TEMPERATURE", "0.0"))
    request_timeout = float(os.getenv("OPENAI_REQUEST_TIMEOUT_SECONDS", "60"))
    llm = ChatOpenAI(model=model_name, temperature=temperature, request_timeout=request_timeout)

    prompt = (
        "You are an expert geographer validator. Validate the vacation destination in this goal:\n"
        f"Goal: {vacation_goal}\n\n"
        "Return EXACTLY ONE of the following three response formats:\n\n"
        "VALID: [brief confirmation of the destination]\n"
        "INVALID_COUNTRY: [explain why the country or place name appears wrong, misspelled, or does not exist]\n"
        "NEEDS_CITY: [name of state/region only provided] — Please specify which city in [state/region] you would like to visit.\n\n"
        "Rules:\n"
        "- If a specific city, well-known resort area, island, or landmark is mentioned: return VALID\n"
        "- Popular tourist regions without a city (e.g. 'Tuscany', 'Bali', 'Goa', 'Patagonia', 'Scottish Highlands') are VALID\n"
        "- If only a country name is given without any city/area: return NEEDS_CITY\n"
        "- If only a state or province name is given (e.g. 'Rajasthan', 'California', 'Bavaria') without a city: return NEEDS_CITY\n"
        "- If the country name is misspelled, made-up, or clearly invalid: return INVALID_COUNTRY\n"
        "- If no destination can be identified at all in the goal: return NEEDS_CITY"
    )

    validation_attempts = max(1, int(os.getenv("DESTINATION_VALIDATION_ATTEMPTS", "2")))
    last_error = None
    for attempt in range(validation_attempts):
        try:
            response = retry_llm_invoke(llm, prompt, "Destination validation")
            result = str(getattr(response, "content", "")).strip()

            if result.startswith("VALID"):
                return ("VALID", result.replace("VALID:", "").strip())
            if result.startswith("INVALID_COUNTRY"):
                return ("INVALID_COUNTRY", result.replace("INVALID_COUNTRY:", "").strip())
            if result.startswith("NEEDS_CITY"):
                return ("NEEDS_CITY", result.replace("NEEDS_CITY:", "").strip())
            last_error = "The response did not match a supported validation status."
        except Exception as exc:
            last_error = str(exc)
    if last_error:
        return ("NEEDS_CITY", f"The destination could not be validated clearly: {last_error}")
    return ("NEEDS_CITY", "Please specify a city or destination.")


# ---------------------------------------------------------------------------
# Live flight fare lookup (web search + LLM extraction, no hardcoded price ranges)
# ---------------------------------------------------------------------------

def _google_flights_fare(origin_city, destination_city, dates, currency):
    """Read the cheapest round-trip fare for the exact dates from Google Flights (already in the target
    currency via curr=). Prefers non-stop; otherwise the fewest stops. Returns a fare dict or None."""
    import urllib.parse
    import urllib.request
    from html import unescape

    target_code = (re.match(r"\s*([A-Za-z]{3})", currency or "") or [None, ""])[1].upper()
    parts = [p.strip() for p in (dates or "").split(" to ")]
    if not (target_code and origin_city and destination_city and re.fullmatch(r"\d{4}-\d{2}-\d{2}", parts[0])):
        return None
    clean = lambda c: c.split(",")[0].split("(")[0].strip()
    ret = f" returning {parts[1]}" if len(parts) > 1 and parts[1] != parts[0] else ""
    q = f"Flights from {clean(origin_city)} to {clean(destination_city)} on {parts[0]} roundtrip{ret}"
    url = f"https://www.google.com/travel/flights?q={urllib.parse.quote(q)}&curr={target_code}&hl=en"
    try:
        google_timeout = float(os.getenv("GOOGLE_FLIGHTS_TIMEOUT_SECONDS", "20"))
        req = urllib.request.Request(url, headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124 Safari/537.36",
            "Accept-Language": "en-US,en;q=0.9",
            "Cookie": "CONSENT=YES+; SOCS=CAI",
        })
        with urllib.request.urlopen(req, timeout=google_timeout) as resp:
            html = unescape(resp.read().decode("utf-8", "ignore"))
    except Exception:
        return None

    options = {}
    for amount, kind, airline in re.findall(
        r"From ([\d,]+) [A-Za-z ]+? round trip total\. (Nonstop|\d+ stops?) flight with ([^.]+?)\.", html
    ):
        stops = 0 if kind == "Nonstop" else int(kind.split()[0])
        options[(stops, float(amount.replace(",", "")), airline.strip())] = True
    if not options:
        return None
    stops, price, airline = min(options)
    return {
        "airline": airline,
        "fare_pp": round(price, 2),
        "currency": currency,
        "exact_dates": True,
        "basis": f"Google Flights round-trip total for {dates}, "
                 f"{'non-stop' if stops == 0 else f'{stops} stop(s)'} (taxes included, 1 adult).",
    }


def lookup_flight_fare(llm, origin_city, destination_city, dates, currency, search_tool):
    """Return a round-trip economy fare per person in the destination currency.

    Google Flights (exact dates, non-stop preferred) is the primary source. If it can't be read, the web
    search + LLM extraction below is used as a fallback, where the LLM only extracts the quoted amount and
    currency; doubling a one-way fare and currency conversion (live exchange rate) are done in code.
    Returns {"airline", "fare_pp", "currency", "basis"} or None when no usable fare is found."""
    google_fare = _google_flights_fare(origin_city, destination_city, dates, currency)
    if google_fare:
        return google_fare
    if not (search_tool and origin_city and destination_city):
        return None
    try:
        query = (
            f"{origin_city} to {destination_city} non-stop direct round trip economy flight fare per person "
            f"price {dates}"
        )
        search_text = search_tool._run(query)
        if not search_text or search_text.startswith(("Search failed", "No Tavily", "No results")):
            return None

        prompt = (
            "Extract ONE quoted flight fare from the search results below. Do not use your own knowledge "
            "of prices and do not do any arithmetic or currency conversion.\n"
            f"Route: {origin_city} to {destination_city} (either direction is fine). Travel dates: {dates}.\n\n"
            "Rules:\n"
            "- Use only a TOTAL fare explicitly shown for this route in economy class. Ignore fees "
            "(cancellation/date change/baggage), 'Base Fare', 'Surcharges', and other routes.\n"
            "- Prefer NON-STOP (direct) flights: pick the lowest non-stop economy total if any is shown; "
            "only if no non-stop fare is stated, use the lowest fare with the fewest stops. "
            "Fares for other dates are acceptable.\n"
            "- trip_type is 'round-trip' ONLY if the source explicitly says round trip/return for that price; "
            "otherwise use 'one-way'.\n"
            "- currency_code is the ISO code of the currency the amount is quoted in (e.g. INR, EUR, USD).\n"
            "- If no usable fare is stated, return null for amount.\n\n"
            'Return ONLY JSON: {"airline": "<airline name or null>", "amount": <number or null>, '
            '"currency_code": "<ISO code>", "trip_type": "one-way" or "round-trip"}\n\n'
            f"SEARCH RESULTS:\n{search_text[:8000]}"
        )
        raw = retry_llm_invoke(llm, prompt, "Flight fare extraction").content
        found = re.search(r"\{.*\}", raw, re.DOTALL)
        data = json.loads(found.group(0)) if found else {}
        amount = data.get("amount")
        src_code = str(data.get("currency_code") or "").strip().upper()
        if not (isinstance(amount, (int, float)) and amount > 0 and re.fullmatch(r"[A-Z]{3}", src_code)):
            return None

        target_code = (re.match(r"\s*([A-Za-z]{3})", currency or "") or [None, ""])[1].upper()
        if not target_code:
            return None

        round_trip = data.get("trip_type") == "round-trip"
        fare = float(amount) if round_trip else float(amount) * 2
        rate = 1.0
        if src_code != target_code:
            rate = get_exchange_rate(src_code, target_code)
            if not rate:
                return None
        basis = (
            f"{src_code} {amount:,.0f} quoted {'round-trip' if round_trip else 'one-way (doubled for round-trip)'}"
            + (f", converted at 1 {src_code} = {rate:.4f} {target_code}" if src_code != target_code else "")
            + "."
        )
        return {
            "airline": data.get("airline") or None,
            "fare_pp": round(fare * rate, 2),
            "currency": currency,
            "exact_dates": False,
            "basis": basis,
        }
    except Exception:
        pass
    return None


def get_exchange_rate(from_code, to_code):
    """Fetch a live exchange rate (no API key needed). Returns None if unavailable."""
    try:
        import urllib.request
        timeout_seconds = float(os.getenv("EXCHANGE_RATE_TIMEOUT_SECONDS", "10"))
        def fetch_rate():
            with urllib.request.urlopen(
                f"https://open.er-api.com/v6/latest/{from_code}",
                timeout=timeout_seconds,
            ) as resp:
                return json.loads(resp.read().decode("utf-8"))
        payload = retry_call(fetch_rate, description="Exchange-rate lookup")
        rate = payload.get("rates", {}).get(to_code)
        return float(rate) if rate else None
    except Exception:
        return None


# Cost categories researched live. Each entry: (label, unit description, search phrase).
# Only unit definitions live here; every price comes from web search results.
_COST_CATEGORIES = {
    "hotel_pn": (
        "Accommodation", "per night for one standard double room (mid-range hotel)",
        "mid-range hotel price per night"
    ),
    "food_ppd": (
        "Food & dining", "per person per day for all meals at typical restaurants",
        "average daily food cost per person restaurant meals"
    ),
    "transport_ppd": (
        "Local transport", "per person per day for local public transport or taxis",
        "local public transport day pass taxi cost"
    ),
    "activity_pp": (
        "Attractions", "per person per typical major attraction ticket",
        "main tourist attractions ticket prices"
    ),
}


def lookup_cost_benchmark(llm, key, destination_city, dates, currency, search_tool):
    """Live-search one cost category at the destination and return it in the destination currency.

    The LLM only extracts the quoted amount and currency from search results; the conversion uses a
    live exchange rate in code. Returns {"label","unit","amount","basis"} or None."""
    if not (search_tool and destination_city and key in _COST_CATEGORIES):
        return None
    label, unit, phrase = _COST_CATEGORIES[key]
    try:
        search_text = search_tool._run(f"{destination_city} {phrase} {dates}")
        if not search_text or search_text.startswith(("Search failed", "No Tavily", "No results")):
            return None

        prompt = (
            f"Extract ONE typical {label.lower()} price for {destination_city} from the search results below. "
            "Do not use your own knowledge of prices and do not do any arithmetic or currency conversion.\n"
            f"Required unit: {unit}.\n\n"
            "Rules:\n"
            "- Use only an amount explicitly stated in the results in exactly this unit (or a range, in which "
            "case return its midpoint as quoted midpoint only if both ends are stated).\n"
            "- currency_code is the ISO code of the currency the amount is quoted in (e.g. USD, EUR, INR).\n"
            "- If no amount in this unit is stated, return null for amount.\n\n"
            'Return ONLY JSON: {"amount": <number or null>, "currency_code": "<ISO code>"}\n\n'
            f"SEARCH RESULTS:\n{search_text[:8000]}"
        )
        raw = retry_llm_invoke(llm, prompt, "Cost benchmark extraction").content
        found = re.search(r"\{.*\}", raw, re.DOTALL)
        data = json.loads(found.group(0)) if found else {}
        amount = data.get("amount")
        src_code = str(data.get("currency_code") or "").strip().upper()
        if not (isinstance(amount, (int, float)) and amount > 0 and re.fullmatch(r"[A-Z]{3}", src_code)):
            return None

        target_code = (re.match(r"\s*([A-Za-z]{3})", currency or "") or [None, ""])[1].upper()
        if not target_code:
            return None
        rate = 1.0
        if src_code != target_code:
            rate = get_exchange_rate(src_code, target_code)
            if not rate:
                return None
        basis = f"{src_code} {amount:,.2f} quoted" + (
            f", converted at 1 {src_code} = {rate:.4f} {target_code}" if src_code != target_code else ""
        )
        return {"label": label, "unit": unit, "amount": round(float(amount) * rate, 2), "basis": basis}
    except Exception:
        return None


def lookup_cost_benchmarks(llm, destination_city, dates, currency, search_tool):
    """Run all category lookups concurrently. Returns {key: benchmark} for the ones found."""
    if not (search_tool and destination_city):
        return {}
    from concurrent.futures import ThreadPoolExecutor
    keys = list(_COST_CATEGORIES)
    with ThreadPoolExecutor(max_workers=len(keys)) as pool:
        results = list(pool.map(
            lambda k: lookup_cost_benchmark(llm, k, destination_city, dates, currency, search_tool), keys
        ))
    return {k: r for k, r in zip(keys, results) if r}


def lookup_preflight_market_data(
    llm,
    origin_city,
    destination_city,
    dates,
    currency,
    search_tool,
):
    """Run independent flight and cost research concurrently."""
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=2) as pool:
        fare_future = pool.submit(
            lookup_flight_fare,
            llm,
            origin_city,
            destination_city,
            dates,
            currency,
            search_tool,
        )
        benchmarks_future = pool.submit(
            lookup_cost_benchmarks,
            llm,
            destination_city,
            dates,
            currency,
            search_tool,
        )
        return fare_future.result(), benchmarks_future.result()


# ---------------------------------------------------------------------------
# CrewAI Multi-Agent Vacation Planner
# ---------------------------------------------------------------------------

def run_vacation_planner(vacation_goal, dates, family_size, preferences, api_key, tavily_api_key="", origin_city="", destination_city=""):
    """Orchestrates the vacation planning pipeline using CrewAI multi-agent architecture.

    Architecture:
    - Pre-flight: Direct ChatOpenAI calls for input enhancement & currency detection (fast)
    - Main Crew: 4 specialized agents with 4 tasks (including async parallel execution)

    Args:
        origin_city: Departure city/airport for flight route pricing.
        destination_city: Target destination city for the vacation.
    """
    # Build explicit flight route string for agent prompts
    flight_route = ""
    if origin_city and destination_city:
        flight_route = f"{origin_city} → {destination_city}"
    elif origin_city:
        flight_route = f"departing from {origin_city}"
    elif destination_city:
        flight_route = f"flying to {destination_city}"
    global _active_search_sources
    _active_search_sources = []  # Reset source collector for this run

    # -----------------------------
    # Simple on-disk cache to speed up repeated runs
    # Cache key is derived from user-visible inputs (not API keys)
    cache_dir = Path.cwd() / ".vacation_cache"
    try:
        cache_dir.mkdir(exist_ok=True)
    except Exception:
        cache_dir = None

    cache_key = None
    cache_file = None
    if cache_dir:
        m = hashlib.sha256()
        m.update(b"vacation-planner-cache-v5")
        m.update(str(vacation_goal).encode("utf-8"))
        m.update(str(dates).encode("utf-8"))
        m.update(str(family_size).encode("utf-8"))
        m.update(str(preferences).encode("utf-8"))
        m.update(str(origin_city).encode("utf-8"))
        m.update(str(destination_city).encode("utf-8"))
        m.update(str(os.getenv("PLANNER_MODEL", "gpt-4o-mini")).encode("utf-8"))
        m.update(str(os.getenv("PLANNER_TEMPERATURE", "0.0")).encode("utf-8"))
        m.update(str(os.getenv("PLANNER_MAX_ITER", "15")).encode("utf-8"))
        m.update(str(os.getenv("PLANNER_MAX_EXEC_TIME", "300")).encode("utf-8"))
        # include whether Tavily is available as it affects results
        m.update(b"tavily" if tavily_api_key else b"notavily")
        cache_key = m.hexdigest()
        cache_file = cache_dir / f"{cache_key}.json"
        if cache_file.exists():
            try:
                cache_ttl_hours = float(os.getenv("VACATION_CACHE_TTL_HOURS", "24"))
                if not cache_file_is_fresh(cache_file, cache_ttl_hours):
                    cache_file.unlink(missing_ok=True)
                    cache_file = None
                    cache_key = None
                else:
                    with open(cache_file, "r", encoding="utf-8") as fh:
                        cached = json.load(fh)
                    # Return cached result immediately to save time
                    return cached
            except Exception:
                pass

    os.environ["OPENAI_API_KEY"] = api_key
    model_name = os.getenv("PLANNER_MODEL", "gpt-4o-mini")
    temperature = float(os.getenv("PLANNER_TEMPERATURE", "0.0"))
    # Tunable agent execution parameters to trade speed vs quality
    # NOTE: now that tools are correctly recognized by crewai (see BaseTool import fix),
    # agents actually invoke them (searches, calculations) and need more than 1-2 steps to finish.
    default_max_iter = int(os.getenv("PLANNER_MAX_ITER", "15"))
    default_max_exec_time = int(os.getenv("PLANNER_MAX_EXEC_TIME", "300"))

    # Direct LLM for fast pre-flight calls (no Crew overhead)
    request_timeout = float(os.getenv("OPENAI_REQUEST_TIMEOUT_SECONDS", "60"))
    llm_direct = ChatOpenAI(model=model_name, temperature=temperature, request_timeout=request_timeout)
    crew_llm = LLM(
        model=f"openai/{model_name}",
        temperature=temperature,
        timeout=request_timeout,
    )

    # Initialize Tavily web search tool (optional — agents fall back to LLM knowledge if not provided)
    web_search_tool = create_web_search_tool(tavily_api_key)

    # Streamlit status indicator: use a simple placeholder container (no chevron/expander)
    progress_placeholder = st.empty()
    progress_container = progress_placeholder.container()

    with progress_container:
        # ==================================================================
        # PRE-FLIGHT PHASE — Direct LLM calls for speed
        # ==================================================================
        st.write("🕵️ Checking live prices and preparing your plan. This can take a few minutes.")
        st.write("🔮 **Step 1/3**: Enhancing inputs & detecting destination local currency...")

        # --- Combined Single Pre-flight Call (Input Enhancement & Currency Detection) ---
        enhanced_goal = vacation_goal
        detected_currency = "Unknown (Unknown)"
        try:
            prompt_preflight = (
                "You are a Travel Pre-flight Specialist. Process inputs and detect destination currency.\n"
                f"Goal: {vacation_goal}\n"
                f"Dates: {dates}\n"
                f"Travelers: {family_size}\n"
                f"Preferences: {preferences}\n\n"
                "Return EXACTLY in this format:\n"
                "ENHANCED_GOAL: [enhanced concise goal description]\n"
                "CURRENCY: [Currency Code] ([Symbol])\n\n"
                "Examples for Currency:\n"
                "- Tokyo, Japan -> CURRENCY: JPY (¥)\n"
                "- Paris, France -> CURRENCY: EUR (€)\n"
                "- New York / Disney USA -> CURRENCY: USD ($)\n"
                "- India -> CURRENCY: INR (₹)"
            )
            response = retry_llm_invoke(llm_direct, prompt_preflight, "Pre-flight setup")
            res_text = response.content.strip()

            for line in res_text.split('\n'):
                if line.startswith("ENHANCED_GOAL:"):
                    enhanced_goal = line.replace("ENHANCED_GOAL:", "").strip()
                elif line.startswith("CURRENCY:"):
                    detected_currency = line.replace("CURRENCY:", "").strip()
        except Exception as e:
            st.error(f"Pre-flight setup failed: {e}")

        # Keep traveler composition and dates strictly preserved from user inputs
        enhanced_family = family_size
        enhanced_dates = validate_and_adjust_dates(dates)
        currency_symbol = get_currency_symbol(detected_currency)

        # Compute ONE authoritative trip-day count from the actual date range so every agent
        # (research/itinerary/financial/coordination) uses the same number instead of each
        # independently inferring it — this is what previously caused the Financial Coordinator to
        # use a different day count (e.g. from wording like "7-day trip") than the exported JSON.
        trip_num_days = 7
        try:
            if " to " in enhanced_dates:
                start_str, end_str = enhanced_dates.split(" to ")
                start_dt = datetime.strptime(start_str.strip(), "%Y-%m-%d")
                end_dt = datetime.strptime(end_str.strip(), "%Y-%m-%d")
                trip_num_days = max(1, (end_dt - start_dt).days + 1)
            else:
                trip_num_days = 1
        except Exception:
            pass
        hotel_nights = max(1, trip_num_days - 1)
        try:
            trip_start = datetime.strptime(enhanced_dates.split(" to ")[0], "%Y-%m-%d").date()
            days_until_trip = (trip_start - datetime.now().date()).days
        except ValueError:
            days_until_trip = None
        trip_duration_line = (
            f"TRIP DURATION: exactly {trip_num_days} days. Use this EXACT number for every "
            f"itinerary and food-day calculation. HOTEL NIGHTS: exactly {hotel_nights} nights "
            "(check-in through the night before departure). Do NOT use hotel nights as itinerary "
            "day count or recount the duration from wording elsewhere.\n"
        )
        if days_until_trip is not None and days_until_trip <= 90:
            booking_guidance = (
                f"The trip begins in {max(0, days_until_trip)} days. Do not recommend booking flights "
                "months in advance; give actions the traveler can take now and note that prices and "
                "availability can change.\n"
            )
        else:
            booking_guidance = (
                "Give date-appropriate booking advice. Do not promise specific savings without a source.\n"
            )
        travel_readiness_line = (
            f"Travel dates: {enhanced_dates}. Check official opening hours for those exact dates, including "
            "public holidays. Exclude seasonal attractions unless an official source confirms they operate "
            "during the trip. If hours cannot be confirmed, mark them unverified and provide a year-round "
            "alternative. Do not infer travelers' passport nationality from their departure city. State that "
            "each traveler must verify visa and entry requirements for their passport; flag this as urgent when "
            f"the trip begins within 30 days ({days_until_trip if days_until_trip is not None else 'unknown'} days).\n"
        )

        # Look up a live round-trip fare in the destination currency so agents don't guess it
        live_fare = None
        cost_benchmarks = {}
        if has_explicit_flight_destination(destination_city):
            live_fare, cost_benchmarks = lookup_preflight_market_data(
                llm_direct,
                origin_city,
                destination_city,
                enhanced_dates,
                detected_currency,
                web_search_tool,
            )
        else:
            cost_benchmarks = lookup_cost_benchmarks(
                llm_direct,
                destination_city,
                enhanced_dates,
                detected_currency,
                web_search_tool,
            )
        flight_fare_line = ""
        if live_fare:
            airline_hint = f" on {live_fare['airline']}" if live_fare["airline"] else ""
            fare_label = (
                "EXACT-DATE LIVE FLIGHT SEARCH RESULT"
                if live_fare.get("exact_dates")
                else "LIVE FLIGHT FARE ESTIMATE (dates may differ)"
            )
            flight_fare_line = (
                f"{fare_label}: {currency_symbol}{live_fare['fare_pp']:,.2f} "
                f"({detected_currency}) per person, round-trip economy{airline_hint}. "
                f"Basis: {live_fare['basis']} "
                "Use this per-person fare for estimates only when the search result matches the exact origin, "
                "destination city/airport, and dates. Otherwise label it unverified. Use it for the flight "
                "section and "
                "flight_pp in the JSON export. Express EVERY amount in "
                f"{detected_currency}; never copy amounts in any other currency (such as INR) from search results.\n"
            )

        if cost_benchmarks:
            flight_fare_line += (
                "LIVE PRICE BENCHMARKS (from web search, already in "
                f"{detected_currency}). Base your estimates on these figures and scale them to the "
                "travel party (rooms needed, number of travelers, trip days); only deviate when the research "
                "findings show a clearly better-sourced figure, and say so:\n"
                + "".join(
                    f"- {b['label']}: {currency_symbol}{b['amount']:,.2f} {b['unit']} ({b['basis']})\n"
                    for b in cost_benchmarks.values()
                )
            )

        # ==================================================================
        # MAIN CREW PHASE — CrewAI Multi-Agent Architecture
        # ==================================================================
        st.write("🗺️ **Step 2/3**: CrewAI agents researching options (accommodations, transit, attractions)...")

        # --- Define CrewAI Tools & Agents ---

        trip_budget_calculator = TripCostCalculatorTool()
        search_tools = [web_search_tool] if web_search_tool else []
        financial_tools = search_tools + [trip_budget_calculator]

        flight_research_instruction = (
            f"- Flights: use the live search result above as a fare estimate for {flight_route}. "
            "Call it exact-date only when the source confirms those exact dates and airports; do not invent alternatives.\n"
            if live_fare
            else f"- Flights: find one round-trip economy fare for the exact route {flight_route} and dates using web search. "
            "Do not repeat searches for the same route and dates.\n"
            if has_explicit_flight_destination(destination_city)
            else (
                "- Flights: the destination field contains no specific city or airport, so do not claim a fare, "
                "airline, or nonstop route for it. If the traveler explicitly named a single arrival city in "
                "the vacation goal, use that city for a clearly labeled search link; otherwise mark the flight "
                "estimate unverified and request a city/airport.\n"
            )
        )

        research_agent = Agent(
            role="Travel & Attractions Research Specialist",
            goal=(
                f"Research comprehensive travel options for: {enhanced_goal}. "
                f"FLIGHT ROUTE: {flight_route} (round-trip). "
                f"Find flight details, accommodations, transport, and 10 must-visit attractions "
                f"with pricing in local currency ({detected_currency}). "
                f"Tailor all recommendations for the travel party: {enhanced_family}."
            ),
            backstory=(
                "You are a seasoned travel researcher with deep expertise in global destinations. "
                "You specialize in finding diverse accommodation options, "
                "and hidden-gem attractions. You always research flights for the EXACT route specified, "
                "naming specific airlines that operate on that route. "
                "You always consider the composition of the travel party "
                "when making recommendations — solo travelers get different suggestions than families with kids."
            ),
            tools=search_tools,
            llm=crew_llm,
            verbose=False,
            allow_delegation=False,
            max_iter=default_max_iter,
            max_execution_time=default_max_exec_time,
        )

        itinerary_agent = Agent(
            role="Itinerary & Logistics Planner",
            goal=(
                f"Build a detailed day-by-day itinerary for: {enhanced_goal}. "
                f"Dates: {enhanced_dates}. Travel party: {enhanced_family}. "
                "Include morning/afternoon/evening activities, travel times, and rest buffers."
            ),
            backstory=(
                "You are an expert travel logistics planner who creates realistic, well-paced daily schedules. "
                "You understand that families with children need slower pacing and rest breaks, while adult-only "
                "travelers can handle more packed itineraries. You always factor in travel time between locations."
            ),
            llm=crew_llm,
            verbose=False,
            allow_delegation=False,
            max_iter=default_max_iter,
            max_execution_time=default_max_exec_time,
        )

        financial_agent = Agent(
            role="Financial Coordinator & Budget Analyst",
            goal=(
                f"Create a realistic, itemized budget for: {enhanced_goal}. "
                f"All amounts must be in local currency ({detected_currency}). "
                f"Calculate costs for the full travel party: {enhanced_family}."
            ),
            backstory=(
                "You are a meticulous financial analyst specializing in travel budgets. "
                "You calculate costs based on real-world pricing, factoring in seasonality, "
                "party size (including whether children need separate tickets/seats), and destination cost of living. "
                "Use the Trip Budget Calculator tool once to perform the itemized budget calculation."
            ),
            tools=financial_tools,
            llm=crew_llm,
            verbose=False,
            allow_delegation=False,
            max_iter=default_max_iter,
            max_execution_time=default_max_exec_time,
        )

        coordination_agent = Agent(
            role="Trip Coordination Director",
            goal=(
                f"Compile all research, itinerary, and budget data into a polished final travel plan. "
                f"Ensure all amounts use local currency ({detected_currency}) with symbol ({currency_symbol}). "
                f"The plan must be tailored for: {enhanced_family}."
            ),
            backstory=(
                "You are a senior travel coordinator who synthesizes complex travel data into clear, "
                "actionable travel plans. You preserve the Financial Coordinator's totals and ensure consistency across sections, "
                "and format the final deliverable for easy sharing with travelers."
            ),
            tools=[],
            llm=crew_llm,
            verbose=False,
            allow_delegation=False,
            max_iter=default_max_iter,
            max_execution_time=default_max_exec_time,
        )

        # --- Define CrewAI Tasks ---
        # Flights/transport and accommodation/attractions are independent — running them as two
        # separate async subagent tasks lets them execute concurrently instead of one long serial task.

        research_task = Task(
            description=(
                f"Research travel options and top attractions for:\n"
                f"Goal: {enhanced_goal}\n"
                f"FLIGHT ROUTE: {flight_route} (round-trip)\n"
                f"Dates: {enhanced_dates}\n"
                f"{trip_duration_line}"
                f"{flight_fare_line}"
                f"Travel party: {enhanced_family}\n"
                f"{travel_readiness_line}"
                f"Preferences: {preferences}\n\n"
                "DYNAMIC PRICING INSTRUCTIONS:\n"
                "1. Analyze travel dates for seasonality impact on pricing\n"
                "2. Provide CURRENT estimated costs (not generic/historical prices)\n"
                "3. Note whether travel dates fall during peak season\n"
                "4. Do not repeat searches for facts already present in the live data below\n\n"
                "Provide DIVERSE and SPECIFIC recommendations:\n"
                f"{flight_research_instruction}"
                f"  * Use the exact city/airport from {flight_route}, or the single arrival city explicitly named "
                "in the vacation goal when the destination field gives only a country. Only claim a specific "
                "airline, nonstop service, or live fare when a source confirms the exact route and dates; "
                "otherwise label it unverified and provide a city-specific search link.\n"
                "- 2-3 accommodation types with SPECIFIC, UNIQUE hotels/properties:\n"
                "  * Avoid generic chain hotels when possible\n"
                "  * Provide options suitable for the composition of the party\n"
                f"  * Estimate per-night rates in LOCAL CURRENCY ({detected_currency}) for dates specified\n"
                "- Local transport options with pricing:\n"
                "  * Rail passes, car rental, ride-sharing and public transit costs\n"
                "- 10 must-visit attractions:\n"
                "  * Attraction name, location, visit duration, cost per person in LOCAL CURRENCY\n"
                "  * Check official opening dates/hours for these exact dates, including public holidays. "
                "Exclude seasonal attractions that are closed; if hours cannot be confirmed, label them "
                "unverified and include a year-round alternative.\n"
                f"  * IMPORTANT: If {enhanced_family} has NO children/kids, do NOT recommend child-centric attractions\n"
                "  * Booking requirements and money-saving tips\n\n"
                f"Use the LOCAL CURRENCY ({detected_currency}) for all pricing.\n"
                "If any option requires online bookings, flag it with 'ACTION REQUIRED'."
            ),
            expected_output=(
                "A comprehensive research report covering: flight details, "
                "accommodation recommendations with nightly rates, local transport options with costs, "
                f"and 10 must-visit attractions with per-person pricing — all in {detected_currency}."
            ),
            agent=research_agent,
        )

        itinerary_task = Task(
            description=(
                f"Build a detailed daily itinerary for the travel party:\n"
                f"Goal: {enhanced_goal}\n"
                f"Dates: {enhanced_dates}\n"
                f"{trip_duration_line}"
                f"Travel party: {enhanced_family}\n"
                f"{travel_readiness_line}"
                f"Preferences: {preferences}\n\n"
                "Use the research findings from the Research Specialist to inform your schedule.\n\n"
                "For each day list:\n"
                "- Morning / Afternoon / Evening activities\n"
                "- Estimated travel time between stops\n"
                "- Notes tailored to the traveler composition\n"
                "- Time buffers for rest or self-exploration\n\n"
                "Return a balanced, realistic daily schedule."
            ),
            expected_output=(
                "A day-by-day itinerary covering each travel day with morning/afternoon/evening "
                "activities, travel times between stops, and practical notes for the travel party."
            ),
            agent=itinerary_agent,
            context=[research_task],
            async_execution=True,
        )

        current_date_str = datetime.now().strftime("%Y-%m-%d")

        budget_task = Task(
            description=(
                f"Create a REALISTIC and ACCURATE budget estimate for:\n"
                f"Goal: {enhanced_goal}\n"
                f"FLIGHT ROUTE: {flight_route} (round-trip)\n"
                f"Dates: {enhanced_dates}\n"
                f"{trip_duration_line}"
                f"{flight_fare_line}"
                f"Travel party: {enhanced_family}\n"
                f"{travel_readiness_line}"
                f"Preferences: {preferences}\n\n"
                "Use the research findings from the Research Specialist and the live price benchmarks supplied above. "
                "Do not search again for prices already supplied.\n"
                "Use the Trip Budget Calculator once for the complete itemized budget after choosing the input rates.\n\n"
                "FLIGHT COSTS:\n"
                f"1. The flight route is: {flight_route} (round-trip). Use this EXACT route for pricing.\n"
                "2. Name an airline and claim nonstop service only when a source supports those exact details.\n"
                "3. Use a live fare only if its source matches the exact origin, destination city/airport and dates. "
                "Otherwise label the fare unverified; never substitute a one-way fare or invent a source.\n"
                "4. Count the total number of travelers. Children aged 2+ require a full paid seat.\n"
                "5. Cite a source for the exact route and dates; if unavailable, say the fare is unverified.\n\n"
                "ACCOMMODATION:\n"
                "- Based on party size, determine number of rooms required.\n"
                f"- Include the combined nightly accommodation cost for all rooms and exactly {hotel_nights} hotel nights "
                "in the budget calculator inputs. Do not include the departure date as a hotel night.\n\n"
                "FOOD & DINING:\n"
                "- Estimate daily food spend per person from the live benchmark above when provided, otherwise "
                "from search results for this destination's cost of living.\n"
                "- Use the selected daily food rate, number of people and trip duration in the budget calculator inputs.\n\n"
                "ACTIVITIES & LOCAL TRANSPORT:\n"
                "- Use attraction ticket prices from research for the specific party composition. The cost for each "
                "attraction must be a total for the whole party. The activity total must equal the sum of the ten "
                "attraction totals listed in the final plan. Do not add unexplained costs.\n"
                "- Estimate local transport costs for the trip duration. Include miscellaneous expenses only when "
                "they are relevant to the stated preferences; otherwise use zero.\n\n"
                "GRAND TOTAL:\n"
                "- Use the budget calculator result for the subtotal, contingency and grand total.\n"
                "- Show minimum and maximum range.\n"
                "- Display prominently.\n\n"
                f"Use the LOCAL CURRENCY ({detected_currency}) for all amounts.\n"
                "Format all amounts with the correct currency symbol.\n"
                "Provide two practical cost-saving tips specific to this route and party."
            ),
            expected_output=(
                f"An itemized budget breakdown in {detected_currency} covering flights, accommodation, "
                "food, activities, transport, and miscellaneous expenses with explicit calculations, subtotal, 12% contingency, "
                "and a prominently displayed grand total with min/max range."
            ),
            agent=financial_agent,
            context=[research_task],
            async_execution=True,
        )

        coordination_task = Task(
            description=(
                "Assemble the FINAL travel plan from all agent outputs.\n\n"
                f"Travel Dates: {enhanced_dates}\n"
                f"{trip_duration_line}"
                f"{flight_fare_line}"
                f"Current Date (Today): {current_date_str}\n\n"
                "CRITICAL INSTRUCTIONS FOR FINAL OUTPUT:\n"
                f"1. ALL currency amounts must use LOCAL CURRENCY ({detected_currency}) with symbol ({currency_symbol})\n"
                "2. Sum all cost categories from the budget breakdown:\n"
                "   - Flights (total for all travelers)\n"
                "   - Accommodation (total for all nights)\n"
                "   - Local transport (total for entire trip)\n"
                "   - Food (total for entire trip)\n"
                "   - Activities and attractions\n"
                "   - Miscellaneous expenses, if any\n"
                "   - Contingency fund (EXACTLY 12% of subtotal — must match the Financial Coordinator's figure)\n"
                "3. Calculate: FINAL TOTAL = Sum of all above categories\n"
                "4. Display prominently:\n"
                f"   'Final Estimated Budget: [AMOUNT] [CURRENCY CODE] ({currency_symbol})'\n"
                "5. Copy the Financial Coordinator's calculated budget totals exactly; do not recalculate them\n"
                "6. Cite flight cost sources (Tavily URLs or general market trends)\n\n"
                "PRODUCE A FINAL DELIVERABLE CONTAINING:\n"
                f"- Executive summary (1-2 paragraphs). Explicitly state travel party: {enhanced_family}\n"
                f"- Top 10 Must-Visit Attractions with descriptions for {enhanced_family}\n"
                f"  * IMPORTANT: If {enhanced_family} has NO kids/children, no child-centric activities\n"
                f"- A day-by-day itinerary with exactly {trip_num_days} numbered days and calendar dates, "
                "each containing morning, afternoon, evening, and opening-hours notes. Do not omit this section.\n"
                f"- Complete Budget Breakdown in LOCAL CURRENCY ({detected_currency}) — clearly itemized. "
                f"FOR FLIGHTS: state the exact route ({flight_route}); only claim airline, nonstop service, "
                "or fare details supported by a source matching that route and these dates. Otherwise label them unverified.\n"
                "- Risk notes and contingencies, including a prominent passport-specific visa/entry check. "
                "Do not infer nationality from departure location; say nationality was not supplied if unknown.\n"
                "- Final total estimated cost prominently displayed with currency code and symbol\n"
                "- MONEY SAVING TIPS: End with a section titled '## Money Saving Tips' with exactly 5 practical tips:\n"
                "  1) flight booking strategy, 2) accommodation saving, 3) food/dining saving,\n"
                "  4) transport saving, 5) activities/attractions saving\n"
                f"  {booking_guidance}"
                "  Do not make up savings; use a sourced estimate or state that savings vary.\n"
                "- Do not include a booking checklist or booking timeline section.\n"
                "- RAW DATA EXPORT: At the very end of your response, output a strict JSON block enclosed in ```json ... ``` tags containing exactly these keys in local currency (costs as floats, text as strings, counts as integers):\n"
                '  {"airline_name": "<airline only if sourced, otherwise null>", "flight_route": "<exact origin city/airport to destination city/airport>", "flight_pp": <round-trip fare PER PERSON>, "hotel_pn": <combined nightly cost for all rooms>, "food_ppd": <food cost PER PERSON PER DAY>, "attraction_costs": [{"name": "<attraction>", "description": "<short description>", "opening_note": "<official date-specific hours/source or explicitly unverified>", "total_cost": <total for all travelers>}], "transport": <total local transport cost>, "misc": <optional other expenses or zero>, "num_adults": <total adults>, "num_children": <total children>, "num_days": '
                f'<MUST be exactly {trip_num_days}, the trip duration given above — do not use any other number>}}\n\n'
                "Python derives the activities total from attraction_costs and applies the fixed 12% contingency; "
                "do not include either as a separate value.\n"
                "Format clearly for sharing with travelers. Ensure all monetary amounts use the correct currency symbol."
            ),
            expected_output=(
                "A polished, complete travel plan document with: executive summary, attractions list, "
                "day-by-day itinerary, itemized budget with grand total, risk notes, and 5 money saving tips. "
                f"All amounts in {detected_currency} with {currency_symbol} symbol."
            ),
            agent=coordination_agent,
            context=[research_task, itinerary_task, budget_task],
        )

        # --- Assemble and Run the CrewAI Crew ---

        st.write("🗓️ **Step 3/3**: CrewAI agents generating itinerary & budget concurrently, then compiling final plan...")

        vacation_crew = Crew(
            agents=[research_agent, itinerary_agent, financial_agent, coordination_agent],
            tasks=[research_task, itinerary_task, budget_task, coordination_task],
            process=Process.sequential,
            cache=True,
            memory=False,
            verbose=False,
        )

        extracted_budget = None
        try:
            crew_output = vacation_crew.kickoff()
            result = str(crew_output)
            if "Agent stopped due to iteration limit or time limit" in result:
                raise RuntimeError(
                    "A CrewAI agent reached its iteration or time limit before completing the plan. "
                    "Try again; the incomplete result will not be cached."
                )
            
            # Extract and remove the strict JSON export from Markdown output.
            extracted_budget, result = extract_exported_budget(result)
            # Enforce the live-searched fare and flag whether the displayed fare is search-backed
            if extracted_budget and isinstance(extracted_budget, dict):
                parsed_adults, parsed_children = parse_travel_party(enhanced_family)
                extracted_budget = complete_missing_attraction_costs(
                    llm_direct,
                    extracted_budget,
                    destination_city,
                    enhanced_dates,
                    detected_currency,
                    parsed_adults,
                    parsed_children,
                    cache_dir,
                )
                extracted_budget, calculated_budget = validate_and_recompute_budget(
                    extracted_budget,
                    parsed_adults,
                    parsed_children,
                    trip_num_days,
                    hotel_nights,
                    currency_symbol,
                    live_fare["fare_pp"] if live_fare else None,
                )
                if extracted_budget.get("attraction_costs"):
                    result = replace_attractions_section(
                        result,
                        render_authoritative_attractions(
                            extracted_budget["attraction_costs"],
                            currency_symbol,
                        ),
                    )
                result = replace_budget_section(
                    result,
                    render_authoritative_budget(
                        calculated_budget,
                        extracted_budget.get("attraction_costs", []),
                        detected_currency,
                    ),
                )
                result = replace_final_total_section(result, calculated_budget)
                if live_fare:
                    if live_fare["airline"]:
                        extracted_budget["airline_name"] = live_fare["airline"]
                extracted_budget["flight_fare_verified"] = bool(
                    live_fare and live_fare.get("exact_dates")
                )
            # Construct highly-accurate dynamic search URL based on traveler specification cities and travel dates
            # instead of using generic landing/cached pages which are not for the right dates.
            precise_search_url = ""
            try:
                origin_p = origin_city.strip() if origin_city else ""
                dest_p = destination_city.strip() if destination_city else ""
                if extracted_budget:
                    route_destination = destination_from_flight_route(
                        extracted_budget.get("flight_route", "")
                    )
                    if route_destination:
                        dest_p = route_destination
                
                # Try to parse start and end dates from enhanced_dates
                start_date_str = ""
                end_date_str = ""
                if " to " in enhanced_dates:
                    parts = enhanced_dates.split(" to ")
                    start_date_str = parts[0].strip()
                    end_date_str = parts[1].strip()
                else:
                    start_date_str = enhanced_dates.strip()
                    end_date_str = start_date_str
                
                if origin_p and dest_p and start_date_str:
                    # Clean up the names to extract city name without airport codes/parenthesis for cleaner travel URLs
                    origin_clean = origin_p.split(",")[0].split("(")[0].strip()
                    dest_clean = dest_p.split(",")[0].split("(")[0].strip()
                    
                    import urllib.parse
                    # Generate a precise Google Flights travel search deep link using exact travel parameters
                    query_term = f"Flights from {origin_clean} to {dest_clean} on {start_date_str} roundtrip returning {end_date_str} nonstop"
                    encoded_query = urllib.parse.quote(query_term)
                    precise_search_url = f"https://www.google.com/travel/flights?q={encoded_query}"
            except Exception:
                pass

            # If we successfully parsed an extracted_budget, try to annotate it with a source URL for key prices
            if extracted_budget and isinstance(extracted_budget, dict):
                # Always use our dynamically constructed exact-travel-date search deep link as first-choice!
                if precise_search_url:
                    flight_src = precise_search_url
                else:
                    flight_src = None
                    for src in _active_search_sources:
                        q = (src.get("query") or "").lower()
                        if "flight" in q or "fare" in q or "flight" in (src.get("title") or "").lower():
                            flight_src = src.get("url")
                            break

                if flight_src:
                    try:
                        extracted_budget["flight_source"] = flight_src
                    except Exception:
                        pass
        except Exception as e:
            progress_placeholder.error(f"Planner stopped before completing the plan: {e}")
            raise RuntimeError(f"CrewAI execution failed: {e}") from e

        progress_placeholder.success("✨ Travel plan generated successfully!")

    result_obj = {
        "enhanced_goal": enhanced_goal,
        "enhanced_dates": enhanced_dates,
        "enhanced_family": enhanced_family,
        "enhanced_preferences": preferences,
        "currency": detected_currency,
        "currency_symbol": currency_symbol,
        "result": result,
        "sources": list(_active_search_sources),  # URLs fetched by Tavily during this run
        "extracted_budget": extracted_budget,
        "origin_city": origin_city,
        "destination_city": destination_city
    }

    # Save to cache (best-effort)
    if cache_file is not None:
        try:
            with open(cache_file, "w", encoding="utf-8") as fh:
                json.dump(result_obj, fh, ensure_ascii=False, indent=2)
        except Exception:
            pass

    return result_obj
