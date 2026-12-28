import os
import certifi
from dotenv import load_dotenv

load_dotenv()
os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

from typing import Any, TypedDict, Annotated
from functools import lru_cache
import operator
import re
import time
import uuid
import asyncio
import json
import airportsdata
import pycountry
import psycopg
from groq import APIStatusError, RateLimitError
from psycopg.rows import dict_row
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.types import Command, interrupt
from langchain_core.messages import (
    AnyMessage,
    HumanMessage,
    AIMessage,
    SystemMessage,
)
from langchain_groq import ChatGroq


from mcp_client import (
    tavily_mcp_search,
    aviation_mcp_call,
    extract_destination,
    forecast_mcp_search,
    weather_mcp_search,
)


def get_database_url():
    database_url = os.getenv("DATABASE_URL")

    if not database_url:
        raise ValueError(
            "DATABASE_URL is missing. "
            "Please add your Render PostgreSQL External Database URL to .env"
        )

    if "sslmode=" not in database_url:
        separator = "&" if "?" in database_url else "?"
        database_url = f"{database_url}{separator}sslmode=require"

    return database_url


GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY is missing. Please add it to your .env file.")

# =========================
# LLM - original model kept
# =========================
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    api_key=GROQ_API_KEY,
)

# =========================
# State - original fields kept, new control fields added
# =========================
class TravelState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], operator.add]
    user_query: str

    # Supervisor + guardrail state
    guardrail_allowed: bool
    guardrail_reason: str
    selected_agents: list[str]
    trip_constraints: dict[str, Any]
    supervisor_reasoning: str

    # Original specialist results
    flight_results: str
    hotel_results: str
    weather_results: str
    itinerary: str

    # New budget + HITL state
    budget_results: str
    approval_request: str
    approved: bool
    human_feedback: str
    final_response: str

    llm_calls: int


# =========================
# Shared helpers
# =========================
KNOWN_AGENTS = {
    "flight_agent",
    "hotel_agent",
    "weather_agent",
    "budget_agent",
    "itinerary_agent",
}

AGENT_ORDER = [
    "flight_agent",
    "hotel_agent",
    "weather_agent",
    "budget_agent",
    "itinerary_agent",
]


def _clip(value: Any, max_chars: int) -> str:
    """Trim text cleanly to stay within model token budgets."""
    text = str(value or "").strip()
    if len(text) <= max_chars:
        return text
    clipped = text[:max_chars].rsplit(" ", 1)[0].rstrip()
    return f"{clipped or text[:max_chars]}..."


def _llm_text(system_prompt: str, user_prompt: str) -> str:
    """Invoke Groq LLM with bounded retry and readable rate-limit errors."""
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ]
    for attempt in range(2):
        try:
            response = llm.invoke(messages)
            return str(response.content)
        except RateLimitError as exc:
            if attempt == 0:
                time.sleep(4.0)
                continue
            raise RuntimeError(
                "Groq API rate limit reached. Please wait a few seconds and try again."
            ) from exc
        except APIStatusError as exc:
            status_code = getattr(exc, "status_code", None)
            if status_code == 413:
                raise RuntimeError(
                    "Travel request context exceeded Groq's 8,000 TPM limit. "
                    "Please try a shorter or more focused request."
                ) from exc
            if status_code == 429 and attempt == 0:
                time.sleep(4.0)
                continue
            raise RuntimeError(f"Groq LLM request failed: {exc}") from exc

    raise RuntimeError("Groq LLM request failed after retry.")


def _json_from_llm(text: str) -> dict[str, Any]:
    """Extract the first complete JSON object returned by the model."""
    start = text.find("{")
    end = text.rfind("}")

    if start == -1 or end == -1 or end < start:
        raise ValueError("The model did not return a JSON object.")

    return json.loads(text[start : end + 1])


def _empty_constraints() -> dict[str, Any]:
    return {
        "destination": "",
        "origin": "",
        "duration": "",
        "budget": "",
        "travel_style": "",
        "special_preferences": [],
    }


# =========================
# Supervisor Agent + Input Guardrail
# =========================
def supervisor_agent(state: TravelState):
    query = state["user_query"]
    llm_calls = state.get("llm_calls", 0)

    guardrail_prompt = f"""
Determine whether the following request belongs to travel planning or travel
information. Valid requests can include destinations, flights, hotels, weather,
budgets, visas, transportation, sightseeing, food, packing, or itineraries.

Block clearly unrelated requests and requests asking for harmful or illegal
instructions. Do not block a valid travel request merely because some details
are missing.

Return strict JSON only:
{{
  "allowed": true,
  "reason": ""
}}

User request:
{query}
"""

    # Fail open on parser/model errors so a temporary JSON-format issue does not
    # break the original travel-planning behavior.
    try:
        guardrail_raw = _llm_text(
            "You are the input guardrail for a travel-planning application. "
            "Return strict JSON only.",
            guardrail_prompt,
        )
        guardrail_result = _json_from_llm(guardrail_raw)
        allowed = bool(guardrail_result.get("allowed", True))
        guardrail_reason = str(guardrail_result.get("reason", "")).strip()
        llm_calls += 1
    except Exception as exc:
        print(f"Guardrail fallback used: {exc}")
        allowed = True
        guardrail_reason = "Guardrail validation fallback allowed the request."

    if not allowed:
        reason = guardrail_reason or (
            "TripMate AI can only help with travel-planning requests. "
            "Please ask about a destination, flight, hotel, weather, budget, "
            "or itinerary."
        )
        return {
            "guardrail_allowed": False,
            "guardrail_reason": reason,
            "selected_agents": [],
            "trip_constraints": _empty_constraints(),
            "supervisor_reasoning": reason,
            "final_response": reason,
            "messages": [AIMessage(content=f"Guardrail blocked request: {reason}")],
            "llm_calls": llm_calls,
        }

    supervisor_prompt = f"""
You are the supervisor of a multi-agent travel-planning system.
Choose only the specialist agents needed for the request.

Available agents:
- flight_agent: flights, airports, airlines, routes, airfare, or booking advice
- hotel_agent: hotels, accommodation, neighborhoods, or places to stay
- weather_agent: weather, climate, season, forecast, or packing advice
- budget_agent: cost, affordability, price limits, or budget feasibility
- itinerary_agent: creates the integrated travel plan and must always be included

Return strict JSON only using this schema:
{{
  "selected_agents": ["flight_agent", "hotel_agent", "weather_agent", "budget_agent", "itinerary_agent"],
  "trip_constraints": {{
    "destination": "",
    "origin": "",
    "duration": "",
    "budget": "",
    "travel_style": "",
    "special_preferences": []
  }},
  "reasoning": ""
}}

User request:
{query}
"""

    try:
        supervisor_raw = _llm_text(
            "You route work to travel specialist agents. Return strict JSON only.",
            supervisor_prompt,
        )
        parsed = _json_from_llm(supervisor_raw)
        requested_agents = parsed.get("selected_agents", [])
        selected_agents = [
            name for name in AGENT_ORDER
            if name in requested_agents and name in KNOWN_AGENTS
        ]

        # The itinerary agent integrates whichever specialist results were selected.
        if "itinerary_agent" not in selected_agents:
            selected_agents.append("itinerary_agent")

        constraints = _empty_constraints()
        parsed_constraints = parsed.get("trip_constraints", {})
        if isinstance(parsed_constraints, dict):
            constraints.update(parsed_constraints)

        reasoning = str(parsed.get("reasoning", "")).strip()
        llm_calls += 1
    except Exception as exc:
        print(f"Supervisor fallback used: {exc}")
        # Original workflow behavior is preserved as the fallback.
        selected_agents = AGENT_ORDER.copy()
        constraints = _empty_constraints()
        reasoning = (
            "Supervisor parsing failed, so the original full travel workflow "
            "was selected as a safe fallback."
        )

    return {
        "guardrail_allowed": True,
        "guardrail_reason": guardrail_reason,
        "selected_agents": selected_agents,
        "trip_constraints": constraints,
        "supervisor_reasoning": reasoning,
        "messages": [AIMessage(content="Supervisor created the agent plan.")],
        "llm_calls": llm_calls,
    }


# =========================
# Guardrail blocked response
# =========================
def guardrail_blocked_agent(state: TravelState):
    reason = state.get("final_response") or state.get("guardrail_reason") or (
        "This request was blocked by the travel input guardrail."
    )
    return {
        "final_response": reason,
        "messages": [AIMessage(content=reason)],
    }


# =========================
# Flight Agent - original behavior kept
# =========================
FLIGHT_AGENT_PROMPT = """
You are a travel flight expert.

User Query:
{query}

Local Airport Reference Data (airportsdata):
{airport_data}

Live Flight Data (AviationStack MCP):
{flight_data}

Generate:
1. Likely departure airport
2. Likely arrival airport
3. Airlines serving this route (only cite live airlines if present in the live data; otherwise note live airline schedules were not retrieved for this route)
4. Typical flight duration
5. Estimated airfare range (note that live flight APIs do not provide ticket prices)
6. Peak season pricing warning
7. Booking advice

Important:
- Rely on the local airport reference data for departure/arrival airport codes and names.
- Never fabricate live flight numbers, live schedules, or real-time availability if live flight data is unavailable, empty, or rate-limited.

Return concise travel guidance in clear bullet points (under 220 words).
"""


NON_COMMERCIAL_AIRPORT_TERMS = (
    "heliport",
    "seaplane",
    "rail",
    "bus station",
    "air base",
    "afb",
    "naval",
    "military",
)


@lru_cache(maxsize=1)
def _get_airports_iata() -> dict[str, dict[str, Any]]:
    """Load and cache the local IATA airport dataset."""
    return airportsdata.load("IATA")


def _country_iso2(term: str) -> str | None:
    """Resolve a country name or code to its ISO 3166-1 alpha-2 code."""
    cleaned = term.strip()
    if not cleaned:
        return None
    try:
        return pycountry.countries.lookup(cleaned).alpha_2
    except LookupError:
        return None


def _match_airports(
    place: str,
    iata_map: dict[str, dict[str, Any]],
    limit: int = 4,
) -> list[dict[str, str]]:
    """Find matching airports by IATA code, city, or country, prioritizing major hubs."""
    term = place.strip()
    if not term:
        return []

    upper_term = term.upper()
    if len(upper_term) == 3 and upper_term in iata_map:
        ap = iata_map[upper_term]
        return [
            {
                "iata": ap["iata"],
                "name": ap["name"],
                "city": ap["city"],
                "country": ap["country"],
                "tz": ap["tz"],
            }
        ]

    lower_term = term.lower()
    country_code = _country_iso2(term)
    matches: list[tuple[int, dict[str, str]]] = []

    for ap in iata_map.values():
        city_lower = (ap.get("city") or "").lower()
        name_lower = (ap.get("name") or "").lower()
        subd_lower = (ap.get("subd") or "").lower()
        ap_country = ap.get("country") or ""
        tz_city = (ap.get("tz") or "").split("/")[-1].replace("_", " ").lower()

        score = 0
        if city_lower == lower_term:
            score = 3
        elif lower_term in city_lower or lower_term in name_lower:
            score = 2
        elif country_code and ap_country == country_code:
            score = 1

        if score == 0:
            continue

        if any(bad in name_lower for bad in NON_COMMERCIAL_AIRPORT_TERMS):
            continue

        is_intl = 1 if ("international" in name_lower or "intl" in name_lower) else 0
        is_tz_hub = 1 if (tz_city and (tz_city == city_lower or tz_city == subd_lower)) else 0
        is_primary_subd = 1 if (city_lower and city_lower == subd_lower) else 0
        has_airport_word = 1 if "airport" in name_lower else 0

        rank = (
            score * 100
            + is_intl * 20
            + is_tz_hub * 10
            + is_primary_subd * 5
            + has_airport_word
        )
        matches.append(
            (
                rank,
                {
                    "iata": ap["iata"],
                    "name": ap["name"],
                    "city": ap["city"],
                    "country": ap["country"],
                    "tz": ap["tz"],
                },
            )
        )

    matches.sort(key=lambda item: item[0], reverse=True)
    return [item[1] for item in matches[:limit]]


def _extract_iata_codes(text: str, iata_map: dict[str, dict[str, Any]]) -> list[str]:
    """Extract explicit 3-letter uppercase IATA codes present in the text."""
    return [
        token
        for token in re.findall(r"\b([A-Z]{3})\b", text)
        if token in iata_map
    ]


def _lookup_airports_for_query(
    query: str,
    trip_constraints: dict[str, Any],
) -> tuple[dict[str, Any], str | None, str | None]:
    """Resolve likely origin and destination airports from local airportsdata."""
    iata_map = _get_airports_iata()
    origin_term = str(trip_constraints.get("origin") or "").strip()
    dest_term = str(trip_constraints.get("destination") or "").strip()

    if not origin_term or not dest_term:
        from_to = re.search(
            r"\bfrom\s+([A-Za-z][A-Za-z\s]{1,30}?)\s+to\s+([A-Za-z][A-Za-z\s]{1,30}?)(?:\bwith\b|\bfor\b|\bin\b|\bon\b|\bunder\b|[.,!?]|$)",
            query,
            flags=re.IGNORECASE,
        )
        to_from = re.search(
            r"\b([A-Za-z][A-Za-z\s]{1,30}?)\s+trip\s+from\s+([A-Za-z][A-Za-z\s]{1,30}?)(?:\bwith\b|\bincluding\b|\bunder\b|[.,!?]|$)",
            query,
            flags=re.IGNORECASE,
        )
        if from_to:
            origin_term = origin_term or from_to.group(1).strip()
            dest_term = dest_term or from_to.group(2).strip()
        elif to_from:
            dest_term = dest_term or to_from.group(1).strip()
            origin_term = origin_term or to_from.group(2).strip()

    origin_airports = _match_airports(origin_term, iata_map) if origin_term else []
    dest_airports = _match_airports(dest_term, iata_map) if dest_term else []

    explicit_codes = _extract_iata_codes(query, iata_map)
    if not origin_airports and explicit_codes:
        origin_airports = _match_airports(explicit_codes[0], iata_map)
    if not dest_airports and len(explicit_codes) >= 2:
        dest_airports = _match_airports(explicit_codes[1], iata_map)

    origin_iata = origin_airports[0]["iata"] if origin_airports else None
    dest_iata = dest_airports[0]["iata"] if dest_airports else None

    return (
        {
            "origin_query": origin_term,
            "destination_query": dest_term,
            "origin_airports": origin_airports,
            "destination_airports": dest_airports,
        },
        origin_iata,
        dest_iata,
    )


def _select_flight_mcp_call(
    query: str,
    origin_iata: str | None,
    dest_iata: str | None,
) -> tuple[str, dict[str, Any]] | None:
    """Choose at most one supported AviationStack MCP tool call for the query."""
    flight_match = re.search(r"\b([A-Z]{2}\s?\d{2,4})\b", query)
    if flight_match:
        flight_iata = flight_match.group(1).replace(" ", "")
        return ("get_flight_status", {"flight_iata": flight_iata})

    airline_match = re.search(
        r"\bairline[:\s]+([A-Za-z][A-Za-z\s]{2,35}?)(?:[.,!?]|$)",
        query,
        flags=re.IGNORECASE,
    )
    if airline_match:
        return (
            "flights_with_airline",
            {
                "airline_name": airline_match.group(1).strip(),
                "number_of_flights": 5,
            },
        )

    if origin_iata:
        return (
            "flight_arrival_departure_schedule",
            {
                "airport_iata_code": origin_iata,
                "schedule_type": "departure",
                "number_of_flights": 5,
            },
        )

    if dest_iata:
        return (
            "flight_arrival_departure_schedule",
            {
                "airport_iata_code": dest_iata,
                "schedule_type": "arrival",
                "number_of_flights": 5,
            },
        )

    return None


def _extract_mcp_text(raw_result: Any) -> str:
    """Extract raw text payload from an MCP tool response."""
    if isinstance(raw_result, list):
        chunks = [
            str(item["text"]) if isinstance(item, dict) and "text" in item else str(item)
            for item in raw_result
        ]
        return "\n".join(chunks).strip()
    return str(raw_result or "").strip()


def _parse_mcp_flight_payload(raw_result: Any) -> dict[str, Any] | str:
    """Parse an AviationStack MCP tool payload into JSON or an error/text string."""
    payload_text = _extract_mcp_text(raw_result)
    try:
        parsed = json.loads(payload_text)
    except (TypeError, ValueError):
        return _clip(payload_text, 1200)

    if isinstance(parsed, dict) and parsed.get("ok") is False:
        err = parsed.get("error") or "Unknown MCP error"
        return (
            f"Live flight data temporarily unavailable ({err}). "
            "Do not fabricate live flight schedules or availability."
        )

    return parsed


def _summarize_schedule_data(
    flights: list[dict[str, Any]],
    target_iatas: set[str],
    direction: str,
) -> dict[str, Any]:
    """Summarize live schedule flights, highlighting matches for target airports."""
    matching: list[dict[str, Any]] = []
    airlines: list[str] = []
    seen_airlines: set[str] = set()

    for fl in flights:
        if not isinstance(fl, dict):
            continue
        airline = str(fl.get("airline") or "").strip()
        if airline and airline not in seen_airlines:
            seen_airlines.add(airline)
            airlines.append(airline)

        other_code = str(
            fl.get("arrival_airport_code" if direction == "departure" else "departure_airport_code")
            or ""
        ).upper()
        if target_iatas and other_code in target_iatas and len(matching) < 4:
            matching.append(
                {
                    "airline": airline,
                    "flight_number": fl.get("flight_number"),
                    "scheduled": fl.get("departure_scheduled_time") or fl.get("arrival_scheduled_time"),
                    "arrival_airport_code": fl.get("arrival_airport_code"),
                    "departure_airport_code": fl.get("departure_airport_code"),
                }
            )

    return {
        "total_checked": len(flights),
        "matching_route_flights": matching,
        "active_airlines_sample": airlines[:8],
    }


async def _fetch_relevant_flight_data(
    query: str,
    airport_info: dict[str, Any],
    origin_iata: str | None,
    dest_iata: str | None,
) -> str:
    """Query supported AviationStack MCP tools for both origin and destination context."""
    mcp_call = _select_flight_mcp_call(query, origin_iata, dest_iata)
    if mcp_call is None:
        return (
            "No specific flight number, airline, or airport IATA code was "
            "identified for a live AviationStack query. Do not fabricate "
            "live flight schedules or availability."
        )

    tool_name, tool_args = mcp_call
    origin_iatas = {ap["iata"] for ap in airport_info.get("origin_airports", [])}
    dest_iatas = {ap["iata"] for ap in airport_info.get("destination_airports", [])}

    if tool_name != "flight_arrival_departure_schedule":
        raw = await aviation_mcp_call(tool_name, tool_args)
        parsed = _parse_mcp_flight_payload(raw)
        return json.dumps(parsed, indent=2)[:1400] if isinstance(parsed, dict) else parsed

    summary: dict[str, Any] = {}
    if origin_iata:
        dep_args = {
            "airport_iata_code": origin_iata,
            "schedule_type": "departure",
            "number_of_flights": 25,
        }
        dep_parsed = _parse_mcp_flight_payload(
            await aviation_mcp_call("flight_arrival_departure_schedule", dep_args)
        )
        if isinstance(dep_parsed, dict):
            summary[f"origin_departures_{origin_iata}"] = _summarize_schedule_data(
                dep_parsed.get("data", []), dest_iatas, "departure"
            )
        else:
            summary[f"origin_departures_{origin_iata}"] = dep_parsed

    direct_found = bool(
        origin_iata
        and isinstance(summary.get(f"origin_departures_{origin_iata}"), dict)
        and summary[f"origin_departures_{origin_iata}"]["matching_route_flights"]
    )
    if dest_iata and not direct_found:
        await asyncio.sleep(1.5)
        arr_args = {
            "airport_iata_code": dest_iata,
            "schedule_type": "arrival",
            "number_of_flights": 15,
        }
        arr_parsed = _parse_mcp_flight_payload(
            await aviation_mcp_call("flight_arrival_departure_schedule", arr_args)
        )
        if isinstance(arr_parsed, dict):
            summary[f"destination_arrivals_{dest_iata}"] = _summarize_schedule_data(
                arr_parsed.get("data", []), origin_iatas, "arrival"
            )
        else:
            summary[f"destination_arrivals_{dest_iata}"] = arr_parsed

    return _clip(json.dumps(summary, indent=2), 1400)


def flight_agent(state: TravelState):
    print("\nINSIDE FLIGHT AGENT\n")
    query = state["user_query"]
    trip_constraints = state.get("trip_constraints") or {}
    llm_calls = state.get("llm_calls", 0)

    try:
        airport_info, origin_iata, dest_iata = _lookup_airports_for_query(
            query, trip_constraints
        )
        try:
            flight_lookup_text = asyncio.run(
                _fetch_relevant_flight_data(query, airport_info, origin_iata, dest_iata)
            )
        except Exception as mcp_exc:
            print(
                f"FLIGHT AGENT MCP ERROR: {type(mcp_exc).__name__}: {mcp_exc}",
                flush=True,
            )
            flight_lookup_text = (
                f"Live flight lookup failed: {mcp_exc}. "
                "Do not fabricate live flight schedules or availability."
            )

        prompt = FLIGHT_AGENT_PROMPT.format(
            query=query,
            airport_data=json.dumps(airport_info, indent=2)[:1500],
            flight_data=flight_lookup_text,
        )

        flight_data = _llm_text(
            "You are an expert travel flight planner.",
            prompt,
        )
        llm_calls += 1
    except Exception as exc:
        flight_data = f"Flight information unavailable: {exc}"

    return {
        "flight_results": flight_data,
        "messages": [AIMessage(content="Flight recommendations generated")],
        "llm_calls": llm_calls,
    }


def _parse_tavily_hotels(raw_result: Any, max_results: int = 4) -> str:
    """Parse raw Tavily MCP JSON and retain concise hotel details."""
    raw_text = _extract_mcp_text(raw_result)
    try:
        payload = json.loads(raw_text)
    except (TypeError, ValueError):
        return _clip(raw_text, 1200)

    results = payload.get("results") if isinstance(payload, dict) else None
    if not isinstance(results, list) or not results:
        return _clip(raw_text, 1200)

    lines: list[str] = []
    for item in results[:max_results]:
        if not isinstance(item, dict):
            continue
        title = str(item.get("title") or "Hotel option").strip()
        url = str(item.get("url") or "").strip()
        snippet = re.sub(r"\s+", " ", str(item.get("content") or "")).strip()
        snippet = _clip(snippet, 220)
        entry = f"- {title}: {snippet}"
        if url:
            entry += f" ({url})"
        lines.append(entry)

    return "\n".join(lines) if lines else _clip(raw_text, 1200)


# =========================
# Hotel Agent - original behavior kept
# =========================
def hotel_agent(state: TravelState):
    query = (
        f"Best hotels for "
        f"{state['user_query']}"
    )

    try:
        raw_hotel_results = asyncio.run(
            tavily_mcp_search(query)
        )
        hotel_results = _parse_tavily_hotels(raw_hotel_results)

    except Exception as exc:
        print(
            f"HOTEL AGENT MCP ERROR: "
            f"{type(exc).__name__}: {exc}",
            flush=True,
        )

        hotel_results = (
            "Live hotel search is temporarily unavailable. "
            "Provide general accommodation and neighborhood "
            "guidance based on the destination and clearly "
            "label it as non-live advice."
        )

    return {
        "hotel_results": hotel_results,
        "messages": [
            AIMessage(
                content="Hotel information processed."
            )
        ],
    }


async def _fetch_weather_and_forecast(city: str) -> tuple[str, str]:
    """Fetch current weather and short-term forecast for a city."""
    current = await weather_mcp_search(city)
    forecast = await forecast_mcp_search(city)
    return _extract_mcp_text(current), _extract_mcp_text(forecast)


# =========================
# Weather Agent - original behavior kept
# =========================
def weather_agent(state: TravelState):
    llm_calls = state.get("llm_calls", 0)
    fallback_dest = str((state.get("trip_constraints") or {}).get("destination") or "").strip()

    try:
        city = extract_destination(state["user_query"])
        llm_calls += 1
    except Exception as exc:
        print(
            f"WEATHER DESTINATION EXTRACTION ERROR: {type(exc).__name__}: {exc}",
            flush=True,
        )
        city = fallback_dest

    if not city:
        return {
            "weather_results": (
                "Destination could not be determined for live weather lookup. "
                "Give general seasonal guidance."
            ),
            "messages": [AIMessage(content="Weather information processed.")],
            "llm_calls": llm_calls,
        }

    try:
        weather_data, forecast_data = asyncio.run(
            _fetch_weather_and_forecast(city)
        )

        weather_results = (
            f"Current Weather ({city}):\n{_clip(weather_data, 450)}\n\n"
            f"Forecast ({city}):\n{_clip(forecast_data, 550)}"
        )

    except Exception as exc:
        print(
            f"WEATHER AGENT MCP ERROR: "
            f"{type(exc).__name__}: {exc}",
            flush=True,
        )

        weather_results = (
            f"Live weather information for {city} "
            "is temporarily unavailable. Give general "
            "seasonal guidance and advise the traveler "
            "to verify the forecast before departure."
        )

    return {
        "weather_results": weather_results,
        "messages": [
            AIMessage(
                content="Weather information processed."
            )
        ],
        "llm_calls": llm_calls,
    }


# =========================
# Budget Agent - new specialist
# =========================
def budget_agent(state: TravelState):
    prompt = f"""
Analyze whether this trip is realistic for the user's budget.
Keep the analysis concise (under 250 words) using clear bullet points.

User Query:
{state['user_query']}

Trip Constraints:
{state.get('trip_constraints', {})}

Flight Summary:
{_clip(state.get('flight_results', ''), 1000)}

Hotel Summary:
{_clip(state.get('hotel_results', ''), 1200)}

Weather Summary:
{_clip(state.get('weather_results', ''), 500)}

Return:
1. Estimated cost categories
2. Budget risk areas
3. Money-saving suggestions
4. Overall feasibility

If exact live prices are unavailable, clearly label estimates as approximate.
"""

    llm_calls = state.get("llm_calls", 0)
    try:
        budget_text = _llm_text(
            "You are a practical travel budget analyst.",
            prompt,
        )
        llm_calls += 1
    except Exception as exc:
        print(f"BUDGET AGENT LLM ERROR: {type(exc).__name__}: {exc}", flush=True)
        budget_text = (
            f"Budget analysis temporarily unavailable ({exc}). "
            "Use approximate mid-range/budget travel cost estimates."
        )

    return {
        "budget_results": budget_text,
        "messages": [AIMessage(content="Budget assessment generated.")],
        "llm_calls": llm_calls,
    }


# =========================
# Itinerary Agent - original behavior extended with selected results
# =========================
def itinerary_agent(state: TravelState):
    prompt = f"""
Create a complete, practical, budget-aware draft travel itinerary ready for human review.
Keep it concise and well-structured (under 550 words) while covering every day, flights, hotels, weather/packing, and budget.

User Query:
{state['user_query']}

Trip Constraints:
{state.get('trip_constraints', {})}

Flight Summary:
{_clip(state.get('flight_results', ''), 1000)}

Hotel Summary:
{_clip(state.get('hotel_results', ''), 1200)}

Weather Summary:
{_clip(state.get('weather_results', ''), 500)}

Budget Summary:
{_clip(state.get('budget_results', ''), 1100)}
"""

    itinerary_text = _llm_text(
        "You are an expert travel planner.",
        prompt,
    )

    approval_request = (
        "Please review the generated draft itinerary. Approve it to create the "
        "final polished plan, or provide feedback for revision."
    )

    return {
        "itinerary": itinerary_text,
        "approval_request": approval_request,
        "messages": [AIMessage(content="Draft itinerary created for human review.")],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }


# =========================
# Human-in-the-Loop approval
# =========================
def human_approval_agent(state: TravelState):
    # Do not wrap interrupt() in try/except. LangGraph uses it to pause execution.
    review = interrupt(
        {
            "question": "Do you approve this itinerary?",
            "draft_itinerary": state.get("itinerary", ""),
            "approval_request": state.get("approval_request", ""),
            "selected_agents": state.get("selected_agents", []),
            "supervisor_reasoning": state.get("supervisor_reasoning", ""),
            "expected_response": {
                "approved": True,
                "feedback": "Optional revision feedback",
            },
        }
    )

    approved = bool(review.get("approved", False))
    human_feedback = str(review.get("feedback", "")).strip()

    return {
        "approved": approved,
        "human_feedback": human_feedback,
        "messages": [AIMessage(content="Human approval step completed.")],
    }


# =========================
# Final Response Agent - original format kept, HITL feedback added
# =========================
def final_agent(state: TravelState):
    if state.get("approved", False):
        review_instruction = (
            "The user approved the draft. Preserve its decisions while polishing it."
        )
    else:
        review_instruction = f"""
The user requested a revision. Apply this feedback carefully:
{state.get('human_feedback', '') or 'Improve the draft before finalizing it.'}
"""

    final_prompt = f"""
Generate the final travel response for the user based on the approved/revised draft itinerary.

Human Review:
{review_instruction}

User Request:
{state['user_query']}

Supervisor Constraints:
{state.get('trip_constraints', {})}

Draft Itinerary:
{_clip(state.get('itinerary', ''), 3200)}

Supporting Highlights (use only if missing from the draft):
- Flights: {_clip(state.get('flight_results', ''), 450)}
- Hotels: {_clip(state.get('hotel_results', ''), 450)}
- Weather: {_clip(state.get('weather_results', ''), 300)}
- Budget: {_clip(state.get('budget_results', ''), 450)}

Format the final answer beautifully using these sections:
1. Trip Summary
2. Flight Information
3. Hotel Suggestions
4. Weather Information
5. Day-by-Day Itinerary
6. Estimated Budget
7. Final Recommendations

Important:
- Be clear, concise, and practical.
- Mention that live flight APIs may not provide ticket prices when pricing is unavailable.
- Include weather-based travel advice.
- Keep the response useful for real travel planning.
- Incorporate the human feedback when revision was requested.
"""

    final_text = _llm_text(
        "You are a professional AI travel booking assistant.",
        final_prompt,
    )

    return {
        "final_response": final_text,
        "messages": [AIMessage(content=final_text)],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }


# =========================
# Dynamic Supervisor Routing
# =========================
ROUTE_MAP = {
    "guardrail_blocked": "guardrail_blocked",
    "flight_agent": "flight_agent",
    "hotel_agent": "hotel_agent",
    "weather_agent": "weather_agent",
    "budget_agent": "budget_agent",
    "itinerary_agent": "itinerary_agent",
}


def _selected_agents(state: TravelState) -> list[str]:
    selected = state.get("selected_agents", [])
    return [agent for agent in AGENT_ORDER if agent in selected]


def route_from_supervisor(state: TravelState) -> str:
    if not state.get("guardrail_allowed", True):
        return "guardrail_blocked"

    selected = _selected_agents(state)
    return selected[0] if selected else "itinerary_agent"


def route_after_agent(current_agent: str):
    def route(state: TravelState) -> str:
        selected = _selected_agents(state)
        current_index = AGENT_ORDER.index(current_agent)

        for next_agent in AGENT_ORDER[current_index + 1 :]:
            if next_agent in selected:
                return next_agent

        return "itinerary_agent"

    return route


# =========================
# Build Graph
# =========================
graph = StateGraph(TravelState)

graph.add_node("supervisor", supervisor_agent)
graph.add_node("guardrail_blocked", guardrail_blocked_agent)
graph.add_node("flight_agent", flight_agent)
graph.add_node("hotel_agent", hotel_agent)
graph.add_node("weather_agent", weather_agent)
graph.add_node("budget_agent", budget_agent)
graph.add_node("itinerary_agent", itinerary_agent)
graph.add_node("human_approval", human_approval_agent)
graph.add_node("final_agent", final_agent)

graph.add_edge(START, "supervisor")
graph.add_conditional_edges("supervisor", route_from_supervisor, ROUTE_MAP)

graph.add_conditional_edges(
    "flight_agent", route_after_agent("flight_agent"), ROUTE_MAP
)
graph.add_conditional_edges(
    "hotel_agent", route_after_agent("hotel_agent"), ROUTE_MAP
)
graph.add_conditional_edges(
    "weather_agent", route_after_agent("weather_agent"), ROUTE_MAP
)
graph.add_conditional_edges(
    "budget_agent", route_after_agent("budget_agent"), ROUTE_MAP
)

graph.add_edge("itinerary_agent", "human_approval")
graph.add_edge("human_approval", "final_agent")
graph.add_edge("final_agent", END)
graph.add_edge("guardrail_blocked", END)

# =========================
# PostgreSQL Checkpointer - original persistence kept
# =========================
DATABASE_URL = get_database_url()
_conn = psycopg.connect(
    DATABASE_URL,
    autocommit=True,
    row_factory=dict_row,
)
checkpointer = PostgresSaver(_conn)
checkpointer.setup()

travel_graph = graph.compile(checkpointer=checkpointer)


# =========================
# FastAPI-facing helpers
# =========================
def _interrupt_payload(result: dict[str, Any]) -> dict[str, Any] | None:
    interrupts = result.get("__interrupt__", [])
    if not interrupts:
        return None

    first_interrupt = interrupts[0]
    payload = getattr(first_interrupt, "value", first_interrupt)
    return payload if isinstance(payload, dict) else {"value": payload}


def _serialize_result(
    result: dict[str, Any],
    thread_id: str,
) -> dict[str, Any]:
    messages = result.get("messages", [])
    last_message = messages[-1].content if messages else ""
    answer = result.get("final_response") or last_message
    interrupt_payload = _interrupt_payload(result)

    if interrupt_payload:
        answer = interrupt_payload.get("draft_itinerary") or result.get(
            "itinerary", ""
        )

    return {
        "thread_id": thread_id,
        "answer": answer,
        "requires_approval": interrupt_payload is not None,
        "approval_request": (
            interrupt_payload.get("approval_request", "")
            if interrupt_payload
            else result.get("approval_request", "")
        ),
        "flight_results": result.get("flight_results", ""),
        "hotel_results": result.get("hotel_results", ""),
        "weather_results": result.get("weather_results", ""),
        "budget_results": result.get("budget_results", ""),
        "itinerary": (
            interrupt_payload.get("draft_itinerary", "")
            if interrupt_payload
            else result.get("itinerary", "")
        ),
        "selected_agents": result.get("selected_agents", []),
        "trip_constraints": result.get("trip_constraints", {}),
        "supervisor_reasoning": result.get("supervisor_reasoning", ""),
        "guardrail_allowed": result.get("guardrail_allowed", True),
        "guardrail_reason": result.get("guardrail_reason", ""),
        "approved": result.get("approved"),
        "human_feedback": result.get("human_feedback", ""),
        "llm_calls": result.get("llm_calls", 0),
    }


def run_travel_agent(user_input: str, thread_id: str | None = None):
    """Start a new travel-planning run and pause at human approval."""
    if not thread_id:
        thread_id = f"user_{uuid.uuid4().hex}"

    config = {"configurable": {"thread_id": thread_id}}

    result = travel_graph.invoke(
        {
            "messages": [HumanMessage(content=user_input)],
            "user_query": user_input,
            "guardrail_allowed": True,
            "guardrail_reason": "",
            "selected_agents": [],
            "trip_constraints": _empty_constraints(),
            "supervisor_reasoning": "",
            "flight_results": "",
            "hotel_results": "",
            "weather_results": "",
            "budget_results": "",
            "itinerary": "",
            "approval_request": "",
            "approved": False,
            "human_feedback": "",
            "final_response": "",
            "llm_calls": 0,
        },
        config=config,
    )

    return _serialize_result(result, thread_id)


class ThreadNotFoundError(ValueError):
    """Raised when no saved workflow state exists for a thread_id."""


class InvalidApprovalStateError(ValueError):
    """Raised when a thread is not currently paused for human approval."""


def resume_travel_agent(
    thread_id: str,
    approved: bool,
    feedback: str = "",
):
    """Resume the paused LangGraph thread after human review."""
    cleaned_thread_id = (thread_id or "").strip()
    if not cleaned_thread_id:
        raise ValueError("thread_id is required to resume a travel plan.")

    config = {"configurable": {"thread_id": cleaned_thread_id}}
    snapshot = travel_graph.get_state(config)
    if not snapshot or not snapshot.values:
        raise ThreadNotFoundError(
            f"No travel session was found for thread_id '{cleaned_thread_id}'."
        )

    has_interrupt = any(
        getattr(task, "interrupts", None) for task in (snapshot.tasks or ())
    )
    if not has_interrupt or "human_approval" not in (snapshot.next or ()):
        raise InvalidApprovalStateError(
            "This travel plan is not currently waiting for human approval."
        )

    result = travel_graph.invoke(
        Command(
            resume={
                "approved": approved,
                "feedback": feedback.strip(),
            }
        ),
        config=config,
    )

    return _serialize_result(result, cleaned_thread_id)
