"""Custom tools for the travel agent.

get_weather_forecast: real daily forecast for a city, from the free Open-Meteo API
(no API key). Returns a structured, validated object instead of free text.

Design notes (see README "Design decisions"):
- Inputs are deliberately simple (city + number of days) instead of calendar dates.
  The LLM does not know today's date, so asking it for dates invites wrong ones;
  "days ahead" cannot be wrong in that way.
- Output is a Pydantic model, so the shape is guaranteed and documented, and the
  LLM, Phoenix and evals all see the same structured JSON.
- Failures (unknown city, API down) return a structured error instead of raising,
  so the agent can tell the user what went wrong instead of crashing the run.
"""

import unicodedata
from typing import Literal, Optional

import httpx
from langchain_core.tools import tool
from pydantic import BaseModel, Field

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
HTTP_TIMEOUT_SECONDS = 10
GEOCODING_CANDIDATES = 10  # fetch several matches and choose deliberately, not just the first hit

US_STATES = {
    "AL": "Alabama", "AK": "Alaska", "AZ": "Arizona", "AR": "Arkansas", "CA": "California",
    "CO": "Colorado", "CT": "Connecticut", "DE": "Delaware", "FL": "Florida", "GA": "Georgia",
    "HI": "Hawaii", "ID": "Idaho", "IL": "Illinois", "IN": "Indiana", "IA": "Iowa", "KS": "Kansas",
    "KY": "Kentucky", "LA": "Louisiana", "ME": "Maine", "MD": "Maryland", "MA": "Massachusetts",
    "MI": "Michigan", "MN": "Minnesota", "MS": "Mississippi", "MO": "Missouri", "MT": "Montana",
    "NE": "Nebraska", "NV": "Nevada", "NH": "New Hampshire", "NJ": "New Jersey", "NM": "New Mexico",
    "NY": "New York", "NC": "North Carolina", "ND": "North Dakota", "OH": "Ohio", "OK": "Oklahoma",
    "OR": "Oregon", "PA": "Pennsylvania", "RI": "Rhode Island", "SC": "South Carolina",
    "SD": "South Dakota", "TN": "Tennessee", "TX": "Texas", "UT": "Utah", "VT": "Vermont",
    "VA": "Virginia", "WA": "Washington", "WV": "West Virginia", "WI": "Wisconsin", "WY": "Wyoming",
}

# WMO weather codes -> human-readable text (subset used by Open-Meteo).
WMO_CODES = {
    0: "clear sky", 1: "mainly clear", 2: "partly cloudy", 3: "overcast",
    45: "fog", 48: "depositing rime fog",
    51: "light drizzle", 53: "moderate drizzle", 55: "dense drizzle",
    56: "light freezing drizzle", 57: "dense freezing drizzle",
    61: "slight rain", 63: "moderate rain", 65: "heavy rain",
    66: "light freezing rain", 67: "heavy freezing rain",
    71: "slight snow", 73: "moderate snow", 75: "heavy snow", 77: "snow grains",
    80: "slight rain showers", 81: "moderate rain showers", 82: "violent rain showers",
    85: "slight snow showers", 86: "heavy snow showers",
    95: "thunderstorm", 96: "thunderstorm with slight hail", 99: "thunderstorm with heavy hail",
}


# ---------- Input schema (what the LLM sees as the tool's parameters) ----------

class WeatherForecastInput(BaseModel):
    city: str = Field(
        description="City name, plus country or state when ambiguous, e.g. 'Lisbon', 'Paris, Texas', 'Portland, ME'."
    )
    days: int = Field(
        default=7, ge=1, le=16,
        description="Number of days to forecast starting today (1-16). Forecasts beyond 16 days are not available.",
    )


# ---------- Output schema (the structured result the tool returns) ----------

class DailyForecast(BaseModel):
    date: str = Field(description="ISO date, YYYY-MM-DD")
    summary: str
    temp_max_c: Optional[float]
    temp_min_c: Optional[float]
    precipitation_probability_pct: Optional[int]
    precipitation_mm: Optional[float]


class WeatherForecastResult(BaseModel):
    status: Literal["ok", "error"]
    warning: Optional[str] = None  # set when the match is uncertain (e.g. the country/state qualifier didn't match)
    city: Optional[str] = None
    region: Optional[str] = None  # state / province, so the resolved place can be checked
    country: Optional[str] = None
    timezone: Optional[str] = None
    days: list[DailyForecast] = []
    error: Optional[str] = None
    source: str = "open-meteo.com"


def _error(message: str) -> dict:
    return WeatherForecastResult(status="error", error=message).model_dump()


def _norm(text: Optional[str]) -> str:
    """Lowercase and strip accents, so 'Bāli' == 'bali' and 'São Paulo' == 'sao paulo'."""
    decomposed = unicodedata.normalize("NFKD", text or "")
    return "".join(c for c in decomposed if not unicodedata.combining(c)).lower().strip()


def _norm_name(text: Optional[str]) -> str:
    """Name comparison key: accent/case-insensitive, and 'St' / 'St.' / 'Saint' treated as the same word."""
    words = _norm(text).replace(".", "").split()
    return " ".join("st" if w == "saint" else w for w in words)


def _matches_qualifier(place: dict, qualifier: str) -> bool:
    """Does a geocoding result match the 'Country' / 'State' / 'CC' part of 'City, Qualifier'?"""
    q = _norm(qualifier)
    q_expanded = _norm(US_STATES.get(qualifier.strip().upper(), qualifier))  # 'ME' -> 'maine'
    fields = [_norm(place.get("country")), _norm(place.get("admin1")), _norm(place.get("country_code"))]
    return any(f and (f == q or f == q_expanded or f.startswith(q_expanded)) for f in fields)


def _name_variants(city_name: str) -> list[str]:
    """The geocoder is spelling-sensitive ('St. Petersburg' misses the Russian city), so try common variants."""
    lowered = city_name.lower()
    for prefix in ("saint ", "st. ", "st "):
        if lowered.startswith(prefix):
            rest = city_name[len(prefix):]
            return [city_name] + [p + rest for p in ("Saint ", "St. ", "St ") if (p + rest).lower() != lowered]
    return [city_name]


def _pick_place(results: list[dict], city_name: str, qualifier: Optional[str]) -> tuple[Optional[dict], bool]:
    """Choose the intended place among geocoding candidates.

    Returns (place, is_exact_name_match); place is None if a qualifier was given but nothing matches it.
    1. If the user gave a qualifier ('Paris, Texas'), keep only candidates matching it.
    2. Prefer exact name matches ('Bali' over 'Balikpapan').
    3. Among those, prefer the most populous (Bali, Indonesia over Bāli, India).
    """
    # Only populated places (GeoNames feature codes PPL*) or islands; never airports, beaches, etc.
    candidates = [p for p in results if str(p.get("feature_code", "")).startswith(("PPL", "ISL"))] or results
    if qualifier:
        candidates = [p for p in candidates if _matches_qualifier(p, qualifier)]
        if not candidates:
            return None, False
    exact = [p for p in candidates if _norm_name(p.get("name")) == _norm_name(city_name)]
    best = max(exact or candidates, key=lambda p: p.get("population") or 0)
    return best, bool(exact)


@tool("get_weather_forecast", args_schema=WeatherForecastInput)
def get_weather_forecast(city: str, days: int = 7) -> dict:
    """Get the daily weather forecast (temperatures, rain chance, conditions) for a city,
    for up to 16 days starting today. Use this whenever the user asks about weather,
    temperature, rain, what to pack, or whether conditions suit an activity or trip.
    Do NOT use web search for weather forecasts. Cannot return historical weather.
    If the trip extends beyond 16 days, tell the user the forecast only covers the first 16 days.
    Check the returned city/region/country: if it is not the place the user meant, retry with a qualifier."""
    # The geocoder only matches on the name, so split off the qualifier and use it to choose among results.
    city_name, _, qualifier = (part.strip() for part in city.partition(","))
    try:
        with httpx.Client(timeout=HTTP_TIMEOUT_SECONDS) as client:
            exact_places, fuzzy_place, first_results, warning = [], None, None, None
            for name in _name_variants(city_name):  # query every spelling, then pick the best exact match overall
                geo_response = client.get(GEOCODING_URL, params={"name": name, "count": GEOCODING_CANDIDATES})
                geo_response.raise_for_status()  # a rate limit (429) must not look like "city not found"
                results = geo_response.json().get("results") or []
                first_results = first_results or results
                candidate, is_exact = _pick_place(results, name, qualifier or None) if results else (None, False)
                if candidate and is_exact:
                    exact_places.append(candidate)
                fuzzy_place = fuzzy_place or candidate
            place = max(exact_places, key=lambda p: p.get("population") or 0) if exact_places else fuzzy_place
            if not place:
                if not first_results:
                    return _error(f"Could not find a city named '{city}'.")
                # Qualifier matched nothing: fall back to the best name match, but say so instead of hiding it.
                place, _ = _pick_place(first_results, city_name, None)
                warning = f"No '{city_name}' found in '{qualifier}'; returning the closest match instead."

            forecast = client.get(
                FORECAST_URL,
                params={
                    "latitude": place["latitude"],
                    "longitude": place["longitude"],
                    "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max,"
                    "precipitation_sum,weather_code",
                    "timezone": "auto",
                    "forecast_days": days,
                },
            )
            forecast.raise_for_status()
            daily = forecast.json()["daily"]
    except (httpx.HTTPError, KeyError, ValueError) as exc:
        return _error(f"Weather service unavailable: {type(exc).__name__}")

    return WeatherForecastResult(
        status="ok",
        warning=warning,
        city=place["name"],
        region=place.get("admin1"),
        country=place.get("country"),
        timezone=place.get("timezone"),
        days=[
            DailyForecast(
                date=daily["time"][i],
                summary=WMO_CODES.get(daily["weather_code"][i], "unknown"),
                temp_max_c=daily["temperature_2m_max"][i],
                temp_min_c=daily["temperature_2m_min"][i],
                precipitation_probability_pct=daily["precipitation_probability_max"][i],
                precipitation_mm=daily["precipitation_sum"][i],
            )
            for i in range(len(daily["time"]))
        ],
    ).model_dump()
