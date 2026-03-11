import os
import time
import json
import argparse
from typing import Any, Dict, List

import requests
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from agno.agent import Agent
from agno.models.openai import OpenAIChat
from agno.tools import tool

load_dotenv(override=True)

AMADEUS_API_KEY = os.getenv("AMADEUS_API_KEY")
AMADEUS_API_SECRET = os.getenv("AMADEUS_API_SECRET")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

AMADEUS_BASE_URL = os.getenv("AMADEUS_BASE_URL", "https://test.api.amadeus.com")

if not AMADEUS_API_KEY or not AMADEUS_API_SECRET:
    raise ValueError("Missing AMADEUS_API_KEY or AMADEUS_API_SECRET in environment.")
if not OPENAI_API_KEY:
    raise ValueError("Missing OPENAI_API_KEY in environment.")

_token_cache: Dict[str, Any] = {"access_token": None, "expires_at": 0}


def get_amadeus_access_token() -> str:
    """Fetch and cache an Amadeus OAuth2 access token."""
    now = time.time()
    if _token_cache["access_token"] and now < _token_cache["expires_at"]:
        return _token_cache["access_token"]

    url = f"{AMADEUS_BASE_URL}/v1/security/oauth2/token"
    data = {
        "grant_type": "client_credentials",
        "client_id": AMADEUS_API_KEY,
        "client_secret": AMADEUS_API_SECRET,
    }
    headers = {"Content-Type": "application/x-www-form-urlencoded"}

    response = requests.post(url, data=data, headers=headers, timeout=30)
    response.raise_for_status()
    payload = response.json()

    access_token = payload["access_token"]
    expires_in = int(payload.get("expires_in", 1800))
    _token_cache["access_token"] = access_token
    _token_cache["expires_at"] = now + expires_in - 60
    return access_token


def search_flights(
    origin: str,
    destination: str,
    departure_date: str,
    adults: int = 1,
    max_results: int = 5,
) -> List[Dict[str, Any]]:
    """Search one-way flight offers using Amadeus shopping API."""
    token = get_amadeus_access_token()
    url = f"{AMADEUS_BASE_URL}/v2/shopping/flight-offers"
    headers = {"Authorization": f"Bearer {token}"}
    params = {
        "originLocationCode": origin,
        "destinationLocationCode": destination,
        "departureDate": departure_date,
        "adults": adults,
        "max": max_results,
    }

    response = requests.get(url, headers=headers, params=params, timeout=30)
    response.raise_for_status()
    payload = response.json()

    offers: List[Dict[str, Any]] = []
    for item in payload.get("data", []):
        itineraries = item.get("itineraries", [])
        if not itineraries:
            continue

        segments = itineraries[0].get("segments", [])
        if not segments:
            continue

        first_segment = segments[0]
        last_segment = segments[-1]
        price = item.get("price", {})
        offers.append(
            {
                "price_total": price.get("total", "N/A"),
                "currency": price.get("currency", "N/A"),
                "departure": first_segment.get("departure", {}).get("at", "N/A"),
                "arrival": last_segment.get("arrival", {}).get("at", "N/A"),
                "origin": first_segment.get("departure", {}).get("iataCode", "N/A"),
                "destination": last_segment.get("arrival", {}).get("iataCode", "N/A"),
                "carrier_code": first_segment.get("carrierCode", "N/A"),
                "number_of_segments": len(segments),
            }
        )

    return offers


@tool()
def search_flights_tool(
    origin: str,
    destination: str,
    departure_date: str,
    adults: int = 1,
    max_results: int = 5,
) -> List[Dict[str, Any]]:
    """Tool wrapper for searching one-way flights."""
    return search_flights(origin, destination, departure_date, adults, max_results)


class FlightOffer(BaseModel):
    my_price_total: str = Field(description="Total price of the flight")
    my_currency: str = Field(description="Currency of the flight")
    my_departure: str = Field(description="Departure date/time of the flight")
    my_arrival: str = Field(description="Arrival date/time of the flight")
    my_origin: str = Field(description="Origin IATA code")
    my_destination: str = Field(description="Destination IATA code")
    carrier_code: str = Field(description="Carrier code of the flight")
    number_of_segments: int = Field(description="Number of segments in the itinerary")


class FlightSearchResponse(BaseModel):
    flights: List[FlightOffer] = Field(description="Available flight offers found.")
    recommendation_reason: str = Field(
        description="Brief explanation of why these flights were selected."
    )


def build_agent(model_id: str = "gpt-4o-mini") -> Agent:
    """Create and return an Agno travel agent with flight search tool."""
    return Agent(
        name="Travel Planner",
        model=OpenAIChat(id=model_id),
        tools=[search_flights_tool],
        instructions=[
            "You are a helpful travel planning assistant.",
            "When the user asks for flights, use the search_flights_tool.",
            "Summarize results clearly with price, route, and departure/arrival times.",
            "If user provides city names only, infer likely IATA airport codes when reasonable.",
        ],
        markdown=True,
        output_schema=FlightSearchResponse,
    )


def _main() -> None:
    parser = argparse.ArgumentParser(description="Search flights via Amadeus API.")
    parser.add_argument(
        "--origin",
        default=os.getenv("AMADEUS_DEFAULT_ORIGIN", "TLV"),
        help="Origin IATA code, e.g. TLV",
    )
    parser.add_argument(
        "--destination",
        default=os.getenv("AMADEUS_DEFAULT_DESTINATION", "JFK"),
        help="Destination IATA code, e.g. JFK",
    )
    parser.add_argument(
        "--departure-date",
        default=os.getenv("AMADEUS_DEFAULT_DEPARTURE_DATE", "2026-04-15"),
        help="Departure date in YYYY-MM-DD format",
    )
    parser.add_argument("--adults", type=int, default=1, help="Number of adults")
    parser.add_argument(
        "--max-results",
        type=int,
        default=5,
        help="Maximum number of results to return",
    )

    args = parser.parse_args()
    # offers = search_flights(
    #     origin=args.origin.upper(),
    #     destination=args.destination.upper(),
    #     departure_date=args.departure_date,
    #     adults=args.adults,
    #     max_results=args.max_results,
    # )
    offers = search_flights(
        origin="Tel Aviv",
        destination="New York",
        departure_date=args.departure_date,
        adults=args.adults,
        max_results=args.max_results,
    )
    print(json.dumps(offers, indent=2))


if __name__ == "__main__":
    _main()

