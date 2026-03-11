"""
Destination Researcher Agent
Uses Agno framework + GPT-4 to compare cities using Serper, Skyscanner, and TripAdvisor APIs.
Outputs a formatted markdown report.
"""

import os
import json
import requests
from datetime import datetime, timedelta
from agno.agent import Agent
from agno.models.openai import OpenAIChat
from agno.tools import tool

# ── API Keys (set these in your environment or .env file) ──────────────────────
OPENAI_API_KEY      = os.getenv("OPENAI_API_KEY")
SERPER_API_KEY      = os.getenv("SERPER_API_KEY")
SKYSCANNER_API_KEY  = os.getenv("SKYSCANNER_API_KEY")   # RapidAPI key
TRIPADVISOR_API_KEY = os.getenv("TRIPADVISOR_API_KEY")


# ── Tool 1: Serper Web Search ──────────────────────────────────────────────────
@tool
def web_search(query: str) -> str:
    """Search the web for travel information about a destination."""
    url = "https://google.serper.dev/search"
    headers = {"X-API-KEY": SERPER_API_KEY, "Content-Type": "application/json"}
    payload = {"q": query, "num": 5}

    response = requests.post(url, headers=headers, json=payload)
    response.raise_for_status()
    results = response.json()

    snippets = []
    for item in results.get("organic", [])[:5]:
        snippets.append(f"- {item.get('title')}: {item.get('snippet')}")
    return "\n".join(snippets) if snippets else "No results found."


# ── Tool 2: Skyscanner Flight Prices ──────────────────────────────────────────
@tool
def get_flight_prices(origin: str, destination: str, date: str) -> str:
    """
    Get flight price estimates from Skyscanner (via RapidAPI).
    Args:
        origin: IATA airport code e.g. 'JFK'
        destination: IATA airport code e.g. 'CDG'
        date: departure date in YYYY-MM-DD format
    """
    url = "https://skyscanner50.p.rapidapi.com/api/v1/searchFlights"
    headers = {
        "X-RapidAPI-Key": SKYSCANNER_API_KEY,
        "X-RapidAPI-Host": "skyscanner50.p.rapidapi.com"
    }
    params = {
        "origin": origin,
        "destination": destination,
        "date": date,
        "adults": "1",
        "currency": "USD"
    }

    response = requests.get(url, headers=headers, params=params)
    response.raise_for_status()
    data = response.json()

    itineraries = data.get("data", {}).get("itineraries", [])
    if not itineraries:
        return f"No flights found from {origin} to {destination} on {date}."

    results = []
    for flight in itineraries[:3]:
        price = flight.get("price", {}).get("formatted", "N/A")
        legs  = flight.get("legs", [{}])
        duration = legs[0].get("durationInMinutes", "N/A")
        stops = len(legs[0].get("stopCount", 0))
        results.append(f"- Price: {price} | Duration: {duration} min | Stops: {stops}")

    return f"Top flights from {origin} to {destination} on {date}:\n" + "\n".join(results)


# ── Tool 3: TripAdvisor Location Search ───────────────────────────────────────
@tool
def get_tripadvisor_attractions(city: str) -> str:
    """
    Get top attractions and rating data for a city from TripAdvisor.
    Args:
        city: city name e.g. 'Paris'
    """
    # Step 1: Search for the location ID
    search_url = "https://api.content.tripadvisor.com/api/v1/location/search"
    search_params = {
        "searchQuery": city,
        "category": "attractions",
        "language": "en",
        "key": TRIPADVISOR_API_KEY
    }
    search_resp = requests.get(search_url, params=search_params)
    search_resp.raise_for_status()
    locations = search_resp.json().get("data", [])

    if not locations:
        return f"No TripAdvisor data found for {city}."

    # Step 2: Get details for top 3 attractions
    results = []
    for loc in locations[:3]:
        loc_id   = loc.get("location_id")
        name     = loc.get("name", "Unknown")
        rating   = loc.get("rating", "N/A")
        category = loc.get("category", {}).get("localized_name", "Attraction")
        results.append(f"- {name} ({category}) | Rating: {rating}/5")

    return f"Top attractions in {city} (TripAdvisor):\n" + "\n".join(results)


# ── Tool 4: TripAdvisor Hotel Prices ──────────────────────────────────────────
@tool
def get_hotel_prices(city: str, checkin: str, checkout: str) -> str:
    """
    Get hotel price ranges for a city from TripAdvisor.
    Args:
        city: city name e.g. 'Barcelona'
        checkin: check-in date YYYY-MM-DD
        checkout: check-out date YYYY-MM-DD
    """
    search_url = "https://api.content.tripadvisor.com/api/v1/location/search"
    params = {
        "searchQuery": city,
        "category": "hotels",
        "language": "en",
        "key": TRIPADVISOR_API_KEY
    }
    resp = requests.get(search_url, params=params)
    resp.raise_for_status()
    hotels = resp.json().get("data", [])

    if not hotels:
        return f"No hotel data found for {city}."

    results = []
    for hotel in hotels[:3]:
        name   = hotel.get("name", "Unknown Hotel")
        rating = hotel.get("rating", "N/A")
        results.append(f"- {name} | Rating: {rating}/5")

    return f"Hotels in {city} ({checkin} → {checkout}):\n" + "\n".join(results)


# ── Destination Researcher Agent ──────────────────────────────────────────────
destination_researcher = Agent(
    name="Destination Researcher",
    model=OpenAIChat(id="gpt-4", api_key=OPENAI_API_KEY),
    tools=[web_search, get_flight_prices, get_tripadvisor_attractions, get_hotel_prices],
    description="You are an expert travel researcher. Your job is to compare multiple destinations "
                "and produce a clear, well-structured report to help a group decide where to travel.",
    instructions=[
        "When given a list of cities and travel dates, research EACH city thoroughly.",
        "For each city, gather: flight prices, top attractions, hotel options, and general travel insights.",
        "Use web_search for cultural tips, safety, and local highlights.",
        "Use get_flight_prices for estimated flight costs (use realistic IATA codes).",
        "Use get_tripadvisor_attractions for top-rated things to do.",
        "Use get_hotel_prices for accommodation cost estimates.",
        "Produce a formatted markdown report with a clear comparison table at the end.",
        "Be concise but thorough — the group needs actionable insights, not fluff.",
        "End with a recommendation of the best city based on value, attractions, and accessibility.",
    ],
    markdown=True,
    # show_tool_calls=True,
)


# ── Report Template Prompt ────────────────────────────────────────────────────
def build_research_prompt(cities: list[str], origin: str, travel_dates: dict) -> str:
    return f"""
Compare the following cities as potential group trip destinations:
Cities: {', '.join(cities)}

Travel details:
- Origin city/airport: {origin}
- Departure date: {travel_dates['departure']}
- Return date: {travel_dates['return']}
- Trip duration: {travel_dates['duration']} days

For each city, research and include:
1. ✈️ Flight costs from {origin}
2. 🏨 Hotel options and price range
3. 🎯 Top 3 attractions (TripAdvisor rated)
4. 🌍 Cultural highlights and travel tips (web search)
5. 💰 Estimated daily budget per person

End with:
- A comparison summary table (City | Flights | Hotels | Highlights | Est. Daily Budget)
- A final recommendation with reasoning
"""


# ── Run the Agent ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # ── Configure your trip here ──────────────────────────────────────────────
    CITIES       = ["Barcelona", "Lisbon", "Amsterdam"]
    ORIGIN       = "JFK"          # Your departure airport (IATA code)
    DEPARTURE    = "2025-06-15"
    RETURN_DATE  = "2025-06-22"
    DURATION     = 7

    travel_dates = {
        "departure": DEPARTURE,
        "return":    RETURN_DATE,
        "duration":  DURATION,
    }

    print("🔍 Destination Researcher Agent starting...\n")
    print(f"Comparing: {', '.join(CITIES)} | Origin: {ORIGIN} | {DEPARTURE} → {RETURN_DATE}\n")
    print("=" * 70)

    prompt = build_research_prompt(CITIES, ORIGIN, travel_dates)
    destination_researcher.print_response(prompt, stream=True)