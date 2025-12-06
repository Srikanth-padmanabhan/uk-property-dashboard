import os
import re
from typing import List, Dict, Optional

import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from groq import Groq
from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from starlette.middleware.sessions import SessionMiddleware

# ------------ ENV & GROQ SETUP ------------ #

load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

client: Optional[Groq] = None
if GROQ_API_KEY:
    client = Groq(api_key=GROQ_API_KEY)

# Simple demo login credentials
SESSION_SECRET_KEY = os.getenv("SESSION_SECRET_KEY", "change_me_please")
DEMO_USERNAME = os.getenv("DEMO_USERNAME", "demo@example.com")
DEMO_PASSWORD = os.getenv("DEMO_PASSWORD", "demo123")

# ------------ FASTAPI & TEMPLATES ------------ #

app = FastAPI()
app.add_middleware(SessionMiddleware, secret_key=SESSION_SECRET_KEY)

templates = Jinja2Templates(directory="templates")

# Common headers to look more like a real browser
DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-GB,en;q=0.9",
}

# ------------ SIMPLE AUTH HELPERS ------------ #

def get_current_user(request: Request) -> Optional[str]:
    return request.session.get("user")


def require_login(request: Request) -> Optional[RedirectResponse]:
    """
    If not logged in, return redirect to /login, else None.
    """
    user = get_current_user(request)
    if not user:
        return RedirectResponse(url="/login", status_code=302)
    return None


# ------------ FALLBACK SUMMARY (NO AI) ------------ #

def basic_fallback_summary(title: str, price: str, location: str) -> str:
    """
    Simple summary used when Groq AI is not available or fails.
    Always returns a short, human-readable block.
    """

    price_clean = price if price and price != "No price" else "a listed price"
    location_clean = location if location else "this area"

    # Tiny heuristic for "rating"
    rating = "Medium"
    risk = "Please review details, contracts, and local market conditions before deciding."

    return (
        f"Summary: Property '{title}' in {location_clean} with {price_clean}.\n"
        f"Investment rating: {rating}\n"
        f"Risk: {risk}"
    )


# ------------ AI ANALYSIS FUNCTION ------------ #

def ai_analyze_property(title: str, price: str, location: str) -> str:
    """
    Use Groq to generate a short analysis of a single property.
    Always returns some text:
    - Groq AI summary if available
    - Fallback summary if AI is off or fails
    """

    # If Groq is not configured, use fallback
    if client is None or not GROQ_API_KEY:
        return basic_fallback_summary(title, price, location)

    prompt = f"""
You are a UK real estate analyst.
Given the property details below, respond in this format:

Summary: (1–2 short lines)
Investment rating: (Low / Medium / High)
Risk: (1 short sentence)

Property:
- Title: {title}
- Price: {price}
- Location: {location}
"""

    try:
        completion = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {
                    "role": "system",
                    "content": "You are an expert UK property investment analyst.",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.4,
        )

        content = completion.choices[0].message.content
        if not content or not content.strip():
            # If AI returned empty string for some reason
            return basic_fallback_summary(title, price, location)

        return content
    except Exception as e:
        print("AI error:", e)
        # On any AI error, still return something
        return basic_fallback_summary(title, price, location)


# ------------ SCRAPER: SPAREROOM (MOBILE SITE) ------------ #

def scrape_spareroom(search_location: str) -> List[Dict]:
    """
    Scrape SpareRoom from the MOBILE site (m.spareroom.co.uk) to make parsing easier.

    NOTE:
    - Works best if search_location is a UK city like "London", "Manchester", "Birmingham", etc.
    - We turn location into a slug: "central london" -> "central_london"
    - We then hit: https://m.spareroom.co.uk/flatshare/<slug>
    """
    slug = search_location.strip().lower().replace(" ", "_")
    if not slug:
        slug = "london"

    url = f"https://m.spareroom.co.uk/flatshare/{slug}"
    response = requests.get(url, headers=DEFAULT_HEADERS, timeout=15)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")

    cards = soup.select("a[href*='/flatshare/']")

    results: List[Dict] = []

    for card in cards:
        text = " ".join(card.get_text(" ", strip=True).split())
        # We only care about items that actually look like an ad with a price
        if "pcm" not in text and "pw" not in text:
            continue

        # Title: take everything up to the first "£"
        price_pos = text.find("£")
        if price_pos != -1:
            title = text[:price_pos].strip()
        else:
            title = text

        # Price: like "£1,000 pcm" or "£825 - £1,100 pcm" or "£280 pw"
        m_price = re.search(r"£[0-9,]+(?:\s*-\s*£[0-9,]+)?\s*(?:pcm|pw)", text, re.I)
        price = m_price.group(0) if m_price else "No price"

        # Location: something like "Brixton (SW2)"
        m_loc = re.search(r"([A-Za-z ]+\([A-Z0-9]{2,}\))", text)
        location = m_loc.group(1) if m_loc else search_location

        href = card.get("href", "#")
        link = "https://m.spareroom.co.uk" + href if href.startswith("/") else href

        # Try to extract an image if available
        img_el = card.select_one("img")
        image_url = img_el.get("src") if img_el and img_el.get("src") else None

        # AI / fallback analysis – always returns some text
        analysis = ai_analyze_property(title, price, location)

        results.append(
            {
                "title": title,
                "price": price,
                "location": location,
                "link": link,
                "image_url": image_url,
                "source": "SpareRoom",
                "analysis": analysis,
            }
        )

        if len(results) >= 8:
            break

    return results


# ------------ SCRAPER: GUMTREE (ROBUST TEXT + IMAGE PARSING) ------------ #

def scrape_gumtree(search_location: str) -> List[Dict]:
    """
    Scrape Gumtree Residential Property To Rent.

    We map `search_location` to:
        https://www.gumtree.com/flats-houses/property-to-rent/uk/<slug>
    and then:
    - Find all <a> tags whose href contains "/p/"
    - Extract title, price, location from anchor text with regex
    - Try multiple attributes to get an image URL
    """
    slug = search_location.strip().lower().replace(" ", "-")
    if not slug or slug == "uk":
        url = "https://www.gumtree.com/flats-houses/property-to-rent/uk"
    else:
        url = f"https://www.gumtree.com/flats-houses/property-to-rent/uk/{slug}"

    response = requests.get(url, headers=DEFAULT_HEADERS, timeout=15)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")

    # Candidate anchors – property ads live under /p/ in the path
    anchors = soup.select("a[href*='/p/']")

    results: List[Dict] = []

    for a in anchors:
        href = a.get("href", "")
        # Filter to property ads (avoid menu etc)
        if "/p/" not in href:
            continue

        # Full visible text inside the anchor
        text = " ".join(a.get_text(" ", strip=True).split())
        if "£" not in text:
            continue  # probably not an actual listing

        # --- Price ---
        m_price = re.search(
            r"£[0-9,]+(?:\.[0-9]{2})?\s*(?:pm|pw|pcm)?", text, flags=re.I
        )
        price = m_price.group(0) if m_price else "No price"

        # --- Location ---
        # Something like "Wembley, London" or "Croydon, London"
        m_loc = re.search(
            r"([A-Z][A-Za-z' ]+,\s*[A-Z][A-Za-z]+)", text
        )
        location = m_loc.group(1) if m_loc else search_location

        # --- Title ---
        # Start from text before price, then clean prefixes and trailing location
        before_price = text[: m_price.start()] if m_price else text

        # Remove "Featured 10" etc
        before_price = re.sub(r"^Featured\s+\d+\s*", "", before_price, flags=re.I)
        # Remove leading image count like "10 "
        before_price = re.sub(r"^\d+\s+", "", before_price)
        # Remove trailing location, if present
        if m_loc:
            loc_text = m_loc.group(1)
            loc_idx = before_price.find(loc_text)
            if loc_idx != -1:
                before_price = before_price[:loc_idx]

        title = before_price.strip(" -|")
        if not title:
            title = "Gumtree listing"

        # --- Image (best effort) ---
        image_url: Optional[str] = None
        img_el = a.find("img")
        if img_el:
            for attr in ("src", "data-src", "data-srcset", "srcset"):
                val = img_el.get(attr)
                if val:
                    # If srcset-like, take the first URL
                    image_url = val.split()[0]
                    break

        # Build absolute link
        link = "https://www.gumtree.com" + href if href.startswith("/") else href

        # AI / fallback analysis – always returns some text
        analysis = ai_analyze_property(title, price, location)

        results.append(
            {
                "title": title,
                "price": price,
                "location": location,
                "link": link,
                "image_url": image_url,
                "source": "Gumtree",
                "analysis": analysis,
            }
        )

        if len(results) >= 8:
            break

    return results


# ------------ SCRAPER MAP ------------ #

SCRAPERS = {
    "spareroom": scrape_spareroom,
    "gumtree": scrape_gumtree,
}


# ------------ AUTH ROUTES ------------ #

@app.get("/login", response_class=HTMLResponse)
async def login_page(request: Request):
    """
    Show simple login form.
    """
    user = get_current_user(request)
    if user:
        return RedirectResponse(url="/", status_code=302)

    return templates.TemplateResponse(
        "login.html",
        {"request": request, "error": None},
    )


@app.post("/login", response_class=HTMLResponse)
async def login_submit(
    request: Request,
    username: str = Form(...),
    password: str = Form(...),
):
    """
    Handle login form submit.
    """
    if username == DEMO_USERNAME and password == DEMO_PASSWORD:
        request.session["user"] = username
        return RedirectResponse(url="/", status_code=302)

    return templates.TemplateResponse(
        "login.html",
        {"request": request, "error": "Invalid username or password"},
    )


@app.get("/logout")
async def logout(request: Request):
    """
    Clear session and redirect to login.
    """
    request.session.clear()
    return RedirectResponse(url="/login", status_code=302)


# ------------ ROUTES (PROTECTED DASHBOARD) ------------ #

@app.get("/", response_class=HTMLResponse)
async def get_dashboard(request: Request):
    """
    Initial page load with empty results.
    Only accessible if logged in.
    """
    redirect = require_login(request)
    if redirect:
        return redirect

    return templates.TemplateResponse(
        "dashboard.html",
        {
            "request": request,
            "properties_left": [],
            "properties_right": [],
            "left_site": "spareroom",
            "right_site": "gumtree",
            "search_location": "",
            "error_left": None,
            "error_right": None,
        },
    )


@app.post("/compare", response_class=HTMLResponse)
async def compare(
    request: Request,
    search_location: str = Form(...),
    left_site: str = Form("spareroom"),
    right_site: str = Form("gumtree"),
):
    """
    Handles form submit: scrapes both selected sites and renders UI.
    Only accessible if logged in.
    """
    redirect = require_login(request)
    if redirect:
        return redirect

    left_scraper = SCRAPERS.get(left_site)
    right_scraper = SCRAPERS.get(right_site)

    properties_left: List[Dict] = []
    properties_right: List[Dict] = []

    error_left: Optional[str] = None
    error_right: Optional[str] = None

    if left_scraper:
        try:
            properties_left = left_scraper(search_location)
        except Exception as e:
            error_left = f"Error scraping {left_site}: {e}"

    if right_scraper:
        try:
            properties_right = right_scraper(search_location)
        except Exception as e:
            error_right = f"Error scraping {right_site}: {e}"

    return templates.TemplateResponse(
        "dashboard.html",
        {
            "request": request,
            "properties_left": properties_left,
            "properties_right": properties_right,
            "left_site": left_site,
            "right_site": right_site,
            "search_location": search_location,
            "error_left": error_left,
            "error_right": error_right,
        },
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
