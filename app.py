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

# Base URL for OnTheMarket (we’ll vary the location slug)
ONTHEMARKET_BASE_URL = (
    "https://www.onthemarket.com/for-sale/property/{slug}/?view=map-list"
)

# Rightmove base
RIGHTMOVE_BASE = "https://www.rightmove.co.uk"

# Gumtree base
GUMTREE_BASE = "https://www.gumtree.com"

# SpareRoom base
SPAREROOM_BASE = "https://www.spareroom.co.uk"

# Default assumed yield (%) when we cannot calculate from listing data
DEFAULT_ASSUMED_YIELD = 5.0  # e.g. 5.00% gross as a generic UK assumption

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


def basic_fallback_summary(
    title: str,
    price: str,
    location: str,
    approx_yield: Optional[float] = None,
) -> str:
    """
    Simple summary used when Groq AI is not available or fails.
    Always returns a short, human-readable block.

    Yield behaviour:
    - If approx_yield is provided, show it as a numeric gross yield.
    - If not, show a generic assumed numeric yield, clearly labelled as an assumption.
    """

    price_clean = price if price and price != "No price" else "a listed price"
    location_clean = location if location else "this area"

    rating = "Medium"
    risk = (
        "Please review full details, local market data, and legal documents before deciding."
    )

    if approx_yield is not None:
        yield_val = approx_yield
        yield_line = (
            f"Yield: {yield_val:.2f}% (estimated gross based on simple price/rent data from the listing).\n"
        )
    else:
        yield_val = DEFAULT_ASSUMED_YIELD
        yield_line = (
            f"Yield: {yield_val:.2f}% gross "
            "(AI-style assumption for this type of UK investment; not calculated from this specific listing).\n"
        )

    return (
        f"Summary: Property '{title}' in {location_clean} with {price_clean}.\n"
        f"Investment rating: {rating}\n"
        f"{yield_line}"
        f"Risk: {risk}"
    )


# ------------ AI ANALYSIS FUNCTION (IMPROVED) ------------ #


def ai_analyze_property(
    title: str,
    price: str,
    location: str,
    extra_details: Optional[Dict[str, str]] = None,
    approx_yield: Optional[float] = None,
) -> str:
    """
    Use Groq to generate a short, professional analysis of a single property.

    Always returns some text:
    - Groq AI summary if available
    - Fallback summary if AI is off or fails

    extra_details:
        Optional dict with richer structured data (beds, baths, EPC, tenure, etc.).

    approx_yield:
        Approximate gross yield (%) if calculated from annual rent and purchase price.
        When provided, the AI MUST display it as a percentage in the Yield line.
    """

    # If AI client not available, fall back
    if client is None or not GROQ_API_KEY:
        return basic_fallback_summary(title, price, location, approx_yield)

    # Turn extra details into a readable bullet-style block for the model
    extra_block = ""
    if extra_details:
        lines = []
        for k, v in extra_details.items():
            if not v:
                continue
            if isinstance(v, list):
                if not v:
                    continue
                preview = ", ".join(v[:6])
                lines.append(f"- {k}: {preview}")
            else:
                lines.append(f"- {k}: {v}")
        if lines:
            extra_block = "\nAdditional structured details:\n" + "\n".join(lines)

    # Hint about yield that the model can use
    if approx_yield is not None:
        yield_hint_line = (
            f"- Approximate gross yield (pre-calculated): {approx_yield:.2f}% "
            f"(based on available price and rent data). "
            f"You MUST reuse this exact number in the Yield line."
        )
    else:
        yield_hint_line = (
            "- No numeric yield has been calculated from the listing. "
            f"You MUST still provide a single numeric assumed gross yield in the Yield line, "
            f"for example '{DEFAULT_ASSUMED_YIELD:.2f}% gross'. "
            "Clearly label it as an AI assumption and say it is NOT calculated from this listing."
        )

    prompt = f"""
You are a senior UK real estate investment analyst.

Audience: a non-expert investor.
Style: clear, concise British English.
Tone: professional, calm and balanced. No emojis, no bullet points.

Keep the WHOLE answer under 80 words.

Return your answer in EXACTLY this format (four lines, in this order):

Summary: <1–2 short sentences describing the property, who it might suit, and the investment angle>
Investment rating: <Low / Medium / High> – <very short justification>
Yield: <either a precise percentage like "5.80% (estimated gross based on listing data)"
        OR a single assumed number like
        "5.00% gross (AI assumption for this type of property and area; not calculated from this listing)">
Risk: <1 short sentence about the main risk or key thing to double-check>

VERY IMPORTANT – Yield rules (you MUST follow these):
1) If I give you an approximate gross yield value below, you MUST:
   - Use that exact number (do not round differently).
   - Use the format:
     "Yield: X.YZ% (estimated gross based on listing data)"
2) If I do NOT give an approximate yield:
   - You MUST still complete the Yield line.
   - Give a single numeric assumed gross yield (e.g. "5.00% gross").
   - Clearly label it as an AI assumption and say it is NOT calculated from this listing.
3) Never leave the Yield line blank.
4) Never say "Not enough data from this listing to calculate reliably" – instead, give a numeric assumption.

When writing the summary, try to:
- Mention property type, basic size and location.
- Highlight key investment hooks (e.g. chain-free, new build, EPC rating, yield level, or area demand).
- Keep the language simple and free of jargon.

Property data from the site:
- Title: {title}
- Price or rent: {price}
- Location: {location}
{extra_block}

Internal helper for you (do not repeat this wording; just use it if helpful):
{yield_hint_line}
"""

    try:
        completion = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are an expert UK property investment analyst. "
                        "Be precise, balanced and easy to understand. "
                        "Always follow the requested output format exactly: "
                        "four lines, starting with 'Summary:', 'Investment rating:', 'Yield:', 'Risk:'."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.4,
        )

        content = completion.choices[0].message.content
        if not content or not content.strip():
            return basic_fallback_summary(title, price, location, approx_yield)

        content = content.strip()
        lines = content.splitlines()

        # --------- ENFORCE YIELD LINE (WITH NUMERIC) ---------
        def has_percent(s: str) -> bool:
            return re.search(r"\d+(\.\d+)?\s*%", s) is not None

        new_lines = []
        yield_line_found = False

        for line in lines:
            if line.strip().lower().startswith("yield:"):
                yield_line_found = True

                # CASE 1: We have a calculated approx_yield from listing data
                if approx_yield is not None:
                    target_yield_str = f"{approx_yield:.2f}%"
                    target_line = (
                        f"Yield: {target_yield_str} (estimated gross based on listing data)"
                    )
                    new_lines.append(target_line)

                # CASE 2: No approx_yield -> ALWAYS use DEFAULT_ASSUMED_YIELD,
                # regardless of what the model wrote, so it matches the badge.
                else:
                    assumed_str = f"{DEFAULT_ASSUMED_YIELD:.2f}%"
                    target_line = (
                        f"Yield: {assumed_str} gross "
                        "(AI assumption for this type of property and area; not calculated from this listing)"
                    )
                    new_lines.append(target_line)
            else:
                new_lines.append(line)

        # If model forgot Yield line completely, add one ourselves
        if not yield_line_found:
            if approx_yield is not None:
                target_yield_str = f"{approx_yield:.2f}%"
                target_line = (
                    f"Yield: {target_yield_str} (estimated gross based on listing data)"
                )
            else:
                assumed_str = f"{DEFAULT_ASSUMED_YIELD:.2f}%"
                target_line = (
                    f"Yield: {assumed_str} gross "
                    "(AI assumption for this type of property and area; not calculated from this listing)"
                )
            new_lines.append(target_line)

        # Ensure we end up with exactly 4 lines: Summary, Investment rating, Yield, Risk
        summary = next((l for l in new_lines if l.startswith("Summary:")), None)
        rating = next(
            (l for l in new_lines if l.startswith("Investment rating:")), None
        )
        yield_line_final = next((l for l in new_lines if l.startswith("Yield:")), None)
        risk = next((l for l in new_lines if l.startswith("Risk:")), None)

        final_lines = []
        if summary:
            final_lines.append(summary)
        if rating:
            final_lines.append(rating)
        if yield_line_final:
            final_lines.append(yield_line_final)
        if risk:
            final_lines.append(risk)

        if len(final_lines) >= 3:
            content = "\n".join(final_lines[:4])
        else:
            content = "\n".join(new_lines[:4])

        return content
    except Exception as e:
        print("AI error:", e)
        return basic_fallback_summary(title, price, location, approx_yield)


# ------------ HELPER: NORMALISE IMAGE URL ------------ #


def normalise_image_url(url: Optional[str], base: str) -> Optional[str]:
    """
    Clean up image URLs:
    - If starts with // -> prefix https:
    - If starts with /  -> prefix the given base
    - If looks like background-image: url("..."), strip wrapper.
    """
    if not url:
        return None

    url = url.strip().strip('"').strip("'")

    # Handle background-image: url(...)
    m = re.search(r"url\((['\"]?)(.+?)\1\)", url)
    if m:
        url = m.group(2).strip().strip('"').strip("'")

    if url.startswith("//"):
        url = "https:" + url
    elif url.startswith("/"):
        url = base.rstrip("/") + url

    return url


def extract_image_from_element(root, base: str) -> Optional[str]:
    """
    Try multiple attributes commonly used for lazy-loaded images.
    root: BeautifulSoup element (e.g. an <a> or <div>)
    """
    if root is None:
        return None

    img_el = root.find("img")
    if not img_el:
        return None

    candidate_attrs = (
        "src",
        "data-src",
        "data-srcset",
        "srcset",
        "data-lazy",
        "data-lazy-src",
        "data-original",
    )

    for attr in candidate_attrs:
        val = img_el.get(attr)
        if val:
            # srcset could be multiple, so take the first URL token
            first = val.split(",")[0].strip().split()[0]
            if first:
                return normalise_image_url(first, base)

    return None


# ------------ SPECIAL IMAGE EXTRACTOR FOR ONTHEMARKET ------------ #


def extract_onthemarket_image(anchor, base: str) -> Optional[str]:
    """
    OnTheMarket uses a mix of <picture>, <img srcset>, and sometimes background-image.
    This walks up parents and looks for images/backgrounds,
    skipping obvious logos/agent images.
    """

    if anchor is None:
        return None

    containers = [anchor]
    parent = anchor
    for _ in range(5):
        if parent.parent:
            parent = parent.parent
            containers.append(parent)
        else:
            break

    skip_keywords = [
        "logo",
        "onthemarket",
        "agent",
        "branch",
        "office",
        "icon",
        "placeholder",
        "brand",
    ]

    candidate_urls: List[str] = []

    for container in containers:
        # 1) <img> tags
        for img in container.find_all("img"):
            alt = (img.get("alt") or "").lower()
            if any(k in alt for k in skip_keywords):
                continue

            for attr in (
                "src",
                "data-src",
                "data-srcset",
                "srcset",
                "data-lazy",
                "data-lazy-src",
                "data-original",
            ):
                val = img.get(attr)
                if not val:
                    continue

                # srcset can be "url1 1x, url2 2x"
                first_val = val.split(",")[0].strip().split()[0]
                if first_val:
                    candidate_urls.append(first_val)
                    break  # move to next <img>

        # 2) <source> tags in <picture>
        for source in container.find_all("source"):
            srcset = source.get("srcset") or source.get("data-srcset")
            if not srcset:
                continue
            first_val = srcset.split(",")[0].strip().split()[0]
            if first_val:
                candidate_urls.append(first_val)

        # 3) background-image in style attributes
        for node in container.find_all(["div", "span"], style=True):
            style = node.get("style", "")
            m = re.search(r"background-image:\s*url\((['\"]?)(.+?)\1\)", style)
            if m:
                bg_url = m.group(2).strip()
                candidate_urls.append(bg_url)

    # Deduplicate
    seen = set()
    cleaned_candidates: List[str] = []
    for raw in candidate_urls:
        if raw and raw not in seen:
            seen.add(raw)
            cleaned_candidates.append(raw)

    # Choose first candidate that doesn't look like logo/icon
    for raw in cleaned_candidates:
        lower = raw.lower()
        if any(k in lower for k in skip_keywords):
            continue
        return normalise_image_url(raw, base)

    if cleaned_candidates:
        return normalise_image_url(cleaned_candidates[0], base)

    return None


# ------------ PRICE & RENT PARSERS ------------ #


def parse_price_to_number(price_str: Optional[str]) -> Optional[float]:
    """
    Convert a price like '£160,000' or '£160000.00' into a float.
    """
    if not price_str:
        return None

    m = re.search(r"£\s*([0-9,]+(?:\.[0-9]{1,2})?)", price_str)
    if not m:
        return None

    num_str = m.group(1).replace(",", "")
    try:
        return float(num_str)
    except ValueError:
        return None


# ------------ ONTHEMARKET DETAILS PARSER (EXTRA INFO) ------------ #


def parse_onthemarket_details(details_url: str) -> Dict[str, Optional[str]]:
    """
    Fetch an individual OnTheMarket property details page and extract richer info.
    """

    info: Dict[str, Optional[str]] = {
        "address": None,
        "property_type": None,
        "beds": None,
        "baths": None,
        "floor_area_sq_ft": None,
        "epc_rating": None,
        "tenure": None,
        "council_tax_band": None,
        "broadband": None,
        "chain_free": None,
        "reduced": None,
        "new_build": None,
        "features": None,
        "price": None,
        "annual_rent": None,
        "monthly_rent": None,
    }

    try:
        resp = requests.get(details_url, headers=DEFAULT_HEADERS, timeout=20)
        resp.raise_for_status()
    except Exception as e:
        print("OnTheMarket detail error:", e)
        return info

    soup = BeautifulSoup(resp.text, "html.parser")

    text = soup.get_text("\n", strip=True)
    lines_raw = [ln for ln in text.split("\n") if ln.strip()]
    lines = [re.sub(r"^#+\s*", "", ln.strip()) for ln in lines_raw]
    lower_lines = [ln.lower() for ln in lines]

    # Price
    m_price = re.search(r"£\s*[0-9,]+(?:\.[0-9]{2})?", text)
    if m_price:
        info["price"] = m_price.group(0).replace("£ ", "£")

    # Annual rent
    m_annual_rent = re.search(
        r"£\s*([0-9,]+)\s*(?:per annum|p\.?\s*a\.?|pa\b)", text, flags=re.I
    )
    if m_annual_rent:
        info["annual_rent"] = m_annual_rent.group(1).replace(",", "")

    # Monthly rent
    m_monthly_rent = re.search(
        r"£\s*([0-9,]+)\s*(?:pcm|per calendar month|per month|pm)\b",
        text,
        flags=re.I,
    )
    if m_monthly_rent:
        info["monthly_rent"] = m_monthly_rent.group(1).replace(",", "")

    # Property type + address
    title_idx: Optional[int] = None
    for i, ln in enumerate(lower_lines):
        if "for sale" in ln and "bed" in ln:
            title_idx = i
            break

    if title_idx is not None:
        info["property_type"] = lines[title_idx]
        if title_idx + 1 < len(lines):
            addr_line = lines[title_idx + 1]
            if "," in addr_line:
                info["address"] = addr_line

    # Beds, baths, floor, EPC
    m_beds = re.search(r"(\d+)\s*beds?\b", text, flags=re.I)
    if m_beds:
        info["beds"] = m_beds.group(1)

    m_baths = re.search(r"(\d+)\s*baths?\b", text, flags=re.I)
    if m_baths:
        info["baths"] = m_baths.group(1)

    m_floor = re.search(r"([0-9,]+)\s*sq\s*ft", text, flags=re.I)
    if m_floor:
        info["floor_area_sq_ft"] = m_floor.group(1).replace(",", "")

    m_epc = re.search(r"EPC rating:\s*([A-G][A-G]?)", text, flags=re.I)
    if m_epc:
        info["epc_rating"] = m_epc.group(1).upper()

    # Key information
    for ln in lines:
        if ln.startswith("Tenure:"):
            info["tenure"] = ln.split(":", 1)[1].strip()
        elif ln.startswith("Council tax:"):
            info["council_tax_band"] = ln.split(":", 1)[1].strip()
        elif ln.startswith("Broadband:"):
            info["broadband"] = ln.split(":", 1)[1].strip()

    # Flags
    lower_text = text.lower()
    if "chain-free" in lower_text or "chain free" in lower_text:
        info["chain_free"] = "Yes"
    if "reduced < 14 days" in lower_text or "reduced" in lower_text:
        info["reduced"] = "Yes"
    if "new build" in lower_text:
        info["new_build"] = "Yes"

    # Features
    features: List[str] = []
    in_features = False
    for ln in lines:
        low = ln.lower()
        if "features and description" in low:
            in_features = True
            continue
        if in_features:
            if low.startswith("video tours") or low.startswith("property information"):
                break
            if ln.startswith("*") or ln.startswith("•"):
                feat = ln.lstrip("*• ").strip()
                if feat:
                    features.append(feat)

    if features:
        info["features"] = ", ".join(features)

    return info


# ------------ SCRAPER: ONTHEMARKET (FOR SALE, RICH DETAILS) ------------ #


def scrape_onthemarket(search_location: str) -> List[Dict]:
    """
    Scrape OnTheMarket 'for sale' properties and build rich property dicts.
    """
    slug = search_location.strip().lower().replace(" ", "-") or "london"
    base = "https://www.onthemarket.com"
    url = ONTHEMARKET_BASE_URL.format(slug=slug)

    response = requests.get(url, headers=DEFAULT_HEADERS, timeout=20)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")
    anchors = soup.select("a[href*='/details/']")

    results: List[Dict] = []

    for a in anchors:
        href = a.get("href", "")
        if "/details/" not in href:
            continue

        text = " ".join(a.get_text(" ", strip=True).split())
        if not text:
            continue

        m_price = re.search(r"£[0-9,]+(?:\.[0-9]{2})?", text)
        list_price = m_price.group(0) if m_price else "No price"

        if m_price:
            before_price = text[: m_price.start()]
        else:
            before_price = text

        words = before_price.split()
        short_title = " ".join(words[:12]) if words else "OnTheMarket listing"

        m_loc = re.search(r"in\s+([A-Za-z ,'-]+)", text)
        location = m_loc.group(1).strip() if m_loc else search_location

        image_url = extract_onthemarket_image(a, base)
        if not image_url:
            image_url = extract_image_from_element(a, base)

        link = base + href if href.startswith("/") else href

        details = parse_onthemarket_details(link)

        final_price = details.get("price") or list_price
        final_title = details.get("property_type") or short_title
        final_location = details.get("address") or location

        analysis_extras = {
            "Property type": details.get("property_type"),
            "Address": details.get("address"),
            "Beds": details.get("beds"),
            "Baths": details.get("baths"),
            "Floor area (sq ft)": details.get("floor_area_sq_ft"),
            "EPC rating": details.get("epc_rating"),
            "Tenure": details.get("tenure"),
            "Council tax": details.get("council_tax_band"),
            "Broadband": details.get("broadband"),
            "Chain-free": details.get("chain_free"),
            "Reduced recently": details.get("reduced"),
            "New build": details.get("new_build"),
            "Key features": details.get("features"),
            "Annual rent (if any)": details.get("annual_rent"),
            "Monthly rent (if any)": details.get("monthly_rent"),
        }

        price_num = parse_price_to_number(final_price)
        annual_rent: Optional[float] = None

        if details.get("annual_rent"):
            try:
                annual_rent = float(details["annual_rent"])
            except ValueError:
                annual_rent = None
        elif details.get("monthly_rent"):
            try:
                monthly = float(details["monthly_rent"])
                annual_rent = monthly * 12.0
            except ValueError:
                annual_rent = None

        approx_yield: Optional[float] = None
        if price_num and annual_rent and price_num > 0:
            approx_yield = (annual_rent / price_num) * 100.0

        analysis = ai_analyze_property(
            title=final_title,
            price=final_price,
            location=final_location,
            extra_details=analysis_extras,
            approx_yield=approx_yield,
        )

        if approx_yield is not None:
            yield_value = approx_yield
            yield_is_assumed = False
        else:
            yield_value = DEFAULT_ASSUMED_YIELD
            yield_is_assumed = True

        yield_display = f"{yield_value:.2f}%"

        results.append(
            {
                "title": final_title,
                "price": final_price,
                "location": final_location,
                "link": link,
                "image_url": image_url,
                "source": "OnTheMarket",
                "analysis": analysis,
                "yield_display": yield_display,
                "yield_is_assumed": yield_is_assumed,
                "address": details.get("address"),
                "beds": details.get("beds"),
                "baths": details.get("baths"),
                "floor_area_sq_ft": details.get("floor_area_sq_ft"),
                "epc_rating": details.get("epc_rating"),
                "tenure": details.get("tenure"),
                "council_tax_band": details.get("council_tax_band"),
                "broadband": details.get("broadband"),
                "chain_free": details.get("chain_free"),
                "reduced": details.get("reduced"),
                "new_build": details.get("new_build"),
                "features": details.get("features"),
                "annual_rent": details.get("annual_rent"),
                "monthly_rent": details.get("monthly_rent"),
                "approx_yield": approx_yield,
            }
        )

        if len(results) >= 8:
            break

    return results


# ------------ RIGHTMOVE HELPERS & SCRAPER ------------ #


def build_rightmove_slug(location: str) -> str:
    """
    Convert user input like:
      'london'          -> 'London'
      'central london'  -> 'Central-London'
      'city of london'  -> 'City-Of-London'
      'm32'             -> 'M32'
    to match Rightmove URL style: /property-for-sale/{slug}.html
    """
    loc = location.strip()
    loc = re.sub(r"[^A-Za-z0-9\s-]", "", loc)
    loc = re.sub(r"\s+", "-", loc)
    slug = loc.title()
    return slug or "London"


def scrape_rightmove(search_location: str) -> List[Dict]:
    """
    Scrape Rightmove 'for sale' properties for a given location slug.
    """
    slug = build_rightmove_slug(search_location)
    url = f"{RIGHTMOVE_BASE}/property-for-sale/{slug}.html"

    response = requests.get(url, headers=DEFAULT_HEADERS, timeout=20)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")

    anchors = soup.find_all("a", href=lambda x: x and "/properties/" in x)

    results: List[Dict] = []

    for a in anchors:
        href = a.get("href", "")
        if "/properties/" not in href:
            continue

        text = " ".join(a.get_text(" ", strip=True).split())
        if not text:
            continue

        m_price = re.search(r"£[0-9,]+(?:\.[0-9]{2})?", text)
        price = m_price.group(0) if m_price else "No price"

        if m_price:
            before_price = text[: m_price.start()]
        else:
            before_price = text

        words = before_price.split()
        short_title = " ".join(words[:12]) if words else "Rightmove listing"

        m_loc = re.search(r"in\s+([A-Za-z ,'-]+)", text)
        location = m_loc.group(1).strip() if m_loc else search_location

        image_url = extract_image_from_element(a, RIGHTMOVE_BASE)

        link = RIGHTMOVE_BASE + href if href.startswith("/") else href

        analysis_extras = {
            "Raw snippet": before_price,
        }

        approx_yield = None  # we don't have rent from Rightmove in this scraper

        analysis = ai_analyze_property(
            title=short_title,
            price=price,
            location=location,
            extra_details=analysis_extras,
            approx_yield=approx_yield,
        )

        yield_value = DEFAULT_ASSUMED_YIELD
        yield_is_assumed = True
        yield_display = f"{yield_value:.2f}%"

        results.append(
            {
                "title": short_title,
                "price": price,
                "location": location,
                "link": link,
                "image_url": image_url,
                "source": "Rightmove",
                "analysis": analysis,
                "yield_display": yield_display,
                "yield_is_assumed": yield_is_assumed,
                "address": None,
                "beds": None,
                "baths": None,
                "floor_area_sq_ft": None,
                "epc_rating": None,
                "tenure": None,
                "council_tax_band": None,
                "broadband": None,
                "chain_free": None,
                "reduced": None,
                "new_build": None,
                "features": None,
                "annual_rent": None,
                "monthly_rent": None,
                "approx_yield": approx_yield,
            }
        )

        if len(results) >= 8:
            break

    return results


# ------------ GUMTREE SCRAPER (SIMPLE) ------------ #


def build_gumtree_slug(location: str) -> str:
    """
    Build a simple Gumtree slug, e.g. 'central london' -> 'central-london'.
    """
    loc = location.strip().lower()
    loc = re.sub(r"[^a-z0-9\s-]", "", loc)
    loc = re.sub(r"\s+", "-", loc)
    return loc or "london"


def scrape_gumtree(search_location: str) -> List[Dict]:
    """
    Scrape Gumtree property-for-sale listings in a simple way.
    This is a best-effort scraper and may need updating if Gumtree changes layout.
    """
    slug = build_gumtree_slug(search_location)
    url = f"{GUMTREE_BASE}/property-for-sale/{slug}"

    response = requests.get(url, headers=DEFAULT_HEADERS, timeout=20)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")

    # Look for main listing links
    anchors = soup.find_all("a", href=lambda x: x and "/p/" in x)

    results: List[Dict] = []

    for a in anchors:
        href = a.get("href", "")
        if "/p/" not in href:
            continue

        text = " ".join(a.get_text(" ", strip=True).split())
        if not text:
            continue

        # Price (Gumtree often shows something like "£200,000"
        m_price = re.search(r"£[0-9,]+(?:\.[0-9]{2})?", text)
        price = m_price.group(0) if m_price else "No price"

        if m_price:
            before_price = text[: m_price.start()]
        else:
            before_price = text

        words = before_price.split()
        short_title = " ".join(words[:12]) if words else "Gumtree listing"

        # Gumtree may not have "in <location>" in the snippet; fallback to search_location
        m_loc = re.search(r"in\s+([A-Za-z ,'-]+)", text)
        location = m_loc.group(1).strip() if m_loc else search_location

        image_url = extract_image_from_element(a, GUMTREE_BASE)

        link = GUMTREE_BASE + href if href.startswith("/") else href

        analysis_extras = {
            "Raw snippet": before_price,
        }

        approx_yield = None  # No purchase price + rent combo here, so use assumed yield

        analysis = ai_analyze_property(
            title=short_title,
            price=price,
            location=location,
            extra_details=analysis_extras,
            approx_yield=approx_yield,
        )

        yield_value = DEFAULT_ASSUMED_YIELD
        yield_is_assumed = True
        yield_display = f"{yield_value:.2f}%"

        results.append(
            {
                "title": short_title,
                "price": price,
                "location": location,
                "link": link,
                "image_url": image_url,
                "source": "Gumtree",
                "analysis": analysis,
                "yield_display": yield_display,
                "yield_is_assumed": yield_is_assumed,
                "address": None,
                "beds": None,
                "baths": None,
                "floor_area_sq_ft": None,
                "epc_rating": None,
                "tenure": None,
                "council_tax_band": None,
                "broadband": None,
                "chain_free": None,
                "reduced": None,
                "new_build": None,
                "features": None,
                "annual_rent": None,
                "monthly_rent": None,
                "approx_yield": approx_yield,
            }
        )

        if len(results) >= 8:
            break

    return results


# ------------ SPAREROOM SCRAPER (ROOMS TO LET) ------------ #


def build_spareroom_slug(location: str) -> str:
    """
    Build a simple SpareRoom slug, e.g. 'central london' -> 'central-london'.
    """
    loc = location.strip().lower()
    loc = re.sub(r"[^a-z0-9\s-]", "", loc)
    loc = re.sub(r"\s+", "-", loc)
    return loc or "london"


def scrape_spareroom(search_location: str) -> List[Dict]:
    """
    Scrape SpareRoom flatshare listings in a simple way.
    This is focused on rooms to let (rental), so yield is assumed.
    """
    slug = build_spareroom_slug(search_location)
    url = f"{SPAREROOM_BASE}/flatshare/{slug}"

    response = requests.get(url, headers=DEFAULT_HEADERS, timeout=20)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")

    # Many SpareRoom results link to 'flatshare_detail.pl' or similar
    anchors = soup.find_all(
        "a", href=lambda x: x and "flatshare" in x and "detail" in x
    )

    results: List[Dict] = []

    for a in anchors:
        href = a.get("href", "")
        if "flatshare" not in href:
            continue

        text = " ".join(a.get_text(" ", strip=True).split())
        if not text:
            continue

        # Rent price like '£750 pcm'
        m_price = re.search(
            r"£[0-9,]+(?:\.[0-9]{2})?\s*(?:pcm|per month|pm)", text, flags=re.I
        )
        if not m_price:
            m_price = re.search(r"£[0-9,]+(?:\.[0-9]{2})?", text)
        price = m_price.group(0) if m_price else "No price"

        if m_price:
            before_price = text[: m_price.start()]
        else:
            before_price = text

        words = before_price.split()
        short_title = " ".join(words[:12]) if words else "SpareRoom listing"

        m_loc = re.search(r"in\s+([A-Za-z ,'-]+)", text)
        location = m_loc.group(1).strip() if m_loc else search_location

        image_url = extract_image_from_element(a, SPAREROOM_BASE)

        link = SPAREROOM_BASE + href if href.startswith("/") else href

        analysis_extras = {
            "Raw snippet": before_price,
            "Note": "Room-to-let listing from SpareRoom (rental).",
        }

        approx_yield = None  # rental listing, no purchase price

        analysis = ai_analyze_property(
            title=short_title,
            price=price,
            location=location,
            extra_details=analysis_extras,
            approx_yield=approx_yield,
        )

        yield_value = DEFAULT_ASSUMED_YIELD
        yield_is_assumed = True
        yield_display = f"{yield_value:.2f}%"

        results.append(
            {
                "title": short_title,
                "price": price,
                "location": location,
                "link": link,
                "image_url": image_url,
                "source": "SpareRoom",
                "analysis": analysis,
                "yield_display": yield_display,
                "yield_is_assumed": yield_is_assumed,
                "address": None,
                "beds": None,
                "baths": None,
                "floor_area_sq_ft": None,
                "epc_rating": None,
                "tenure": None,
                "council_tax_band": None,
                "broadband": None,
                "chain_free": None,
                "reduced": None,
                "new_build": None,
                "features": None,
                "annual_rent": None,
                "monthly_rent": None,
                "approx_yield": approx_yield,
            }
        )

        if len(results) >= 8:
            break

    return results


# ------------ SCRAPER MAP (ONTHEMARKET + RIGHTMOVE + GUMTREE + SPAREROOM) ------------ #

SCRAPERS = {
    "onthemarket": scrape_onthemarket,
    "rightmove": scrape_rightmove,
    "gumtree": scrape_gumtree,
    "spareroom": scrape_spareroom,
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
        "dashboard.html",  # updated name
        {
            "request": request,
            "properties": [],
            "site": "onthemarket",
            "search_location": "",
            "error": None,
        },
    )


@app.post("/compare", response_class=HTMLResponse)
async def compare(
    request: Request,
    search_location: str = Form(...),
    site: str = Form("onthemarket"),
):
    """
    Handles form submit: scrapes the selected site and renders UI.
    Only accessible if logged in.
    """
    redirect = require_login(request)
    if redirect:
        return redirect

    scraper = SCRAPERS.get(site)

    properties: List[Dict] = []
    error: Optional[str] = None

    if scraper:
        try:
            properties = scraper(search_location)
        except Exception as e:
            error = f"Error scraping {site}: {e}"
    else:
        error = f"Unknown site: {site}"

    return templates.TemplateResponse(
        "dashboard.html",  # updated name
        {
            "request": request,
            "properties": properties,
            "site": site,
            "search_location": search_location,
            "error": error,
        },
    )


if __name__ == "__main__":
    import uvicorn

    # Make sure the module name here matches your filename (e.g. "app:app")
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
