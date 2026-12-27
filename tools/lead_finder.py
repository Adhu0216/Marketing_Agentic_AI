import os
import re
import json
import requests

from collections import Counter
from urllib.parse import urlparse
from datetime import datetime, timezone
from dotenv import load_dotenv
from langchain_core.tools import tool

load_dotenv()

FIRECRAWL_API_KEY = os.getenv("FIRECRAWL_API_KEY")
BASE_URL = "https://api.firecrawl.dev/v2"

# Sites that Firecrawl cannot scrape or that do not list business contacts
SKIP_DOMAINS = ("justdial.com", "facebook.com", "instagram.com", "youtube.com")

MAX_PAGES = 5  # limits the Firecrawl credits used by one request

# The fields Firecrawl must extract for every business on a page
BUSINESS_SCHEMA = {
    "type": "object",
    "properties": {
        "businesses": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "address": {"type": "string"},
                    "phone": {"type": "string"},
                    "email": {"type": "string"},
                    "website": {"type": "string"},
                },
                "required": ["name"],
            },
        }
    },
    "required": ["businesses"],
}


# ============================================================
# FIRECRAWL API
# ============================================================

def firecrawl_request(endpoint: str, payload: dict) -> dict:

    if not FIRECRAWL_API_KEY:
        raise ValueError("FIRECRAWL_API_KEY is missing.")

    response = requests.post(
        f"{BASE_URL}/{endpoint}",
        headers={
            "Authorization": f"Bearer {FIRECRAWL_API_KEY}",
            "Content-Type": "application/json"
        },
        json=payload,
        timeout=120
    )

    response.raise_for_status()

    result = response.json()

    if not result.get("success"):
        raise RuntimeError("Firecrawl request failed.")

    return result


def search_web(query: str, limit: int) -> list:

    result = firecrawl_request("search", {"query": query, "limit": limit})

    data = result.get("data", {})

    if isinstance(data, dict):
        return data.get("web", [])

    return data if isinstance(data, list) else []


def scrape_page(url: str, business_category: str, location: str) -> dict:
    """Return the page text and the list of businesses found on it."""

    result = firecrawl_request(
        "scrape",
        {
            "url": url,
            "formats": [
                "markdown",
                {
                    "type": "json",
                    "schema": BUSINESS_SCHEMA,
                    "prompt": (
                        f"List every business of type '{business_category}' "
                        f"located in {location}. Give each business only its "
                        "own contact details as written on the page. Do not "
                        "use the listing website's phone or email. Leave a "
                        "field empty if it is not on the page. Never guess."
                    ),
                },
            ],
        }
    )

    return result.get("data", {})


# ============================================================
# VALIDATE THE EXTRACTED DETAILS
# ============================================================

def clean_phone(phone: str, page_text: str) -> str:
    """Keep a phone number only if it is real and written on the page."""

    number = re.sub(r"\D", "", phone or "")[-10:]

    if len(number) < 8:
        return ""

    # Placeholders such as 9876543210 or 9999999999
    if number in "98765432109876543210" or number in "12345678901234567890":
        return ""

    if number.startswith(("98765432", "87654321", "12345678")) or len(set(number)) <= 2:
        return ""

    page_digits = re.sub(r"(?<=\d)[\s\-().]+(?=\d)", "", page_text)

    return phone.strip() if number in page_digits else ""


def clean_email(email: str, page_text: str) -> str:
    """Keep an email only if it is written on the page."""

    email = (email or "").strip().lower()

    if "@" not in email or "example." in email:
        return ""

    return email if email in page_text.lower() else ""


def leads_from_page(page: dict, source_url: str) -> list:

    page_text = page.get("markdown") or ""
    businesses = (page.get("json") or {}).get("businesses") or []
    leads = []

    for business in businesses:

        name = (business.get("name") or "").strip()

        if not name:
            continue

        leads.append({
            "business_name": name,
            "address": (business.get("address") or "").strip(),
            "phone": clean_phone(business.get("phone"), page_text),
            "email": clean_email(business.get("email"), page_text),
            "website": (business.get("website") or "").strip(),
            "source_url": source_url,
            "phone_source_url": "",
            "email_source_url": "",
        })

    # The same number on several businesses belongs to the listing site
    for field in ("phone", "email"):
        counts = Counter(lead[field] for lead in leads if lead[field])

        for lead in leads:
            if counts[lead[field]] > 1:
                lead[field] = ""

            # Record which page each contact detail came from
            if lead[field]:
                lead[f"{field}_source_url"] = source_url

    return leads


def add_lead(leads: dict, lead: dict):
    """Add a lead, or fill the missing details of one already found."""

    key = re.sub(r"\W", "", lead["business_name"].lower())

    if key not in leads:
        leads[key] = lead
        return

    for field, value in lead.items():
        if not leads[key][field]:
            leads[key][field] = value


# ============================================================
# MAIN LEAD GENERATION TOOL
# ============================================================

@tool
def find_business_leads(
    business_category: str,
    location: str,
    max_leads: int = 10
) -> str:
    """
    Find potential business leads using Firecrawl.

    Returns each business's name, address, phone, email, website
    and the page where the details were found. Details that are
    not published are returned as "not_found".

    Args:
        business_category: Type of business to search.
        location: City or locality.
        max_leads: Maximum number of leads to return.
    """

    max_leads = max(1, min(max_leads, 30))

    query = f"{business_category} in {location} contact number address"

    print(f"\n[LEAD FINDER] Searching: {query}")

    try:
        results = search_web(query, limit=MAX_PAGES * 2)

    except Exception as error:
        return json.dumps({
            "status": "failed",
            "error": str(error),
            "leads": []
        })

    urls = []

    for result in results:
        url = result.get("url", "")
        domain = urlparse(url).netloc.lower()

        if url.startswith("http") and not domain.endswith(SKIP_DOMAINS):
            urls.append(url)

    leads = {}
    errors = []

    for url in urls[:MAX_PAGES]:

        print(f"[LEAD FINDER] Scraping: {url}")

        try:
            page = scrape_page(url, business_category, location)

            for lead in leads_from_page(page, url):
                add_lead(leads, lead)

        except Exception as error:
            print(f"[LEAD FINDER] Scrape failed: {error}")
            errors.append(str(error))

    if not leads and errors:
        return json.dumps({"status": "failed", "error": errors[0], "leads": []})

    # Businesses with a phone or email come first
    ranked = sorted(
        leads.values(),
        key=lambda lead: (
            bool(lead["phone"]) + bool(lead["email"]),
            bool(lead["address"]),
        ),
        reverse=True
    )[:max_leads]

    for lead in ranked:
        for field, value in lead.items():
            lead[field] = value or "not_found"

    return json.dumps(
        {
            "status": "success",
            "total_leads": len(ranked),
            "business_category": business_category,
            "location": location,
            "discovered_at": datetime.now(timezone.utc).isoformat(),
            "leads": ranked
        },
        indent=2,
        ensure_ascii=False
    )
