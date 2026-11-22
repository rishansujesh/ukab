from __future__ import annotations

from bs4 import BeautifulSoup


def extract_fight_urls(html: str) -> list[str]:
    soup = BeautifulSoup(html, "html.parser")

    urls: list[str] = []
    seen: set[str] = set()

    # Primary extraction path for UFCStats event pages.
    for tag in soup.find_all(attrs={"data-link": True}):
        data_link = tag.get("data-link")
        if not isinstance(data_link, str):
            continue
        if "/fight-details/" not in data_link:
            continue
        if data_link in seen:
            continue
        seen.add(data_link)
        urls.append(data_link)

    # Fallback for pages that expose fight URLs directly in href attributes.
    for link in soup.find_all("a", href=True):
        href = link["href"]
        if not isinstance(href, str):
            continue
        if "/fight-details/" not in href:
            continue
        if href in seen:
            continue
        seen.add(href)
        urls.append(href)

    return urls
