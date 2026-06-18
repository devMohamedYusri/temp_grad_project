import json
import logging
import concurrent.futures
from typing import Tuple
from scrapling import Fetcher
from src.api.schemas import FurnitureItem

logger = logging.getLogger("multi_search.services.scraper")


def parse_product_info(
    html_content: str, url: str
) -> tuple[bool, str | None, str | None]:
    """
    Parse HTML content programmatically to determine if it is a product page,
    and extract the price and currency.
    """
    is_product_page = False
    price = None
    currency = None

    url_lower = url.lower()
    product_url_keywords = {
        "/product/",
        "/p/",
        "/item/",
        "/products/",
        "/shop/",
        "/buy/",
        "product-details",
    }
    url_match = any(kw in url_lower for kw in product_url_keywords)

    # 1. Parse JSON-LD (Search for product schema)
    import re

    json_ld_patterns = re.findall(
        r'<script\b[^>]*type=["\']application/ld\+json["\'][^>]*>(.*?)</script>',
        html_content,
        re.DOTALL | re.IGNORECASE,
    )

    for block in json_ld_patterns:
        try:
            data = json.loads(block.strip())
            blocks = []
            if isinstance(data, dict):
                if "@graph" in data:
                    blocks.extend(data["@graph"])
                else:
                    blocks.append(data)
            elif isinstance(data, list):
                blocks.extend(data)

            for b in blocks:
                if isinstance(b, dict) and b.get("@type") == "Product":
                    is_product_page = True
                    offers = b.get("offers")
                    if isinstance(offers, dict):
                        price = offers.get("price")
                        currency = offers.get("priceCurrency")
                    elif isinstance(offers, list) and len(offers) > 0:
                        price = offers[0].get("price")
                        currency = offers[0].get("priceCurrency")
                    if price:
                        break
            if is_product_page and price:
                break
        except Exception:
            continue

    # 2. Check Meta Tags
    if not is_product_page or not price:
        og_type_match = re.search(
            r'<meta\b[^>]*property=["\']og:type["\'][^>]*content=["\']product["\']',
            html_content,
            re.IGNORECASE,
        )
        if og_type_match:
            is_product_page = True

        price_match = re.search(
            r'<meta\b[^>]*property=["\']product:price:amount["\'][^>]*content=["\']([^"\']+)["\']',
            html_content,
            re.IGNORECASE,
        )
        if not price_match:
            price_match = re.search(
                r'<meta\b[^>]*name=["\']price["\'][^>]*content=["\']([^"\']+)["\']',
                html_content,
                re.IGNORECASE,
            )
        if price_match:
            price = price_match.group(1)

        curr_match = re.search(
            r'<meta\b[^>]*property=["\']product:price:currency["\'][^>]*content=["\']([^"\']+)["\']',
            html_content,
            re.IGNORECASE,
        )
        if not curr_match:
            curr_match = re.search(
                r'<meta\b[^>]*name=["\']currency["\'][^>]*content=["\']([^"\']+)["\']',
                html_content,
                re.IGNORECASE,
            )
        if curr_match:
            currency = curr_match.group(1)

    # 3. Check common product action indicators
    if not is_product_page or not price:
        product_indicators = {
            "add to cart",
            "add to basket",
            "buy now",
            "in stock",
            "out of stock",
            "price:",
            "specifications",
            "أضف إلى العربة",
            "شراء الآن",
            "السعر",
        }
        # search a snippet of page text (remove script/style first)
        text_snippet = re.sub(
            r"<script\b[^>]*>.*?</script>",
            "",
            html_content,
            flags=re.DOTALL | re.IGNORECASE,
        )
        text_snippet = re.sub(
            r"<style\b[^>]*>.*?</style>",
            "",
            text_snippet,
            flags=re.DOTALL | re.IGNORECASE,
        )
        text_snippet = re.sub(r"<[^>]+>", " ", text_snippet)
        text_snippet_lower = text_snippet.lower()

        if url_match or any(
            indicator in text_snippet_lower for indicator in product_indicators
        ):
            is_product_page = True

            # Search price patterns in text
            price_patterns = [
                r"(?:EGP|LE|L\.E\.|USD|\$)\s*(\d{1,3}(?:,\d{3})*(?:\.\d{2})?)",
                r"(\d{1,3}(?:,\d{3})*(?:\.\d{2})?)\s*(?:EGP|LE|L\.E\.|USD|\$)",
            ]
            for pattern in price_patterns:
                price_search = re.search(pattern, text_snippet, re.IGNORECASE)
                if price_search:
                    price = price_search.group(1)
                    if (
                        "egp" in price_search.group(0).lower()
                        or "le" in price_search.group(0).lower()
                    ):
                        currency = "EGP"
                    elif (
                        "$" in price_search.group(0)
                        or "usd" in price_search.group(0).lower()
                    ):
                        currency = "USD"
                    break

    if price:
        price_str = str(price).replace(",", "").strip()
        try:
            float(price_str)
            price = price_str
        except ValueError:
            price = None

    return is_product_page, price, currency


class ScraperService:
    def __init__(self):
        # Programmatic parser; no VLM LLM client needed.
        pass

    def scrape_matches(self, item: FurnitureItem) -> Tuple[FurnitureItem, str]:
        """Concurrent scraping of product pages for enriched details and prices using Scrapling."""
        if not item.final_matches:
            return item, "None"

        def scrape_single(index, url):
            try:
                # Fetch page directly using Scrapling Fetcher
                page = Fetcher.get(url, timeout=15)
                if page.status == 200:
                    html_source = page.text if hasattr(page, "text") else ""
                    if not html_source and hasattr(page, "html_content"):
                        html_source = page.html_content
                    if not html_source:
                        html_source = page.get_all_text()

                    is_prod, price, currency = parse_product_info(html_source, url)
                    price_update = None
                    if is_prod and price:
                        price_update = f"{currency or 'EGP'} {price}".strip()

                    details = page.get_all_text()[:500] + "..."
                    return (
                        index,
                        True,
                        details,
                        price_update,
                        "ProgrammaticParser",
                        is_prod,
                    )
                else:
                    return (
                        index,
                        False,
                        "Could not fetch page details.",
                        None,
                        "None",
                        False,
                    )
            except Exception as e:
                logger.error(f"Scraper error for {url}: {e}")
                return index, False, "Scraping failed.", None, "Error", False

        urls_to_scrape = [(i, m.url) for i, m in enumerate(item.final_matches) if m.url]
        if not urls_to_scrape:
            return item, "None"

        sources = []
        is_product_list = [False] * len(item.final_matches)

        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
            futures = [
                executor.submit(scrape_single, i, url) for i, url in urls_to_scrape
            ]
            for future in concurrent.futures.as_completed(futures):
                res = future.result()
                if len(res) == 6:
                    index, success, details, price_update, source, is_product_page = res
                    sources.append(source)
                    is_product_list[index] = is_product_page
                else:
                    index = res[0]
                    success = False
                    details = "Error"
                    price_update = None
                    source = "Unknown"
                    is_product_list[index] = False

                item.final_matches[index].details["technical_specs"] = details
                item.final_matches[index].details["success"] = success
                item.final_matches[index].details["is_product_page"] = is_product_list[
                    index
                ]

                if price_update:
                    current_price = item.final_matches[index].price
                    if not current_price or "website" in str(current_price).lower():
                        item.final_matches[index].price = price_update

        # Filter final_matches to ONLY include verified product pages or matches we failed to scrape
        valid_matches = []
        for m in item.final_matches:
            success = m.details.get("success", False)
            is_prod = m.details.get("is_product_page", False)
            if not success or is_prod:
                valid_matches.append(m)
            else:
                logger.info(f"Filtering out verified non-product page URL: {m.url}")

        item.final_matches = valid_matches

        logger.info(
            f"Concurrently scraped {len(urls_to_scrape)} matches; retained {len(valid_matches)} verified product pages."
        )
        source = sources[0] if sources else "Unknown"
        return item, source
