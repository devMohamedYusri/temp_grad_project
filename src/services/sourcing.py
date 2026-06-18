import logging
import concurrent.futures
from typing import Dict, Any, Optional, List

from src.api.schemas import FurnitureItem
from src.services.intelligence import IntelligenceService
from src.services.search import SearchService
from src.services.scraper import ScraperService
from src.services.aggregator import AggregatorService

logger = logging.getLogger("multi_search.services.sourcing")

# Maximum number of product results returned per item
_MAX_RESULTS_PER_ITEM = 2


class SourcingService:
    def __init__(self, intel_service: Optional[IntelligenceService] = None):
        # Accept a shared IntelligenceService instance (dependency injection).
        # Falls back to creating its own only when used standalone.
        self.intel = intel_service or IntelligenceService()
        self.search = SearchService()
        self.scraper = ScraperService()
        self.aggregator = AggregatorService()

    def source_item(self, item: FurnitureItem, skip_extraction: bool = False) -> Optional[Dict[str, Any]]:
        """
        Orchestrate a targeted search for a single detected item.

        Pipeline:
          1. Enrich item attributes via VLM (IntelligenceService)
          2. Visual search (Google Lens) + text search (Serper)
          3. Rank / aggregate top results (multimodal LLM)
          4. Scrape top results for final prices & verification

        Returns None if no results were found (item is dropped from final output).
        """
        logger.info("Starting targeted search for item: %s", item.label)

        # 1. Enrich attributes
        if not skip_extraction:
            item, _ = self.intel.extract_attributes(item)

        # 2. Search
        item = self.search.find_matches(item)

        # 3. Rank — aggregator selects the best matches
        item = self.aggregator.rank_matches(item)

        # 4. Scrape top results
        item, _ = self.scraper.scrape_matches(item)

        # Limit to _MAX_RESULTS_PER_ITEM best results
        top = item.final_matches[:_MAX_RESULTS_PER_ITEM]

        if not top:
            return None

        return {
            "item": item,
            "top_matches": top,
        }

    def source_all_items_parallel(
        self, items: List[FurnitureItem]
    ) -> List[Dict[str, Any]]:
        """
        Source all items fully in parallel using a thread pool.

        - All items are submitted simultaneously (true parallelism for I/O-bound
          search & scrape tasks; Ollama calls will queue internally but network
          work proceeds concurrently).
        - Items with no results are silently dropped from the output.
        - Results are returned in order of completion, not submission order.
        """
        if not items:
            return []

        logger.info(
            "Batching VLM extraction for %d items, then parallel sourcing...", len(items)
        )

        # 1. Batch LLM Call
        enriched_results = self.intel.extract_attributes_batch(items)
        enriched_items = [res[0] for res in enriched_results]

        results: List[Dict[str, Any]] = []

        max_workers = min(len(enriched_items), 12)  # cap at 12 to avoid resource exhaustion
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_item = {
                executor.submit(self.source_item, item, True): item for item in enriched_items
            }
            for future in concurrent.futures.as_completed(future_to_item):
                item = future_to_item[future]
                try:
                    result = future.result()
                    if result is not None:  # drop items with no matches
                        results.append(result)
                        logger.info(
                            "✅ Sourced '%s': %d result(s)",
                            item.label,
                            len(result["top_matches"]),
                        )
                    else:
                        logger.info("⚠️  '%s' had no results — excluded.", item.label)
                except Exception as exc:
                    logger.error("❌ Sourcing failed for '%s': %s", item.label, exc)
                    # Item is silently dropped — do not add to results

        logger.info(
            "Parallel sourcing complete: %d/%d items have results.",
            len(results),
            len(items),
        )
        return results
