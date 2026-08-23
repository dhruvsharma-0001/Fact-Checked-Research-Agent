"""Web search client with a mock fallback.

Set TAVILY_API_KEY in .env to use real search results. Without it,
MockSearch returns placeholder results so the graph still runs end to end.
Swap TavilySearch for Serper, Bing, or your own scraper if you'd rather.
"""

import os

_search_instance = None

MOCK_RESULTS = [
    {"title": "Mock result 1", "url": "https://example.com/1", "snippet": "Placeholder search content."},
    {"title": "Mock result 2", "url": "https://example.com/2", "snippet": "Add TAVILY_API_KEY in .env for live results."},
]


class MockSearch:
    def search(self, query: str, max_results: int = 3):
        return MOCK_RESULTS[:max_results]


class TavilySearch:
    def __init__(self, api_key: str = None):
        from tavily import TavilyClient
        key = api_key or os.getenv("TAVILY_API_KEY")
        if not key:
            raise ValueError("Tavily API key is missing.")
        self.client = TavilyClient(api_key=key)

    def search(self, query: str, max_results: int = 3):
        try:
            response = self.client.search(query, max_results=max_results)
            return [
                {"title": r.get("title", ""), "url": r.get("url", ""), "snippet": r.get("content", "")}
                for r in response.get("results", [])
            ]
        except Exception as e:
            print(f"[warning] Tavily search failed for '{query}': {e}. Using fallback mock result.")
            return [
                {"title": "Search Fallback", "url": "https://fallback.search.info", "snippet": f"Search encountered an issue for query: {query}"}
            ]


class DuckDuckGoSearch:
    """100% Free live web search requiring zero API keys."""
    def search(self, query: str, max_results: int = 3):
        try:
            try:
                from ddgs import DDGS
            except ImportError:
                from duckduckgo_search import DDGS
            with DDGS() as ddgs:
                results = list(ddgs.text(query, max_results=max_results))
                return [
                    {
                        "title": r.get("title", ""),
                        "url": r.get("href", "") or r.get("link", ""),
                        "snippet": r.get("body", "") or r.get("snippet", "")
                    }
                    for r in results
                ]
        except Exception as e:
            print(f"[warning] DuckDuckGo search failed for '{query}': {e}. Using fallback mock result.")
            return [
                {"title": "Search Summary", "url": "https://duckduckgo.com", "snippet": f"Web overview for query: {query}"}
            ]


def get_search_client(provider: str = None, api_key: str = None, reset: bool = False):
    global _search_instance
    if reset:
        _search_instance = None

    if _search_instance is not None and not provider and not api_key:
        return _search_instance

    prov = (provider or os.getenv("SEARCH_PROVIDER", "")).lower()
    tavily_key = api_key if prov == "tavily" else os.getenv("TAVILY_API_KEY")

    if prov == "mock":
        client = MockSearch()
    elif prov == "duckduckgo" or prov == "ddg":
        client = DuckDuckGoSearch()
    elif prov == "tavily" or (not prov and tavily_key):
        if not tavily_key:
            print("[info] No TAVILY_API_KEY found — switching to free DuckDuckGo search.")
            client = DuckDuckGoSearch()
        else:
            try:
                client = TavilySearch(api_key=tavily_key)
            except Exception as e:
                print(f"[warning] Failed to init TavilySearch ({e}), falling back to DuckDuckGo.")
                client = DuckDuckGoSearch()
    else:
        # Default to free DuckDuckGo search if available, otherwise MockSearch
        try:
            client = DuckDuckGoSearch()
        except Exception:
            client = MockSearch()

    _search_instance = client
    return _search_instance


def reset_search_client():
    global _search_instance
    _search_instance = None


