from ddgs import DDGS

def web_search(query, n=4):
    """
    Search the internet and return
    a small collection of results.
    """
    try:
        results = DDGS().text(
            query,
            max_results=n
        )

        return [
            {
                "title": item.get("title", ""),
                "href": item.get("href", ""),
                "body": item.get("body", "")
            }
            # The library returns a list of result dictionaries
            for item in results
        ]

    except Exception as error:
        print("Web search error:", error)
        return []
