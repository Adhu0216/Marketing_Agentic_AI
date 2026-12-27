
from tools import web_search, scrape_url


def test_web_search():

    print("\n========== WEB SEARCH TEST ==========\n")

    query = "Healthcare industry trends in India 2026"

    results = web_search.invoke({
        "query": query
    })

    print(results)

    return results


def test_scrape_url(url):

    print("\n========== WEBPAGE EXTRACTION TEST ==========\n")

    result = scrape_url.invoke({
        "url": url
    })

    print(result)


if __name__ == "__main__":

    search_results = test_web_search()

    # Get the first URL returned by the search
    import re

    urls = re.findall(r"URL:\s*(https?://\S+)", search_results)

    if urls:
        test_scrape_url(urls[0])
    else:
        print("\nNo URL found to test webpage extraction.")
