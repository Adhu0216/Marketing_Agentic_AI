
from tools.instagram_analytics import get_instagram_account_insights


def main():
    print("=" * 60)
    print("TESTING INSTAGRAM ACCOUNT INSIGHTS")
    print("=" * 60)

    print("\n[STEP 1] Fetching account insights...")

    result = get_instagram_account_insights.invoke({})

    if "error" in result:
        print("\n[FAILED]", result["error"])
        return

    print("\n[SUCCESS] Insights response received.")

    metrics = result.get("data", [])

    if not metrics:
        print("\n[INFO] No insights data returned.")
        return

    for metric in metrics:
        print("\n" + "-" * 50)

        print("Metric:", metric.get("name"))
        print("Period:", metric.get("period"))

        # Total-value metrics
        total_value = metric.get("total_value")

        if total_value is not None:
            print("Total Value:", total_value)
        else:
            print("Total Value: Not available")

        # Time-series metrics
        values = metric.get("values")

        if values is not None:
            print("Values:", values)
        else:
            print("Values: Not available")

        # Inspect complete metric response
        print("\nFull Metric Response:")
        print(metric)

    print("\n" + "=" * 60)
    print("INSTAGRAM INSIGHTS TEST COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
