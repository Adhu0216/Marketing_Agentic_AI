import json

from tools.lead_finder import find_business_leads


print("\nStarting Lead Finder Test...\n")

result = find_business_leads.invoke({
    "business_category": "Function halls",
    "location": "Musheerabad, Hyderabad",
    "max_leads": 3
})

data = json.loads(result)

print(json.dumps(data, indent=4, ensure_ascii=False))