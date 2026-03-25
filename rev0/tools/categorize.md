# categorize

Classify the user's problem into 1-3 predefined social service categories.

## Parameters

- **categories** (string[], required): List of 1-3 category keys from: housing, food, healthcare, employment, financial, legal, childcare, disability, education, crisis.
- **summary** (string, required): A one-sentence summary of the user's core need.
- **location** (string | null, optional): The user's location if mentioned.

## Returns

A JSON object confirming the categorization:

```json
{
  "status": "ok",
  "categories": ["housing", "financial"],
  "summary": "User needs help with rent and utility bills",
  "location": "Chicago, IL"
}
```
