# display_results

Present the final organized list of services to the user. Call this once after all searching is complete.

## Parameters

- **summary** (string, required): Brief summary of the user's situation and what was found.
- **categories** (string[], required): The matched category names.
- **services** (object[], required): List of services found. Each object has:
  - **name** (string): Organization or program name.
  - **description** (string): What they offer (1-2 sentences).
  - **url** (string): Website URL.
  - **contact** (string): Phone, email, or "See website".
  - **category** (string): Which category this service falls under.

## Returns

Confirmation that results were displayed.
