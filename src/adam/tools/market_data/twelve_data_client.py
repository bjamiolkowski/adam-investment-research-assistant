"""Client for retrieving market data from the Twelve Data REST API."""

import httpx

from adam.config import (
    TWELVE_DATA_BASE_URL,
    TWELVE_DATA_TIMEOUT,
    provider_api_key,
    public_demo_enabled,
)


def request(endpoint: str, **params) -> dict:
    """Retrieve a JSON response from a Twelve Data endpoint.

    Authenticates requests using the configured API key and
    validates both HTTP status codes and API-level errors.
    Parameters with None values are excluded from the request.

    Args:
        endpoint: Twelve Data REST API endpoint name.
        **params: Query parameters supported by the endpoint.

    Returns:
        Decoded JSON response as a dictionary.

    Raises:
        ValueError: If the API key is missing or the response
            format is invalid.
        httpx.RequestError: If the HTTP request fails.
        httpx.HTTPStatusError: If the HTTP status is unsuccessful.
        RuntimeError: If Twelve Data returns an API-level error.
    """
    api_key = provider_api_key("TWELVE_DATA_API_KEY")

    if not api_key:
        raise ValueError("TWELVE_DATA_API_KEY is not configured.")

    url = f"{TWELVE_DATA_BASE_URL.rstrip('/')}/{endpoint}"

    headers = {
        "Authorization": f"apikey {api_key}",
    }

    params = {
        key: value
        for key, value in params.items()
        if value is not None
    }

    response = httpx.get(
        url=url,
        headers=headers,
        params=params,
        timeout=TWELVE_DATA_TIMEOUT,
    )

    response.raise_for_status()

    data = response.json()

    if not isinstance(data, dict):
        raise ValueError("Unexpected Twelve Data response format.")

    if data.get("status") == "error":
        if public_demo_enabled():
            raise RuntimeError("Twelve Data API error.")
        raise RuntimeError(
            data.get("message", "Twelve Data API error.")
        )

    return data