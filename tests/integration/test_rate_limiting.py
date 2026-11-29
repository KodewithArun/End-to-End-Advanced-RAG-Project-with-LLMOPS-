from fastapi.testclient import TestClient
import main
from multi_doc_chat.security import SlidingWindowRateLimiter


def test_rate_limiter_headers_present(client: TestClient):
    """Test that rate limit headers are added to API responses."""
    main.RATE_LIMITER.reset()
    resp = client.get("/api/v1/ratelimit/status")
    assert resp.status_code == 200
    assert "X-RateLimit-Limit" in resp.headers
    assert "X-RateLimit-Remaining" in resp.headers
    assert "X-RateLimit-Reset" in resp.headers


def test_rate_limiter_triggers_429_when_exceeded(client: TestClient):
    """Test that HTTP 429 is returned once the rate limit threshold is exceeded."""
    orig_limit = main.RATE_LIMITER.default_limit
    orig_window = main.RATE_LIMITER.window_seconds
    try:
        # Set a small test limit of 3 requests per 60 seconds
        main.RATE_LIMITER.default_limit = 3
        main.RATE_LIMITER.reset()

        # 1st request -> Allowed
        r1 = client.get("/api/v1/ratelimit/status")
        assert r1.status_code == 200
        assert r1.headers.get("X-RateLimit-Remaining") == "2"

        # 2nd request -> Allowed
        r2 = client.get("/api/v1/ratelimit/status")
        assert r2.status_code == 200
        assert r2.headers.get("X-RateLimit-Remaining") == "1"

        # 3rd request -> Allowed
        r3 = client.get("/api/v1/ratelimit/status")
        assert r3.status_code == 200
        assert r3.headers.get("X-RateLimit-Remaining") == "0"

        # 4th request -> Rate Limited (429)
        r4 = client.get("/api/v1/ratelimit/status")
        assert r4.status_code == 429
        assert "Rate limit exceeded" in r4.json()["detail"]
        assert "Retry-After" in r4.headers
        assert r4.headers["X-RateLimit-Remaining"] == "0"

        # Test reset endpoint resets counter
        reset_resp = client.post("/api/v1/ratelimit/reset")
        assert reset_resp.status_code == 200

        # 5th request should now succeed
        r5 = client.get("/api/v1/ratelimit/status")
        assert r5.status_code == 200
    finally:
        main.RATE_LIMITER.default_limit = orig_limit
        main.RATE_LIMITER.window_seconds = orig_window
        main.RATE_LIMITER.reset()


def test_api_key_auth_lifecycle(client: TestClient):
    """Test API key authentication guard with X-API-Key and Bearer tokens."""
    orig_enabled = main.API_KEY_VALIDATOR.enabled
    orig_keys = main.API_KEY_VALIDATOR.valid_keys
    try:
        main.API_KEY_VALIDATOR.enabled = True
        main.API_KEY_VALIDATOR.valid_keys = {"prod-secret-key-42"}

        # 1. Exempt routes remain open without auth
        root_resp = client.get("/")
        assert root_resp.status_code == 200

        # 2. Protected API without key -> 401 Unauthorized
        unauth_resp = client.get("/api/v1/ratelimit/status")
        assert unauth_resp.status_code == 401
        assert "Invalid or missing API Key" in unauth_resp.json()["detail"]

        # 3. Protected API with invalid key -> 401 Unauthorized
        invalid_resp = client.get("/api/v1/ratelimit/status", headers={"X-API-Key": "wrong-key"})
        assert invalid_resp.status_code == 401

        # 4. Protected API with valid X-API-Key -> 200 OK
        valid_hdr_resp = client.get("/api/v1/ratelimit/status", headers={"X-API-Key": "prod-secret-key-42"})
        assert valid_hdr_resp.status_code == 200
        assert valid_hdr_resp.json()["enabled"] is True

        # 5. Protected API with valid Authorization: Bearer token -> 200 OK
        valid_bearer_resp = client.get(
            "/api/v1/ratelimit/status",
            headers={"Authorization": "Bearer prod-secret-key-42"},
        )
        assert valid_bearer_resp.status_code == 200
    finally:
        main.API_KEY_VALIDATOR.enabled = orig_enabled
        main.API_KEY_VALIDATOR.valid_keys = orig_keys


def test_rate_limiter_isolated_identifiers():
    """Unit test verify rate limiting isolates distinct IP or API key identifiers."""
    limiter = SlidingWindowRateLimiter(default_limit=2, window_seconds=60, enabled=True)
    limiter.reset()

    # User A uses quota
    res1 = limiter.is_rate_limited("user_a")
    assert res1.allowed is True
    res2 = limiter.is_rate_limited("user_a")
    assert res2.allowed is True
    res3 = limiter.is_rate_limited("user_a")
    assert res3.allowed is False

    # User B is completely unaffected
    res_b = limiter.is_rate_limited("user_b")
    assert res_b.allowed is True
    assert res_b.remaining == 1
