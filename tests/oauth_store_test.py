# Copyright 2026 Google LLC All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests that OAuth sign-ins survive a server restart with a durable store."""

import base64
import hashlib
import unittest
from unittest.mock import AsyncMock, MagicMock, patch
from urllib.parse import parse_qs, urlparse

from analytics_mcp import oauth, oauth_store, server
from analytics_mcp.tools import client
from google.api_core import exceptions as google_exceptions
from mcp.server.auth.provider import TokenError
from starlette.testclient import TestClient

_BASE_URL = "http://127.0.0.1:8000"
_REDIRECT_URI = "https://chatgpt.com/connector/oauth/abc123"
_SCOPE = "https://www.googleapis.com/auth/analytics.readonly"
_CODE_VERIFIER = "verifier-" + "x" * 48
_CODE_CHALLENGE = (
    base64.urlsafe_b64encode(hashlib.sha256(_CODE_VERIFIER.encode()).digest())
    .decode()
    .rstrip("=")
)
_GOOGLE_REFRESH_TOKEN = "1//google-refresh-token"


class FakeStateStore:
    """In-memory stand-in for a durable store that outlives a provider."""

    def __init__(self):
        self.clients = {}
        self.refresh_tokens = {}

    async def get_client(self, client_id):
        return self.clients.get(client_id)

    async def save_client(self, client_info):
        self.clients[client_info.client_id] = client_info

    async def get_refresh_token(self, token):
        return self.refresh_tokens.get(token)

    async def save_refresh_token(self, refresh_token):
        self.refresh_tokens[refresh_token.token] = refresh_token

    async def delete_refresh_token(self, token):
        self.refresh_tokens.pop(token, None)


def _google_token_endpoint(response_json):
    """Patches the httpx client the provider uses to call Google."""
    fake_response = MagicMock()
    fake_response.status_code = 200
    fake_response.json.return_value = response_json
    mock_http_client = AsyncMock()
    mock_http_client.post.return_value = fake_response
    mock_client_cm = AsyncMock()
    mock_client_cm.__aenter__.return_value = mock_http_client
    return patch(
        "analytics_mcp.oauth.httpx.AsyncClient", return_value=mock_client_cm
    )


class TestOAuthStateSurvivesRestart(unittest.TestCase):
    """Drives the real HTTP endpoints across a simulated server restart."""

    def setUp(self):
        env_patcher = patch.dict(
            "os.environ",
            {
                "GOOGLE_OAUTH_CLIENT_ID": "google-client-id",
                "GOOGLE_OAUTH_CLIENT_SECRET": "google-client-secret",
            },
        )
        env_patcher.start()
        self.addCleanup(env_patcher.stop)
        self.addCleanup(client.set_require_request_credentials, False)

    def _start_server(self, store):
        """Builds a fresh server process' worth of state around `store`."""
        args = server.parse_args(["--transport", "http", "--oauth"])
        with patch.object(
            server, "create_oauth_state_store", return_value=store
        ):
            app = server.build_http_app(args)
        return TestClient(app, base_url=_BASE_URL, follow_redirects=False)

    def _authorize(self, http, client_id):
        return http.get(
            "/authorize",
            params={
                "response_type": "code",
                "client_id": client_id,
                "redirect_uri": _REDIRECT_URI,
                "scope": _SCOPE,
                "code_challenge": _CODE_CHALLENGE,
                "code_challenge_method": "S256",
                "state": "client-state",
            },
        )

    def _register_and_sign_in(self, http):
        """Registers an MCP client and completes a Google sign-in for it."""
        registration = http.post(
            "/register", json={"redirect_uris": [_REDIRECT_URI]}
        )
        self.assertEqual(registration.status_code, 201, registration.text)
        mcp_client = registration.json()

        to_google = self._authorize(http, mcp_client["client_id"])
        self.assertEqual(to_google.status_code, 302, to_google.text)
        google_state = parse_qs(urlparse(to_google.headers["location"]).query)[
            "state"
        ][0]

        with patch.object(
            oauth.GoogleOAuthProvider,
            "_exchange_code_with_google",
            new=AsyncMock(
                return_value={
                    "access_token": "ya29.first-access-token",
                    "refresh_token": _GOOGLE_REFRESH_TOKEN,
                    "expires_in": 3600,
                    "scope": _SCOPE,
                }
            ),
        ):
            to_client = http.get(
                "/oauth/callback",
                params={"state": google_state, "code": "google-code"},
            )
        self.assertEqual(to_client.status_code, 302, to_client.text)
        mcp_code = parse_qs(urlparse(to_client.headers["location"]).query)[
            "code"
        ][0]

        tokens = http.post(
            "/token",
            data={
                "grant_type": "authorization_code",
                "code": mcp_code,
                "redirect_uri": _REDIRECT_URI,
                "client_id": mcp_client["client_id"],
                "client_secret": mcp_client["client_secret"],
                "code_verifier": _CODE_VERIFIER,
            },
        )
        self.assertEqual(tokens.status_code, 200, tokens.text)
        self.assertEqual(tokens.json()["refresh_token"], _GOOGLE_REFRESH_TOKEN)
        return mcp_client

    def _refresh(self, http, mcp_client):
        with _google_token_endpoint(
            {"access_token": "ya29.second-access-token", "expires_in": 3600}
        ):
            return http.post(
                "/token",
                data={
                    "grant_type": "refresh_token",
                    "refresh_token": _GOOGLE_REFRESH_TOKEN,
                    "client_id": mcp_client["client_id"],
                    "client_secret": mcp_client["client_secret"],
                },
            )

    def test_memory_only_state_is_lost_on_restart(self):
        """Documents the default behaviour the durable store exists to fix."""
        mcp_client = self._register_and_sign_in(self._start_server(None))

        restarted = self._start_server(None)

        reconnect = self._authorize(restarted, mcp_client["client_id"])
        self.assertEqual(reconnect.status_code, 400)
        self.assertIn("not found", reconnect.json()["error_description"])
        self.assertEqual(self._refresh(restarted, mcp_client).status_code, 401)

    def test_durable_store_keeps_sign_in_across_restart(self):
        """A known client can refresh and sign in again after a restart."""
        store = FakeStateStore()
        mcp_client = self._register_and_sign_in(self._start_server(store))

        restarted = self._start_server(store)

        refreshed = self._refresh(restarted, mcp_client)
        self.assertEqual(refreshed.status_code, 200, refreshed.text)
        self.assertEqual(
            refreshed.json()["access_token"], "ya29.second-access-token"
        )

        reconnect = self._authorize(restarted, mcp_client["client_id"])
        self.assertEqual(reconnect.status_code, 302, reconnect.text)
        self.assertEqual(
            urlparse(reconnect.headers["location"]).netloc,
            "accounts.google.com",
        )

    def test_restarted_server_still_checks_client_secret_and_owner(self):
        """Persisted state must not weaken client authentication."""
        store = FakeStateStore()
        first = self._start_server(store)
        owner = self._register_and_sign_in(first)
        registration = first.post(
            "/register", json={"redirect_uris": [_REDIRECT_URI]}
        )
        other = registration.json()

        restarted = self._start_server(store)

        wrong_secret = dict(owner, client_secret="not-the-secret")
        self.assertEqual(
            self._refresh(restarted, wrong_secret).status_code, 401
        )
        # `other` never completed a sign-in, so the restart forgot it.
        self.assertEqual(self._refresh(restarted, other).status_code, 401)

    def test_registration_without_sign_in_is_not_persisted(self):
        """Unauthenticated /register calls must not write to the store."""
        store = FakeStateStore()
        http = self._start_server(store)

        registration = http.post(
            "/register", json={"redirect_uris": [_REDIRECT_URI]}
        )

        self.assertEqual(registration.status_code, 201, registration.text)
        self.assertEqual(store.clients, {})
        self.assertEqual(store.refresh_tokens, {})


class TestRefreshTokenStoreMaintenance(unittest.IsolatedAsyncioTestCase):
    """Tests that stored refresh token records track Google's view of them."""

    async def asyncSetUp(self):
        self.store = FakeStateStore()
        self.provider = oauth.GoogleOAuthProvider(
            google_client_id="google-client-id",
            google_client_secret="google-client-secret",
            issuer_url=_BASE_URL,
            state_store=self.store,
        )
        self.mcp_client = oauth.OAuthClientInformationFull(
            client_id="mcp-test-client", redirect_uris=[_REDIRECT_URI]
        )
        self.refresh_token = oauth.RefreshToken(
            token=_GOOGLE_REFRESH_TOKEN,
            client_id="mcp-test-client",
            scopes=[_SCOPE],
            resource=f"{_BASE_URL}/mcp",
        )
        await self.store.save_refresh_token(self.refresh_token)

    async def test_token_of_another_client_is_not_loaded(self):
        intruder = oauth.OAuthClientInformationFull(
            client_id="someone-else", redirect_uris=[_REDIRECT_URI]
        )
        self.assertIsNone(
            await self.provider.load_refresh_token(
                intruder, _GOOGLE_REFRESH_TOKEN
            )
        )
        self.assertIsNotNone(
            await self.provider.load_refresh_token(
                self.mcp_client, _GOOGLE_REFRESH_TOKEN
            )
        )

    async def test_rotated_refresh_token_replaces_stored_record(self):
        with _google_token_endpoint(
            {
                "access_token": "ya29.new",
                "refresh_token": "1//rotated",
                "expires_in": 3600,
            }
        ):
            await self.provider.exchange_refresh_token(
                self.mcp_client, self.refresh_token, [_SCOPE]
            )
        self.assertEqual(list(self.store.refresh_tokens), ["1//rotated"])
        self.assertEqual(
            self.store.refresh_tokens["1//rotated"].client_id,
            "mcp-test-client",
        )

    async def test_refresh_token_rejected_by_google_is_forgotten(self):
        with _google_token_endpoint(
            {"error": "invalid_grant", "error_description": "Token revoked."}
        ):
            with self.assertRaises(TokenError):
                await self.provider.exchange_refresh_token(
                    self.mcp_client, self.refresh_token, [_SCOPE]
                )
        self.assertEqual(self.store.refresh_tokens, {})

    async def test_transient_google_error_keeps_stored_record(self):
        with _google_token_endpoint({"error": "temporarily_unavailable"}):
            with self.assertRaises(TokenError):
                await self.provider.exchange_refresh_token(
                    self.mcp_client, self.refresh_token, [_SCOPE]
                )
        self.assertIn(_GOOGLE_REFRESH_TOKEN, self.store.refresh_tokens)

    async def test_revoked_refresh_token_is_forgotten(self):
        with _google_token_endpoint({}):
            await self.provider.revoke_token(self.refresh_token)
        self.assertEqual(self.store.refresh_tokens, {})


class TestOAuthStoreConfiguration(unittest.TestCase):
    """Tests store selection and the startup access check."""

    def test_memory_is_the_default_store(self):
        with patch.dict("os.environ", {}, clear=False) as env:
            env.pop("ANALYTICS_MCP_OAUTH_STORE", None)
            self.assertEqual(server.parse_args([]).oauth_store, "memory")
        self.assertIsNone(oauth_store.create_oauth_state_store("memory"))

    def test_store_is_read_from_flag_and_environment(self):
        with patch.dict(
            "os.environ", {"ANALYTICS_MCP_OAUTH_STORE": " Firestore "}
        ):
            self.assertEqual(server.parse_args([]).oauth_store, "firestore")
            self.assertEqual(
                server.parse_args(["--oauth-store", "memory"]).oauth_store,
                "memory",
            )

    def test_unknown_store_is_fatal_rather_than_falling_back(self):
        with patch.dict(
            "os.environ", {"ANALYTICS_MCP_OAUTH_STORE": "firestor"}
        ):
            with self.assertRaises(SystemExit):
                server.parse_args([])
        with self.assertRaises(oauth_store.OAuthStoreConfigurationError):
            oauth_store.create_oauth_state_store("firestor")

    def test_missing_database_or_permission_fails_startup(self):
        for error in (
            google_exceptions.NotFound("The database (default) does not exist"),
            google_exceptions.PermissionDenied("Missing permissions"),
        ):
            fake_firestore = MagicMock()
            document = (
                fake_firestore.Client.return_value.collection.return_value.document.return_value
            )
            document.set.side_effect = error
            with patch.object(
                oauth_store, "_import_firestore", return_value=fake_firestore
            ):
                with self.assertRaises(
                    oauth_store.OAuthStoreConfigurationError
                ) as raised:
                    oauth_store.create_oauth_state_store("firestore")
            self.assertIn("roles/datastore.user", str(raised.exception))

    def test_transient_startup_error_does_not_block_startup(self):
        fake_firestore = MagicMock()
        document = (
            fake_firestore.Client.return_value.collection.return_value.document.return_value
        )
        document.set.side_effect = google_exceptions.ServiceUnavailable("503")
        with patch.object(
            oauth_store, "_import_firestore", return_value=fake_firestore
        ):
            with self.assertLogs("analytics_mcp.oauth_store", level="WARNING"):
                store = oauth_store.create_oauth_state_store("firestore")
        self.assertIsInstance(store, oauth_store.FirestoreOAuthStateStore)


if __name__ == "__main__":
    unittest.main()
