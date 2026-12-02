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

"""Durable storage for the OAuth state that must survive a server restart.

The built-in OAuth provider keeps everything in process memory by default, so a
restart (a redeploy, or Cloud Run scaling to zero) forgets every registered MCP
client and every refresh token. MCP clients keep using the client ID they were
issued, so after a restart they can neither refresh nor sign in again.

A store persists the two long-lived pieces of state:

- MCP client registrations, keyed by client ID.
- Which MCP client a Google refresh token was issued to. The refresh token
  itself is never stored; records are keyed by its SHA-256 digest.

Pending authorizations, authorization codes, and access tokens are short-lived
and stay in memory.
"""

import hashlib
import logging
from typing import Optional, Protocol

from mcp.server.auth.provider import RefreshToken
from mcp.shared.auth import OAuthClientInformationFull

logger = logging.getLogger(__name__)

OAUTH_STORE_MEMORY = "memory"
OAUTH_STORE_FIRESTORE = "firestore"
OAUTH_STORE_CHOICES = (OAUTH_STORE_MEMORY, OAUTH_STORE_FIRESTORE)

_CLIENTS_COLLECTION = "analytics_mcp_oauth_clients"
_REFRESH_TOKENS_COLLECTION = "analytics_mcp_oauth_refresh_tokens"
_HEALTH_COLLECTION = "analytics_mcp_oauth_health"
_HEALTH_DOCUMENT = "startup"
_STARTUP_CHECK_TIMEOUT_SECONDS = 15


class OAuthStoreConfigurationError(RuntimeError):
    """Raised when the configured OAuth state store cannot be used."""


class OAuthStateStore(Protocol):
    """Durable storage for MCP client registrations and refresh token owners."""

    async def get_client(
        self, client_id: str
    ) -> Optional[OAuthClientInformationFull]:
        """Returns the stored registration for client_id, if any."""

    async def save_client(
        self, client_info: OAuthClientInformationFull
    ) -> None:
        """Stores an MCP client registration."""

    async def get_refresh_token(self, token: str) -> Optional[RefreshToken]:
        """Returns the stored record for a refresh token, if any."""

    async def save_refresh_token(self, refresh_token: RefreshToken) -> None:
        """Stores which client and scopes a refresh token was issued for."""

    async def delete_refresh_token(self, token: str) -> None:
        """Removes the stored record for a refresh token."""


def _refresh_token_key(token: str) -> str:
    """Derives a non-reversible document ID for a refresh token."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _import_firestore():
    """Imports the optional Firestore client library."""
    try:
        from google.cloud import firestore
    except ImportError as exc:
        raise OAuthStoreConfigurationError(
            "The 'firestore' OAuth store requires the google-cloud-firestore "
            "package. Install it with: pip install 'analytics-mcp[firestore]'"
        ) from exc
    return firestore


class FirestoreOAuthStateStore:
    """Stores OAuth state in the project's default Firestore database."""

    def __init__(self) -> None:
        self._firestore = _import_firestore()
        self._client = None

    def _db(self):
        """Returns the async client, created on first use inside the event loop."""
        if self._client is None:
            self._client = self._firestore.AsyncClient()
        return self._client

    def check_access(self) -> None:
        """Verifies at startup that the database exists and is writable.

        Raises OAuthStoreConfigurationError for problems that will not fix
        themselves (no database, no permission), so a misconfigured deployment
        fails immediately instead of silently losing sign-ins at the next
        restart. Transient errors are logged and do not block startup.
        """
        from google.api_core import exceptions as google_exceptions
        from google.auth import exceptions as auth_exceptions

        try:
            sync_client = self._firestore.Client()
            sync_client.collection(_HEALTH_COLLECTION).document(
                _HEALTH_DOCUMENT
            ).set(
                {"checked_at": self._firestore.SERVER_TIMESTAMP},
                timeout=_STARTUP_CHECK_TIMEOUT_SECONDS,
            )
        except (
            google_exceptions.NotFound,
            google_exceptions.PermissionDenied,
            google_exceptions.FailedPrecondition,
            auth_exceptions.DefaultCredentialsError,
        ) as exc:
            raise OAuthStoreConfigurationError(
                "The 'firestore' OAuth store is not usable. Check that a "
                "Firestore (Native mode) default database exists in this "
                "project and that the server's service account has the "
                f"'roles/datastore.user' role. Underlying error: {exc}"
            ) from exc
        except google_exceptions.GoogleAPICallError as exc:
            logger.warning(
                "Could not verify the Firestore OAuth store at startup; "
                "continuing: %s",
                exc,
            )

    async def get_client(
        self, client_id: str
    ) -> Optional[OAuthClientInformationFull]:
        snapshot = (
            await self._db()
            .collection(_CLIENTS_COLLECTION)
            .document(client_id)
            .get()
        )
        if not snapshot.exists:
            return None
        return OAuthClientInformationFull.model_validate_json(
            snapshot.get("client_json")
        )

    async def save_client(
        self, client_info: OAuthClientInformationFull
    ) -> None:
        await self._db().collection(_CLIENTS_COLLECTION).document(
            client_info.client_id
        ).set(
            {
                "client_json": client_info.model_dump_json(),
                "updated_at": self._firestore.SERVER_TIMESTAMP,
            }
        )

    async def get_refresh_token(self, token: str) -> Optional[RefreshToken]:
        snapshot = (
            await self._db()
            .collection(_REFRESH_TOKENS_COLLECTION)
            .document(_refresh_token_key(token))
            .get()
        )
        if not snapshot.exists:
            return None
        data = snapshot.to_dict()
        return RefreshToken(
            token=token,
            client_id=data["client_id"],
            scopes=list(data.get("scopes") or []),
            resource=data.get("resource"),
        )

    async def save_refresh_token(self, refresh_token: RefreshToken) -> None:
        await self._db().collection(_REFRESH_TOKENS_COLLECTION).document(
            _refresh_token_key(refresh_token.token)
        ).set(
            {
                "client_id": refresh_token.client_id,
                "scopes": list(refresh_token.scopes),
                "resource": refresh_token.resource,
                "updated_at": self._firestore.SERVER_TIMESTAMP,
            }
        )

    async def delete_refresh_token(self, token: str) -> None:
        await self._db().collection(_REFRESH_TOKENS_COLLECTION).document(
            _refresh_token_key(token)
        ).delete()


def create_oauth_state_store(kind: str) -> Optional[OAuthStateStore]:
    """Creates the configured store, or None to keep all state in memory."""
    if kind == OAUTH_STORE_MEMORY:
        return None
    if kind == OAUTH_STORE_FIRESTORE:
        store = FirestoreOAuthStateStore()
        store.check_access()
        return store
    raise OAuthStoreConfigurationError(
        f"Unknown OAuth store {kind!r}. Expected one of: "
        f"{', '.join(OAUTH_STORE_CHOICES)}."
    )
