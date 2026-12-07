"""Database-authoritative liveness checks for non-SAML WebSocket sessions."""

from __future__ import annotations

import time

import structlog
from channels.db import database_sync_to_async
from django.conf import settings
from django.utils import timezone

from accounts.models.auth_token import (
    AUTH_TOKEN_EXPIRATION_TIME_IN_MINUTES,
    AuthToken,
    AuthTokenType,
)

logger = structlog.get_logger(__name__)

# Close code for a revoked or expired access token.
REVOKED_TOKEN_CLOSE_CODE = 4001


class AccessTokenGuard:
    """Revalidate non-SAML access tokens before inbound frames and periodic pushes.

    A refused credential closes the socket with 4001. The guard checks the token
    is still active, not expired due to inactivity, and not deleted. This covers
    sign-out (is_active=False), password changes (token deleted or invalidated),
    administrative invalidation (is_active=False), and deleted rows.
    """

    def __init__(self, consumer):
        self.consumer = consumer
        self.revoked = False
        self.closed = False
        self._last_validated_at: float | None = None

    def stop(self) -> None:
        """Mark the socket as closed; no further validation needed."""
        self.closed = True

    def _is_inactive(self) -> bool:
        return self.revoked or self.closed

    async def ensure_live(self, *, inbound: bool) -> bool:
        """Return whether the socket remains usable, closing revoked sessions.

        Revalidates the access token from the database at a bounded interval.
        Returns False if the token is no longer valid, True otherwise.
        For SAML sockets (auth_scope is not None), always returns True as they
        are validated by SamlSocketGuard.
        """
        auth_scope = self.consumer.scope.get("auth_scope")
        if auth_scope is not None:
            return True
        token_id = self.consumer.scope.get("auth_token_id")
        if token_id is None:
            return True
        if self._is_inactive():
            return False

        now_monotonic = time.monotonic()
        interval = getattr(settings, "ACCESS_TOKEN_SOCKET_REVALIDATE_SECONDS", 30)
        if (
            not inbound
            and self._last_validated_at is not None
            and now_monotonic - self._last_validated_at < interval
        ):
            return True

        try:
            is_valid = await self._validate(token_id)
            if not is_valid:
                await self._revoke("token_invalid")
                return False
        except Exception as exc:
            logger.warning(
                "access_token_socket_check_failed",
                error_type=type(exc).__name__,
                transport="websocket",
            )
            return True

        if self._is_inactive():
            return False
        self._last_validated_at = now_monotonic
        return True

    @database_sync_to_async
    def _validate(self, token_id) -> bool:
        """Check if the access token is still valid.

        Returns True if the token exists, is active, is an access token,
        and has not expired due to inactivity.
        """
        token_row = (
            AuthToken.objects.filter(id=token_id)
            .values("id", "is_active", "auth_type", "last_used_at", "auth_origin")
            .first()
        )
        if token_row is None:
            return False
        if not token_row["is_active"]:
            return False
        if token_row["auth_type"] != AuthTokenType.ACCESS.value:
            return False

        now = timezone.now()
        from datetime import timedelta

        expiration_threshold = now - timedelta(
            minutes=AUTH_TOKEN_EXPIRATION_TIME_IN_MINUTES
        )
        if (
            token_row["last_used_at"] is None
            or token_row["last_used_at"] < expiration_threshold
        ):
            return False

        return True

    async def _revoke(self, reason: str) -> None:
        if self._is_inactive():
            return
        self.revoked = True
        logger.info(
            "access_token_socket_revoked",
            reason=reason,
            transport="websocket",
        )
        await self.consumer.close(code=REVOKED_TOKEN_CLOSE_CODE)
        await self._notify_consumer("_on_access_token_revoked")

    async def _notify_consumer(self, hook_name: str) -> None:
        """Await the consumer's optional hook; a failing hook is logged."""

        hook = getattr(self.consumer, hook_name, None)
        if hook is None:
            return
        try:
            await hook()
        except Exception as exc:
            logger.warning(
                "access_token_socket_hook_failed",
                hook=hook_name,
                error_type=type(exc).__name__,
                transport="websocket",
            )
