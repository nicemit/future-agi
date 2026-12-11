"""Database-authoritative validation for non-SAML access tokens on WebSockets."""

import asyncio
import types
from datetime import timedelta
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest
from django.utils import timezone

from accounts.models.auth_token import AuthToken, AuthTokenType
from sockets.access_token_guard import REVOKED_TOKEN_CLOSE_CODE, AccessTokenGuard


@pytest.fixture
def mock_consumer():
    """Create a mock consumer with required attributes."""
    return types.SimpleNamespace(
        scope={
            "user": types.SimpleNamespace(id=uuid4()),
            "auth_scope": None,
            "auth_token_id": uuid4(),
        },
        close=AsyncMock(),
    )


@pytest.fixture
def mock_consumer_saml():
    """Create a mock consumer for SAML auth (should bypass access token checks)."""
    return types.SimpleNamespace(
        scope={
            "user": types.SimpleNamespace(id=uuid4()),
            "auth_scope": types.SimpleNamespace(org_id=uuid4(), token_id=uuid4()),
            "auth_token_id": uuid4(),
        },
        close=AsyncMock(),
    )


@pytest.mark.parametrize("start", [5.0, 10_000.0], ids=["early", "later"])
def test_pushes_reuse_a_recent_check_until_the_interval_ends(
    start, mock_consumer, settings
):
    """Inbound frames always check; pushes reuse a check within the interval."""
    settings.ACCESS_TOKEN_SOCKET_REVALIDATE_SECONDS = 30
    clock = types.SimpleNamespace(now=start)
    guard = AccessTokenGuard(mock_consumer)

    async def run():
        assert await guard.ensure_live(inbound=True)
        clock.now = start + 29.5
        assert await guard.ensure_live(inbound=False)
        assert check.await_count == 1
        assert await guard.ensure_live(inbound=True)
        assert check.await_count == 2
        clock.now = start + 29.5 + 30
        assert await guard.ensure_live(inbound=False)
        assert check.await_count == 3

    with (
        patch(
            "sockets.access_token_guard.time",
            types.SimpleNamespace(monotonic=lambda: clock.now),
        ),
        patch.object(AccessTokenGuard, "_validate", new_callable=AsyncMock) as check,
    ):
        check.return_value = True
        asyncio.run(run())


def test_saml_tokens_bypass_access_token_guard(mock_consumer_saml):
    """SAML tokens (auth_scope not None) are not checked by AccessTokenGuard."""
    guard = AccessTokenGuard(mock_consumer_saml)

    async def run():
        assert await guard.ensure_live(inbound=True)
        assert await guard.ensure_live(inbound=False)

    with patch.object(AccessTokenGuard, "_validate", new_callable=AsyncMock) as check:
        asyncio.run(run())

    check.assert_not_awaited()


def test_revoked_token_closes_socket(mock_consumer):
    """When a token is revoked, the socket closes with 4001."""
    guard = AccessTokenGuard(mock_consumer)

    async def run():
        await guard.ensure_live(inbound=True)

    with patch.object(AccessTokenGuard, "_validate", new_callable=AsyncMock) as check:
        check.return_value = False
        asyncio.run(run())

    mock_consumer.close.assert_awaited_once_with(code=REVOKED_TOKEN_CLOSE_CODE)
    assert guard.revoked is True


def test_revoked_socket_cannot_be_reused(mock_consumer):
    """Once revoked, subsequent checks return False immediately."""
    guard = AccessTokenGuard(mock_consumer)

    async def run():
        await guard.ensure_live(inbound=True)
        assert not await guard.ensure_live(inbound=True)
        assert not await guard.ensure_live(inbound=False)

    with patch.object(AccessTokenGuard, "_validate", new_callable=AsyncMock) as check:
        check.return_value = False
        asyncio.run(run())

    assert check.await_count == 1


def test_closed_socket_returns_false(mock_consumer):
    """A closed socket returns False without checking the database."""
    guard = AccessTokenGuard(mock_consumer)
    guard.stop()

    async def run():
        assert not await guard.ensure_live(inbound=True)
        assert not await guard.ensure_live(inbound=False)

    with patch.object(AccessTokenGuard, "_validate", new_callable=AsyncMock) as check:
        asyncio.run(run())

    check.assert_not_awaited()


def test_validation_error_keeps_socket_open(mock_consumer):
    """Database errors during validation do not close the socket."""
    guard = AccessTokenGuard(mock_consumer)

    async def run():
        result = await guard.ensure_live(inbound=True)
        return result

    with patch.object(AccessTokenGuard, "_validate", new_callable=AsyncMock) as check:
        check.side_effect = Exception("Database error")
        result = asyncio.run(run())

    assert result is True
    mock_consumer.close.assert_not_awaited()


@pytest.mark.django_db(transaction=True)
def test_inactive_token_fails_validation(user):
    """A token with is_active=False fails validation."""
    token = AuthToken.objects.create(
        user=user,
        auth_type=AuthTokenType.ACCESS.value,
        is_active=False,
        last_used_at=timezone.now(),
    )
    guard = AccessTokenGuard(types.SimpleNamespace(scope={}, close=AsyncMock()))

    async def run():
        return await guard._validate(token.id)

    result = asyncio.run(run())
    assert result is False


@pytest.mark.django_db(transaction=True)
def test_deleted_token_fails_validation(user):
    """A deleted token (not in DB) fails validation."""
    token_id = uuid4()
    guard = AccessTokenGuard(types.SimpleNamespace(scope={}, close=AsyncMock()))

    async def run():
        return await guard._validate(token_id)

    result = asyncio.run(run())
    assert result is False


@pytest.mark.django_db(transaction=True)
def test_expired_token_fails_validation(user):
    """A token expired due to inactivity fails validation."""
    from accounts.models.auth_token import AUTH_TOKEN_EXPIRATION_TIME_IN_MINUTES

    old_time = timezone.now() - timedelta(
        minutes=AUTH_TOKEN_EXPIRATION_TIME_IN_MINUTES + 1
    )
    token = AuthToken.objects.create(
        user=user,
        auth_type=AuthTokenType.ACCESS.value,
        is_active=True,
        last_used_at=old_time,
    )
    guard = AccessTokenGuard(types.SimpleNamespace(scope={}, close=AsyncMock()))

    async def run():
        return await guard._validate(token.id)

    result = asyncio.run(run())
    assert result is False


@pytest.mark.django_db(transaction=True)
def test_active_token_passes_validation(user):
    """An active, non-expired access token passes validation."""
    token = AuthToken.objects.create(
        user=user,
        auth_type=AuthTokenType.ACCESS.value,
        is_active=True,
        last_used_at=timezone.now(),
    )
    guard = AccessTokenGuard(types.SimpleNamespace(scope={}, close=AsyncMock()))

    async def run():
        return await guard._validate(token.id)

    result = asyncio.run(run())
    assert result is True


@pytest.mark.django_db(transaction=True)
def test_non_access_token_fails_validation(user):
    """A refresh token fails validation (only access tokens are valid)."""
    token = AuthToken.objects.create(
        user=user,
        auth_type=AuthTokenType.REFRESH.value,
        is_active=True,
        last_used_at=timezone.now(),
    )
    guard = AccessTokenGuard(types.SimpleNamespace(scope={}, close=AsyncMock()))

    async def run():
        return await guard._validate(token.id)

    result = asyncio.run(run())
    assert result is False


def test_consumer_hook_called_on_revocation(mock_consumer):
    """When a token is revoked, the consumer's hook is called if it exists."""
    hook_called = []

    async def on_revoked():
        hook_called.append(True)

    mock_consumer._on_access_token_revoked = on_revoked
    guard = AccessTokenGuard(mock_consumer)

    async def run():
        await guard.ensure_live(inbound=True)

    with patch.object(AccessTokenGuard, "_validate", new_callable=AsyncMock) as check:
        check.return_value = False
        asyncio.run(run())

    assert len(hook_called) == 1


def test_missing_consumer_hook_does_not_error(mock_consumer):
    """If the consumer has no hook, revocation still works."""
    guard = AccessTokenGuard(mock_consumer)

    async def run():
        await guard.ensure_live(inbound=True)

    with patch.object(AccessTokenGuard, "_validate", new_callable=AsyncMock) as check:
        check.return_value = False
        asyncio.run(run())

    mock_consumer.close.assert_awaited_once()


def test_failing_consumer_hook_does_not_break_revocation(mock_consumer):
    """If the consumer's hook raises, revocation still completes."""

    async def failing_hook():
        raise RuntimeError("Hook failed")

    mock_consumer._on_access_token_revoked = failing_hook
    guard = AccessTokenGuard(mock_consumer)

    async def run():
        await guard.ensure_live(inbound=True)

    with patch.object(AccessTokenGuard, "_validate", new_callable=AsyncMock) as check:
        check.return_value = False
        asyncio.run(run())

    mock_consumer.close.assert_awaited_once()
    assert guard.revoked is True
