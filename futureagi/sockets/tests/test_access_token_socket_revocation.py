"""End-to-end tests for access token revocation on WebSocket connections."""

import asyncio
from datetime import timedelta
from unittest.mock import AsyncMock
from urllib.parse import urlencode

import pytest
from channels.testing import WebsocketCommunicator
from django.utils import timezone

from accounts.authentication import generate_access_token
from accounts.models.auth_token import AUTH_TOKEN_EXPIRATION_TIME_IN_MINUTES, AuthToken
from sockets.access_token_guard import REVOKED_TOKEN_CLOSE_CODE
from sockets.consumer import DataConsumer


async def _connect_relay(org, user, token):
    """Helper to connect a relay socket with an access token."""
    query = urlencode({"token": token["access"], "organization_id": str(org.pk)})
    communicator = WebsocketCommunicator(
        DataConsumer.as_asgi(), f"/ws/connect/?{query}"
    )
    connected, _ = await communicator.connect()
    return communicator, connected


@pytest.mark.asyncio
@pytest.mark.django_db
async def test_signout_closes_idle_socket(organization, user):
    """Signing out (is_active=False) closes an idle WebSocket."""
    token = generate_access_token(user=user)
    communicator, connected = await _connect_relay(organization, user, token)
    assert connected

    token_obj = AuthToken.objects.get(id=token["access_id"])
    token_obj.is_active = False
    token_obj.save(update_fields=["is_active"])

    await asyncio.sleep(0.1)
    await communicator.send_json_to({"type": "ping"})

    response = await communicator.receive_output(timeout=5)
    assert response["type"] == "websocket.close"
    assert response["code"] == REVOKED_TOKEN_CLOSE_CODE
    await communicator.disconnect()


@pytest.mark.asyncio
@pytest.mark.django_db
async def test_deleted_token_closes_idle_socket(organization, user):
    """Deleting a token row closes an idle WebSocket."""
    token = generate_access_token(user=user)
    communicator, connected = await _connect_relay(organization, user, token)
    assert connected

    AuthToken.objects.filter(id=token["access_id"]).delete()

    await asyncio.sleep(0.1)
    await communicator.send_json_to({"type": "ping"})

    response = await communicator.receive_output(timeout=5)
    assert response["type"] == "websocket.close"
    assert response["code"] == REVOKED_TOKEN_CLOSE_CODE
    await communicator.disconnect()


@pytest.mark.asyncio
@pytest.mark.django_db
async def test_expired_token_closes_idle_socket(organization, user):
    """A token expired due to inactivity closes an idle WebSocket."""
    token = generate_access_token(user=user)
    communicator, connected = await _connect_relay(organization, user, token)
    assert connected

    token_obj = AuthToken.objects.get(id=token["access_id"])
    old_time = timezone.now() - timedelta(minutes=AUTH_TOKEN_EXPIRATION_TIME_IN_MINUTES + 1)
    token_obj.last_used_at = old_time
    token_obj.save(update_fields=["last_used_at"])

    await asyncio.sleep(0.1)
    await communicator.send_json_to({"type": "ping"})

    response = await communicator.receive_output(timeout=5)
    assert response["type"] == "websocket.close"
    assert response["code"] == REVOKED_TOKEN_CLOSE_CODE
    await communicator.disconnect()


@pytest.mark.asyncio
@pytest.mark.django_db
async def test_administrative_invalidation_closes_socket(organization, user):
    """Administrative token invalidation (is_active=False) closes the socket."""
    token = generate_access_token(user=user)
    communicator, connected = await _connect_relay(organization, user, token)
    assert connected

    AuthToken.objects.filter(id=token["access_id"]).update(is_active=False)

    await asyncio.sleep(0.1)
    await communicator.send_json_to({"type": "ping"})

    response = await communicator.receive_output(timeout=5)
    assert response["type"] == "websocket.close"
    assert response["code"] == REVOKED_TOKEN_CLOSE_CODE
    await communicator.disconnect()


@pytest.mark.asyncio
@pytest.mark.django_db
async def test_valid_token_keeps_socket_open(organization, user):
    """A valid token keeps the socket open and responsive."""
    token = generate_access_token(user=user)
    communicator, connected = await _connect_relay(organization, user, token)
    assert connected

    await asyncio.sleep(0.1)
    await communicator.send_json_to({"type": "ping"})

    response = await communicator.receive_json_from(timeout=5)
    assert response["type"] == "pong"

    await communicator.disconnect()


@pytest.mark.asyncio
@pytest.mark.django_db
async def test_multiple_invalidation_scenarios(organization, user):
    """Test that only the invalidated socket closes, not others."""
    token1 = generate_access_token(user=user)
    token2 = generate_access_token(user=user)

    comm1, connected1 = await _connect_relay(organization, user, token1)
    assert connected1
    comm2, connected2 = await _connect_relay(organization, user, token2)
    assert connected2

    AuthToken.objects.filter(id=token1["access_id"]).update(is_active=False)

    await asyncio.sleep(0.1)

    await comm1.send_json_to({"type": "ping"})
    response1 = await comm1.receive_output(timeout=5)
    assert response1["type"] == "websocket.close"
    assert response1["code"] == REVOKED_TOKEN_CLOSE_CODE

    await comm2.send_json_to({"type": "ping"})
    response2 = await comm2.receive_json_from(timeout=5)
    assert response2["type"] == "pong"

    await comm1.disconnect()
    await comm2.disconnect()


@pytest.mark.asyncio
@pytest.mark.django_db
async def test_token_check_during_message_delivery(organization, user, monkeypatch):
    """Token validation happens before message delivery."""
    from sockets.consumer import DataConsumer

    token = generate_access_token(user=user)
    communicator, connected = await _connect_relay(organization, user, token)
    assert connected

    AuthToken.objects.filter(id=token["access_id"]).update(is_active=False)

    send_data_called = []
    original_send_json = DataConsumer.send_json

    async def mock_send_json(self, content, close=False):
        send_data_called.append(content)
        return await original_send_json(self, content, close)

    monkeypatch.setattr(DataConsumer, "send_json", mock_send_json)

    await communicator.send_json_to({"type": "ping"})

    response = await communicator.receive_output(timeout=5)
    assert response["type"] == "websocket.close"
    assert response["code"] == REVOKED_TOKEN_CLOSE_CODE

    await communicator.disconnect()


@pytest.mark.asyncio
@pytest.mark.django_db
async def test_password_change_simulation(organization, user):
    """Simulates password change by invalidating all user tokens."""
    token = generate_access_token(user=user)
    communicator, connected = await _connect_relay(organization, user, token)
    assert connected

    AuthToken.objects.filter(user=user).update(is_active=False)

    await asyncio.sleep(0.1)
    await communicator.send_json_to({"type": "ping"})

    response = await communicator.receive_output(timeout=5)
    assert response["type"] == "websocket.close"
    assert response["code"] == REVOKED_TOKEN_CLOSE_CODE
    await communicator.disconnect()
