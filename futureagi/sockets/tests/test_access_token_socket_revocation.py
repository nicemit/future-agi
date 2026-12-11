"""Open relay sockets close once the access token behind them is revoked.

Sockets go through the production JWT middleware and URL router with real
access tokens; only the token row is changed directly, as sign-out, a password
change, or an administrator would change it.
"""

import asyncio
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from asgiref.sync import sync_to_async
from django.utils import timezone

from accounts.authentication import decrypt_message, generate_encrypted_message
from accounts.models.auth_token import AUTH_TOKEN_EXPIRATION_TIME_IN_MINUTES, AuthToken
from accounts.services.token_service import issue_tokens
from sockets.access_token_guard import REVOKED_TOKEN_CLOSE_CODE
from sockets.tests.test_membership_revalidation import (
    APPLICATION,
    WebsocketCommunicator,
    closed,
    create_member,
    create_organization,
    frames,
    outputs,
)
from tfc.middleware.jwt_auth import JWTAuthMiddleware

pytestmark = pytest.mark.django_db(transaction=True)


@pytest.fixture(autouse=True)
def process_channel_layer(settings):
    settings.CHANNEL_LAYERS = {
        "default": {"BACKEND": "tfc.channel_layers.ThreadSafeInMemoryChannelLayer"}
    }


async def open_relay_socket(user, org):
    """Open a relay socket and return it with the id of its access token row."""

    token = await sync_to_async(lambda: issue_tokens(user)["access"])()
    socket = WebsocketCommunicator(
        APPLICATION, f"/ws/connect/?token={token}&organization_id={org.pk}"
    )
    connected, code = await socket.connect(timeout=10)
    assert connected, code
    await socket.send_json_to({"type": "ping"})
    assert await socket.receive_json_from(timeout=10) == {"type": "pong"}
    return socket, decrypt_message(token)["id"]


def sign_out(token_id):
    AuthToken.objects.filter(id=token_id).update(is_active=False)


def delete_token(token_id):
    AuthToken.objects.filter(id=token_id).delete()


def expire_token(token_id):
    AuthToken.objects.filter(id=token_id).update(
        last_used_at=timezone.now()
        - timedelta(minutes=AUTH_TOKEN_EXPIRATION_TIME_IN_MINUTES + 1)
    )


@pytest.mark.parametrize(
    "revoke",
    [sign_out, delete_token, expire_token],
    ids=["signed-out", "deleted", "expired"],
)
def test_open_relay_socket_closes_when_its_access_token_is_revoked(revoke):
    org, owner, _, _ = create_organization()

    async def run():
        socket, token_id = await open_relay_socket(owner, org)
        try:
            await sync_to_async(revoke)(token_id)
            await socket.send_json_to({"type": "ping"})
            events = await outputs(socket)
            assert (frames(events), closed(events)) == ([], [REVOKED_TOKEN_CLOSE_CODE])
        finally:
            await socket.disconnect()

    asyncio.run(run())


def test_revoking_one_token_leaves_other_sockets_open():
    org, owner, workspace, _ = create_organization()
    member = create_member(org, workspace)

    async def run():
        revoked, token_id = await open_relay_socket(owner, org)
        kept, _ = await open_relay_socket(member, org)
        try:
            await sync_to_async(sign_out)(token_id)
            await revoked.send_json_to({"type": "ping"})
            events = await outputs(revoked)
            assert closed(events) == [REVOKED_TOKEN_CLOSE_CODE]

            await kept.send_json_to({"type": "ping"})
            assert await kept.receive_json_from(timeout=10) == {"type": "pong"}
        finally:
            await revoked.disconnect()
            await kept.disconnect()

    asyncio.run(run())


@pytest.mark.asyncio
async def test_middleware_records_the_access_token_row_for_a_non_saml_sign_in():
    scopes = []

    async def consumer(scope, receive, send):
        scopes.append(scope)
        assert (await receive())["type"] == "websocket.connect"
        await send({"type": "websocket.accept"})

    bearer = generate_encrypted_message({"user_id": "u", "id": "row-id"})
    middleware = JWTAuthMiddleware(consumer)
    middleware.get_user_from_token = AsyncMock(return_value=(object(), None, bearer))
    middleware.is_support_bearer = AsyncMock(return_value=False)
    socket = WebsocketCommunicator(middleware, f"/ws/connect/?token={bearer}")
    assert (await socket.connect())[0]
    await socket.wait()

    assert scopes[-1]["auth_scope"] is None
    assert scopes[-1]["auth_token_id"] == "row-id"


@pytest.mark.asyncio
async def test_middleware_keeps_the_saml_credential_id():
    scopes = []

    async def consumer(scope, receive, send):
        scopes.append(scope)
        assert (await receive())["type"] == "websocket.connect"
        await send({"type": "websocket.accept"})

    bearer = generate_encrypted_message({"user_id": "u", "id": "row-id"})
    middleware = JWTAuthMiddleware(consumer)
    middleware.get_user_from_token = AsyncMock(
        return_value=(object(), SimpleNamespace(token_id="saml-id"), bearer)
    )
    middleware.is_support_bearer = AsyncMock(return_value=False)
    socket = WebsocketCommunicator(middleware, f"/ws/connect/?token={bearer}")
    assert (await socket.connect())[0]
    await socket.wait()

    assert scopes[-1]["auth_token_id"] == "saml-id"
