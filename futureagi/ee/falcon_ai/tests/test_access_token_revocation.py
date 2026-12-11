"""Open Falcon AI sockets close once the access token behind them is revoked.

Sockets go through the production JWT middleware with real access tokens. Only
the agent run itself is replaced, by a task that waits until it is stopped,
and the token row is changed directly, as sign-out or a password change would.
"""

import asyncio
from unittest.mock import patch

import pytest
from asgiref.sync import sync_to_async
from channels.routing import URLRouter
from django.urls import re_path

from accounts.authentication import decrypt_message
from accounts.models.auth_token import AuthToken
from accounts.services.token_service import issue_tokens
from ee.falcon_ai.consumers import FalconAIConsumer
from sockets.access_token_guard import REVOKED_TOKEN_CLOSE_CODE
from sockets.tests.test_membership_revalidation import (
    WebsocketCommunicator,
    closed,
    create_member,
    create_organization,
    frames,
    outputs,
)
from tfc.middleware.jwt_auth import JWTAuthMiddleware

pytestmark = pytest.mark.django_db(transaction=True)

APPLICATION = JWTAuthMiddleware(
    URLRouter([re_path(r"ws/falcon-ai/$", FalconAIConsumer.as_asgi())])
)


@pytest.fixture(autouse=True)
def falcon_environment(settings):
    settings.CHANNEL_LAYERS = {
        "default": {"BACKEND": "tfc.channel_layers.ThreadSafeInMemoryChannelLayer"}
    }
    runs = []

    async def start_run(self, content):
        # Stand in for the agent loop: a run that lasts until it is stopped.
        runs.append(self._start_agent_run(asyncio.Event().wait()))

    with (
        patch("ee.falcon_ai.consumers.check_ee_feature"),
        patch.object(FalconAIConsumer, "_handle_chat", start_run),
    ):
        yield runs


async def open_falcon_socket(user, workspace):
    """Open a Falcon socket and return it with the id of its access token row."""

    token = await sync_to_async(lambda: issue_tokens(user)["access"])()
    socket = WebsocketCommunicator(
        APPLICATION, f"/ws/falcon-ai/?token={token}&workspace_id={workspace.pk}"
    )
    connected, code = await socket.connect(timeout=10)
    assert connected, code
    await socket.send_json_to({"type": "ping"})
    assert await socket.receive_json_from(timeout=10) == {"type": "pong"}
    return socket, decrypt_message(token)["id"]


async def start_agent_run(socket, runs):
    started = len(runs)
    await socket.send_json_to({"type": "chat", "message": "synthetic question"})
    for _ in range(100):
        if len(runs) > started:
            return runs[-1]
        await asyncio.sleep(0.02)
    raise AssertionError("agent run did not start")


async def wait_until_done(task):
    for _ in range(100):
        if task.done():
            return
        await asyncio.sleep(0.02)


def sign_out(token_id):
    AuthToken.objects.filter(id=token_id).update(is_active=False)


def delete_token(token_id):
    AuthToken.objects.filter(id=token_id).delete()


@pytest.mark.parametrize(
    "revoke", [sign_out, delete_token], ids=["signed-out", "deleted"]
)
def test_open_falcon_socket_closes_and_stops_its_run_when_its_token_is_revoked(
    falcon_environment, revoke
):
    org, owner, workspace, _ = create_organization()
    member = create_member(org, workspace)

    async def run():
        revoked, token_id = await open_falcon_socket(member, workspace)
        kept, _ = await open_falcon_socket(owner, workspace)
        try:
            revoked_run = await start_agent_run(revoked, falcon_environment)
            kept_run = await start_agent_run(kept, falcon_environment)

            await sync_to_async(revoke)(token_id)
            await revoked.send_json_to({"type": "ping"})
            events = await outputs(revoked)
            assert (frames(events), closed(events)) == ([], [REVOKED_TOKEN_CLOSE_CODE])
            await wait_until_done(revoked_run)
            assert revoked_run.cancelled()

            # Another sign-in keeps its socket and run.
            assert not kept_run.done()
            await kept.send_json_to({"type": "ping"})
            assert await kept.receive_json_from(timeout=10) == {"type": "pong"}
        finally:
            for task in falcon_environment:
                task.cancel()
            await revoked.disconnect()
            await kept.disconnect()

    asyncio.run(run())
