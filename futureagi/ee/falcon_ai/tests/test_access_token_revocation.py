"""Falcon AI sockets close when their access token is revoked.

Sockets go through the production JWT middleware with real access tokens. When
a token is invalidated (sign-out, password change, admin action, or deleted),
the socket closes and stops its agent run.
"""

import asyncio
from unittest.mock import patch

import pytest
from asgiref.sync import sync_to_async
from channels.routing import URLRouter
from django.urls import re_path

from accounts.models.auth_token import AuthToken
from accounts.services.token_service import issue_tokens
from ee.falcon_ai.consumers import FalconAIConsumer
from sockets.access_token_guard import REVOKED_TOKEN_CLOSE_CODE
from sockets.tests.test_membership_revalidation import (
    FakeClock,
    WebsocketCommunicator,
    closed,
    create_member,
    create_organization,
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
        runs.append(self._start_agent_run(asyncio.Event().wait()))

    with (
        patch("ee.falcon_ai.consumers.check_ee_feature"),
        patch.object(FalconAIConsumer, "_handle_chat", start_run),
    ):
        yield runs


async def open_falcon_socket(user, workspace):
    token_dict = await sync_to_async(lambda: issue_tokens(user))()
    token = token_dict["access"]
    token_id = token_dict["access_id"]
    socket = WebsocketCommunicator(
        APPLICATION, f"/ws/falcon-ai/?token={token}&workspace_id={workspace.pk}"
    )
    connected, code = await socket.connect(timeout=10)
    assert connected, code
    await socket.send_json_to({"type": "ping"})
    assert await socket.receive_json_from(timeout=10) == {"type": "pong"}
    return socket, token_id


async def start_agent_run(socket, runs):
    started = len(runs)
    await socket.send_json_to({"type": "chat", "message": "test question"})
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


def test_signout_closes_falcon_socket_and_stops_run(falcon_environment):
    """Signing out (is_active=False) closes Falcon socket and stops the run."""
    org, owner, workspace, _ = create_organization()

    async def run():
        socket, token_id = await open_falcon_socket(owner, workspace)
        try:
            agent_run = await start_agent_run(socket, falcon_environment)
            assert not agent_run.done()

            await sync_to_async(lambda: AuthToken.objects.filter(id=token_id).update(is_active=False))()

            await asyncio.sleep(0.5)

            await socket.send_json_to({"type": "ping"})

            close_frame = await outputs(socket)
            assert closed(close_frame, REVOKED_TOKEN_CLOSE_CODE)

            await wait_until_done(agent_run)
            assert agent_run.done()

        finally:
            await socket.disconnect()

    with FakeClock():
        asyncio.run(run())


def test_deleted_token_closes_falcon_socket(falcon_environment):
    """Deleting a token closes Falcon socket and stops the run."""
    org, owner, workspace, _ = create_organization()

    async def run():
        socket, token_id = await open_falcon_socket(owner, workspace)
        try:
            agent_run = await start_agent_run(socket, falcon_environment)
            assert not agent_run.done()

            await sync_to_async(lambda: AuthToken.objects.filter(id=token_id).delete())()

            await asyncio.sleep(0.5)

            await socket.send_json_to({"type": "ping"})

            close_frame = await outputs(socket)
            assert closed(close_frame, REVOKED_TOKEN_CLOSE_CODE)

            await wait_until_done(agent_run)
            assert agent_run.done()

        finally:
            await socket.disconnect()

    with FakeClock():
        asyncio.run(run())


def test_valid_token_keeps_falcon_socket_open(falcon_environment):
    """A valid token keeps the Falcon socket open."""
    org, owner, workspace, _ = create_organization()

    async def run():
        socket, token_id = await open_falcon_socket(owner, workspace)
        try:
            agent_run = await start_agent_run(socket, falcon_environment)
            assert not agent_run.done()

            await asyncio.sleep(0.5)

            await socket.send_json_to({"type": "ping"})
            response = await socket.receive_json_from(timeout=10)
            assert response["type"] == "pong"

            assert not agent_run.done()

        finally:
            await socket.disconnect()

    with FakeClock():
        asyncio.run(run())


def test_one_revoked_token_does_not_affect_other_sockets(falcon_environment):
    """Revoking one token closes only that socket, not others."""
    org, owner, workspace, _ = create_organization()
    member = create_member(org, workspace)

    async def run():
        owner_socket, owner_token_id = await open_falcon_socket(owner, workspace)
        member_socket, member_token_id = await open_falcon_socket(member, workspace)
        try:
            owner_run = await start_agent_run(owner_socket, falcon_environment)
            member_run = await start_agent_run(member_socket, falcon_environment)

            await sync_to_async(lambda: AuthToken.objects.filter(id=owner_token_id).update(is_active=False))()

            await asyncio.sleep(0.5)

            await owner_socket.send_json_to({"type": "ping"})
            close_frame = await outputs(owner_socket)
            assert closed(close_frame, REVOKED_TOKEN_CLOSE_CODE)

            await wait_until_done(owner_run)
            assert owner_run.done()

            await member_socket.send_json_to({"type": "ping"})
            response = await member_socket.receive_json_from(timeout=10)
            assert response["type"] == "pong"
            assert not member_run.done()

        finally:
            await owner_socket.disconnect()
            await member_socket.disconnect()

    with FakeClock():
        asyncio.run(run())
