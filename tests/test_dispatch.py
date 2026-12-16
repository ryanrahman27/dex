import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from taku_live.runtime import Rejected, Request
from taku_live.server import Frames, app_for


def req(ident="one", revision=0, skill="pick", target="blue"):
    return Request(request_id=ident, skill=skill, target=target, expected_scene_revision=revision)


def test_rejections(rt):
    with pytest.raises(Rejected, match="INVALID_TARGET"):
        rt.submit(req("a", target="unknown"))
    with pytest.raises(Rejected, match="PRECONDITION"):
        rt.submit(req("b", skill="place", target="right"))
    with pytest.raises(Rejected, match="STALE_SCENE"):
        rt.submit(req("c", revision=1))
    with pytest.raises(ValidationError):
        Request(**req().model_dump(), joint=[0])
    assert not rt.active


def test_exclusive_idempotent_and_cancel(rt):
    receipt = rt.submit(req())
    assert rt.submit(req()) == receipt
    with pytest.raises(Rejected, match="ID_CONFLICT"):
        rt.submit(req(target="red"))
    with pytest.raises(Rejected, match="BUSY"):
        rt.submit(req("second", 1))
    for _ in range(30):
        rt.tick()
    with pytest.raises(Rejected, match="STALE_EXECUTION"):
        rt.cancel("other")
    event = rt.cancel(receipt["execution_id"])
    assert event["status"] == "CANCELED"
    old = rt.world.d.ctrl.copy()
    for _ in range(20):
        rt.tick()
    np.testing.assert_array_equal(old, rt.world.d.ctrl)
    assert rt.submit(req()) == receipt
    assert not rt.active
    assert rt.execute("pick", "green")["status"] == "SUCCEEDED"


def test_interrupt_carry(rt):
    rt.execute("pick", "blue")
    assert rt.world.held == "blue"
    receipt = rt.submit(req("carry", rt.revision, "place", "left"))
    for _ in range(40):
        rt.tick()
    rt.cancel(receipt["execution_id"])
    for _ in range(40):
        rt.tick()
    assert rt.world.held == "blue"
    assert rt.execute("place", "right")["status"] == "SUCCEEDED"
    assert rt.world.location("blue") == "right"


def test_api(rt):
    with TestClient(app_for(rt, Frames()), base_url="http://127.0.0.1:8000") as client:
        assert client.get("/").status_code == 200
        assert client.get("/static/app.js").headers["content-type"].startswith("text/javascript")
        assert client.get("/state").json()["available"]["pick"] == ["blue", "green", "red"]
        assert client.get("/skills").json()["arm"] == "right"
        assert client.get("/camera/unknown").status_code == 404
        assert client.get("/state", headers={"host": "attacker.test"}).status_code == 403
        assert client.post("/skills", json=req().model_dump()).status_code == 403
        client.headers["X-Taku"] = "dashboard"
        assert (
            client.post(
                "/skills", json=req().model_dump(), headers={"origin": "https://example.org"}
            ).status_code
            == 403
        )
        assert client.post("/perturb/blue").status_code == 404
        r = client.post("/skills", json=req().model_dump())
        assert r.status_code == 202
        assert client.post("/cancel/other").status_code == 409
        assert client.post("/cancel/" + r.json()["execution_id"]).json()["status"] == "CANCELED"
        assert client.post("/skills", json={}).status_code == 422
