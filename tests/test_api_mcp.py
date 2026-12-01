"""Tests for api/mcp.py, the `revenant mcp` server (spec place-history, Properties 4 and 5).

CPU only: synthetic outputs trees in temporary folders, small PNG check sheets made with Pillow,
and one real subprocess that speaks the stdio transport. No network, no Modal.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from PIL import Image

from api import history, mcp, store
from tests.test_api_history import DESK
from tests.test_api_store import make_commit, make_diff

REPO = Path(__file__).resolve().parents[1]


def build_outputs(root: Path, *, sheet_size: tuple[int, int] = (1600, 896)) -> None:
    """A place `desk` with commits a, b, c; diffs a..b (with two check sheets) and b..c (no diff)."""
    for c in ("a", "b", "c"):
        make_commit(root, c)
    make_commit(root, "loose")
    store.create_place(root, "desk", ["a", "b", "c"])
    folder = make_diff(root, "a", "b", counts=DESK["counts"], registration=DESK["registration"])
    (folder / "views").mkdir()
    for name, colour in (("000087.png", (200, 30, 40)), ("000295.png", (30, 200, 60))):
        Image.new("RGB", sheet_size, colour).save(folder / "views" / name)
    report = json.loads((folder / "report.json").read_text())
    (folder / "report.json").write_text(json.dumps({**report, "views": ["000087.png", "000295.png"]}))
    make_diff(root, "b", "c", status="no_diff", reason="too few shared points (12)")


def call(server: mcp.McpServer, method: str, params: dict | None = None, rid: int = 1) -> dict:
    out = server.handle({"jsonrpc": "2.0", "id": rid, "method": method, "params": params or {}})
    assert out is not None and out["id"] == rid and out["jsonrpc"] == "2.0"
    return out


def tool(server: mcp.McpServer, name: str, **arguments: object) -> dict:
    return call(server, "tools/call", {"name": name, "arguments": arguments})["result"]


def text_of(result: dict) -> str:
    return "\n".join(c["text"] for c in result["content"] if c["type"] == "text")


@pytest.fixture
def server(tmp_path: Path) -> mcp.McpServer:
    build_outputs(tmp_path)
    return mcp.McpServer(tmp_path, log=lambda _line: None)


# --- protocol ------------------------------------------------------------------------------------


@pytest.mark.parametrize("asked", list(mcp.PROTOCOL_VERSIONS))
def test_initialize_echoes_a_supported_version(server: mcp.McpServer, asked: str) -> None:
    result = call(server, "initialize", {"protocolVersion": asked, "capabilities": {}})["result"]
    assert result["protocolVersion"] == asked
    assert result["serverInfo"]["name"] == "revenant"
    assert set(result["capabilities"]) == {"tools", "prompts", "resources"}
    assert result["capabilities"]["resources"] == {"subscribe": False, "listChanged": False}
    assert "unfilmed" in result["instructions"]


@pytest.mark.parametrize("asked", ["1999-01-01", None, 5])
def test_initialize_answers_the_newest_version_otherwise(server: mcp.McpServer, asked: object) -> None:
    result = call(server, "initialize", {"protocolVersion": asked})["result"]
    assert result["protocolVersion"] == mcp.PROTOCOL_VERSIONS[0]


def test_ping_unknown_method_and_bad_params(server: mcp.McpServer) -> None:
    assert call(server, "ping")["result"] == {}
    assert call(server, "resources/subscribe", {"uri": mcp.PLACES_URI})["error"]["code"] == mcp.METHOD_NOT_FOUND
    out = server.handle({"jsonrpc": "2.0", "id": "x", "method": "ping", "params": [1]})
    assert out == {
        "jsonrpc": "2.0",
        "id": "x",
        "error": {"code": mcp.INVALID_PARAMS, "message": out["error"]["message"]},
    }
    assert server.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    assert server.handle({"jsonrpc": "2.0", "id": 4, "result": {}}) is None  # a client response
    assert json.loads(server.handle_line("not json"))["error"]["code"] == mcp.PARSE_ERROR
    assert json.loads(server.handle_line("[]"))["error"]["code"] == mcp.INVALID_REQUEST
    assert server.handle({"jsonrpc": "2.0", "id": None, "method": "ping"})["error"]["code"] == mcp.INVALID_REQUEST
    assert server.handle({"jsonrpc": "1.0", "id": 2, "method": "ping"})["error"]["code"] == mcp.INVALID_REQUEST


def test_internal_errors_hide_the_traceback(server: mcp.McpServer, monkeypatch: pytest.MonkeyPatch) -> None:
    logged: list[str] = []
    server.log = logged.append

    def boom(_args: dict) -> tuple:
        raise RuntimeError("secret detail")

    monkeypatch.setitem(server._tools, "list_places", boom)
    out = call(server, "tools/call", {"name": "list_places"})
    assert out["error"]["code"] == mcp.INTERNAL_ERROR
    assert "secret detail" not in json.dumps(out)
    assert "secret detail" in logged[0]


json_values = st.recursive(
    st.none() | st.booleans() | st.integers() | st.floats(allow_nan=False) | st.text(max_size=6),
    lambda inner: st.lists(inner, max_size=3) | st.dictionaries(st.text(max_size=8), inner, max_size=4),
    max_leaves=10,
)
methods = st.sampled_from(
    [
        "initialize",
        "ping",
        "tools/list",
        "tools/call",
        "prompts/list",
        "prompts/get",
        "resources/list",
        "resources/templates/list",
        "resources/read",
        "nope",
    ]
)
requests = st.fixed_dictionaries(
    {"jsonrpc": st.just("2.0") | json_values, "method": methods | json_values},
    optional={"id": st.integers() | st.text(max_size=4) | json_values, "params": json_values},
)


@settings(max_examples=150)
@given(st.one_of(json_values, requests))
def test_property_4_one_well_formed_answer_per_request(message: object) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        server = mcp.McpServer(Path(tmp), log=lambda _line: None)
        line = server.handle_line(json.dumps(message))
    is_response = isinstance(message, dict) and "method" not in message and ("result" in message or "error" in message)
    if isinstance(message, dict) and ("id" not in message or is_response):
        assert line is None
        return
    assert line is not None and "\n" not in line
    answer = json.loads(line)
    assert answer["jsonrpc"] == "2.0"
    assert ("result" in answer) != ("error" in answer)
    rid = message.get("id") if isinstance(message, dict) else None
    good_id = isinstance(rid, str | int) and not isinstance(rid, bool)
    assert answer["id"] == (rid if good_id else None)
    if isinstance(message, dict) and good_id and message.get("method") == "nope" and message.get("jsonrpc") == "2.0":
        params = message.get("params", {})
        if params is None or isinstance(params, dict):
            assert answer["error"]["code"] == mcp.METHOD_NOT_FOUND


# --- tools ---------------------------------------------------------------------------------------


def test_tools_list_is_read_only_and_complete(server: mcp.McpServer) -> None:
    tools = call(server, "tools/list")["result"]["tools"]
    assert [t["name"] for t in tools] == list(mcp.TOOL_NAMES)
    for t in tools:
        assert t["inputSchema"]["type"] == "object"
        assert t["annotations"]["readOnlyHint"] is True
        assert set(t["inputSchema"]["required"]) <= set(t["inputSchema"]["properties"])
    config = json.loads((REPO / ".kiro" / "settings" / "mcp.json").read_text())
    assert config["mcpServers"]["revenant"]["autoApprove"] == list(mcp.TOOL_NAMES)


def test_list_places_and_place_log(server: mcp.McpServer) -> None:
    result = tool(server, "list_places")
    assert result["isError"] is False
    places = result["structuredContent"]["places"]
    assert [p["place"] for p in places] == ["desk"]
    assert places[0]["latest_diff"]["older"] == "b" and places[0]["latest_diff"]["status"] == "no_diff"
    assert result["structuredContent"]["commits_without_place"] == ["loose"]
    assert "place desk: 3 commits (a, b, c)" in text_of(result)
    log = tool(server, "place_log", place="desk")
    assert [c["name"] for c in log["structuredContent"]["commits"]] == ["c", "b", "a"]
    assert "a..b: 3 removed regions, 1 added region" in text_of(log)


def test_show_commit(server: mcp.McpServer) -> None:
    result = tool(server, "show_commit", commit="a")
    assert result["structuredContent"]["name"] == "a" and result["structuredContent"]["place"] == "desk"
    assert text_of(result).startswith("commit a (place desk)")


def test_what_changed_with_views_sends_small_jpegs(server: mcp.McpServer) -> None:
    result = tool(server, "what_changed", older="a", newer="b", include_views=True)
    assert result["isError"] is False
    assert result["structuredContent"]["regions"][0]["gaussians"] == 4717
    images = [c for c in result["content"] if c["type"] == "image"]
    assert len(images) == 2
    for image in images:
        assert image["mimeType"] == "image/jpeg"
        with Image.open(io.BytesIO(base64.b64decode(image["data"]))) as im:
            assert im.format == "JPEG" and max(im.size) <= mcp.MAX_EDGE
    assert "3 removed regions" in text_of(result) and "2 x 2 grid" in text_of(result)
    plain = tool(server, "what_changed", older="a", newer="b")
    assert not [c for c in plain["content"] if c["type"] == "image"]


def test_what_changed_by_place_uses_the_newest_pair(server: mcp.McpServer) -> None:
    result = tool(server, "what_changed", place="desk", include_views=True)
    assert result["isError"] is False
    assert (result["structuredContent"]["older"], result["structuredContent"]["newer"]) == ("b", "c")
    assert "No diff shown: too few shared points (12). Both commits are kept." in text_of(result)
    assert not [c for c in result["content"] if c["type"] == "image"]


def test_view_cap_and_check_sheet(tmp_path: Path) -> None:
    build_outputs(tmp_path, sheet_size=(300, 200))
    server = mcp.McpServer(tmp_path, max_views=1, log=lambda _line: None)
    result = tool(server, "what_changed", older="a", newer="b", include_views=True)
    assert len([c for c in result["content"] if c["type"] == "image"]) == 1
    assert "000295.png" in text_of(result)
    sheet = tool(server, "check_sheet", older="a", newer="b")
    assert sheet["structuredContent"]["view"] == "000087.png"
    with Image.open(io.BytesIO(base64.b64decode(sheet["content"][-1]["data"]))) as im:
        assert im.size == (300, 200)  # never enlarged
    assert tool(server, "check_sheet", older="a", newer="b", view="000295.png")["isError"] is False
    assert tool(server, "check_sheet", older="a", newer="b", view="../report.json")["isError"] is True
    assert tool(server, "check_sheet", older="b", newer="c")["isError"] is True


@pytest.mark.parametrize(
    ("name", "arguments", "words"),
    [
        ("place_log", {}, "missing argument 'place'"),
        ("place_log", {"place": "nowhere"}, "not found"),
        ("place_log", {"place": 3}, "must be a str"),
        ("show_commit", {"commit": "../a"}, "commit"),
        ("what_changed", {}, "give older and newer, or place"),
        ("what_changed", {"older": "a"}, "give both older and newer"),
        ("what_changed", {"older": "a", "newer": "c"}, "no diff of 'a' and 'c'"),
        ("what_changed", {"place": "desk", "include_views": "yes"}, "must be a bool"),
    ],
)
def test_tool_errors_are_results(server: mcp.McpServer, name: str, arguments: dict, words: str) -> None:
    result = tool(server, name, **arguments)
    assert result["isError"] is True
    assert words in text_of(result)


def test_unknown_tool_and_bad_arguments(server: mcp.McpServer) -> None:
    assert call(server, "tools/call", {"name": "start_commit"})["error"]["code"] == mcp.INVALID_PARAMS
    assert call(server, "tools/call", {"name": ["list_places"]})["error"]["code"] == mcp.INVALID_PARAMS
    result = call(server, "tools/call", {"name": "list_places", "arguments": [1]})["result"]
    assert result["isError"] is True


def test_capture_advice_and_prompts(server: mcp.McpServer) -> None:
    assert "Keep the scene still" in text_of(tool(server, "capture_advice"))
    prompts = call(server, "prompts/list")["result"]["prompts"]
    assert [p["name"] for p in prompts] == ["shift_handoff"]
    got = call(server, "prompts/get", {"name": "shift_handoff", "arguments": {"place": "desk"}})["result"]
    message = got["messages"][0]
    assert message["role"] == "user" and 'place "desk"' in message["content"]["text"]
    assert "Never call these removed" in message["content"]["text"]
    assert call(server, "prompts/get", {"name": "shift_handoff"})["error"]["code"] == mcp.INVALID_PARAMS
    assert call(server, "prompts/get", {"name": "other"})["error"]["code"] == mcp.INVALID_PARAMS


def test_what_changed_carries_the_caution_hints(tmp_path: Path) -> None:
    from tests.test_api_history import HINTED

    build_outputs(tmp_path, sheet_size=(32, 18))
    make_diff(tmp_path, "a", "c", counts=HINTED["counts"], registration=HINTED["registration"])
    server = mcp.McpServer(tmp_path, log=lambda _line: None)
    result = tool(server, "what_changed", older="a", newer="c")
    assert result["isError"] is False
    s = result["structuredContent"]
    assert s["regions"][1]["cautions"][0].startswith("Region 2 (added) may be region 1 moved")
    assert s["cautions"][0].startswith("Only 55.0 %")
    assert history.CAUTION_HEADER in text_of(result)
    assert "    Region 3 may be noise or a fragment" in text_of(result)
    desk = tool(server, "what_changed", older="a", newer="b")
    assert history.CAUTION_NONE in text_of(desk)
    assert all(g["cautions"] == [] for g in desk["structuredContent"]["regions"])


# --- resources -----------------------------------------------------------------------------------


def read(server: mcp.McpServer, uri: object) -> dict:
    return call(server, "resources/read", {"uri": uri})


def test_resources_list_and_templates(server: mcp.McpServer) -> None:
    listed = call(server, "resources/list")["result"]["resources"]
    by_uri = {r["uri"]: r for r in listed}
    assert list(by_uri) == [
        "revenant://places",
        "revenant://place/desk/log",
        "revenant://commit/a",
        "revenant://commit/b",
        "revenant://commit/c",
        "revenant://commit/loose",
        "revenant://diff/a/b",
        "revenant://diff/a/b/sheet/000087",
        "revenant://diff/a/b/sheet/000295",
        "revenant://diff/b/c",  # no_diff: no sheets
    ]
    assert by_uri["revenant://places"]["mimeType"] == "application/json"
    assert by_uri["revenant://place/desk/log"]["mimeType"] == "text/plain"
    assert by_uri["revenant://diff/a/b/sheet/000087"]["mimeType"] == "image/jpeg"
    assert all({"uri", "name", "mimeType"} <= set(r) for r in listed)
    templates = call(server, "resources/templates/list")["result"]["resourceTemplates"]
    assert [t["uriTemplate"] for t in templates] == [
        "revenant://place/{place}/log",
        "revenant://commit/{commit}",
        "revenant://diff/{older}/{newer}",
        "revenant://diff/{older}/{newer}/sheet/{sheet}",
    ]
    for r in listed:  # everything listed can be read, with the listed type
        content = read(server, r["uri"])["result"]["contents"]
        assert len(content) == 1 and content[0]["uri"] == r["uri"] and content[0]["mimeType"] == r["mimeType"]


def test_resources_read_each_kind(server: mcp.McpServer) -> None:
    places = json.loads(read(server, "revenant://places")["result"]["contents"][0]["text"])
    assert places == tool(server, "list_places")["structuredContent"]
    log = read(server, "revenant://place/desk/log")["result"]["contents"][0]
    assert log["text"] == text_of(tool(server, "place_log", place="desk"))
    card = json.loads(read(server, "revenant://commit/a")["result"]["contents"][0]["text"])
    assert card == tool(server, "show_commit", commit="a")["structuredContent"]
    diff = json.loads(read(server, "revenant://diff/a/b")["result"]["contents"][0]["text"])
    assert diff == tool(server, "what_changed", older="a", newer="b")["structuredContent"]
    assert diff["regions"][0]["cautions"] == []
    for uri in ("revenant://diff/a/b/sheet/000087", "revenant://diff/a/b/sheet/000087.png"):
        sheet = read(server, uri)["result"]["contents"][0]
        assert sheet["mimeType"] == "image/jpeg" and "text" not in sheet
        with Image.open(io.BytesIO(base64.b64decode(sheet["blob"]))) as im:
            assert im.format == "JPEG" and max(im.size) <= mcp.MAX_EDGE


@pytest.mark.parametrize(
    "uri",
    [
        "revenant://nowhere",
        "revenant://place/nowhere/log",
        "revenant://place/desk",
        "revenant://place/../log",
        "revenant://place/desk/log/",
        "revenant://commit/missing",
        "revenant://commit/..",
        "revenant://commit/a/../../etc",
        "revenant://commit/%2e%2e",
        "revenant://commit/A",
        "revenant://diff/a/c",
        "revenant://diff/a/a",
        "revenant://diff/a__x/b",
        "revenant://diff/a/b/sheet/../report.json",
        "revenant://diff/a/b/sheet/000999",
        "revenant://diff/a/b/sheet/000087.jpg",
        "revenant://diff/a/b/views/000087",
        "revenant://diff/b/c/sheet/000087",
        "revenant://places?x=1",
        "file:///etc/passwd",
        "revenant:/places",
    ],
)
def test_unknown_resources_answer_resource_not_found(server: mcp.McpServer, uri: str) -> None:
    out = read(server, uri)
    assert out["error"]["code"] == mcp.RESOURCE_NOT_FOUND == -32002
    assert out["error"]["message"] == "Resource not found"
    assert out["error"]["data"]["uri"] == uri


def test_resources_read_needs_a_uri(server: mcp.McpServer) -> None:
    for params in ({}, {"uri": 3}, {"uri": ""}):
        assert call(server, "resources/read", params)["error"]["code"] == mcp.INVALID_PARAMS


def test_resource_ring_matches_the_tool(tmp_path: Path) -> None:
    from pipeline.colmap_io import write_model
    from tests.fakes import synthetic_model

    build_outputs(tmp_path, sheet_size=(400, 200))
    write_model(tmp_path / "a" / "scene" / "sparse" / "0", synthetic_model(["000087.jpg"], 200, 100, model_id=1))
    folder = tmp_path / "_diffs" / "a__b"
    report = json.loads((folder / "report.json").read_text())
    report["counts"] = {**report["counts"], "regions": [{"kind": "removed", "gaussians": 7, "centre": [0, 0, 5]}]}
    (folder / "report.json").write_text(json.dumps(report))
    server = mcp.McpServer(tmp_path, log=lambda _line: None)
    blob = read(server, "revenant://diff/a/b/sheet/000087")["result"]["contents"][0]["blob"]
    image = tool(server, "check_sheet", older="a", newer="b", view="000087.png")["content"][-1]["data"]
    assert blob == image  # the same JPEG, ring included


@given(st.text(max_size=40))
def test_parse_resource_uri_accepts_only_names(tail: str) -> None:
    try:
        kind, ids = mcp.parse_resource_uri("revenant://" + tail)
    except ValueError:
        return
    assert kind in ("places", "log", "commit", "diff", "sheet")
    for name in ids[:2]:
        assert store.COMMIT_NAME.fullmatch(name) and "/" not in name and ".." not in name
    if kind in ("diff", "sheet"):
        assert "__" not in ids[0] + ids[1] and ids[0] != ids[1]


# --- Property 5 ----------------------------------------------------------------------------------


def snapshot(root: Path) -> dict[str, str]:
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else "dir"
        for p in sorted(root.rglob("*"))
    }


arg_values = st.sampled_from(["a", "b", "c", "desk", "loose", "nowhere", "000087.png", "../x", ""]) | st.booleans()
calls = st.lists(
    st.tuples(
        st.sampled_from([*mcp.TOOL_NAMES, "nope"]),
        st.dictionaries(st.sampled_from(["place", "commit", "older", "newer", "view", "include_views"]), arg_values),
    ),
    max_size=6,
)
uris = st.lists(
    st.sampled_from(
        [
            mcp.PLACES_URI,
            "revenant://place/desk/log",
            "revenant://commit/a",
            "revenant://diff/a/b",
            "revenant://diff/a/b/sheet/000087",
            "revenant://diff/b/c/sheet/000087",
            "revenant://diff/../b",
        ]
    )
    | st.text(max_size=12).map(lambda t: "revenant://" + t),
    max_size=4,
)


@settings(max_examples=40, deadline=None)
@given(calls, uris)
def test_property_5_reading_history_changes_nothing(sequence: list[tuple[str, dict]], read: list[str]) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        build_outputs(root, sheet_size=(64, 36))
        before = snapshot(root)
        server = mcp.McpServer(root, log=lambda _line: None)
        for name, arguments in sequence:
            server.handle(
                {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": arguments}}
            )
        server.handle({"jsonrpc": "2.0", "id": 2, "method": "resources/list"})
        for uri in read:
            answer = server.handle({"jsonrpc": "2.0", "id": 3, "method": "resources/read", "params": {"uri": uri}})
            assert answer is not None and ("result" in answer or answer["error"]["code"] == mcp.RESOURCE_NOT_FOUND)
        assert snapshot(root) == before


# --- the real stdio transport --------------------------------------------------------------------

SCRIPT = """
import json, sys
from pipeline import cli
code = cli.main(["mcp", "--outputs", sys.argv[1]])
loaded = sorted(m for m in sys.modules if m.split(".")[0] in ("infra", "modal"))
sys.stderr.write("LOADED " + json.dumps(loaded) + "\\n")
sys.exit(code)
"""


def test_stdio_handshake_and_clean_exit(tmp_path: Path) -> None:
    build_outputs(tmp_path, sheet_size=(64, 36))
    lines = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "what_changed", "arguments": {"place": "desk"}},
        },
    ]
    stdin = "\n".join(json.dumps(m) for m in lines) + "\n\n"
    done = subprocess.run(
        [sys.executable, "-c", SCRIPT, str(tmp_path)],
        input=stdin,
        capture_output=True,
        text=True,
        cwd=REPO,
        timeout=60,
    )
    assert done.returncode == 0, done.stderr
    answers = [json.loads(line) for line in done.stdout.splitlines()]
    assert [a["id"] for a in answers] == [1, 2]
    assert answers[0]["result"]["protocolVersion"] == "2025-06-18"
    assert answers[1]["result"]["structuredContent"]["status"] == "no_diff"
    assert "LOADED []" in done.stderr


def test_sheets_carry_numbered_rings_where_regions_fall(tmp_path: Path) -> None:
    from pipeline.colmap_io import write_model
    from tests.fakes import synthetic_model

    build_outputs(tmp_path, sheet_size=(400, 200))
    write_model(tmp_path / "a" / "scene" / "sparse" / "0", synthetic_model(["000087.jpg"], 200, 100, model_id=1))
    folder = tmp_path / "_diffs" / "a__b"
    report = json.loads((folder / "report.json").read_text())
    report["counts"] = {**report["counts"], "regions": [{"kind": "removed", "gaussians": 7, "centre": [0, 0, 5]}]}
    (folder / "report.json").write_text(json.dumps(report))
    server = mcp.McpServer(tmp_path, log=lambda _line: None)
    sheet = tool(server, "check_sheet", older="a", newer="b", view="000087.png")
    assert sheet["structuredContent"]["rings"] == [{"n": 1, "kind": "removed", "x": 0.5, "y": 0.5}]
    assert "Rings: 1 removed (50% across, 50% down a tile)." in text_of(sheet)
    with Image.open(io.BytesIO(base64.b64decode(sheet["content"][-1]["data"]))) as im:
        assert im.size == (400, 200)
        assert im.getpixel((100, 50 - 6))[1] > 100  # yellow ring on the photo tile (plain red: G = 30)
        assert im.getpixel((20, 20))[1] < 80  # away from the ring the sheet is still red
    plain = tool(server, "check_sheet", older="a", newer="b", view="000295.png")
    assert "No region centre falls in it." in text_of(plain)
    changed = tool(server, "what_changed", older="a", newer="b")
    assert changed["structuredContent"]["regions"][0]["in_views"] == ["000087.png"]


def test_kiro_power_is_well_formed() -> None:
    power = REPO / "powers" / "revenant"
    plugin = json.loads((power / "plugin.json").read_text())
    assert plugin["name"] == "revenant" and plugin["keywords"] and plugin["author"]["name"]
    assert {"$schema", "version", "description"} <= set(plugin)
    server = json.loads((power / "mcp.json").read_text())["mcpServers"]["revenant"]
    assert server["type"] == "stdio" and server["args"][-2:] == ["revenant", "mcp"]
    assert server["env"] == {"REVENANT_OUTPUTS": "${REVENANT_OUTPUTS}"}
    skill = (power / "skills" / "place-history" / "SKILL.md").read_text()
    head = skill.split("---")[1]
    assert "name: place-history" in head and "description:" in head
    for name in mcp.TOOL_NAMES:
        if name not in ("show_commit", "check_sheet"):
            assert name in skill, name


def test_repeat_provenance_reaches_list_places_and_what_changed(tmp_path: Path) -> None:
    build_outputs(tmp_path)
    make_commit(tmp_path, "r")
    folder = tmp_path / "_diffs" / "b__c"
    report = json.loads((folder / "report.json").read_text())
    repeat = {"commit": "r", "run_id": "run-r", "reg_id": "x", "matrix": [], "joint_to_older": []}
    (folder / "report.json").write_text(json.dumps({**report, "repeat_before": repeat}))
    server = mcp.McpServer(tmp_path, log=lambda _line: None)
    places = tool(server, "list_places")
    assert places["structuredContent"]["places"][0]["latest_diff"]["repeat_before"] == "r"
    assert "checked against repeat capture r" in text_of(places)
    changed = tool(server, "what_changed", older="b", newer="c")
    assert changed["structuredContent"]["repeat"]["commit"] == "r"
    assert "Repeat limits:" in text_of(changed)
    plain = tool(server, "what_changed", older="a", newer="b")
    assert plain["structuredContent"]["repeat"] is None and "Repeat limits" not in text_of(plain)
