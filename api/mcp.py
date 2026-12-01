"""The Revenant MCP server (spec `.kiro/specs/place-history`, Requirements 4 and 5): `revenant mcp`.

A Model Context Protocol server on stdio, so Kiro's Agent (or any MCP client) can read a place's
history: places, logs, commits, diffs and the diff's check sheets as images. Started by Kiro from
`.kiro/settings/mcp.json`. The same views are tools, and resources addressed by `revenant://` URIs
(`resources/list`, `resources/templates/list`, `resources/read`; no subscriptions).

Transport: JSON-RPC 2.0, UTF-8, one message per line on stdin and stdout (the MCP stdio
transport). Only protocol messages go to stdout, ASCII-escaped; logs and tracebacks go to stderr.
Standard library only, plus Pillow (already a dependency) to downscale check sheets; the MCP SDK
would add anyio, pydantic, httpx and starlette for the handful of methods served here.

Read-only: tools read through `api.store` and `api.history`, never write under the outputs
folder, never queue a job, and never import `infra` or `modal`; paid work stays behind the
Spend_Gate in `revenant commit`, `revenant diff` and `revenant serve`.
"""

from __future__ import annotations

import base64
import io
import json
import re
import sys
import traceback
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import IO, Any

from api import history, store
from api.common import ApiError
from pipeline.paths import COMMIT_NAME

# Newest first. The answer echoes the client's version when it is one of these (Requirement 4.1).
PROTOCOL_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
SERVER_NAME = "revenant"

PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603
RESOURCE_NOT_FOUND = -32002  # MCP spec (server/resources, "Error Handling")

MAX_VIEWS = 4  # check sheets per what_changed call: ~4 x 120 kB of base64 keeps a reply light
MAX_EDGE = 1024  # px, longest edge of a sent check sheet (the originals are 1600 x 896 PNG)
JPEG_QUALITY = 82  # proposed, unmeasured: red silhouettes stay legible at this setting

INSTRUCTIONS = (
    "Revenant keeps the history of a physical place the way git keeps code. A commit is one phone "
    "video of the place reconstructed as a 3D Gaussian splat; a diff of two commits marks what was "
    "removed (red: only in the older commit), added (green: only in the newer one) and unfilmed "
    "(grey: the newer video never looked there; never call it removed). Start with list_places, "
    "then place_log or what_changed (include_views: true returns check sheets you can look at). "
    "All tools are read-only and free; reconstruction runs on paid GPUs and is started by the "
    "owner with `revenant commit`, never from here. Sizes are in the reconstruction's own units. "
    "Caution hints on a diff are rules of thumb, not findings. The same data is also offered as "
    "read-only resources (revenant://places, revenant://diff/<older>/<newer>, ...)."
)

SHEET_LAYOUT = (
    "Each check sheet is a 2 x 2 grid from one camera of the older video: top left the older "
    "video's photo, top right the older splat, bottom left the newer splat placed in the older "
    "frame, bottom right the diff (removed red, added green, unfilmed grey). Numbered rings on the "
    "photo and the diff mark where each region's centre falls (yellow removed, cyan added); a ring "
    "can sit on something in front of its region, so name the object the colour covers."
)

CAPTURE_ADVICE = """How to film a place so Revenant can make a commit of it:

- One video per commit, at most 60 seconds, landscape or portrait.
- Keep the scene still while filming: no people walking through, nothing moving.
- Walk slowly and keep the phone moving the whole time; a clip that never moves is refused.
- Circle or sweep past what you care about from several heights and angles.
- Later videos of the same place only need to overlap some stable things (walls, floor,
  furniture) with the first one; that overlap is what places them in the base commit's frame.
- Film the same areas you want compared: anything the newer video never shows is marked
  unfilmed (grey), not removed.
- Good light, no motion blur. Avoid pointing only at blank walls, mirrors or glass.

Then: `REVENANT_APPROVED_SPEND=1 uv run revenant commit video.mp4 --name <commit>` (paid Modal
GPU time, approved by the owner) and `revenant diff <older> <newer>`."""

HANDOFF_PROMPT = """Write a shift handoff note for the place "{place}" from Revenant's history.

1. Call the revenant tool what_changed with place "{place}" and include_views true.
2. Look at the check sheets. {layout}
3. Write the note in plain words for the person taking over:
   - Removed: what is gone (name the objects you can see under the red regions, largest first).
   - Added: what is new (green).
   - Changed appearance: same shape, new colour (amber), if the summary lists any.
   - Not checked: areas the newer video did not cover (grey). Never call these removed.
   - Confidence: say which findings are uncertain (small regions, a region you cannot match to
     an object, a low unchanged share or a weak alignment) and suggest a re-film if needed.
4. End with the two commit names compared and their video names (place_log; its dates are when
   each commit was built, not when it was filmed).
Keep it under 150 words. Do not claim anything the summary and the sheets do not show."""


class ToolError(Exception):
    """A tool failure the Agent can read and act on: sent back as a result with isError true."""


class RpcError(Exception):
    def __init__(self, code: int, message: str, data: dict | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.data = data


@dataclass(frozen=True)
class Tool:
    name: str
    title: str
    description: str
    properties: dict
    required: tuple[str, ...] = ()

    def listing(self) -> dict:
        return {
            "name": self.name,
            "title": self.title,
            "description": self.description,
            "inputSchema": {
                "type": "object",
                "properties": self.properties,
                "required": list(self.required),
                "additionalProperties": False,
            },
            "annotations": {"title": self.title, "readOnlyHint": True, "openWorldHint": False},
        }


_NAME = {"type": "string", "pattern": "^[a-z0-9][a-z0-9_-]{0,63}$"}

TOOLS = (
    Tool(
        "list_places",
        "List places",
        "Every place (a room, a desk, a shop front) with its commits oldest first and the headline of "
        "its newest diff; also commits in no place and every diff on disk. Call this first.",
        {},
    ),
    Tool(
        "place_log",
        "Place log",
        "The history of one place like `git log`: commits newest first with status, splat size, date "
        "and video, and for each commit what changed since the one before it.",
        {"place": {**_NAME, "description": "the place name, from list_places"}},
        ("place",),
    ),
    Tool(
        "show_commit",
        "Show commit",
        "One commit like `git show`: its video, how many frames were kept, the camera solve, the "
        "trained splat, each step's seconds, and whether it was a real run or a simulated one.",
        {"commit": {**_NAME, "description": "the commit name"}},
        ("commit",),
    ),
    Tool(
        "what_changed",
        "What changed",
        "What changed between two commits of a place: removed (red), added (green), changed "
        "appearance (amber) and unfilmed (grey) regions, the alignment quality, and optionally the "
        "check sheets as images so you can see and name the objects. Give older and newer, or just "
        "place for its newest diff.",
        {
            "older": {**_NAME, "description": "the older commit"},
            "newer": {**_NAME, "description": "the newer commit"},
            "place": {**_NAME, "description": "a place; its newest diffed pair of consecutive commits is used"},
            "include_views": {
                "type": "boolean",
                "description": f"attach up to {MAX_VIEWS} check sheets as images (default false)",
            },
        },
    ),
    Tool(
        "check_sheet",
        "Check sheet",
        "One check sheet of a diff as an image. " + SHEET_LAYOUT,
        {
            "older": {**_NAME, "description": "the older commit"},
            "newer": {**_NAME, "description": "the newer commit"},
            "view": {"type": "string", "description": "a sheet name such as 000087.png (default: the first)"},
        },
        ("older", "newer"),
    ),
    Tool(
        "capture_advice",
        "Capture advice",
        "How to film a place so Revenant can make a commit of it and compare it with earlier ones.",
        {},
    ),
)
TOOL_NAMES = tuple(t.name for t in TOOLS)

PROMPTS = (
    {
        "name": "shift_handoff",
        "title": "Shift handoff note",
        "description": "Ask the Agent to read a place's newest diff and its check sheets and write a "
        "short handoff note: removed, added, not checked, and how sure it is.",
        "arguments": [{"name": "place", "description": "the place to hand over", "required": True}],
    },
)

# Resources: the same read-only views as the tools, addressed by URI so a client can attach them
# as context. Every id in a URI must be a Commit_Name (diff ids also without `__`, as in
# `history.parse_range`); ids are never paths, so `..`, `/`, `%2F` and the like never match.
SCHEME = "revenant://"
PLACES_URI = f"{SCHEME}places"
JSON, TEXT, JPEG = "application/json", "text/plain", "image/jpeg"
_SHEET_ID = re.compile(r"([0-9]{1,12})(?:\.png)?")  # a check sheet: 000087 or 000087.png

RESOURCE_TEMPLATES = (
    {
        "uriTemplate": f"{SCHEME}place/{{place}}/log",
        "name": "place_log",
        "title": "Place log",
        "description": "A place's history like `git log`: commits newest first, each with what changed "
        "since the one before it (the place_log tool's text).",
        "mimeType": TEXT,
    },
    {
        "uriTemplate": f"{SCHEME}commit/{{commit}}",
        "name": "commit",
        "title": "Commit card",
        "description": "One commit like `git show`: video, frames, camera solve, splat, step seconds, real or "
        "simulated (the show_commit tool's data).",
        "mimeType": JSON,
    },
    {
        "uriTemplate": f"{SCHEME}diff/{{older}}/{{newer}}",
        "name": "diff",
        "title": "Change summary",
        "description": "What changed between two commits: removed, added and unfilmed counts, the regions "
        "with their caution hints, the alignment and the check sheets (the what_changed tool's data).",
        "mimeType": JSON,
    },
    {
        "uriTemplate": f"{SCHEME}diff/{{older}}/{{newer}}/sheet/{{sheet}}",
        "name": "check_sheet",
        "title": "Check sheet",
        "description": "One check sheet of a diff as a JPEG with numbered region rings. " + SHEET_LAYOUT,
        "mimeType": JPEG,
    },
)


def parse_resource_uri(uri: object) -> tuple[str, tuple[str, ...]]:
    """(kind, ids) of a Revenant resource URI: ("places", ()), ("log", (place,)), ("commit",
    (commit,)), ("diff", (older, newer)) or ("sheet", (older, newer, "<digits>.png")).
    ValueError for anything else. Pure; nothing is read."""
    if not isinstance(uri, str) or not uri.startswith(SCHEME):
        raise ValueError(f"not a {SCHEME} URI")
    parts = uri[len(SCHEME) :].split("/")
    if parts == ["places"]:
        return "places", ()
    if len(parts) == 3 and parts[0] == "place" and parts[2] == "log":
        return "log", (_resource_id(parts[1]),)
    if len(parts) == 2 and parts[0] == "commit":
        return "commit", (_resource_id(parts[1]),)
    if len(parts) in (3, 5) and parts[0] == "diff":
        older, newer = parts[1], parts[2]
        if history.parse_range(f"{older}{history.RANGE_SEP}{newer}") != (older, newer):
            raise ValueError("not a pair of commit names")
        if len(parts) == 3:
            return "diff", (older, newer)
        sheet = _SHEET_ID.fullmatch(parts[4])
        if parts[3] == "sheet" and sheet is not None:
            return "sheet", (older, newer, f"{sheet.group(1)}.png")
    raise ValueError("no Revenant resource has this form")


def _resource_id(text: str) -> str:
    if COMMIT_NAME.fullmatch(text) is None:
        raise ValueError(f"names must match {COMMIT_NAME.pattern}")
    return text


def _server_version() -> str:
    try:
        return version("revenant")
    except PackageNotFoundError:
        return "0.0.0"


def _text(text: str) -> dict:
    return {"type": "text", "text": text}


def _resource(uri: str, name: str, title: str, description: str | None, mime: str) -> dict:
    out = {"uri": uri, "name": name, "title": title, "mimeType": mime}
    if description:
        out["description"] = description
    return out


def _json_text(obj: object) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False, default=str)


def _arg(args: dict, key: str, kind: type, required: bool = False) -> Any:
    value = args.get(key)
    if value is None:
        if required:
            raise ToolError(f"missing argument {key!r}")
        return None
    if not isinstance(value, kind) or (kind is not bool and isinstance(value, bool)):
        raise ToolError(f"argument {key!r} must be a {kind.__name__}, got {type(value).__name__}")
    return value


class McpServer:
    """Answers one JSON-RPC message at a time; `serve_stdio` feeds it lines."""

    def __init__(
        self,
        root: Path,
        *,
        max_views: int = MAX_VIEWS,
        max_edge: int = MAX_EDGE,
        log: Callable[[str], None] | None = None,
    ) -> None:
        self.root = Path(root)
        self.max_views = max_views
        self.max_edge = max_edge
        self.log = log or (lambda line: print(line, file=sys.stderr, flush=True))
        self._tools: dict[str, Callable[[dict], tuple[list[dict], dict]]] = {
            "list_places": self._list_places,
            "place_log": self._place_log,
            "show_commit": self._show_commit,
            "what_changed": self._what_changed,
            "check_sheet": self._check_sheet,
            "capture_advice": self._capture_advice,
        }

    # --- framing ---------------------------------------------------------------------------------

    def handle_line(self, line: str) -> str | None:
        """One line in, at most one line out (no trailing newline). Parse errors answer -32700."""
        try:
            message = json.loads(line)
        except ValueError:
            return _dumps(_error(None, PARSE_ERROR, "parse error: the line is not JSON"))
        response = self.handle(message)
        return None if response is None else _dumps(response)

    def handle(self, message: object) -> dict | None:
        """The response to one parsed message, or None for notifications and client responses."""
        if not isinstance(message, dict):
            return _error(None, INVALID_REQUEST, "expected one JSON-RPC request object (batches are not supported)")
        if "id" not in message:
            return None  # a notification (initialized, cancelled, ...): never answered
        rid = message["id"]
        if isinstance(rid, bool) or not isinstance(rid, str | int):
            return _error(None, INVALID_REQUEST, "id must be a string or an integer")
        method = message.get("method")
        if message.get("jsonrpc") != "2.0" or not isinstance(method, str):
            if "method" not in message and ("result" in message or "error" in message):
                return None  # a response to a request we never send
            return _error(rid, INVALID_REQUEST, 'expected "jsonrpc": "2.0" and a string "method"')
        params = message.get("params", {})
        if params is None:
            params = {}
        if not isinstance(params, dict):
            return _error(rid, INVALID_PARAMS, "params must be an object")
        try:
            return {"jsonrpc": "2.0", "id": rid, "result": self._dispatch(method, params)}
        except RpcError as exc:
            return _error(rid, exc.code, exc.message, exc.data)
        except Exception:
            self.log(traceback.format_exc())
            return _error(rid, INTERNAL_ERROR, "internal error (details on the server's stderr)")

    def _dispatch(self, method: str, params: dict) -> dict:
        if method == "initialize":
            return self._initialize(params)
        if method == "ping":
            return {}
        if method == "tools/list":
            return {"tools": [t.listing() for t in TOOLS]}
        if method == "tools/call":
            return self._call_tool(params)
        if method == "prompts/list":
            return {"prompts": list(PROMPTS)}
        if method == "prompts/get":
            return self._get_prompt(params)
        if method == "resources/list":
            return {"resources": self._list_resources()}
        if method == "resources/templates/list":
            return {"resourceTemplates": list(RESOURCE_TEMPLATES)}
        if method == "resources/read":
            return self._read_resource(params)
        raise RpcError(METHOD_NOT_FOUND, f"method not found: {method}")

    def _initialize(self, params: dict) -> dict:
        asked = params.get("protocolVersion")
        chosen = asked if asked in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0]
        client = params.get("clientInfo") if isinstance(params.get("clientInfo"), dict) else {}
        self.log(f"revenant mcp: initialize from {client.get('name', 'a client')!s}, protocol {chosen}")
        return {
            "protocolVersion": chosen,
            "capabilities": {
                "tools": {"listChanged": False},
                "prompts": {"listChanged": False},
                "resources": {"subscribe": False, "listChanged": False},
            },
            "serverInfo": {"name": SERVER_NAME, "title": "Revenant: git for places", "version": _server_version()},
            "instructions": INSTRUCTIONS,
        }

    def _call_tool(self, params: dict) -> dict:
        name = params.get("name")
        if not isinstance(name, str) or name not in self._tools:
            raise RpcError(INVALID_PARAMS, f"unknown tool: {name!r}; tools are {', '.join(TOOL_NAMES)}")
        args = params.get("arguments")
        args = {} if args is None else args
        try:
            if not isinstance(args, dict):
                raise ToolError("arguments must be an object")
            content, structured = self._tools[name](args)
        except (ToolError, ApiError, ValueError) as exc:
            message = exc.message if isinstance(exc, ApiError) else str(exc)
            return {"content": [_text(message)], "isError": True}
        return {"content": content, "structuredContent": structured, "isError": False}

    def _get_prompt(self, params: dict) -> dict:
        if params.get("name") != "shift_handoff":
            raise RpcError(INVALID_PARAMS, f"unknown prompt: {params.get('name')!r}")
        args = params.get("arguments") if isinstance(params.get("arguments"), dict) else {}
        place = args.get("place")
        if not isinstance(place, str) or not place:
            raise RpcError(INVALID_PARAMS, "the shift_handoff prompt needs the argument 'place'")
        text = HANDOFF_PROMPT.format(place=place, layout=SHEET_LAYOUT)
        return {
            "description": f"Shift handoff note for {place}",
            "messages": [{"role": "user", "content": _text(text)}],
        }

    # --- resources -------------------------------------------------------------------------------

    def _list_resources(self) -> list[dict]:
        """Every resource on disk now: the places list, each place's log, each commit with a
        report, each diff and each current check sheet. One page; no cursor."""
        out = [_resource(PLACES_URI, "places", "Places", "Every place, its commits and newest diff.", JSON)]
        for p in store.list_places(self.root):
            name = p["place"]
            out.append(_resource(f"{SCHEME}place/{name}/log", f"place/{name}/log", f"Log of place {name}", None, TEXT))
        for c in store.list_commits(self.root):
            name = c["name"]
            if (self.root / name / "report.json").is_file():
                out.append(_resource(f"{SCHEME}commit/{name}", f"commit/{name}", f"Commit {name}", None, JSON))
        for d in store.list_diffs(self.root):
            older, newer = d["older"], d["newer"]
            base = f"diff/{older}/{newer}"
            out.append(_resource(f"{SCHEME}{base}", base, f"Diff {older}..{newer}", f"status {d['status']}", JSON))
            try:
                views = store.diff_report(self.root, older, newer)["views"]
            except ApiError:
                continue
            for view in views:
                stem = view.rsplit(".", 1)[0]
                out.append(
                    _resource(
                        f"{SCHEME}{base}/sheet/{stem}",
                        f"{base}/sheet/{stem}",
                        f"Check sheet {stem} of {older}..{newer}",
                        None,
                        JPEG,
                    )
                )
        return out

    def _read_resource(self, params: dict) -> dict:
        uri = params.get("uri")
        if not isinstance(uri, str) or not uri:
            raise RpcError(INVALID_PARAMS, "resources/read needs the string parameter 'uri'")
        try:
            kind, ids = parse_resource_uri(uri)
            content = self._resource_content(kind, ids)
        except (ToolError, ApiError, ValueError, OSError) as exc:
            reason = exc.message if isinstance(exc, ApiError) else str(exc)
            raise RpcError(RESOURCE_NOT_FOUND, "Resource not found", {"uri": uri, "reason": reason}) from None
        return {"contents": [{"uri": uri, **content}]}

    def _resource_content(self, kind: str, ids: tuple[str, ...]) -> dict:
        """{"mimeType", "text"} or {"mimeType", "blob"} of one parsed resource URI."""
        if kind == "places":
            return {"mimeType": JSON, "text": _json_text(self._list_places({})[1])}
        if kind == "log":
            return {"mimeType": TEXT, "text": history.format_log(history.place_log(self.root, ids[0]))}
        if kind == "commit":
            return {"mimeType": JSON, "text": _json_text(history.commit_card(self.root, ids[0]))}
        summary, rings = self._summary(ids[0], ids[1])
        if kind == "diff":
            return {"mimeType": JSON, "text": _json_text(summary)}
        older, newer, view = ids
        if view not in summary["views"]:
            raise ToolError(f"diff {older}..{newer} has no current check sheet {view!r}")
        path = store.diff_file(self.root, older, newer, f"views/{view}")
        return {"mimeType": JPEG, "blob": jpeg_base64(path, self.max_edge, rings.get(view, []))}

    # --- tools -----------------------------------------------------------------------------------

    def _list_places(self, args: dict) -> tuple[list[dict], dict]:
        places = []
        for p in store.list_places(self.root):
            pair = history.latest_pair(self.root, p["place"])
            latest = None
            if pair is not None:
                s = history.change_summary(store.diff_report(self.root, *pair))
                repeat = (s["repeat"] or {}).get("commit")
                latest = {
                    "older": pair[0],
                    "newer": pair[1],
                    "status": s["status"],
                    "headline": s["headline"],
                    "repeat_before": repeat,
                }
            places.append({**p, "latest_diff": latest})
        loose = [c["name"] for c in store.list_commits(self.root) if c["place"] is None]
        diffs = [{"older": d["older"], "newer": d["newer"], "status": d["status"]} for d in store.list_diffs(self.root)]
        lines = []
        for p in places:
            lines.append(f"place {p['place']}: {len(p['commits'])} commits ({', '.join(p['commits']) or 'none'})")
            if p["latest_diff"]:
                d = p["latest_diff"]
                lines.append(f"    newest diff {d['older']}..{d['newer']}: {d['headline']}")
                if d["repeat_before"]:
                    note = f"checked against repeat capture {d['repeat_before']}; see what_changed for its limits"
                    lines.append(f"    ({note})")
        if not places:
            lines.append("No places yet.")
        if loose:
            lines.append(f"Commits in no place: {', '.join(loose)}")
        if diffs:
            lines.append("Diffs on disk: " + ", ".join(f"{d['older']}..{d['newer']} ({d['status']})" for d in diffs))
        return [_text("\n".join(lines))], {"places": places, "commits_without_place": loose, "diffs": diffs}

    def _place_log(self, args: dict) -> tuple[list[dict], dict]:
        log = history.place_log(self.root, _arg(args, "place", str, required=True))
        return [_text(history.format_log(log))], log

    def _show_commit(self, args: dict) -> tuple[list[dict], dict]:
        card = history.commit_card(self.root, _arg(args, "commit", str, required=True))
        return [_text(history.format_commit(card))], card

    def _pair(self, args: dict) -> tuple[str, str]:
        older, newer, place = (_arg(args, k, str) for k in ("older", "newer", "place"))
        if older is not None and newer is not None:
            return older, newer
        if older is not None or newer is not None:
            raise ToolError("give both older and newer, or only place")
        if place is None:
            raise ToolError("give older and newer, or place (list_places shows both)")
        pair = history.latest_pair(self.root, place)
        if pair is None:
            raise ToolError(f"place {place!r} has no diff between consecutive commits yet")
        return pair

    def _summary(self, older: str, newer: str) -> tuple[dict, dict[str, list[dict]]]:
        """The Change_Summary of a diff (with each Region's sheets) and the rings per sheet."""
        summary = history.change_summary(store.diff_report(self.root, older, newer))
        summary["older"], summary["newer"] = older, newer
        return summary, history.region_views(self.root, summary)

    def _what_changed(self, args: dict) -> tuple[list[dict], dict]:
        older, newer = self._pair(args)
        with_views = bool(_arg(args, "include_views", bool))
        summary, marks = self._summary(older, newer)
        text = history.format_summary(summary, views=summary["views"], web_url=history.diff_web_url(older, newer))
        text += (
            "\nRemoved (red) is only in the older commit, added (green) only in the newer one; unfilmed "
            "(grey) is where the newer video never looked, so nothing can be said about it."
        )
        content = [_text(text)]
        if with_views and summary["views"]:
            content.append(_text(SHEET_LAYOUT))
            for name in summary["views"][: self.max_views]:
                content += self._sheet(older, newer, name, marks.get(name, []))
            if len(summary["views"]) > self.max_views:
                rest = ", ".join(summary["views"][self.max_views :])
                content.append(_text(f"More check sheets (fetch with check_sheet): {rest}"))
        return content, summary

    def _check_sheet(self, args: dict) -> tuple[list[dict], dict]:
        older = _arg(args, "older", str, required=True)
        newer = _arg(args, "newer", str, required=True)
        summary, rings = self._summary(older, newer)
        views = summary["views"]
        if not views:
            raise ToolError(f"diff {older}..{newer} has no check sheets (render them with `revenant diff --views N`)")
        view = _arg(args, "view", str) or views[0]
        if view not in views:
            raise ToolError(f"no check sheet {view!r}; the sheets are {', '.join(views)}")
        marks = rings.get(view, [])
        structured = {"older": older, "newer": newer, "view": view, "rings": marks}
        return [_text(SHEET_LAYOUT), *self._sheet(older, newer, view, marks)], structured

    def _capture_advice(self, args: dict) -> tuple[list[dict], dict]:
        return [_text(CAPTURE_ADVICE)], {"advice": CAPTURE_ADVICE}

    def _sheet(self, older: str, newer: str, name: str, marks: list[dict]) -> list[dict]:
        """A caption naming the rings and the sheet as JPEG image content, or a note when it
        cannot be read."""
        path = store.diff_file(self.root, older, newer, f"views/{name}")
        try:
            data = jpeg_base64(path, self.max_edge, marks)
        except OSError as exc:
            return [_text(f"check sheet {name} could not be read ({type(exc).__name__})")]
        rings = "; ".join(f"{m['n']} {m['kind']} ({m['x']:.0%} across, {m['y']:.0%} down a tile)" for m in marks)
        caption = f"Check sheet {name}." + (f" Rings: {rings}." if rings else " No region centre falls in it.")
        return [_text(caption), {"type": "image", "data": data, "mimeType": "image/jpeg"}]


RING_COLOURS = {"removed": (255, 221, 0), "added": (0, 214, 255)}  # stand out on red and green tints


def jpeg_base64(path: Path, max_edge: int, marks: Sequence[dict] = ()) -> str:
    """`path` as base64 JPEG, shrunk (never enlarged) so its longest edge is at most `max_edge`,
    with a numbered ring per mark on the photo (top left) and the diff (bottom right) tiles."""
    from PIL import Image

    with Image.open(path) as im:
        rgb = im.convert("RGB")
    if marks:
        draw_rings(rgb, marks)
    rgb.thumbnail((max_edge, max_edge))
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=JPEG_QUALITY, optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def draw_rings(sheet: Any, marks: Sequence[dict]) -> None:
    """Numbered rings at each mark's (x, y) tile fraction, drawn in place on the 2 x 2 `sheet`."""
    from PIL import ImageDraw, ImageFont

    tile_w, tile_h = sheet.width // 2, sheet.height // 2
    radius = max(6, round(0.025 * tile_w))
    width = max(2, radius // 4)
    try:
        font = ImageFont.load_default(size=max(10, round(radius * 1.4)))
    except (TypeError, OSError):  # Pillow built without FreeType
        font = ImageFont.load_default()
    draw = ImageDraw.Draw(sheet)
    for m in marks:
        colour = RING_COLOURS.get(m.get("kind"), (255, 255, 255))
        for ox, oy in ((0, 0), (tile_w, tile_h)):  # the older photo and the diff
            x, y = ox + m["x"] * tile_w, oy + m["y"] * tile_h
            box = [x - radius, y - radius, x + radius, y + radius]
            draw.ellipse(box, outline=(0, 0, 0), width=width + 2)
            draw.ellipse(box, outline=colour, width=width)
            draw.text(
                (x + radius + 2, y - radius), str(m["n"]), fill=colour, font=font, stroke_width=2, stroke_fill=(0, 0, 0)
            )


def _error(rid: object, code: int, message: str, data: dict | None = None) -> dict:
    error: dict = {"code": code, "message": message}
    if data is not None:
        error["data"] = data
    return {"jsonrpc": "2.0", "id": rid, "error": error}


def _dumps(obj: dict) -> str:
    return json.dumps(obj, ensure_ascii=True, separators=(",", ":"), allow_nan=False, default=str)


def serve_stdio(root: Path, stdin: IO[str] | None = None, stdout: IO[str] | None = None) -> int:
    """Read requests from `stdin` line by line until it closes; exit 0 (Requirement 4.6)."""
    stdin = stdin if stdin is not None else sys.stdin
    stdout = stdout if stdout is not None else sys.stdout
    server = McpServer(root)
    server.log(f"revenant mcp: reading {Path(root).absolute()} (read-only)")
    try:
        for line in stdin:
            if not line.strip():
                continue
            answer = server.handle_line(line)
            if answer is not None:
                stdout.write(answer + "\n")
                stdout.flush()
    except (KeyboardInterrupt, BrokenPipeError):
        pass
    return 0
