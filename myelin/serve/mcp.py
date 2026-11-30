"""MCP server: Myelin-AI as long-term memory for an assistant such as Claude Code.

    myelin-mcp                         # memories in ~/.myelin/memory.db
    myelin-mcp --db-path ./memory.db   # one store per project

Speaks the Model Context Protocol over stdio (one JSON-RPC message per
line), using only the standard library. Tools:

* ``remember``     store something worth keeping (tagged with the agent
  it came from, shown again by ``recall``)
* ``recall``       the best-matching memories that fit a token budget
* ``mark_used``    say which recalled memories the answer relied on
* ``forget``       delete one memory
* ``memory_stats`` how much is stored
* ``entity``       look up a knowledge-graph entity and its links
* ``neighbors``    traverse 1- or 2-hop graph relationships
* ``flag``         report stale, contradictory, or missing knowledge

``mark_used`` is what lets the store learn: memories that keep being
recalled and not used rank lower next time.

``myelin-mcp --http`` serves the same tools over HTTP for agents that
run on another machine; see ``myelin.serve.mcp_http``.

Hybrid search is on when the ``static`` extra is installed
(``pip install "myelin-ai[static]"``); otherwise search is lexical.
Nothing is pruned automatically.
"""

from __future__ import annotations

import argparse
import json
import secrets
import sys
import threading
from collections import OrderedDict
from pathlib import Path
from typing import IO, Any

from myelin import MemoryClient, __version__, format_context
from myelin.types import AmbiguousEntityError, Edge, Entity, SearchResult

DEFAULT_DB_PATH = "~/.myelin/memory.db"
DEFAULT_USER_ID = "default"
PROTOCOL_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
# How many recalls are kept so that ``mark_used`` can refer back to one.
RECALLS_KEPT = 32

INSTRUCTIONS = (
    "Long-term memory that persists between sessions. "
    "Call `recall` at the start of a task, and whenever earlier context, "
    "preferences or decisions might matter. "
    "Call `entity` and `neighbors` to inspect known people, projects, "
    "organizations, and their relationships over time. "
    "Call `flag` to report stale, contradictory, or missing knowledge to the curator. "
    "Call `remember` when the user states a lasting preference, fact or "
    "decision, or when you learn something a future session would need; "
    "store one self-contained statement per call. "
    "After answering with the help of recalled memories, call `mark_used` "
    "with the numbers of the ones you relied on (an empty list if none), "
    "so that useful memories rank higher next time. "
    "Do not store secrets such as passwords or API keys."
)

TOOLS: list[dict[str, Any]] = [
    {
        "name": "remember",
        "description": (
            "Store one lasting fact, preference or decision so that future "
            "sessions can recall it. Write a self-contained sentence that "
            "names who or what it is about. Never store secrets."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "content": {"type": "string", "description": "What to remember."},
                "importance": {
                    "type": "number", "minimum": 0, "maximum": 1,
                    "description": "0 to 1; default 0.5. Higher is kept longer.",
                },
            },
            "required": ["content"],
        },
    },
    {
        "name": "recall",
        "description": (
            "Find stored memories relevant to a question or topic. Returns "
            "numbered memories, oldest first, and a recall_id for mark_used."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "What you want to know."},
                "token_budget": {
                    "type": "integer", "minimum": 100,
                    "description": "Most tokens of memory to return; default 2000.",
                },
                "about": {
                    "type": "string",
                    "description": "Optional entity id, name, or alias to restrict recall to memories mentioning that entity.",
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "mark_used",
        "description": (
            "Report which memories from a recall your answer relied on, by "
            "their numbers. Pass an empty list if none were useful."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "recall_id": {"type": "string"},
                "used": {"type": "array", "items": {"type": "integer", "minimum": 1}},
            },
            "required": ["recall_id", "used"],
        },
    },
    {
        "name": "forget",
        "description": "Delete one memory by its id (ids are listed by recall).",
        "inputSchema": {
            "type": "object",
            "properties": {"memory_id": {"type": "string"}},
            "required": ["memory_id"],
        },
    },
    {
        "name": "memory_stats",
        "description": "How many memories, graph entities, edges, and open flags are stored, where, and how search works.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "entity",
        "description": (
            "Look up a knowledge-graph entity by id, name, or alias. Returns "
            "its type, summary, page path, links grouped by predicate, and "
            "how many live memories mention it."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Entity id, name, or alias.",
                },
                "as_of": {
                    "type": "string",
                    "description": "Optional ISO-8601 date (YYYY-MM-DD) or UTC timestamp for historical lookup.",
                },
            },
            "required": ["name"],
        },
    },
    {
        "name": "neighbors",
        "description": (
            "Traverse 1- or 2-hop graph relationships around an entity. "
            "Returns one line per link with source, predicate, target, since, "
            "and evidencing episode id."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "entity": {
                    "type": "string",
                    "description": "Entity id, name, or alias.",
                },
                "predicate": {
                    "type": "string",
                    "description": "Optional predicate filter (e.g. reports_to, owns).",
                },
                "direction": {
                    "type": "string",
                    "enum": ["out", "in", "both"],
                    "description": "Edge direction relative to entity; default 'both'.",
                },
                "depth": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 2,
                    "description": "Hop depth (1 or 2); default 1.",
                },
                "as_of": {
                    "type": "string",
                    "description": "Optional ISO-8601 date (YYYY-MM-DD) or UTC timestamp.",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 500,
                    "description": "Maximum links to return; default 100.",
                },
            },
            "required": ["entity"],
        },
    },
    {
        "name": "flag",
        "description": (
            "Report stale, contradictory, or missing knowledge to the curator. "
            "Pass a target entity, edge, or memory id when flagging an existing record, "
            "or omit target to report missing knowledge."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "note": {
                    "type": "string",
                    "description": "What needs curation, correction, or addition.",
                },
                "target": {
                    "type": "string",
                    "description": "Optional entity id/name/alias, edge id, or memory id.",
                },
            },
            "required": ["note"],
        },
    },
]


def clean_source(name: Any) -> str | None:
    """A short label for the agent a memory came from, or None."""
    if not isinstance(name, str):
        return None
    label = "".join(c if c.isalnum() or c in "-_." else "-" for c in name.strip().lower())
    return label.strip("-")[:40] or None


class ToolError(Exception):
    """A tool call that cannot be carried out; reported to the model."""


class MemoryServer:
    """The tools, over one :class:`MemoryClient`."""

    def __init__(
        self,
        client: MemoryClient,
        *,
        db_path: str | None = None,
        user_id: str | None = None,
        source: str | None = None,
        adopt_client_name: bool = True,
    ) -> None:
        self.client = client
        self.db_path = db_path
        # Whose memories these tools read and write; None is the client's own.
        self.user_id = user_id
        # Which agent is writing, recorded on each memory it stores. When
        # not given, the name the client announces at initialize is used.
        self.source = clean_source(source)
        # Over stdio one client owns the connection, so its name can stand
        # in for a missing label. Over HTTP many clients share these tools.
        self._adopt_client_name = adopt_client_name
        self._recalls: OrderedDict[str, tuple[str, list[SearchResult]]] = OrderedDict()
        self._lock = threading.Lock()

    # ---- tools -----------------------------------------------------------

    def remember(self, args: dict[str, Any]) -> str:
        content = str(args.get("content") or "").strip()
        if not content:
            raise ToolError("content is empty")
        importance = float(args.get("importance", 0.5))
        if not 0.0 <= importance <= 1.0:
            raise ToolError("importance must be between 0 and 1")
        memory = self.client.add(
            content,
            importance=importance,
            user_id=self.user_id,
            metadata={"source": self.source} if self.source else None,
        )
        return f"Remembered (id {memory.id})."

    def recall(self, args: dict[str, Any]) -> str:
        query = str(args.get("query") or "").strip()
        if not query:
            raise ToolError("query is empty")
        budget_raw = args.get("token_budget")
        if budget_raw is None:
            budget = 2000
        elif isinstance(budget_raw, bool) or not isinstance(budget_raw, int):
            raise ToolError("token_budget must be an integer")
        else:
            budget = max(100, budget_raw)
        raw_about = args.get("about")
        if raw_about is None:
            about = None
        elif not isinstance(raw_about, str) or not raw_about.strip():
            raise ToolError("about must be a non-empty string")
        else:
            about = raw_about.strip()
        if about is not None:
            try:
                resolved = self.client.entity(about, user_id=self.user_id)
            except NotImplementedError as exc:
                raise ToolError(str(exc)) from exc
            if resolved is None:
                return f"No entity matching {about!r}."
            if resolved.ambiguous:
                return _format_disambiguation(about, resolved.matches)
            assert resolved.entity is not None
            hits = self.client.recall(
                query, token_budget=budget, user_id=self.user_id, about=resolved.entity.id
            )
        else:
            hits = self.client.recall(query, token_budget=budget, user_id=self.user_id)
        if not hits:
            return "No memories match."
        # Random, so an id from before a restart can never match a new recall.
        recall_id = "r" + secrets.token_hex(4)
        with self._lock:
            self._recalls[recall_id] = (query, hits)
            while len(self._recalls) > RECALLS_KEPT:
                self._recalls.popitem(last=False)
        ids = "\n".join(
            f"[{n}] {hit.memory.id}"
            + (f" (from {origin})" if (origin := (hit.memory.metadata or {}).get("source")) else "")
            for n, hit in enumerate(hits, start=1)
        )
        return (
            f"{format_context(hits, numbered=True)}\n\n"
            f"Memory ids:\n{ids}\n\n"
            f"recall_id: {recall_id}. After answering, call mark_used with "
            "this recall_id and the numbers you relied on."
        )

    def mark_used(self, args: dict[str, Any]) -> str:
        recall_id = str(args.get("recall_id") or "")
        with self._lock:
            found = self._recalls.get(recall_id)
        if found is None:
            raise ToolError(f"unknown recall_id {recall_id!r}; call recall again")
        query, hits = found
        used = sorted({int(n) for n in args.get("used") or []})
        if any(n < 1 or n > len(hits) for n in used):
            raise ToolError(f"used must be numbers from 1 to {len(hits)}")
        counts = self.client.cite_used(hits, used, query=query)
        return f"Recorded: {counts['used']} used, {counts['unused']} not used."

    def forget(self, args: dict[str, Any]) -> str:
        memory_id = str(args.get("memory_id") or "")
        if not memory_id:
            raise ToolError("memory_id is empty")
        memory = self.client.get(memory_id)
        owner = self.user_id or self.client.user_id
        # Another user's memory is reported exactly as a missing one.
        if memory is None or memory.user_id != owner or not self.client.delete(memory_id):
            raise ToolError(f"no memory with id {memory_id!r}")
        return "Forgotten."

    def memory_stats(self, args: dict[str, Any]) -> str:
        total = self.client.count(user_id=self.user_id)
        search = "hybrid (words and meaning)" if self.client.hybrid_search else "lexical (words)"
        where = f" in {self.db_path}" if self.db_path else ""
        try:
            gstats = self.client.graph_stats(user_id=self.user_id)
        except NotImplementedError:
            return f"{total} memories{where}. Search: {search}."
        return (
            f"{total} memories{where}. "
            f"Graph: {gstats.entities} entities, {gstats.edges} edges, "
            f"{gstats.open_flags} open flags. "
            f"Search: {search}."
        )

    def entity(self, args: dict[str, Any]) -> str:
        name = str(args.get("name") or "").strip()
        if not name:
            raise ToolError("name is empty")
        raw_as_of = args.get("as_of")
        as_of = str(raw_as_of).strip() if raw_as_of is not None and str(raw_as_of).strip() else None
        try:
            result = self.client.entity(name, user_id=self.user_id, as_of=as_of)
        except NotImplementedError as exc:
            raise ToolError(str(exc)) from exc
        if result is None:
            return f"No entity matching {name!r}."
        if result.ambiguous:
            return _format_disambiguation(name, result.matches)
        assert result.entity is not None
        ent = result.entity
        lines = [f"[{ent.type}] {ent.name} ({ent.id})"]
        if ent.summary:
            lines.append(f"Summary: {ent.summary}")
        if ent.page_path:
            lines.append(f"Page: {ent.page_path}")
        if result.links:
            lines.append("Links:")
            for pred, edges in result.links.items():
                lines.append(f"  {pred}:")
                for edge in edges:
                    lines.append(f"    - {_format_edge_line(edge)}")
        else:
            lines.append("Links: none")
        noun = "memory" if result.mention_count == 1 else "memories"
        lines.append(f"Mentions: {result.mention_count} live {noun}")
        return "\n".join(lines)

    def neighbors(self, args: dict[str, Any]) -> str:
        entity_query = str(args.get("entity") or "").strip()
        if not entity_query:
            raise ToolError("entity is empty")
        raw_pred = args.get("predicate")
        predicate = str(raw_pred).strip() if raw_pred is not None and str(raw_pred).strip() else None
        direction = str(args.get("direction") or "both").strip()
        depth_raw = args.get("depth")
        if depth_raw is None:
            depth = 1
        elif isinstance(depth_raw, bool) or not isinstance(depth_raw, int):
            raise ToolError("depth must be an integer (1 or 2)")
        else:
            depth = depth_raw
        limit_raw = args.get("limit")
        if limit_raw is None:
            limit = 100
        elif isinstance(limit_raw, bool) or not isinstance(limit_raw, int):
            raise ToolError("limit must be an integer between 1 and 500")
        else:
            limit = limit_raw
        if not 1 <= limit <= 500:
            raise ToolError("limit must be between 1 and 500")
        raw_as_of = args.get("as_of")
        as_of = str(raw_as_of).strip() if raw_as_of is not None and str(raw_as_of).strip() else None

        try:
            result = self.client.neighbors(
                entity_query,
                predicate=predicate,
                direction=direction,
                depth=depth,
                as_of=as_of,
                limit=limit,
                user_id=self.user_id,
            )
        except NotImplementedError as exc:
            raise ToolError(str(exc)) from exc
        if result.ambiguous:
            return _format_disambiguation(entity_query, result.matches)
        if not result.found:
            return f"No entity matching {entity_query!r}."
        assert result.entity is not None
        if not result.hops:
            return f"No links found for {result.entity.name} ({result.entity.id})."
        lines = [
            _format_edge_line(edge, hop=hop if depth > 1 else None)
            for hop, edge in result.hops
        ]
        return "\n".join(lines)

    def flag(self, args: dict[str, Any]) -> str:
        raw_note = args.get("note")
        if not isinstance(raw_note, str) or not raw_note.strip():
            raise ToolError("note is empty")
        raw_target = args.get("target")
        if raw_target is None:
            target = None
        elif not isinstance(raw_target, str) or not raw_target.strip():
            raise ToolError("target must be a non-empty string")
        else:
            target = raw_target.strip()
        try:
            created = self.client.flag(
                raw_note.strip(),
                target=target,
                source=self.source,
                user_id=self.user_id,
            )
        except AmbiguousEntityError as exc:
            raise ToolError(_format_disambiguation(target or "", exc.matches)) from exc
        except (NotImplementedError, ValueError) as exc:
            raise ToolError(str(exc)) from exc
        if created.target_id is not None:
            return f"Flagged {created.target_kind} {created.target_id} (flag id {created.id})."
        return f"Flagged missing knowledge (flag id {created.id})."

    # ---- protocol --------------------------------------------------------

    def handle(self, message: dict[str, Any]) -> dict[str, Any] | None:
        """Answer one JSON-RPC message; ``None`` for a notification."""
        method = message.get("method")
        if "id" not in message:
            return None
        request_id = message["id"]
        params = message.get("params") or {}
        try:
            if method == "initialize":
                if self.source is None and self._adopt_client_name:
                    self.source = clean_source((params.get("clientInfo") or {}).get("name"))
                asked = params.get("protocolVersion")
                version = asked if asked in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0]
                result: dict[str, Any] = {
                    "protocolVersion": version,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "myelin-ai", "version": __version__},
                    "instructions": INSTRUCTIONS,
                }
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": TOOLS}
            elif method == "tools/call":
                result = self._call(params)
            else:
                return _error(request_id, -32601, f"method not found: {method}")
        except Exception as exc:  # noqa: BLE001 - a broken request must not stop the server
            return _error(request_id, -32603, f"{type(exc).__name__}: {exc}")
        return {"jsonrpc": "2.0", "id": request_id, "result": result}

    def _call(self, params: dict[str, Any]) -> dict[str, Any]:
        name = params.get("name")
        tool = {t["name"] for t in TOOLS}
        if name not in tool:
            return _text(f"unknown tool: {name}", error=True)
        try:
            return _text(getattr(self, name)(params.get("arguments") or {}))
        except ToolError as exc:
            return _text(str(exc), error=True)
        except (TypeError, ValueError) as exc:
            return _text(f"bad arguments: {exc}", error=True)


def _format_disambiguation(query: str, matches: tuple[Entity, ...]) -> str:
    lines = [f"Multiple entities match {query!r}. Choose one by id:"]
    for ent in matches:
        lines.append(f"- {ent.id} ({ent.type}): {ent.name}")
    return "\n".join(lines)


def _format_date(dt: Any) -> str:
    if dt.hour == 0 and dt.minute == 0 and dt.second == 0 and dt.microsecond == 0:
        return dt.date().isoformat()
    return dt.isoformat()


def _format_edge_line(edge: Edge, *, hop: int | None = None) -> str:
    details = [f"since {_format_date(edge.t_valid)}"]
    if edge.t_invalid is not None:
        details.append(f"until {_format_date(edge.t_invalid)}")
    if edge.event_id:
        details.append(f"evidence {edge.event_id}")
    if hop is not None:
        details.append(f"hop {hop}")
    return f"{edge.src_id} -[{edge.predicate}]-> {edge.dst_id} ({', '.join(details)})"


def _text(text: str, *, error: bool = False) -> dict[str, Any]:
    return {"content": [{"type": "text", "text": text}], "isError": error}


def _error(request_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}


def serve(server: MemoryServer, stdin: IO[str], stdout: IO[str]) -> None:
    """Read messages from ``stdin`` until it closes, answering on ``stdout``."""
    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            replies: list[dict[str, Any]] = [_error(None, -32700, "parse error")]
        else:
            batch = message if isinstance(message, list) else [message]
            replies = [
                reply for item in batch
                if isinstance(item, dict) and (reply := server.handle(item)) is not None
            ]
        for reply in replies:
            stdout.write(json.dumps(reply, ensure_ascii=False) + "\n")
            stdout.flush()


def _embedder(kind: str = "static") -> Any:
    """The chosen bundled embedder when its extra is installed, else None."""
    try:
        if kind == "neural":
            from myelin.embedders import NeuralEmbedder

            embedder: Any = NeuralEmbedder()
        else:
            from myelin.embedders import StaticEmbedder

            embedder = StaticEmbedder()
        return embedder
    except Exception as exc:  # noqa: BLE001 - any failure to load means lexical search
        print(f"myelin-mcp: lexical search only ({exc})", file=sys.stderr)
        return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="myelin-mcp", description="Myelin-AI memory as an MCP server over stdio."
    )
    parser.add_argument(
        "--db-path", default=DEFAULT_DB_PATH,
        help=f"SQLite file holding the memories (default {DEFAULT_DB_PATH})",
    )
    parser.add_argument(
        "--user-id", default=DEFAULT_USER_ID,
        help="whose memories these are; separate ids do not see each other",
    )
    parser.add_argument(
        "--no-embedder", action="store_true",
        help="lexical search only, even if the static extra is installed",
    )
    parser.add_argument(
        "--embedder", choices=("static", "neural"), default="static",
        help="static: fast, CPU only (extra 'static'). neural: finds more, "
        "needs PyTorch and is about a hundred times slower to embed (extra "
        "'neural'). After switching, run once with --backfill",
    )
    parser.add_argument(
        "--backfill", action="store_true",
        help="before serving, embed the memories that have no vector from "
        "the chosen embedder (those written without one, or with the other)",
    )
    parser.add_argument(
        "--source", default="",
        help="label recorded on each memory this agent stores (default: the "
        "name the connecting client announces)",
    )
    http = parser.add_argument_group("serving over HTTP instead of stdio")
    http.add_argument(
        "--http", action="store_true",
        help="serve MCP over HTTP (for agents that run somewhere else)",
    )
    http.add_argument("--host", default="127.0.0.1", help="address to listen on")
    http.add_argument("--port", type=int, default=8766)
    http.add_argument(
        "--tokens-file", default="",
        help="JSON file mapping access tokens to user ids, for several people; "
        "for one person set MYELIN_MCP_TOKEN instead",
    )
    http.add_argument(
        "--allow-origin", action="append", default=[],
        help="a browser origin allowed to call the server (repeatable); none by default",
    )
    http.add_argument(
        "--bots-file", default="",
        help="JSON file of bots allowed to sign in with OAuth (client "
        "credentials); create entries with --add-bot",
    )
    http.add_argument(
        "--public-url", default="",
        help="the https address callers use, e.g. https://memory.example.com; "
        "published in the OAuth metadata",
    )
    http.add_argument(
        "--token-seconds", type=int, default=3600,
        help="how long an OAuth access token lasts (default 3600)",
    )
    bots = parser.add_argument_group("managing OAuth bots (does not start a server)")
    bots.add_argument(
        "--add-bot", default="", metavar="NAME",
        help="add a bot to --bots-file for --user-id, or give an existing one "
        "a new secret; prints the secret once",
    )
    bots.add_argument(
        "--read-only", action="store_true",
        help="with --add-bot: the bot may recall but not store, mark or forget",
    )
    bots.add_argument(
        "--can-flag", action="store_true",
        help="with --add-bot --read-only: also grant memory:flag so the bot may report gaps without remember, mark_used or forget",
    )
    args = parser.parse_args(argv)

    if args.add_bot:
        from myelin.serve import mcp_oauth

        if not args.bots_file:
            parser.error("--add-bot needs --bots-file")
        if args.can_flag and not args.read_only:
            parser.error("--can-flag requires --read-only")
        try:
            issued = mcp_oauth.add_bot(
                args.bots_file,
                args.add_bot,
                args.user_id,
                read_only=args.read_only,
                can_flag=args.can_flag,
            )
        except mcp_oauth.BotsFileError as exc:
            print(f"myelin-mcp: {exc}", file=sys.stderr)
            return 2
        if args.read_only and args.can_flag:
            may = "read only, can flag"
        elif args.read_only:
            may = "read only"
        else:
            may = "read, write and flag"
        print(
            f"Bot {args.add_bot} added for user {args.user_id} ({may}).\n"
            f"  client id:     {args.add_bot}\n"
            f"  client secret: {issued}\n"
            "The secret is shown once and is not stored; only its hash is in "
            f"{args.bots_file}. Run this again to replace it."
        )
        return 0

    # Only protocol messages may reach stdout; anything a library prints
    # goes to stderr.
    protocol_out = sys.stdout
    sys.stdout = sys.stderr

    db_path = args.db_path
    if db_path != ":memory:":
        path = Path(db_path).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        db_path = str(path)
    client = MemoryClient(
        db_path=db_path,
        user_id=args.user_id,
        embedder=None if args.no_embedder else _embedder(args.embedder),
        cite_learning=True,
    )
    try:
        if args.backfill:
            print(f"myelin-mcp: embedded {client.backfill_embeddings()} memories",
                  file=sys.stderr)
        if args.http:
            from myelin.serve import mcp_http

            return mcp_http.run(
                client, host=args.host, port=args.port, user_id=args.user_id,
                tokens_file=args.tokens_file, allowed_origins=args.allow_origin,
                bots_file=args.bots_file, public_url=args.public_url,
                token_seconds=args.token_seconds,
            )
        serve(
            MemoryServer(client, db_path=db_path, source=args.source or None),
            sys.stdin, protocol_out,
        )
    finally:
        client.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
