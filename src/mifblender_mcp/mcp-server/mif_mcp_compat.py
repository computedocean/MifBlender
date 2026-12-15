# Copyright 2026 Mifsopo. All Rights Reserved.
"""One place where MifBridge's MCP server meets the mcp SDK's internals, so it runs on mcp 1.x and 2.x (spec 1.5.6).

WHY. mcp 2.0 renamed FastMCP to MCPServer (mcp.server.mcpserver), and on 2.x `import mcp.server.fastmcp` raises at
import: a Linux distribution that packages python-mcp 2.x killed the server before its first line (found 2026-12-07).
server.py had reached into the SDK in about ten places - the base class, the low-level server for the listChanged
declaration, a listed tool's inputSchema and meta, call_tool's result shape, get_context(), fn_metadata and the Tool
class. Each now goes through a name here, and each read has a fallback with one stderr line, as the unknown-argument
check already did: a third SDK shape costs a feature and says so, never the server.

WHAT DIFFERS, measured on mcp 1.27.2, 1.30.0 and 2.3.0 (wheels from the local pip cache, 2026-12-11):
  * base class      1.x mcp.server.fastmcp.FastMCP          2.x mcp.server.mcpserver.MCPServer
  * low-level       1.x server._mcp_server                  2.x server._lowlevel_server
  * listed tool     1.x Tool.inputSchema (field name)       2.x Tool.input_schema (alias inputSchema); meta both
  * call_tool       1.x (name, arguments) -> blocks, or     2.x (name, arguments, context) -> CallToolResult
                        (blocks, structured)
  * context         1.x server.get_context()                2.x none on the server: the Context is call_tool's
                                                                argument, so it is bound here for the call
  * client name     1.x client_params.clientInfo.name       2.x client_params.client_info.name
  * Tool class      1.x mcp.server.fastmcp.tools.base.Tool  2.x mcp.server.mcpserver.tools.base.Tool
  _tool_manager._tools, fn_metadata.convert_result, NotificationOptions, session.send_tool_list_changed and
  ctx.report_progress keep their names on both.

The 1.x import is tried first on purpose: the offline suites replace mcp.server.fastmcp.FastMCP with a stub before
they import server.py, and on 2.x that module raises, so the order also decides IS_V2 without a version string (mcp
2.3.0 has no mcp.__version__; SDK_VERSION is the installed distribution's, for reports only).
"""
import contextvars
import sys

_NOTED = set()


def note_once(key, text):
    """One stderr line per missing feature (stdout carries the JSON-RPC stream)."""
    if key not in _NOTED:
        _NOTED.add(key)
        print("[mif] " + text, file=sys.stderr, flush=True)


def _dist_version():
    try:
        from importlib.metadata import version  # noqa: PLC0415
        return version("mcp")
    except Exception:  # noqa: BLE001 - a vendored or stubbed SDK has no metadata
        return None


SDK_VERSION = _dist_version()

try:
    import mcp.server.fastmcp as _fast  # noqa: E402
    ServerBase = _fast.FastMCP
    IS_V2 = False
except ImportError:  # mcp 2.x: the module exists only to raise its migration message
    from mcp.server.mcpserver import MCPServer as ServerBase  # noqa: E402, F401 - re-exported
    IS_V2 = True


def tool_class():
    """The SDK's Tool model (Tool.from_function builds a held-back tool's schema), or None."""
    try:
        if IS_V2:
            from mcp.server.mcpserver.tools.base import Tool  # noqa: PLC0415
        else:
            from mcp.server.fastmcp.tools.base import Tool  # noqa: PLC0415
        return Tool
    except Exception:  # noqa: BLE001
        note_once("toolclass", "this mcp SDK has no Tool class where MifBridge looks: held-back tools' schemas are empty")
        return None


def lowlevel(server):
    """The SDK's low-level Server under the high-level one, or None."""
    low = getattr(server, "_lowlevel_server", None) or getattr(server, "_mcp_server", None)
    if low is None:
        note_once("lowlevel", "this mcp SDK has no low-level server where MifBridge looks: listChanged and the "
                              "release in the handshake are not declared")
    return low


def registry(server):
    """{name: Tool} of the registered tools, or None when the SDK moved it."""
    tools = getattr(getattr(server, "_tool_manager", None), "_tools", None)
    return tools if isinstance(tools, dict) else None


def schema_of(listed):
    """A listed tool's input schema, whichever field name the SDK uses."""
    for attr in ("inputSchema", "input_schema"):
        value = getattr(listed, attr, None)
        if isinstance(value, dict):
            return value
    return {}


def with_fields(listed, *, schema=None, description=None, meta=None, annotations=None):
    """A copy of a listed tool with these fields replaced (None keeps the field), under the SDK's own field names."""
    fields = getattr(type(listed), "model_fields", {}) or {}
    update = {}
    if schema is not None:
        update["input_schema" if "input_schema" in fields else "inputSchema"] = schema
    if description is not None:
        update["description"] = description
    if meta is not None:
        update["meta"] = meta
    if annotations is not None:
        update["annotations"] = annotations
    return listed.model_copy(update=update)


# THE REQUEST'S CONTEXT ON 2.x. MCPServer has no get_context(); it hands the Context to call_tool. bind_context sets it
# for the call, and asyncio.to_thread copies context variables, so a sync tool on its worker thread reads it too.
_CTX = contextvars.ContextVar("mif_mcp_context", default=None)


def bind_context(ctx):
    """Make ctx the current request's context; returns the token for unbind_context."""
    return _CTX.set(ctx)


def unbind_context(token):
    try:
        _CTX.reset(token)
    except Exception:  # noqa: BLE001 - a token from another context: the variable dies with that context anyway
        pass


def current_context(server):
    """The current request's Context. Raises LookupError outside a request (both SDKs raise there)."""
    if IS_V2:
        ctx = _CTX.get()
        if ctx is None:
            raise LookupError("no MCP request in progress")
        return ctx
    return server.get_context()


def client_name(ctx):
    """The name the client gave itself at initialize, or ""."""
    params = getattr(getattr(ctx, "session", None), "client_params", None)
    info = getattr(params, "client_info", None) or getattr(params, "clientInfo", None)
    return getattr(info, "name", None) or ""


def result_blocks(result):
    """(blocks, rebuild): the content blocks of a call_tool result as a list, and how to put changed blocks back in
    the SDK's own result shape. 1.x returns a list of blocks or (blocks, structured); 2.x a CallToolResult. rebuild is
    None for anything else, which passes through untouched."""
    if isinstance(result, tuple) and result and isinstance(result[0], (list, tuple)):
        rest = tuple(result[1:])
        return list(result[0]), (lambda blocks: (blocks,) + rest)
    if isinstance(result, (list, tuple)):
        return list(result), (lambda blocks: blocks)
    content = getattr(result, "content", None)
    if isinstance(content, list) and hasattr(result, "model_copy"):
        return list(content), (lambda blocks: result.model_copy(update={"content": blocks}))
    return None, None


def as_refusal(exc):
    """A refusal this server raised itself (a plain ValueError: an unknown argument, a response control that cannot be
    used), as the SDK's own ToolError on 2.x, which MCPServer logs as one line where it logs a ValueError as a crash
    with its traceback. The client reads the same text either way. Anything else, and anything on 1.x, is returned as
    it came."""
    if not IS_V2 or type(exc) is not ValueError:
        return exc
    try:
        from mcp.server.mcpserver.exceptions import ToolError  # noqa: PLC0415
    except Exception:  # noqa: BLE001
        return exc
    return ToolError(str(exc))


def describe():
    """{mcpSdk, api}: the installed SDK and which of its APIs this server took."""
    return {"mcpSdk": SDK_VERSION, "api": "MCPServer (mcp 2.x)" if IS_V2 else "FastMCP (mcp 1.x)"}
