# Copyright 2026 Mifsopo. All Rights Reserved.
"""Where the other programs' connectors live, and what a server says when its package does not carry one.

THE UNREAL PACKAGES CARRY NO OTHER PROGRAM'S CONNECTOR (2026-12-10, release 1.5.3). The editor halves of Godot, Defold,
GIMP/Krita, Houdini, Minecraft and the web programs, and the Roblox Studio plugin, ship in their own download,
MifBridge-<version>-other-engines.zip, beside the same MCP server. An Unreal package still carries the whole server, so
its mif_<program> backends are there and list their tools; what is missing is the folder each backend reads its endpoint
table from (../../<connector> from the backend). Without that table a call cannot be checked or sent, so the backend
refuses it here, by name, and says where the connector is - never "copy tools/<folder>", a folder that package lacks.
the internal notes, "The other-engines package".
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OTHER_ENGINES_ZIP = "MifBridge-%s-other-engines.zip"


def mifbridge_version():
    """VersionName of the MifBridge.uplugin this server belongs to (an Unreal package or a checkout), or None (the
    other-engines package, the Unity package): the same walk server.py's _server_plugin_version makes."""
    d = HERE
    for _ in range(6):
        d = os.path.dirname(d)
        path = os.path.join(d, "MifBridge.uplugin")
        if os.path.isfile(path):
            try:
                with open(path, "r", encoding="utf-8-sig") as fh:
                    return json.load(fh).get("VersionName") or None
            except (OSError, ValueError):
                return None
    return None


def other_engines_zip():
    """The download that carries the connectors, by its file name when this server knows its version."""
    v = mifbridge_version()
    return OTHER_ENGINES_ZIP % v if v else "MifBridge's other-engines download (MifBridge-<version>-other-engines.zip)"


def where(program):
    """One sentence: where <program> support is, for a message that would otherwise name a folder."""
    return "%s support is in %s; install it from there" % (program, other_engines_zip())


def missing(program, path):
    """None when the connector folder or file at `path` is here, else the refusal every call to <program> returns: nothing
    was sent, and the error says where the connector is."""
    if os.path.exists(path):
        return None
    return {"ok": False, "ran": False, "refusedRule": "connector", "connectorMissing": program,
            "otherEnginesPackage": other_engines_zip(),
            "error": "%s. This MifBridge package carries the MCP server but not the %s connector, so nothing was sent."
                     % (where(program), program)}
