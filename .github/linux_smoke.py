"""The Linux job's driver: a real background Blender, served by `mifblender-mcp serve-headless`, driven through the MCP
server over stdio the way an AI app drives it.

    python3 .github/linux_smoke.py --blender /opt/blender/blender --mcp .venv-mcp1/bin/mifblender-mcp --out render.png

It starts serve-headless, waits for its one ready line on stdout, then starts the MCP server (no arguments, stdio) with
the same port and token file and calls, through mif_call: bl_status (it must say background true), bl_create_primitive
(a cube), bl_set_render_settings (Cycles on the CPU, 128 px, 4 samples) and bl_render_still. The PNG it writes must not
be a blank frame: its pixels are decoded here and more than one colour must be found. Then the same on EEVEE, which needs
a graphics driver: without one the add-on must render with Cycles and say so. Each step prints one line; with
--summary the same lines go to that file (GITHUB_STEP_SUMMARY) beside the Blender and mcp versions it ran. Blender is
stopped through serve-headless, by the process this started, never by name. Standard library only.
"""
import argparse
import json
import os
import queue
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
import zlib

READY = "MifBlender serving on "


def png_colours(path, limit=64):
    """Distinct pixel values in an 8-bit PNG (greyscale, RGB, grey+alpha, RGBA; not interlaced), up to `limit`."""
    with open(path, "rb") as fh:
        data = fh.read()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("%s is not a PNG" % path)
    pos, idat, head = 8, [], None
    while pos < len(data):
        n, kind = struct.unpack(">I4s", data[pos:pos + 8])
        body = data[pos + 8:pos + 8 + n]
        if kind == b"IHDR":
            head = struct.unpack(">IIBBBBB", body)
        elif kind == b"IDAT":
            idat.append(body)
        elif kind == b"IEND":
            break
        pos += 12 + n
    if head is None:
        raise ValueError("%s has no IHDR" % path)
    w, h, depth, ctype, _c, _f, interlace = head
    channels = {0: 1, 2: 3, 4: 2, 6: 4}.get(ctype)
    if depth != 8 or channels is None or interlace:
        raise ValueError("%s: only 8-bit non-interlaced grey/RGB/RGBA PNGs are read (depth %d, type %d)" % (path, depth,
                                                                                                         ctype))
    raw, bpp, stride = zlib.decompress(b"".join(idat)), channels, w * channels
    prev, seen, i = bytearray(stride), set(), 0
    for _y in range(h):
        filt, line = raw[i], bytearray(raw[i + 1:i + 1 + stride])
        i += 1 + stride
        for x in range(stride):
            a = line[x - bpp] if x >= bpp else 0
            b = prev[x]
            c = prev[x - bpp] if x >= bpp else 0
            if filt == 1:
                line[x] = (line[x] + a) & 255
            elif filt == 2:
                line[x] = (line[x] + b) & 255
            elif filt == 3:
                line[x] = (line[x] + ((a + b) >> 1)) & 255
            elif filt == 4:
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                line[x] = (line[x] + (a if pa <= pb and pa <= pc else b if pb <= pc else c)) & 255
        for x in range(0, stride, bpp):
            seen.add(bytes(line[x:x + bpp]))
            if len(seen) >= limit:
                return seen
        prev = line
    return seen


def reply_from_blocks(content):
    """The tool's reply from MCP content blocks. The first text block is the reply; the server may add further text blocks
    (notes for the AI), which are not part of it, so joining them all is not JSON. A first block that is not JSON is an
    error."""
    texts = [b.get("text", "") for b in content if b.get("type") == "text"]
    if not texts or not texts[0]:
        return {"error": "the reply has no text: %s" % json.dumps(content)[:300]}
    try:
        return json.loads(texts[0])
    except ValueError:
        return {"error": texts[0][:500]}


class Rpc:
    """Newline-delimited JSON-RPC to an MCP server on stdio."""

    def __init__(self, cmd, env):
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=sys.stderr, env=env,
                                     text=True, encoding="utf-8")
        self.lines, self.next_id = queue.Queue(), 0
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.proc.stdout:
            self.lines.put(line)
        self.lines.put(None)

    def send(self, method, params=None, notify=False):
        msg = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        if not notify:
            self.next_id += 1
            msg["id"] = self.next_id
        self.proc.stdin.write(json.dumps(msg) + "\n")
        self.proc.stdin.flush()
        return None if notify else self.next_id

    def request(self, method, params=None, timeout=300.0):
        want, end = self.send(method, params), time.time() + timeout
        while True:
            try:
                line = self.lines.get(timeout=max(0.1, end - time.time()))
            except queue.Empty:
                raise SystemExit("FAIL %s: no answer in %.0f s" % (method, timeout))
            if line is None:
                raise SystemExit("FAIL %s: the MCP server closed its stdout (exit %s)" % (method, self.proc.poll()))
            try:
                msg = json.loads(line)
            except ValueError:
                raise SystemExit("FAIL %s: a line on stdout that is not JSON-RPC: %r" % (method, line[:200]))
            if msg.get("id") == want:
                if "error" in msg:
                    raise SystemExit("FAIL %s: %s" % (method, msg["error"]))
                return msg.get("result") or {}

    def call(self, tool, args, timeout=300.0):
        """mif_call(tool, args) and the tool's own reply as a dict. A tool error is a failure."""
        res = self.request("tools/call", {"name": "mif_call", "arguments": {"tool": tool, "args": args}}, timeout)
        reply = res.get("structuredContent")
        if not isinstance(reply, dict) or not reply:
            reply = reply_from_blocks(res.get("content") or [])
        if isinstance(reply, dict) and isinstance(reply.get("result"), dict) and len(reply) == 1:
            reply = reply["result"]
        if res.get("isError") or not isinstance(reply, dict) or reply.get("error"):
            raise SystemExit("FAIL %s: %s" % (tool, json.dumps(reply)[:800]))
        return reply

    def close(self):
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        try:
            self.proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(timeout=20)


def start_headless(mcp_cmd, blender, port, token_file, timeout):
    """serve-headless and the line it prints once the add-on listens; it fails on an early exit or the timeout."""
    base = list(mcp_cmd) if isinstance(mcp_cmd, (list, tuple)) else [mcp_cmd]
    cmd = base + ["serve-headless", "--blender", blender, "--port", str(port), "--token-file", token_file]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=sys.stderr, text=True, encoding="utf-8")
    lines = queue.Queue()

    def pump():
        for line in proc.stdout:
            lines.put(line)
        lines.put(None)
    threading.Thread(target=pump, daemon=True).start()
    end = time.time() + timeout
    while True:
        try:
            line = lines.get(timeout=max(0.1, end - time.time()))
        except queue.Empty:
            stop(proc)
            raise SystemExit("FAIL serve-headless: no ready line in %.0f s" % timeout)
        if line is None:
            raise SystemExit("FAIL serve-headless: it exited with %s before the add-on listened" % proc.wait())
        if line.startswith(READY):
            return proc, line.strip()


def stop(proc):
    """The serve-headless this started, by its own process: it stops its own Blender on the way out."""
    if proc.poll() is None:
        # SIGTERM skips the wrapper's finally block on Linux. Ctrl-C lets it reap its own Blender.
        if os.name == "posix":
            proc.send_signal(signal.SIGINT)
        else:
            proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=30)


def windows_image_check(rpc, png):
    """Round-trip a missing Windows image in the smoke session and relink it by its original file name."""
    with tempfile.TemporaryDirectory(prefix="mif-path-") as root:
        blend = os.path.join(root, "windows.blend")
        image = rpc.call("bl_load_image", {"filepath": png, "name": "SmokeTexture", "fake_user": True})["image"]
        source = r"C:\Textures\albedo.PNG"
        rpc.call("bl_set_image_path", {"image": image, "filepath": source, "allow_missing": True, "reload": False})
        rpc.call("bl_save_file", {"filepath": blend, "repoint_session": True})
        opened = rpc.call("bl_open_file", {"filepath": blend})
        if not opened.get("opened") or opened.get("filepath") != blend:
            raise SystemExit("FAIL bl_open_file: the saved Windows path fixture did not reopen")
        report = rpc.call("bl_manage_external_data", {"action": "REPORT", "kinds": ["IMAGE"], "missing_only": True})
        if not report.get("warning") or not any(
                f.get("name") == image and f.get("filepath", "").replace("\\", "/").endswith("/Textures/albedo.PNG")
                and f.get("exists") is False and f.get("packed") is False for f in report.get("files", [])):
            raise SystemExit("FAIL bl_manage_external_data: missing Windows texture was silent: %s" % str(report)[:500])
        folder = os.path.join(root, "Textures")
        os.mkdir(folder)
        local = os.path.join(folder, "albedo.PNG")
        shutil.copyfile(png, local)
        result = rpc.call("bl_set_image_path", {"image": image, "directory": folder})
        rows = result.get("images") or []
        if (len(rows) != 1 or rows[0].get("after") != local or not rows[0].get("exists")
                or rows[0].get("sizeAfter") != [128, 128]):
            raise SystemExit("FAIL bl_set_image_path: expected Textures/albedo.PNG with pixels: %s" % str(result)[:500])


def eevee_check(rpc, png):
    """EEVEE on a runner that may have no graphics driver: a picture either way, the reply naming the engine used, the
    scene's engine put back, and Blender still answering."""
    rpc.call("bl_set_render_settings", {"engine": "EEVEE"})
    asked = rpc.call("bl_render_info", {}).get("engine")
    out = os.path.splitext(png)[0] + "_eevee.png"
    still = rpc.call("bl_render_still", {"file_path": out}, timeout=600)
    if not os.path.isfile(out) or len(png_colours(out)) < 2:
        raise SystemExit("FAIL bl_render_still on EEVEE: no picture: %s" % json.dumps(still)[:600])
    used = still.get("engineUsed") or still.get("engine")
    if used != asked and (still.get("engineAsked") != asked or not still.get("engineReason")):
        raise SystemExit("FAIL bl_render_still on EEVEE: %s rendered and the reply does not say why" % used)
    now = rpc.call("bl_render_info", {}).get("engine")
    if now != asked:
        raise SystemExit("FAIL bl_render_still on EEVEE: the scene's engine is %s, it was %s" % (now, asked))
    return "bl_render_still on EEVEE: %s used, Blender alive, the engine put back%s" % (
        used, " (%s)" % still["engineReason"] if still.get("engineReason") else "")


def run(a):
    lines = []

    def say(text):
        print(text, flush=True)
        lines.append(text)
    token_file = os.path.abspath(a.token_file)
    os.makedirs(os.path.dirname(token_file), exist_ok=True)
    scratch = tempfile.mkdtemp(prefix="mif-render-")
    headless, ready = start_headless(a.mcp, a.blender, a.port, token_file, a.ready_timeout)
    rpc = None
    try:
        say("PASS serve-headless: %s" % ready)
        env = dict(os.environ, MIF_BLENDER_PORT=str(a.port), MIF_BLENDER_TOKEN_FILE=token_file,
                   MIF_BLENDER_LISTENERS=os.path.join(os.path.dirname(token_file), "no_listeners.json"))
        rpc = Rpc([a.mcp], env)
        init = rpc.request("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                          "clientInfo": {"name": "linux-smoke", "version": "1"}}, timeout=120)
        rpc.send("notifications/initialized", notify=True)
        info = init.get("serverInfo") or init.get("server_info") or {}
        say("PASS initialize: %s %s" % (info.get("name"), info.get("version")))
        status = rpc.call("bl_status", {})
        sdk = status.get("mcpServer") or {}
        blender = status.get("blenderVersionString") or "?"
        if status.get("background") is not True:
            raise SystemExit("FAIL bl_status: background is %r, not true: %s" % (status.get("background"),
                                                                                 json.dumps(status)[:600]))
        say("PASS bl_status: background true, Blender %s, mcp %s" % (blender, sdk.get("mcpSdk") or "?"))
        cube = rpc.call("bl_create_primitive", {"kind": "cube", "name": "SmokeCube", "size": 1.0})
        say("PASS bl_create_primitive: %s" % cube.get("name"))
        rpc.call("bl_set_render_settings", {"engine": "CYCLES", "device": "CPU", "resolution_x": 128,
                                            "resolution_y": 128, "percentage": 100, "samples": 4})
        # Tools may write only to the scratch folders unless a person lists another one, so the render goes there and
        # this script copies it out.
        out = os.path.join(scratch, os.path.basename(a.out))
        still = rpc.call("bl_render_still", {"file_path": out}, timeout=600)
        size = os.path.getsize(out) if os.path.isfile(out) else 0
        colours = len(png_colours(out)) if size else 0
        if not size or colours < 2:
            raise SystemExit("FAIL bl_render_still: %s (%d bytes, %d colours): %s" % (out, size, colours,
                                                                                    json.dumps(still)[:600]))
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        shutil.copyfile(out, a.out)
        say("PASS bl_render_still: %s, %d bytes, %s colours" % (os.path.basename(out), size,
                                                               "64 or more" if colours >= 64 else colours))
        say("PASS " + eevee_check(rpc, out))
        if sys.platform.startswith("linux"):
            windows_image_check(rpc, out)
            say("PASS Windows image path: reopened .blend, reported missing texture and reloaded Textures/albedo.PNG")
        return 0
    finally:
        try:
            if rpc is not None:
                rpc.close()
        finally:
            stop(headless)
            shutil.rmtree(scratch, ignore_errors=True)
        if a.summary:
            with open(a.summary, "a", encoding="utf-8") as fh:
                fh.write("### %s\n\n" % a.title + "".join("- %s\n" % t for t in lines) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--blender", required=True, help="the Blender executable")
    ap.add_argument("--mcp", required=True, help="the mifblender-mcp console script of the venv under test")
    ap.add_argument("--port", type=int, default=8792)
    ap.add_argument("--token-file", default=os.path.join("smoke", "blender_token"))
    ap.add_argument("--out", default=os.path.join("smoke", "render.png"))
    ap.add_argument("--ready-timeout", type=float, default=240.0)
    ap.add_argument("--summary", help="append the results to this file (GITHUB_STEP_SUMMARY)")
    ap.add_argument("--title", default="Linux smoke")
    return run(ap.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
