"""JoinQuant Research browser bridge CLI implementing the SubprocessJqTransport --op protocol."""
from __future__ import annotations

import argparse, base64, binascii, json, os, re, subprocess, time
from collections.abc import Callable, Sequence
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import parse_qs, quote, unquote, urlparse

DEFAULT_SESSION, DEFAULT_BROWSER_BIN, DEFAULT_ROLLING_NOTEBOOK = "tmpalign", "agent-browser", "jq_gapfill_runner.ipynb"
UPLOAD_CHUNK_CHARS, DOWNLOAD_CHUNK_CHARS = 1536, 65536
_FORBIDDEN_SUBCOMMANDS = frozenset({"open", "goto", "close", "navigate"})
_HTTP_429_RE = re.compile(r"(?:http(?:[_\s]?status)?[:=\s]+429|\b429\b.*too many requests|too many requests.*\b429\b)", re.IGNORECASE)
_BRIDGE_ERRORS = (OSError, subprocess.SubprocessError, ValueError, TypeError, KeyError, json.JSONDecodeError, binascii.Error)
CommandRunner = Callable[..., subprocess.CompletedProcess[str]]
_JS_PRE = (
    "const iframe=document.querySelector('#research');"
    "const doc=(iframe&&iframe.contentDocument)?iframe.contentDocument:document;"
    "const win=(iframe&&iframe.contentWindow)?iframe.contentWindow:window;"
    "const xsrf=((doc.cookie||'').match(/_xsrf=([^;]+)/)||[])[1]||'';"
    "const req=(m,u,b)=>{const x=new win.XMLHttpRequest();x.open(m,u,false);"
    "if(b!==undefined)x.setRequestHeader('Content-Type','application/json');"
    "if(xsrf&&m!=='GET')x.setRequestHeader('X-XSRFToken',xsrf);x.send(b);return x;};"
)

def _js_iife(body: str) -> str:
    return f"(()=>{{try{{{_JS_PRE}{body}}}catch(e){{return JSON.stringify({{ok:false,http_status:null,error:String(e)}});}}}})()"

def _validate_remote_name(name: str) -> str:
    cleaned = name.strip()
    if not cleaned or cleaned.startswith("/") or "\\" in cleaned or ".." in cleaned or any(c in cleaned for c in ("\x00", "?", "#", "\n", "\r")):
        raise ValueError(f"Invalid remote_name: {name!r}")
    return cleaned

def _strip_result(raw: str) -> str:
    text = (raw or "").strip()
    for p in ("result: ", "result:"):
        if text.startswith(p):
            text = text[len(p) :].strip()
    if text.startswith('"') and text.endswith('"'):
        try:
            parsed = json.loads(text)
            return parsed if isinstance(parsed, str) else text
        except json.JSONDecodeError:
            pass
    return text

def _parse_eval_json(raw: str) -> dict[str, Any]:
    text = _strip_result(raw)
    try:
        parsed = json.loads(text)
        parsed = json.loads(parsed) if isinstance(parsed, str) else parsed
        return parsed if isinstance(parsed, dict) else {"ok": False, "error": f"non_dict_eval:{type(parsed).__name__}"}
    except json.JSONDecodeError:
        return {"ok": False, "error": f"invalid_eval_json:{text[:200]}"}

def extract_open_notebooks(url_or_ref: str) -> set[str]:
    """Extract lowercase ``*.ipynb`` basenames referenced by a browser URL or query parameter."""
    found, seen, queue = set(), set(), ([url_or_ref.strip()] if url_or_ref else [])
    while queue:
        if not (item := queue.pop()) or item in seen:
            continue
        seen.add(item)
        if (dec := unquote(item)) != item:
            queue.append(dec)
        parsed = urlparse(item)
        found.update(s.lower() for s in PurePosixPath(unquote(parsed.path)).parts if s.lower().endswith(".ipynb"))
        for vals in parse_qs(parsed.query).values():
            queue.extend(vals)
    return found

def build_runner_notebook(remote_extractor: str, remote_config: str) -> dict[str, Any]:
    """Build a minimal single-cell nbformat-4 notebook executing ``remote_extractor`` with ``remote_config``."""
    ext, cfg = _validate_remote_name(remote_extractor), _validate_remote_name(remote_config)
    code = f"import os, runpy, sys\nos.environ['JQ_EXTRACTOR_CONFIG']={cfg!r}\nsys.argv=[{ext!r},'--config',{cfg!r}]\nrunpy.run_path({ext!r},run_name='__main__')\n"
    return {"nbformat": 4, "nbformat_minor": 4, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}, "cells": [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": code}]}

class BrowserClient:
    """Thin injectable wrapper over ``agent-browser`` forbidding navigation and session listing."""
    def __init__(self, *, session: str | None = None, cdp_port: str | None = None, browser_bin: str | None = None, timeout_s: float = 60.0, command_runner: CommandRunner | None = None) -> None:
        self.session = (session or os.environ.get("AGENT_BROWSER_SESSION_OVERRIDE") or DEFAULT_SESSION).strip()
        self.cdp_port = (cdp_port or os.environ.get("AGENT_BROWSER_CDP_PORT") or "").strip() or None
        self.browser_bin = (browser_bin or os.environ.get("ALPHAKILN_AGENT_BROWSER_BIN") or DEFAULT_BROWSER_BIN).strip()
        self.timeout_s, self._run = float(timeout_s), (command_runner or subprocess.run)

    def run(self, *args: str, timeout_s: float | None = None) -> subprocess.CompletedProcess[str]:
        if not args or args[0] in _FORBIDDEN_SUBCOMMANDS or (args[0] == "session" and len(args) > 1 and args[1] == "list"):
            raise ValueError(f"Forbidden agent-browser command: {args!r}")
        cmd = [self.browser_bin, "--session", self.session] + (["--cdp", self.cdp_port] if self.cdp_port else []) + list(args)
        return self._run(cmd, capture_output=True, text=True, timeout=timeout_s or self.timeout_s, check=False)

    def get_url(self) -> tuple[bool, str]:
        proc = self.run("get", "url")
        return (True, _strip_result(proc.stdout or "")) if proc.returncode == 0 else (False, (proc.stderr or proc.stdout or f"rc={proc.returncode}").strip())

    def eval_json(self, js_code: str, *, timeout_s: float | None = None) -> dict[str, Any]:
        proc = self.run("eval", js_code, timeout_s=timeout_s)
        return _parse_eval_json(proc.stdout or "") if proc.returncode == 0 else {"ok": False, "http_status": None, "error": f"eval_failed:rc={proc.returncode}:{(proc.stderr or proc.stdout).strip()}"}

def _resolve_base_url(client: BrowserClient) -> tuple[str | None, dict[str, Any]]:
    res = client.eval_json(_js_iife(
        "const b=(doc.body&&doc.body.getAttribute('data-base-url'))||(document.body&&document.body.getAttribute('data-base-url'))||'';"
        "const iu=(iframe&&iframe.contentWindow&&iframe.contentWindow.location)?iframe.contentWindow.location.href:'';"
        "return JSON.stringify({ok:Boolean(b),base_url:b,page_url:window.location.href||'',iframe_url:iu,http_status:b?200:null,error:b?null:'missing_jupyter_base_url'});"
    ))
    base = str(res.get("base_url") or "").strip()
    if not res.get("ok") or not base:
        return None, {"ok": False, "http_status": res.get("http_status"), "error": str(res.get("error") or "missing_jupyter_base_url")}
    return (base if base.endswith("/") else f"{base}/"), res

def _upload_payload(client: BrowserClient, base_url: str, remote_name: str, body_text: str, *, content_type: str, fmt: str) -> dict[str, Any]:
    api_url = f"{base_url}api/contents/{quote(remote_name, safe='/')}"
    if not (prep := client.eval_json(_js_iife("win.__akBridgeParts=[];return JSON.stringify({ok:true});"))).get("ok"):
        return {"ok": False, "http_status": prep.get("http_status"), "error": str(prep.get("error") or "upload_init_failed")}
    try:
        for offset in range(0, len(body_text), UPLOAD_CHUNK_CHARS):
            chunk = json.dumps(body_text[offset : offset + UPLOAD_CHUNK_CHARS], ensure_ascii=True)
            step = client.eval_json(_js_iife(f"if(!Array.isArray(win.__akBridgeParts))return JSON.stringify({{ok:false,error:'upload_buffer_missing'}});win.__akBridgeParts.push({chunk});return JSON.stringify({{ok:true}});"))
            if not step.get("ok"):
                return {"ok": False, "http_status": step.get("http_status"), "error": str(step.get("error") or "upload_chunk_failed")}
        body_expr = "JSON.parse(raw)" if fmt == "json" else "raw"
        return client.eval_json(_js_iife(
            f"const raw=(win.__akBridgeParts||[]).join('');const x=req('PUT',{json.dumps(api_url)},JSON.stringify({{type:{json.dumps(content_type)},format:{json.dumps(fmt)},content:{body_expr}}}));"
            "const ok=x.status===200||x.status===201;return JSON.stringify({ok:ok,http_status:x.status,error:ok?null:(x.responseText||'').slice(0,400)});"
        ))
    finally:
        client.eval_json(_js_iife("delete win.__akBridgeParts;return JSON.stringify({ok:true});"))

def _shutdown_kernel(client: BrowserClient, base_url: str, *, session_id: str | None, kernel_id: str | None) -> dict[str, Any]:
    return client.eval_json(_js_iife(
        f"const sid={json.dumps(session_id)},kid={json.dumps(kernel_id)},base={json.dumps(base_url)};let st=204;"
        "if(sid)st=req('DELETE',base+'api/sessions/'+encodeURIComponent(sid)).status;"
        "if(kid){const r=req('DELETE',base+'api/kernels/'+encodeURIComponent(kid));if(st!==204&&st!==404)st=r.status;}"
        "const rem=JSON.parse(req('GET',base+'api/kernels').responseText||'[]');const alive=Boolean(kid&&rem.some(k=>k&&k.id===kid));"
        "return JSON.stringify({ok:!alive,http_status:st,remaining_kernels:rem.length,error:alive?'kernel_still_alive':null});"
    ))

def op_list(client: BrowserClient) -> dict[str, Any]:
    base_url, ctx = _resolve_base_url(client)
    if base_url is None: return ctx
    res = client.eval_json(_js_iife(
        f"const x=req('GET',{json.dumps(base_url + 'api/contents?content=1')});"
        "if(x.status!==200)return JSON.stringify({ok:false,http_status:x.status,error:(x.responseText||'').slice(0,400)});"
        "const items=(JSON.parse(x.responseText||'{}').content)||[];return JSON.stringify({ok:true,http_status:x.status,files:Array.isArray(items)?items.map(i=>String(i.name||'')).filter(Boolean):[]});"
    ))
    return {"ok": True, "http_status": res.get("http_status", 200), "files": [str(f) for f in res["files"]]} if res.get("ok") and isinstance(res.get("files"), list) else {"ok": False, "http_status": res.get("http_status"), "error": str(res.get("error") or "list_failed")}

def op_upload(client: BrowserClient, local_file: Path, remote_name: str) -> dict[str, Any]:
    target = _validate_remote_name(remote_name)
    if not local_file.is_file():
        return {"ok": False, "http_status": None, "error": f"local_file_missing:{local_file}"}
    base_url, ctx = _resolve_base_url(client)
    if base_url is None: return ctx
    res = _upload_payload(client, base_url, target, base64.b64encode(local_file.read_bytes()).decode("ascii"), content_type="file", fmt="base64")
    return {"ok": bool(res.get("ok")), "http_status": res.get("http_status"), "remote_name": target, **({} if res.get("ok") else {"error": str(res.get("error") or "upload_failed")})}

def op_download(client: BrowserClient, remote_name: str, dest: Path) -> dict[str, Any]:
    target = _validate_remote_name(remote_name)
    base_url, ctx = _resolve_base_url(client)
    if base_url is None: return ctx
    api_url = f"{base_url}api/contents/{quote(target, safe='/')}?content=1&type=file"
    meta = client.eval_json(_js_iife(
        f"const x=req('GET',{json.dumps(api_url)});if(x.status!==200)return JSON.stringify({{ok:false,http_status:x.status,error:(x.responseText||'').slice(0,400)}});"
        "const d=JSON.parse(x.responseText||'{}');const c=String(d.content||'');win.__akBridgeDownload={content:c,format:String(d.format||'text')};"
        "return JSON.stringify({ok:true,http_status:x.status,size:c.length,format:win.__akBridgeDownload.format});"
    ))
    if not meta.get("ok"):
        return {"ok": False, "http_status": meta.get("http_status"), "error": str(meta.get("error") or "download_init_failed")}
    size, parts = meta.get("size"), []
    try:
        if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
            return {"ok": False, "http_status": meta.get("http_status"), "error": "empty_remote_file"}
        for start in range(0, size, DOWNLOAD_CHUNK_CHARS):
            chunk = client.eval_json(_js_iife(f"const d=win.__akBridgeDownload;if(!d)return JSON.stringify({{ok:false,error:'download_buffer_missing'}});return JSON.stringify({{ok:true,content:d.content.slice({start},{min(start + DOWNLOAD_CHUNK_CHARS, size)})}});"))
            if not chunk.get("ok"):
                return {"ok": False, "http_status": chunk.get("http_status"), "error": str(chunk.get("error") or "download_chunk_failed")}
            parts.append(str(chunk.get("content") or ""))
    finally:
        client.eval_json(_js_iife("delete win.__akBridgeDownload;return JSON.stringify({ok:true});"))
    joined = "".join(parts)
    if len(joined) != size:
        return {"ok": False, "http_status": meta.get("http_status"), "error": "download_truncated"}
    payload = base64.b64decode(joined, validate=True) if meta.get("format") == "base64" else joined.encode("utf-8")
    if not payload:
        return {"ok": False, "http_status": meta.get("http_status"), "error": "empty_downloaded_payload"}
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.tmp.{os.getpid()}")
    try:
        tmp.write_bytes(payload)
        os.replace(tmp, dest)
    except OSError:
        tmp.unlink(missing_ok=True)
        raise
    return {"ok": True, "http_status": meta.get("http_status", 200), "remote_name": target, "bytes": len(payload), "dest": str(dest)}

def op_delete(client: BrowserClient, remote_name: str) -> dict[str, Any]:
    target = _validate_remote_name(remote_name)
    url_ok, current_url = client.get_url()
    if not url_ok:
        return {"ok": False, "http_status": None, "error": f"cannot_verify_open_notebook:{current_url}", "remote_name": target}
    target_base = PurePosixPath(target).name.lower()
    if target_base in extract_open_notebooks(current_url):
        return {"ok": False, "http_status": None, "error": "refuse_delete_open_notebook", "remote_name": target}
    base_url, ctx = _resolve_base_url(client)
    if base_url is None: return ctx
    if any(target_base in extract_open_notebooks(str(ctx.get(k) or "")) for k in ("page_url", "iframe_url")):
        return {"ok": False, "http_status": None, "error": "refuse_delete_open_notebook", "remote_name": target}
    api_url = f"{base_url}api/contents/{quote(target, safe='/')}"
    res = client.eval_json(_js_iife(
        f"const x=req('DELETE',{json.dumps(api_url)});"
        "const ok=x.status===200||x.status===204;return JSON.stringify({ok:ok,http_status:x.status,error:ok?null:(x.responseText||'').slice(0,400)});"
    ))
    return {"ok": bool(res.get("ok")), "http_status": res.get("http_status"), "remote_name": target, **({} if res.get("ok") else {"error": str(res.get("error") or "delete_failed")})}

def op_run(client: BrowserClient, remote_extractor: str, remote_config: str, *, notebook_name: str | None = None, run_timeout_s: float = 1800.0, poll_interval_s: float = 2.0, sleep_fn: Callable[[float], None] = time.sleep) -> dict[str, Any]:
    nb_name, nb_doc = _validate_remote_name(notebook_name or DEFAULT_ROLLING_NOTEBOOK), build_runner_notebook(remote_extractor, remote_config)
    base_url, ctx = _resolve_base_url(client)
    if base_url is None: return ctx
    up = _upload_payload(client, base_url, nb_name, json.dumps(nb_doc, ensure_ascii=True, separators=(",", ":")), content_type="notebook", fmt="json")
    if not up.get("ok"):
        return {"ok": False, "http_status": up.get("http_status"), "output": "", "error": str(up.get("error") or "notebook_upload_failed")}
    session_id = kernel_id = None
    kernel_cleaned = False
    try:
        sess = client.eval_json(_js_iife(
            f"const x=req('POST',{json.dumps(base_url + 'api/sessions')},JSON.stringify({{path:{json.dumps(nb_name)},name:{json.dumps(nb_name)},type:'notebook',kernel:{{name:'python3'}}}}));"
            "const ok=x.status===200||x.status===201;const d=ok?JSON.parse(x.responseText||'{}'):{};"
            "return JSON.stringify({ok:ok,http_status:x.status,session_id:d.id||null,kernel_id:(d.kernel&&d.kernel.id)||null,error:ok?null:(x.responseText||'').slice(0,400)});"
        ))
        session_id, kernel_id = (str(sess["session_id"]) if sess.get("session_id") else None), (str(sess["kernel_id"]) if sess.get("kernel_id") else None)
        if not sess.get("ok") or not kernel_id:
            return {"ok": False, "http_status": sess.get("http_status"), "output": "", "error": str(sess.get("error") or "session_start_failed")}
        start = client.eval_json(_js_iife(
            f"const kid={json.dumps(kernel_id)},code={json.dumps(str(nb_doc['cells'][0]['source']))},base={json.dumps(base_url)},runId='ak_'+Date.now()+'_'+Math.random().toString(16).slice(2);"
            "const proto=win.location.protocol==='https:'?'wss:':'ws:';const ws=new win.WebSocket(proto+'//'+win.location.host+base+'api/kernels/'+encodeURIComponent(kid)+'/channels?session_id='+encodeURIComponent(runId));"
            "const st={done:false,ok:false,http_status:null,output:[],error:null};win.__akBridgeRuns=win.__akBridgeRuns||{};win.__akBridgeRuns[runId]=st;"
            "ws.onopen=()=>ws.send(JSON.stringify({header:{msg_id:runId,username:'ak',session:runId,msg_type:'execute_request',version:'5.3'},parent_header:{},metadata:{},content:{code:code,silent:false,store_history:false,user_expressions:{},allow_stdin:false,stop_on_error:true},channel:'shell'}));"
            "ws.onmessage=(ev)=>{const m=JSON.parse(ev.data);if(!m.parent_header||m.parent_header.msg_id!==runId)return;"
            "if(m.msg_type==='stream'&&m.content&&m.content.text)st.output.push(String(m.content.text));"
            "else if(m.msg_type==='error'&&m.content){st.error=(m.content.ename||'')+': '+(m.content.evalue||'');st.output.push((m.content.traceback||[]).join('\\n'));}"
            "else if(m.msg_type==='execute_reply'&&m.content){st.ok=m.content.status==='ok';if(st.ok)st.http_status=200;if(!st.ok&&!st.error)st.error=String(m.content.evalue||m.content.status);st.done=true;ws.close();}};"
            "ws.onerror=()=>{st.error='ws_error';st.ok=false;st.done=true;};ws.onclose=()=>{if(!st.done){st.error=st.error||'ws_closed';st.ok=false;st.done=true;}};return JSON.stringify({ok:true,http_status:200,run_id:runId});"
        ))
        if not start.get("ok") or not start.get("run_id"):
            return {"ok": False, "http_status": start.get("http_status"), "output": "", "error": str(start.get("error") or "execute_start_failed")}
        run_id, deadline = str(start["run_id"]), time.monotonic() + max(0.1, float(run_timeout_s))
        poll_res: dict[str, Any] = {"ok": False, "done": False, "http_status": None, "output": "", "error": "run_timeout"}
        while True:
            poll_res = client.eval_json(_js_iife(
                f"const m=win.__akBridgeRuns&&win.__akBridgeRuns[{json.dumps(run_id)}];if(!m)return JSON.stringify({{done:true,ok:false,http_status:null,output:'',error:'run_state_missing'}});"
                f"const out={{done:Boolean(m.done),ok:Boolean(m.ok),http_status:m.http_status??null,output:(m.output||[]).join(''),error:m.error||null}};if(m.done)delete win.__akBridgeRuns[{json.dumps(run_id)}];return JSON.stringify(out);"
            ))
            if poll_res.get("done") or poll_res.get("http_status") == 429 or poll_res.get("error"): break
            if time.monotonic() >= deadline:
                poll_res = {"ok": False, "done": True, "http_status": None, "output": str(poll_res.get("output") or ""), "error": "run_timeout"}
                break
            sleep_fn(poll_interval_s)
    finally:
        if session_id or kernel_id:
            kernel_cleaned = bool(_shutdown_kernel(client, base_url, session_id=session_id, kernel_id=kernel_id).get("ok"))
    output_txt, error_txt, http_status = str(poll_res.get("output") or ""), str(poll_res.get("error") or "").strip() or None, poll_res.get("http_status")
    ok = bool(poll_res.get("ok")) and error_txt is None and http_status != 429
    if not ok and http_status != 429 and _HTTP_429_RE.search(f"{output_txt}\n{error_txt or ''}"):
        http_status = 429
    if ok and not kernel_cleaned:
        ok, error_txt = False, "kernel_shutdown_failed"
    return {"ok": ok, "http_status": http_status, "output": output_txt, "error": None if ok else (error_txt or "remote_run_failed"), "kernel_cleaned": kernel_cleaned}

def main(argv: Sequence[str] | None = None, *, command_runner: CommandRunner | None = None, sleep_fn: Callable[[float], None] = time.sleep) -> int:
    parser = argparse.ArgumentParser(prog="jq-research-bridge")
    parser.add_argument("--op", required=True, choices=("list", "upload", "run", "download", "delete"))
    for flag, kw in (("--session", {}), ("--cdp", {}), ("--browser-bin", {}), ("--timeout", {"type": float, "default": 60.0}), ("--run-timeout", {"type": float, "default": 1800.0}), ("--poll-interval", {"type": float, "default": 2.0}), ("--local-file", {"type": Path}), ("--remote-name", {}), ("--remote-extractor", {}), ("--remote-config", {}), ("--notebook-name", {}), ("--dest", {"type": Path})):
        parser.add_argument(flag, **kw)
    args = parser.parse_args(argv)
    client = BrowserClient(session=args.session, cdp_port=args.cdp, browser_bin=args.browser_bin, timeout_s=args.timeout, command_runner=command_runner)
    try:
        if args.op == "list": res = op_list(client)
        elif args.op == "upload":
            if args.local_file is None or not args.remote_name: raise ValueError("upload requires --local-file and --remote-name")
            res = op_upload(client, args.local_file, args.remote_name)
        elif args.op == "download":
            if not args.remote_name or args.dest is None: raise ValueError("download requires --remote-name and --dest")
            res = op_download(client, args.remote_name, args.dest)
        elif args.op == "delete":
            if not args.remote_name: raise ValueError("delete requires --remote-name")
            res = op_delete(client, args.remote_name)
        else:
            if not args.remote_extractor or not args.remote_config: raise ValueError("run requires --remote-extractor and --remote-config")
            res = op_run(client, args.remote_extractor, args.remote_config, notebook_name=args.notebook_name, run_timeout_s=args.run_timeout, poll_interval_s=args.poll_interval, sleep_fn=sleep_fn)
    except _BRIDGE_ERRORS as exc:
        res = {"ok": False, "http_status": None, "error": str(exc)}
    print(json.dumps(res, ensure_ascii=False, separators=(",", ":")))
    return 0 if res.get("ok") else 1

if __name__ == "__main__":
    raise SystemExit(main())
