"""JoinQuant Research browser bridge CLI implementing the SubprocessJqTransport --op protocol."""
from __future__ import annotations

import argparse, base64, binascii, json, os, re, subprocess, time
from collections.abc import Callable, Sequence
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import parse_qs, quote, unquote, urlparse

DEFAULT_SESSION, DEFAULT_BROWSER_BIN, DEFAULT_ROLLING_NOTEBOOK = "tmpalign", "agent-browser", "jq_gapfill_runner.ipynb"
DEFAULT_RUN_TIMEOUT_S, UPLOAD_CHUNK_CHARS, DOWNLOAD_CHUNK_CHARS = 540.0, 1536, 65536  # 540s leaves 60s headroom under 600s transport.
_FORBIDDEN_SUBCOMMANDS = frozenset({"open", "goto", "close", "navigate"})
_HTTP_429_RE = re.compile(r"(?:http(?:[_\s]?status)?[:=\s]+429|\b429\b.*too many requests|too many requests.*\b429\b)", re.IGNORECASE)
_BRIDGE_ERRORS = (OSError, subprocess.SubprocessError, ValueError, TypeError, KeyError, json.JSONDecodeError, binascii.Error)
CommandRunner = Callable[..., subprocess.CompletedProcess[str]]
_JS_PRE = (
    "const iframe=document.querySelector('#research');"
    "const doc=(iframe&&iframe.contentDocument)?iframe.contentDocument:document;"
    "const win=(iframe&&iframe.contentWindow)?iframe.contentWindow:window;"
    "const xsrf=((doc.cookie||'').match(/_xsrf=([^;]+)/)||[])[1]||'';"
    "const req=(m,u,b)=>{let url=u;"
    "if(m==='GET'){const seq=(win.__akReqSeq=(win.__akReqSeq||0)+1);"
    "url+=(u.indexOf('?')>=0?'&':'?')+'_='+Date.now()+'_'+seq+'_'+Math.random().toString(36).slice(2,10);}"
    "const x=new win.XMLHttpRequest();x.open(m,url,false);"
    "if(m==='GET'){x.setRequestHeader('Cache-Control','no-cache');x.setRequestHeader('Pragma','no-cache');}"
    "if(b!==undefined)x.setRequestHeader('Content-Type','application/json');"
    "if(xsrf&&m!=='GET')x.setRequestHeader('X-XSRFToken',xsrf);x.send(b);return x;};"
)

class _RunAbort(Exception):
    def __init__(self, payload: dict[str, Any]) -> None:
        super().__init__(str(payload.get("error") or "run_aborted"))
        self.payload = payload

def _js_iife(body: str) -> str:
    return f"(()=>{{try{{{_JS_PRE}{body}}}catch(e){{return JSON.stringify({{ok:false,http_status:null,error:String(e)}});}}}})()"

def _validate_remote_name(name: str) -> str:
    cleaned = name.strip()
    if not cleaned or cleaned.startswith("/") or "\\" in cleaned or ".." in cleaned or any(c in cleaned for c in ("\x00", "?", "#", "\n", "\r")):
        raise ValueError(f"Invalid remote_name: {name!r}")
    return cleaned

def _strip_result(raw: str) -> str:
    text = (raw or "").strip()
    for prefix in ("result: ", "result:"):
        if text.startswith(prefix):
            text = text[len(prefix) :].strip()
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
        item = queue.pop()
        if not item or item in seen:
            continue
        seen.add(item)
        if (decoded := unquote(item)) != item:
            queue.append(decoded)
        parsed = urlparse(item)
        found.update(s.lower() for s in PurePosixPath(unquote(parsed.path)).parts if s.lower().endswith(".ipynb"))
        for values in parse_qs(parsed.query).values():
            queue.extend(values)
    return found

def build_runner_notebook(remote_extractor: str, remote_config: str) -> dict[str, Any]:
    """Build a single-cell nbformat-4 notebook executing ``remote_extractor`` while accepting ``SystemExit(0)``."""
    ext, cfg = _validate_remote_name(remote_extractor), _validate_remote_name(remote_config)
    code = (
        f"import os, runpy, sys\nos.environ['JQ_EXTRACTOR_CONFIG']={cfg!r}\nsys.argv=[{ext!r},'--config',{cfg!r}]\n"
        f"try:\n    runpy.run_path({ext!r},run_name='__main__')\nexcept SystemExit as _e:\n    if _e.code not in (None, 0):\n        raise\n"
    )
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
        return self._run(cmd, capture_output=True, text=True, timeout=self.timeout_s if timeout_s is None else float(timeout_s), check=False)
    def get_url(self, *, timeout_s: float | None = None) -> tuple[bool, str]:
        proc = self.run("get", "url", timeout_s=timeout_s)
        return (True, _strip_result(proc.stdout or "")) if proc.returncode == 0 else (False, (proc.stderr or proc.stdout or f"rc={proc.returncode}").strip())
    def eval_json(self, js_code: str, *, timeout_s: float | None = None) -> dict[str, Any]:
        proc = self.run("eval", js_code, timeout_s=timeout_s)
        return _parse_eval_json(proc.stdout or "") if proc.returncode == 0 else {"ok": False, "http_status": None, "error": f"eval_failed:rc={proc.returncode}:{(proc.stderr or proc.stdout).strip()}"}

def _resolve_base_url(client: BrowserClient, *, timeout_s: float | None = None) -> tuple[str | None, dict[str, Any]]:
    res = client.eval_json(_js_iife(
        "const b=(doc.body&&doc.body.getAttribute('data-base-url'))||(document.body&&document.body.getAttribute('data-base-url'))||'';"
        "const iu=(iframe&&iframe.contentWindow&&iframe.contentWindow.location)?iframe.contentWindow.location.href:'';"
        "return JSON.stringify({ok:Boolean(b),base_url:b,page_url:window.location.href||'',iframe_url:iu,http_status:b?200:null,error:b?null:'missing_jupyter_base_url'});"
    ), timeout_s=timeout_s)
    base = str(res.get("base_url") or "").strip()
    return ((base if base.endswith("/") else f"{base}/"), res) if (res.get("ok") and base) else (None, {"ok": False, "http_status": res.get("http_status"), "error": str(res.get("error") or "missing_jupyter_base_url")})

def _upload_payload(client: BrowserClient, base_url: str, remote_name: str, body_text: str, *, content_type: str, fmt: str, timeout_fn: Callable[[], float] | None = None) -> dict[str, Any]:
    next_t = timeout_fn or (lambda: client.timeout_s)
    api_url = f"{base_url}api/contents/{quote(remote_name, safe='/')}"
    prep = client.eval_json(_js_iife("win.__akBridgeParts=[];return JSON.stringify({ok:true});"), timeout_s=next_t())
    if not prep.get("ok"):
        return {"ok": False, "http_status": prep.get("http_status"), "error": str(prep.get("error") or "upload_init_failed")}
    try:
        for offset in range(0, len(body_text), UPLOAD_CHUNK_CHARS):
            chunk = json.dumps(body_text[offset : offset + UPLOAD_CHUNK_CHARS], ensure_ascii=True)
            step = client.eval_json(_js_iife(f"if(!Array.isArray(win.__akBridgeParts))return JSON.stringify({{ok:false,error:'upload_buffer_missing'}});win.__akBridgeParts.push({chunk});return JSON.stringify({{ok:true}});"), timeout_s=next_t())
            if not step.get("ok"):
                return {"ok": False, "http_status": step.get("http_status"), "error": str(step.get("error") or "upload_chunk_failed")}
        body_expr = "JSON.parse(raw)" if fmt == "json" else "raw"
        return client.eval_json(_js_iife(
            f"const raw=(win.__akBridgeParts||[]).join('');const x=req('PUT',{json.dumps(api_url)},JSON.stringify({{type:{json.dumps(content_type)},format:{json.dumps(fmt)},content:{body_expr}}}));"
            "const ok=x.status===200||x.status===201;return JSON.stringify({ok:ok,http_status:x.status,error:ok?null:(x.responseText||'').slice(0,400)});"
        ), timeout_s=next_t())
    finally:
        try:
            client.eval_json(_js_iife("delete win.__akBridgeParts;return JSON.stringify({ok:true});"), timeout_s=min(5.0, client.timeout_s))
        except _BRIDGE_ERRORS:
            pass

def _delete_content(client: BrowserClient, base_url: str, target: str, *, allow_404: bool = False, timeout_s: float | None = None) -> dict[str, Any]:
    api_url = f"{base_url}api/contents/{quote(target, safe='/')}"
    ok_cond = "x.status===200||x.status===204||x.status===404" if allow_404 else "x.status===200||x.status===204"
    return client.eval_json(_js_iife(f"const x=req('DELETE',{json.dumps(api_url)});const ok={ok_cond};return JSON.stringify({{ok:ok,http_status:x.status,error:ok?null:(x.responseText||'').slice(0,400)}});"), timeout_s=timeout_s)
def _check_content_absent(client: BrowserClient, base_url: str, target: str, *, timeout_s: float | None = None) -> dict[str, Any]:
    api_url = f"{base_url}api/contents/{quote(target, safe='/')}?content=0"
    return client.eval_json(_js_iife(
        f"const x=req('GET',{json.dumps(api_url)});"
        "if(x.status===404)return JSON.stringify({ok:true,http_status:404,exists:false,error:null});"
        "if(x.status===200)return JSON.stringify({ok:false,http_status:200,exists:true,error:'notebook_already_exists'});"
        "return JSON.stringify({ok:false,http_status:x.status,exists:null,error:(x.responseText||'').slice(0,400)||('notebook_check_failed:'+x.status)});"
    ), timeout_s=timeout_s)
def _snapshot_runtime(client: BrowserClient, base_url: str, *, timeout_s: float | None = None) -> dict[str, Any]:
    return client.eval_json(_js_iife(
        f"const base={json.dumps(base_url)};const kr=req('GET',base+'api/kernels'),sr=req('GET',base+'api/sessions');"
        "if(kr.status!==200)return JSON.stringify({ok:false,http_status:kr.status,error:'kernel_snapshot_failed:'+kr.status});"
        "if(sr.status!==200)return JSON.stringify({ok:false,http_status:sr.status,error:'session_snapshot_failed:'+sr.status});"
        "const ks=JSON.parse(kr.responseText),ss=JSON.parse(sr.responseText);"
        "if(!Array.isArray(ks)||!Array.isArray(ss))return JSON.stringify({ok:false,http_status:200,error:'invalid_runtime_snapshot'});"
        "return JSON.stringify({ok:true,http_status:200,kernels:ks.map(k=>String(k&&k.id||'')).filter(Boolean),"
        "sessions:ss.map(s=>String(s&&s.id||'')).filter(Boolean),session_paths:ss.map(s=>String((s&&(s.path||(s.notebook&&s.notebook.path)))||'')).filter(Boolean)});"
    ), timeout_s=timeout_s)
def _shutdown_kernel(client: BrowserClient, base_url: str, *, session_id: str | None, kernel_id: str | None, timeout_s: float | None = None) -> dict[str, Any]:
    return client.eval_json(_js_iife(
        f"const sid={json.dumps(session_id)},kid={json.dumps(kernel_id)},base={json.dumps(base_url)};let delOk=true,st=204;"
        "if(sid){const r=req('DELETE',base+'api/sessions/'+encodeURIComponent(sid));st=r.status;delOk=delOk&&(st===200||st===204||st===404);}"
        "if(kid){const r=req('DELETE',base+'api/kernels/'+encodeURIComponent(kid));if(st===204||st===404)st=r.status;delOk=delOk&&(r.status===200||r.status===204||r.status===404);}"
        "const gr=req('GET',base+'api/kernels');if(gr.status!==200)return JSON.stringify({ok:false,http_status:gr.status,error:'kernel_inventory_failed:'+gr.status});"
        "const rem=JSON.parse(gr.responseText);if(!Array.isArray(rem))return JSON.stringify({ok:false,http_status:gr.status,error:'invalid_kernel_inventory'});"
        "const alive=Boolean(kid&&rem.some(k=>k&&k.id===kid));let sAlive=false;"
        "if(sid){const sr=req('GET',base+'api/sessions');if(sr.status!==200)return JSON.stringify({ok:false,http_status:sr.status,error:'session_inventory_failed:'+sr.status});"
        "const srem=JSON.parse(sr.responseText);if(!Array.isArray(srem))return JSON.stringify({ok:false,http_status:sr.status,error:'invalid_session_inventory'});sAlive=srem.some(s=>s&&s.id===sid);}"
        "const ok=delOk&&!alive&&!sAlive;return JSON.stringify({ok:ok,http_status:st,remaining_kernels:rem.length,error:ok?null:(alive||sAlive?'kernel_still_alive':'kernel_delete_failed:'+st)});"
    ), timeout_s=timeout_s)
def op_list(client: BrowserClient) -> dict[str, Any]:
    base_url, ctx = _resolve_base_url(client)
    if base_url is None:
        return ctx
    res = client.eval_json(_js_iife(
        f"const x=req('GET',{json.dumps(base_url + 'api/contents?content=1')});"
        "if(x.status!==200)return JSON.stringify({ok:false,http_status:x.status,error:(x.responseText||'').slice(0,400)});"
        "const items=(JSON.parse(x.responseText||'{}').content)||[];return JSON.stringify({ok:true,http_status:x.status,files:Array.isArray(items)?items.map(i=>String(i.name||'')).filter(Boolean):[]});"
    ))
    if res.get("ok") and isinstance(res.get("files"), list):
        return {"ok": True, "http_status": res.get("http_status", 200), "files": [str(f) for f in res["files"]]}
    return {"ok": False, "http_status": res.get("http_status"), "error": str(res.get("error") or "list_failed")}
def op_upload(client: BrowserClient, local_file: Path, remote_name: str) -> dict[str, Any]:
    target = _validate_remote_name(remote_name)
    if not local_file.is_file():
        return {"ok": False, "http_status": None, "error": f"local_file_missing:{local_file}"}
    base_url, ctx = _resolve_base_url(client)
    if base_url is None:
        return ctx
    res = _upload_payload(client, base_url, target, base64.b64encode(local_file.read_bytes()).decode("ascii"), content_type="file", fmt="base64")
    return {"ok": bool(res.get("ok")), "http_status": res.get("http_status"), "remote_name": target, **({} if res.get("ok") else {"error": str(res.get("error") or "upload_failed")})}

def op_download(client: BrowserClient, remote_name: str, dest: Path) -> dict[str, Any]:
    target = _validate_remote_name(remote_name)
    base_url, ctx = _resolve_base_url(client)
    if base_url is None:
        return ctx
    api_url = f"{base_url}api/contents/{quote(target, safe='/')}?content=1&type=file"
    meta = client.eval_json(_js_iife(
        f"const x=req('GET',{json.dumps(api_url)});if(x.status!==200)return JSON.stringify({{ok:false,http_status:x.status,error:(x.responseText||'').slice(0,400)}});"
        "const d=JSON.parse(x.responseText||'{}'),c=String(d.content||'');win.__akBridgeDownload={content:c,format:String(d.format||'text')};"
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
    payload = base64.b64decode(joined.replace("\r", "").replace("\n", ""), validate=True) if meta.get("format") == "base64" else joined.encode("utf-8")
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
    if base_url is None:
        return ctx
    if any(target_base in extract_open_notebooks(str(ctx.get(k) or "")) for k in ("page_url", "iframe_url")):
        return {"ok": False, "http_status": None, "error": "refuse_delete_open_notebook", "remote_name": target}
    res = _delete_content(client, base_url, target, allow_404=False)
    return {"ok": bool(res.get("ok")), "http_status": res.get("http_status"), "remote_name": target, **({} if res.get("ok") else {"error": str(res.get("error") or "delete_failed")})}

def op_run(client: BrowserClient, remote_extractor: str, remote_config: str, *, notebook_name: str | None = None, run_timeout_s: float = DEFAULT_RUN_TIMEOUT_S, poll_interval_s: float = 2.0, sleep_fn: Callable[[float], None] = time.sleep) -> dict[str, Any]:
    budget_s = max(0.1, float(run_timeout_s))
    entry_deadline = time.monotonic() + budget_s
    exec_deadline = entry_deadline - min(30.0, budget_s * 0.2)

    def _err(msg: str, st: int | None = None, output: str = "") -> dict[str, Any]:
        return {"ok": False, "http_status": st, "output": output, "error": msg}
    def _budget() -> float:
        rem = exec_deadline - time.monotonic()
        if rem <= 0.0:
            raise _RunAbort(_err("run_timeout"))
        return min(client.timeout_s, rem)
    def _must(res: dict[str, Any], default_err: str) -> dict[str, Any]:
        if not res.get("ok"):
            raise _RunAbort(_err(str(res.get("error") or default_err), res.get("http_status")))
        return res
    nb_name, nb_doc = (_validate_remote_name(notebook_name) if notebook_name else None), build_runner_notebook(remote_extractor, remote_config)
    base_url: str | None = None
    owned_session_id = owned_kernel_id = None
    uploaded_nb = False
    kernel_cleaned = notebook_cleaned = None
    cleanup_errors: list[str] = []
    last_output: str = ""
    observed_429: bool = False

    try:
        url_ok, current_url = client.get_url(timeout_s=_budget())
        if not url_ok:
            raise _RunAbort(_err(f"cannot_verify_research_tab:{current_url}"))
        base_url, ctx = _resolve_base_url(client, timeout_s=_budget())
        if base_url is None:
            raise _RunAbort(_err(str(ctx.get("error") or "missing_jupyter_base_url"), ctx.get("http_status")))
        open_nbs = extract_open_notebooks(current_url) | extract_open_notebooks(str(ctx.get("page_url") or "")) | extract_open_notebooks(str(ctx.get("iframe_url") or ""))
        if nb_name and PurePosixPath(nb_name).name.lower() in open_nbs:
            raise _RunAbort(_err("refuse_overwrite_open_notebook"))
        snap = _must(_snapshot_runtime(client, base_url, timeout_s=_budget()), "runtime_snapshot_failed")
        pre_kernels, pre_sessions = set(snap.get("kernels") or ()), set(snap.get("sessions") or ())
        if nb_name and PurePosixPath(nb_name).name.lower() in {PurePosixPath(p).name.lower() for p in (snap.get("session_paths") or ()) if p}:
            raise _RunAbort(_err("notebook_session_already_active"))
        if nb_name:
            _must(_check_content_absent(client, base_url, nb_name, timeout_s=_budget()), "notebook_already_exists")
            _must(_upload_payload(client, base_url, nb_name, json.dumps(nb_doc, ensure_ascii=True, separators=(",", ":")), content_type="notebook", fmt="json", timeout_fn=_budget), "notebook_upload_failed")
            uploaded_nb = True
        endpoint = f"{base_url}{'api/sessions' if nb_name else 'api/kernels'}"
        body = {"path": nb_name, "name": nb_name, "type": "notebook", "kernel": {"name": "python3"}} if nb_name else {"name": "python3"}
        spawn = client.eval_json(_js_iife(
            f"const x=req('POST',{json.dumps(endpoint)},{json.dumps(json.dumps(body))});const ok=x.status===200||x.status===201,d=ok?JSON.parse(x.responseText||'{{}}'):{{}};"
            f"return JSON.stringify({{ok:ok,http_status:x.status,session_id:{'d.id||null' if nb_name else 'null'},kernel_id:{'(d.kernel&&d.kernel.id)||null' if nb_name else 'd.id||null'},error:ok?null:(x.responseText||'').slice(0,400)}});"
        ), timeout_s=_budget())
        sid, kid = (str(spawn["session_id"]) if spawn.get("session_id") else None), (str(spawn["kernel_id"]) if spawn.get("kernel_id") else None)
        if sid and sid not in pre_sessions:
            owned_session_id = sid
        if kid and kid not in pre_kernels:
            owned_kernel_id = kid
        if not spawn.get("ok") or not kid:
            raise _RunAbort(_err(str(spawn.get("error") or ("session_start_failed" if nb_name else "kernel_start_failed")), spawn.get("http_status")))
        if owned_kernel_id is None or (sid and owned_session_id is None):
            raise _RunAbort(_err("reused_existing_session" if nb_name else "reused_existing_kernel", spawn.get("http_status")))
        if uploaded_nb and nb_name:
            _must(_delete_content(client, base_url, nb_name, allow_404=True, timeout_s=_budget()), "ephemeral_notebook_delete_failed")
            uploaded_nb, notebook_cleaned = False, True
        start = _must(client.eval_json(_js_iife(
            f"const kid={json.dumps(owned_kernel_id)},code={json.dumps(str(nb_doc['cells'][0]['source']))},base={json.dumps(base_url)},runId='ak_'+Date.now()+'_'+Math.random().toString(16).slice(2);"
            "const proto=win.location.protocol==='https:'?'wss:':'ws:';const ws=new win.WebSocket(proto+'//'+win.location.host+base+'api/kernels/'+encodeURIComponent(kid)+'/channels?session_id='+encodeURIComponent(runId));"
            "const st={done:false,reply_done:false,iopub_idle:false,ok:false,http_status:null,output:[],error:null};win.__akBridgeRuns=win.__akBridgeRuns||{};win.__akBridgeRuns[runId]=st;"
            "const finish=()=>{if(!st.done){st.done=true;try{ws.close();}catch(_){}}};"
            "ws.onopen=()=>ws.send(JSON.stringify({header:{msg_id:runId,username:'ak',session:runId,msg_type:'execute_request',version:'5.3'},parent_header:{},metadata:{},content:{code:code,silent:false,store_history:false,user_expressions:{},allow_stdin:false,stop_on_error:true},channel:'shell'}));"
            "ws.onmessage=(ev)=>{const m=JSON.parse(ev.data);if(!m.parent_header||m.parent_header.msg_id!==runId)return;"
            "if(m.msg_type==='stream'&&m.content&&m.content.text)st.output.push(String(m.content.text));"
            "else if(m.msg_type==='error'&&m.content){st.error=(m.content.ename||'')+': '+(m.content.evalue||'');st.output.push((m.content.traceback||[]).join('\\n'));}"
            "else if(m.msg_type==='status'&&m.content&&m.content.execution_state==='idle'){st.iopub_idle=true;if(st.reply_done)finish();}"
            "else if(m.msg_type==='execute_reply'&&m.content){st.ok=m.content.status==='ok';if(st.ok)st.http_status=200;if(!st.ok&&!st.error)st.error=String(m.content.evalue||m.content.status);st.reply_done=true;if(st.iopub_idle)finish();else setTimeout(finish,2000);}};"
            "ws.onerror=()=>{st.error='ws_error';st.ok=false;finish();};ws.onclose=()=>{if(!st.done){if(!st.reply_done){st.error=st.error||'ws_closed';st.ok=false;}st.done=true;}};return JSON.stringify({ok:true,http_status:200,run_id:runId});"
        ), timeout_s=_budget()), "execute_start_failed")
        if not start.get("run_id"):
            raise _RunAbort(_err("execute_start_failed", start.get("http_status")))
        run_id, primary = str(start["run_id"]), _err("run_timeout")
        while True:
            poll_res = client.eval_json(_js_iife(
                f"const m=win.__akBridgeRuns&&win.__akBridgeRuns[{json.dumps(run_id)}];if(!m)return JSON.stringify({{done:true,ok:false,http_status:null,output:'',error:'run_state_missing'}});"
                f"const out={{done:Boolean(m.done),ok:Boolean(m.ok),http_status:m.http_status??null,output:(m.output||[]).join(''),error:m.error||null}};if(m.done)delete win.__akBridgeRuns[{json.dumps(run_id)}];return JSON.stringify(out);"
            ), timeout_s=_budget())
            if poll_res.get("output"):
                last_output = str(poll_res["output"])
            if poll_res.get("http_status") == 429 or _HTTP_429_RE.search(f"{last_output}\n{poll_res.get('error') or ''}"):
                observed_429 = True
            primary = poll_res
            if poll_res.get("done") or "done" not in poll_res or poll_res.get("http_status") == 429:
                break
            sleep_s = min(float(poll_interval_s), max(0.0, exec_deadline - time.monotonic()))
            if sleep_s <= 0.0:
                primary = _err("run_timeout", output=last_output)
                break
            sleep_fn(sleep_s)
    except _RunAbort as aborted:
        primary = {**aborted.payload, "output": aborted.payload.get("output") or last_output}
    except _BRIDGE_ERRORS as exc:
        primary = _err(str(exc), output=last_output)
    finally:
        def _run_cleanup(fn: Callable[[float], dict[str, Any]], label: str) -> bool:
            try:
                out = fn(max(1.0, min(client.timeout_s, entry_deadline - time.monotonic())))
                if not out.get("ok"):
                    cleanup_errors.append(str(out.get("error") or f"{label}_failed"))
                return bool(out.get("ok"))
            except _BRIDGE_ERRORS as exc:
                cleanup_errors.append(f"{label}_exc:{exc}")
                return False

        if base_url is not None and (owned_session_id or owned_kernel_id):
            kernel_cleaned = _run_cleanup(lambda t: _shutdown_kernel(client, base_url, session_id=owned_session_id, kernel_id=owned_kernel_id, timeout_s=t), "kernel_shutdown")
        if base_url is not None and uploaded_nb and nb_name:
            notebook_cleaned = _run_cleanup(lambda t: _delete_content(client, base_url, nb_name, allow_404=True, timeout_s=t), "notebook_cleanup")

    output_txt, error_txt, http_status = str(primary.get("output") or last_output), str(primary.get("error") or "").strip() or None, primary.get("http_status")
    ok = bool(primary.get("ok")) and error_txt is None and http_status != 429 and not observed_429
    if observed_429 or http_status == 429 or _HTTP_429_RE.search(f"{output_txt}\n{error_txt or ''}"):
        http_status, ok, error_txt = 429, False, (error_txt or "http_429_rate_limited")
    cleanup_ok = not cleanup_errors and kernel_cleaned is not False and notebook_cleaned is not False
    if ok and not cleanup_ok:
        ok, error_txt = False, (cleanup_errors[0] if cleanup_errors else "kernel_cleanup_failed")
    res: dict[str, Any] = {"ok": ok, "http_status": http_status, "output": output_txt, "error": None if ok else (error_txt or "remote_run_failed"), "cleanup_ok": cleanup_ok}
    for key, val in (("kernel_cleaned", kernel_cleaned), ("notebook_cleaned", notebook_cleaned), ("cleanup_error", "; ".join(cleanup_errors) or None)):
        if val is not None:
            res[key] = val
    return res

def main(argv: Sequence[str] | None = None, *, command_runner: CommandRunner | None = None, sleep_fn: Callable[[float], None] = time.sleep) -> int:
    parser = argparse.ArgumentParser(prog="jq-research-bridge")
    parser.add_argument("--op", required=True, choices=("list", "upload", "run", "download", "delete"))
    for flag, kw in (("--session", {}), ("--cdp", {}), ("--browser-bin", {}), ("--timeout", {"type": float, "default": 60.0}), ("--run-timeout", {"type": float, "default": DEFAULT_RUN_TIMEOUT_S}), ("--poll-interval", {"type": float, "default": 2.0}), ("--local-file", {"type": Path}), ("--remote-name", {}), ("--remote-extractor", {}), ("--remote-config", {}), ("--notebook-name", {}), ("--dest", {"type": Path})):
        parser.add_argument(flag, **kw)
    args = parser.parse_args(argv)
    client = BrowserClient(session=args.session, cdp_port=args.cdp, browser_bin=args.browser_bin, timeout_s=args.timeout, command_runner=command_runner)
    def _req(val: Any, msg: str) -> Any:
        if val is None or val == "":
            raise ValueError(msg)
        return val
    try:
        if args.op == "list":
            res = op_list(client)
        elif args.op == "upload":
            res = op_upload(client, _req(args.local_file, "upload requires --local-file"), _req(args.remote_name, "upload requires --remote-name"))
        elif args.op == "download":
            res = op_download(client, _req(args.remote_name, "download requires --remote-name"), _req(args.dest, "download requires --dest"))
        elif args.op == "delete":
            res = op_delete(client, _req(args.remote_name, "delete requires --remote-name"))
        else:
            res = op_run(client, _req(args.remote_extractor, "run requires --remote-extractor"), _req(args.remote_config, "run requires --remote-config"), notebook_name=args.notebook_name, run_timeout_s=args.run_timeout, poll_interval_s=args.poll_interval, sleep_fn=sleep_fn)
    except _BRIDGE_ERRORS as exc:
        res = {"ok": False, "http_status": None, "error": str(exc)}
    print(json.dumps(res, ensure_ascii=False, separators=(",", ":")))
    return 0 if res.get("ok") else 1

if __name__ == "__main__":
    raise SystemExit(main())
