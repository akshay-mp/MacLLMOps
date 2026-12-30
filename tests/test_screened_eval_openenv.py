"""Pinned OpenEnv ASGI contract and real Pi wire-routing regression.

Run with OpenEnv 0.7.0 installed and loopback sockets permitted. No Modal calls.
"""
import importlib.metadata
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import shutil
import socket
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request

try:
    from fastapi.testclient import TestClient
    from openenv.core.harness.capture.server import create_app
    import uvicorn
    HAS_OPENENV = importlib.metadata.version('openenv') == '0.7.0'
except ImportError:
    HAS_OPENENV = False

from pi_modal.screened_eval import development_session_payload, validate_development_registration
from pi_modal.rpc import PiRpcClient


class _LocalEngine(BaseHTTPRequestHandler):
    def log_message(self, *_args):
        pass

    def do_GET(self):
        self._reply({'data':[{'id':'pi-dev-start-frozen'},{'id':'pi-dev-candidate-frozen'}]})

    def _reply(self, payload):
        encoded=json.dumps(payload).encode()
        self.send_response(200); self.send_header('Content-Type','application/json')
        self.send_header('Content-Length',str(len(encoded))); self.end_headers(); self.wfile.write(encoded)

    def do_POST(self):
        body=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        self.server.requests.append(body)
        model=body['model']
        content='START_READY' if model=='pi-dev-start-frozen' else 'CANDIDATE_READY'
        temperature=float(body.get('temperature',1)) or 1
        entry={'token':'token_id:42','logprob':-.2,'bytes':None,'top_logprobs':[
            {'token':'token_id:42','logprob':-.2}, {'token':'token_id:43','logprob':-.2-1/temperature}]}
        self._reply({'id':'local-fixture','object':'chat.completion','created':1,'model':model,
            'prompt_token_ids':[1,2,3], 'choices':[{'index':0,
            'message':{'role':'assistant','content':content},'finish_reason':'stop',
            'token_ids':[42],'logprobs':{'content':[entry]}}],
            'usage':{'prompt_tokens':3,'completion_tokens':1,'total_tokens':4}})


@unittest.skipUnless(HAS_OPENENV,'requires the pinned OpenEnv 0.7.0 CPU test environment')
class PinnedOpenEnvContractTests(unittest.TestCase):
    def test_old_sampling_rejection_and_boolean_metadata_acceptance(self):
        app=create_app(require_registered=True,capture_level='tokens',admin_key='local-admin',max_output_tokens=4096)
        with TestClient(app) as client:
            payload=development_session_payload('pi_'+'a'*40,'pi-dev-candidate-frozen','dev-one')
            old=client.post('/sessions',json={**payload,'llm_url':'','sampling':{'temperature':.8,'max_tokens':4096}},
                headers={'Authorization':'Bearer local-admin'})
            self.assertEqual(old.status_code,400)
            self.assertIn('unsupported training sampling fields: max_tokens',old.json()['error']['message'])
            accepted=client.post('/sessions',json={**payload,'llm_url':''},headers={'Authorization':'Bearer local-admin'})
            self.assertEqual(accepted.status_code,200)
            session=app.state.registry.get(payload['session_id'])
            self.assertIs(session.metadata['development_only'],True)

    def test_real_pi_pins_released_and_early_aliases_through_asgi(self):
        if not shutil.which('pi'):
            self.skipTest('Pi CLI unavailable')
        try:
            engine=ThreadingHTTPServer(('127.0.0.1',0),_LocalEngine)
            sock=socket.socket(); sock.bind(('127.0.0.1',0))
        except PermissionError:
            self.skipTest('loopback sockets require the approved local test invocation')
        engine.requests=[]; engine.daemon_threads=True
        engine_thread=threading.Thread(target=engine.serve_forever,daemon=True); engine_thread.start()
        app=create_app(require_registered=True,capture_level='tokens',admin_key='local-admin',max_output_tokens=4096,max_model_calls=48)
        server=uvicorn.Server(uvicorn.Config(app,log_level='error',lifespan='off'))
        thread=threading.Thread(target=lambda:server.run(sockets=[sock]),daemon=True); thread.start()
        base=f'http://127.0.0.1:{sock.getsockname()[1]}'
        try:
            for _ in range(100):
                if server.started: break
                time.sleep(.02)
            self.assertTrue(server.started)
            with tempfile.TemporaryDirectory() as temporary:
                root=Path(temporary)
                for index,alias in enumerate(('pi-dev-start-frozen','pi-dev-candidate-frozen')):
                    session='pi_'+str(index)*40
                    payload=development_session_payload(session,alias,'dev-one')
                    payload['llm_url']=f'http://127.0.0.1:{engine.server_port}/v1'
                    request=urllib.request.Request(base+'/sessions',data=json.dumps(payload).encode(),
                        headers={'Authorization':'Bearer local-admin','Content-Type':'application/json'})
                    with urllib.request.urlopen(request,timeout=10) as response:
                        registered=json.load(response)
                    validate_development_registration(registered,session,alias)
                    workspace=root/f'workspace-{index}'; workspace.mkdir()
                    client=PiRpcClient(workspace=workspace,model=alias,base_url=base+'/v1',
                        api_key=session,agent_dir=root/f'agent-{index}',timeout_seconds=25)
                    try:
                        result=client.prompt_and_wait('Reply with the fixture readiness message. Do not use tools.')
                        messages=client.command('get_messages')
                    finally:
                        client.close()
                    self.assertTrue(result['settled'])
                    text=json.dumps(messages)
                    self.assertIn('START_READY' if index==0 else 'CANDIDATE_READY',text)
                    self.assertIn(alias,text)
                    config=json.loads((root/f'agent-{index}/models.json').read_text())
                    self.assertEqual(config['providers']['pi_modal']['models'][0]['id'],alias)
                    pi_requests=[row for row in engine.requests if row.get('messages') and
                        'fixture readiness' in json.dumps(row['messages'])]
                    self.assertEqual(pi_requests[-1]['model'],alias)
                    self.assertEqual(pi_requests[-1]['temperature'],.8)
                    self.assertLessEqual(pi_requests[-1]['max_tokens'],4096)
                    delete=urllib.request.Request(base+'/sessions/'+session,method='DELETE',headers={'Authorization':'Bearer local-admin'})
                    with urllib.request.urlopen(delete,timeout=5) as response:
                        self.assertTrue(json.load(response)['deleted'])
        finally:
            server.should_exit=True; thread.join(5); sock.close()
            engine.shutdown(); engine.server_close(); engine_thread.join(3)


if __name__=='__main__':
    unittest.main()
