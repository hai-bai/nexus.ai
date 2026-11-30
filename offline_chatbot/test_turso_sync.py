"""Data-integrity regression tests using a synthetic SQLite-backed Hrana server."""
import concurrent.futures
import http.client
import http.server
import json
import os
import sqlite3
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from offline_chatbot.app import create_server
from offline_chatbot.storage import OfflineStore
from offline_chatbot.turso_sync import (
    TursoSyncConflict, TursoSyncError, _turso_pipeline, prepare_turso_sync,
    turso_load_snapshot_version, turso_save_snapshot,
)


class HranaFixture:
    def __init__(self):
        self.db = sqlite3.connect(':memory:', check_same_thread=False)
        self.lock = threading.Lock()
        outer = self
        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                data = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                results = []
                with outer.lock:
                    for req in data['requests']:
                        if req['type'] == 'close':
                            results.append({'type': 'ok', 'response': {'type': 'close'}})
                            continue
                        stmt = req['stmt']
                        try:
                            cursor = outer.db.execute(stmt['sql'], [v.get('value') for v in stmt.get('args', [])])
                            rows = [[{'type': 'text', 'value': str(value)} for value in row]
                                    for row in cursor.fetchall()]
                            outer.db.commit()
                            results.append({'type': 'ok', 'response': {'result': {'rows': rows}}})
                        except sqlite3.Error:
                            outer.db.rollback()
                            results.append({'type': 'error', 'error': {'message': 'synthetic SQL error'}})
                body = json.dumps({'results': results}).encode()
                self.send_response(200)
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            def log_message(self, *args):
                pass
        self.server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.env = patch.dict(os.environ, {'TURSO_DATABASE_URL': f'https://127.0.0.1:{self.server.server_port}',
                                          'TURSO_AUTH_TOKEN': 'synthetic-token'})
        self.env.start()
        # Exercise the pipeline against the local SQL fixture without requiring a CA.
        self.transport = patch('offline_chatbot.turso_sync.HTTPSConnection', http.client.HTTPConnection)
        self.transport.start()

    def close(self):
        self.transport.stop()
        self.env.stop()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
        self.db.close()


class TursoSyncTests(unittest.TestCase):
    def setUp(self):
        self.fixture = HranaFixture()
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.fixture.close()
        self.tmp.cleanup()

    def store(self, name):
        return OfflineStore(Path(self.tmp.name) / name)

    def test_two_writers_cannot_overwrite_a_newer_version(self):
        base = turso_save_snapshot('owner', {'value': 'base'}, 'time-0', expected_version=None)
        barrier = threading.Barrier(2)
        def writer(value):
            barrier.wait(timeout=5)
            try:
                return turso_save_snapshot('owner', {'value': value}, 'time-1', expected_version=base)
            except TursoSyncConflict:
                return None
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(writer, ['first', 'second']))
        self.assertEqual(sum(v is not None for v in results), 1)
        payload, version = turso_load_snapshot_version('owner')
        self.assertIn(payload['value'], {'first', 'second'})
        self.assertIn(version, results)
        with self.assertRaises(TursoSyncConflict):
            turso_save_snapshot('owner', {'value': 'stale'}, 'time-2', expected_version=base)
        self.assertEqual(turso_load_snapshot_version('owner'), (payload, version))

    def test_legacy_snapshot_migrates_and_unversioned_updates_are_rejected(self):
        with self.fixture.lock:
            self.fixture.db.execute('CREATE TABLE nexus_vault_snapshots (workspace_id TEXT PRIMARY KEY, payload_json TEXT NOT NULL, updated_at TEXT NOT NULL)')
            self.fixture.db.execute('INSERT INTO nexus_vault_snapshots VALUES (?, ?, ?)', ('owner', '{"value":"old"}', 'time-0'))
            self.fixture.db.commit()
        payload, version = turso_load_snapshot_version('owner')
        self.assertEqual((payload, version), ({'value': 'old'}, ''))
        with self.assertRaises(TursoSyncError):
            _turso_pipeline([{'sql': 'UPDATE nexus_vault_snapshots SET payload_json = ? WHERE workspace_id = ?',
                              'args': [{'type':'text','value':'{"value":"unsafe"}'}, {'type':'text','value':'owner'}]}])
        new = turso_save_snapshot('owner', {'value': 'updated'}, 'time-1', expected_version=version)
        self.assertEqual(turso_load_snapshot_version('owner'), ({'value': 'updated'}, new))

    def test_restore_failure_or_existing_local_data_never_establishes_a_base(self):
        source = self.store('source.db')
        source.add_memory('synthetic remote memory')
        turso_save_snapshot('owner', source.export_vault(), 'time-0', expected_version=None)
        source.close()
        local = self.store('local.db')
        try:
            local.add_memory('synthetic local memory')
            with self.assertRaises(TursoSyncConflict):
                prepare_turso_sync(local, 'owner')
            self.assertEqual(local.turso_sync_base('owner'), (False, None))
            self.assertEqual(len(local.list_memories()), 1)
        finally:
            local.close()
        fresh = self.store('fresh.db')
        try:
            with patch.object(fresh, 'restore_vault', side_effect=RuntimeError('synthetic failure')):
                with self.assertRaises(RuntimeError):
                    prepare_turso_sync(fresh, 'owner')
            self.assertEqual(fresh.turso_sync_base('owner'), (False, None))
            restored = prepare_turso_sync(fresh, 'owner')
            self.assertEqual(restored['memories'], 1)
            self.assertTrue(fresh.turso_sync_base('owner')[0])
        finally:
            fresh.close()
        partial = self.store('partial.db')
        try:
            def fail_after_writing(_snapshot):
                partial.add_memory('synthetic partial restore')
                raise RuntimeError('synthetic failure')
            with patch.object(partial, 'restore_vault', side_effect=fail_after_writing):
                with self.assertRaises(RuntimeError):
                    prepare_turso_sync(partial, 'owner')
            self.assertEqual(partial.turso_sync_base('owner'), (False, None))
            with self.assertRaises(TursoSyncConflict):
                prepare_turso_sync(partial, 'owner')
        finally:
            partial.close()

    def test_snapshot_export_and_restore_do_not_drop_large_workspaces(self):
        source = self.store('large-source.db')
        destination = self.store('large-destination.db')
        try:
            for i in range(251):
                source.create_conversation(title=f'Synthetic conversation {i}')
            for i in range(501):
                source.add_memory(f'Synthetic memory {i}')
            snapshot = source.export_vault()
            self.assertEqual(len(snapshot['conversations']), 251)
            self.assertEqual(len(snapshot['memories']), 501)
            restored = destination.restore_vault(snapshot)
            self.assertEqual(restored['conversations'], 251)
            self.assertEqual(restored['memories'], 501)
            again = destination.restore_vault(snapshot)
            self.assertEqual(again['conversations'], 0)
            self.assertEqual(again['memories'], 0)
        finally:
            source.close()
            destination.close()

    def test_serverless_startup_restores_and_records_remote_base(self):
        import importlib
        import sys
        source = self.store('serverless-source.db')
        try:
            source.add_memory('synthetic startup memory')
            version = turso_save_snapshot('owner', source.export_vault(), 'time-0', expected_version=None)
        finally:
            source.close()
        module_name = 'offline_chatbot.api.index'
        with patch.dict(os.environ, {'VERCEL': '1', 'NEXUS_WORKSPACE_ID': 'owner',
                                     'NEXUS_DB_PATH': str(Path(self.tmp.name) / 'serverless.db')}):
            sys.modules.pop(module_name, None)
            module = importlib.import_module(module_name)
            try:
                self.assertEqual(module._CTX.store.turso_sync_base('owner'), (True, version))
                self.assertEqual(len(module._CTX.store.list_memories()), 1)
            finally:
                module._CTX.store.close()
                sys.modules.pop(module_name, None)

    def test_http_conflict_preserves_both_local_and_remote_data(self):
        import base64
        password = 'synthetic-owner-password-at-least-32'
        auth = 'Basic ' + base64.b64encode(('owner:' + password).encode()).decode()
        with patch.dict(os.environ, {'NEXUS_OWNER_PASSWORD': password}):
            server, ctx = create_server(port=0, db_path=str(Path(self.tmp.name) / 'api.db'))
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            def push():
                connection = http.client.HTTPConnection('127.0.0.1', server.server_port, timeout=5)
                try:
                    connection.request('POST', '/api/vault/turso-sync', '{"direction":"push"}',
                                       {'Authorization': auth, 'Content-Type':'application/json'})
                    response = connection.getresponse()
                    return response.status, json.loads(response.read())
                finally:
                    connection.close()
            try:
                ctx.store.add_memory('synthetic first memory')
                self.assertEqual(push()[0], 200)
                remote, version = turso_load_snapshot_version('default')
                remote['memories'].append({'content': 'synthetic remote update'})
                turso_save_snapshot('default', remote, 'time-2', expected_version=version)
                ctx.store.add_memory('synthetic local update')
                status, body = push()
                self.assertEqual(status, 409)
                self.assertIn('cloud snapshot changed', body['error'].lower())
                self.assertEqual(len(ctx.store.list_memories()), 2)
                self.assertTrue(any(m['content'] == 'synthetic remote update'
                                    for m in turso_load_snapshot_version('default')[0]['memories']))
            finally:
                server.shutdown()
                server.server_close()
                thread.join()
                ctx.store.close()

    def test_lost_write_response_fails_closed_on_retry(self):
        import base64
        password = 'synthetic-owner-password-at-least-32'
        auth = 'Basic ' + base64.b64encode(('owner:' + password).encode()).decode()
        with patch.dict(os.environ, {'NEXUS_OWNER_PASSWORD': password}):
            server, ctx = create_server(port=0, db_path=str(Path(self.tmp.name) / 'retry.db'))
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            def push():
                connection = http.client.HTTPConnection('127.0.0.1', server.server_port, timeout=5)
                try:
                    connection.request('POST', '/api/vault/turso-sync', '{"direction":"push"}',
                                       {'Authorization': auth, 'Content-Type': 'application/json'})
                    response = connection.getresponse()
                    return response.status, json.loads(response.read())
                finally:
                    connection.close()
            def saved_but_response_lost(*args, **kwargs):
                turso_save_snapshot(*args, **kwargs)
                raise OSError('synthetic lost response')
            try:
                ctx.store.add_memory('synthetic memory')
                with patch('offline_chatbot.app.turso_save_snapshot', side_effect=saved_but_response_lost):
                    status, body = push()
                    self.assertEqual(status, 503)
                    self.assertIn('remote status is unknown', body['error'])
                remote, version = turso_load_snapshot_version('default')
                self.assertEqual(ctx.store.turso_sync_base('default'), (True, None))
                self.assertEqual(push()[0], 409)
                self.assertEqual(turso_load_snapshot_version('default'), (remote, version))
                self.assertEqual(len(ctx.store.list_memories()), 1)
            finally:
                server.shutdown()
                server.server_close()
                thread.join()
                ctx.store.close()


if __name__ == '__main__':
    unittest.main()
