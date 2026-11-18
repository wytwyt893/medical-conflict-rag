"""异常监测只读：区分断线、普通异常、进程退出和网络恢复；无模型调用。"""
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

SPEC = importlib.util.spec_from_file_location('experiment_watch_tests',
    Path(__file__).resolve().parents[2] / 'scripts/watch_experiment.py')
W = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(W)


class ExperimentWatchTests(unittest.TestCase):
    def test_smoke_monitor_stops_at_full_gate_or_fatal_error_but_not_between_jobs(self):
        result={'state':'running','stage_states':{'partner_smoke':'running'},'parent_dead':False}
        self.assertIsNone(W.stop_reason(result,'partner_smoke'))
        result['stage_states']['partner_smoke']='completed'
        self.assertIsNone(W.stop_reason(result,'partner_smoke')) # Parent is still finishing the report.
        result['state']='waiting_for_full_configuration'
        self.assertIn('完成',W.stop_reason(result,'partner_smoke'))
        result['state']='failed'
        self.assertIn('异常',W.stop_reason(result,'partner_smoke'))
        result.update(state='running',parent_dead=True)
        self.assertIn('异常',W.stop_reason(result,'partner_smoke'))

    def test_records_original_error_time_in_beijing_and_keeps_unknown_time_explicit(self):
        self.assertEqual(W.event_time('2026-11-16T15:06:06+00:00'),'2026-11-16T23:06:06+08:00')
        self.assertIn('未记录',W.event_time(None))
        self.assertIn('未注明时区',W.event_time('2026-11-16T15:06:06'))
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            (root/'status.json').write_text(json.dumps({'state':'failed','error_type':'TimeoutError',
                'finished_at':'2026-11-16T15:06:06+00:00'}))
            with patch.object(W,'log') as log:
                W.Watcher(root).check()
                self.assertIn('23:06:06+08:00',str(log.call_args_list))

    def test_reports_remote_disconnect_preserves_original_files_and_does_not_repeat_detail(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            status = root / 'status.json'
            status.write_text(json.dumps(dict(state='failed', error_type='RemoteDisconnected', error='peer closed')))
            output = root / 'gpu0.log'
            output.write_text('Traceback (most recent call last):\nhttp.client.RemoteDisconnected: closed\n')
            before = {p.name: p.read_bytes() for p in root.iterdir()}
            watcher = W.Watcher(root)
            with patch.object(W, 'log') as log:
                result = watcher.check()
                self.assertEqual(result['failed_statuses'], 1)
                first = log.call_count
                watcher.check()
                self.assertEqual(log.call_count, first + 1)  # Heartbeat only.
            self.assertEqual(before, {p.name: p.read_bytes() for p in root.iterdir()})

    def test_partial_lines_are_read_when_finished_and_rotation_does_not_hide_errors(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'run.log'
            path.write_text('RuntimeError: par')
            tail = W.LogTail()
            self.assertEqual(list(tail.lines(path)), [])
            with path.open('a') as stream:
                stream.write('tial\n')
            self.assertEqual(list(tail.lines(path)), ['RuntimeError: partial'])
            self.assertEqual(list(tail.lines(path)), [])
            path.unlink()
            path.write_text('TimeoutError: now\n')
            self.assertEqual(list(tail.lines(path)), ['TimeoutError: now'])

    def test_dead_running_process_alerts_but_waiting_for_user_is_not_an_error(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / 'status.json'
            watcher = W.Watcher(root)
            path.write_text(json.dumps(dict(state='running', pid=999)))
            with patch.object(W, 'alive', return_value=False), patch.object(W, 'log'):
                self.assertEqual(watcher.check()['failed_statuses'], 1)
                path.write_text(json.dumps(dict(state='waiting_for_full_configuration', pid=999)))
                self.assertEqual(watcher.check()['failed_statuses'], 0)

    def test_ordinary_sample_warning_is_not_a_failed_queue_and_does_not_print_question_text(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / 'status.json').write_text('{"state":"running"}')
            (root / 'predictions.jsonl').write_text(json.dumps(dict(question_id='q7',
                question='DO NOT PRINT ME', sample_error=dict(type='OutputFormatError', message='bad'))) + '\n')
            with patch.object(W, 'log') as log:
                self.assertEqual(W.Watcher(root).check()['failed_statuses'], 0)
                printed = str(log.call_args_list)
                self.assertIn('WARN', printed)
                self.assertNotIn('DO NOT PRINT ME', printed)

    def test_network_recovery_is_reported_without_resetting_failed_status(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / 'status.json').write_text('{"state":"failed"}')
            watcher = W.Watcher(root, base_url='http://127.0.0.1:18191')
            with patch.object(W, 'health', side_effect=['unavailable:TimeoutError', 'ready']), patch.object(W, 'log') as log:
                watcher.check()
                result = watcher.check()
                self.assertEqual((result['state'], result['health']), ('failed', 'ready'))
                self.assertIn('NETWORK READY', str(log.call_args_list))

    def test_health_rejects_other_services_and_does_not_retry_timeout(self):
        with self.assertRaises(ValueError):
            W.health('http://example.org')
        opener = Mock()
        opener.open.side_effect = TimeoutError('fixture')
        with patch.object(W.urllib.request, 'build_opener', return_value=opener):
            self.assertEqual(W.health('http://127.0.0.1:18191'), 'unavailable:TimeoutError')
            self.assertEqual(opener.open.call_count, 1)

    def test_health_requires_ready_true(self):
        response = Mock(status=200)
        response.read.return_value = b'{"ready":false}'
        opener = Mock()
        opener.open.return_value.__enter__ = Mock(return_value=response)
        opener.open.return_value.__exit__ = Mock(return_value=False)
        with patch.object(W.urllib.request, 'build_opener', return_value=opener):
            self.assertEqual(W.health('http://127.0.0.1:18191'), 'not_ready')


if __name__ == '__main__':
    unittest.main()
