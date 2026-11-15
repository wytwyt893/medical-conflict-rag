"""空卡监测必须拒绝未知/遗漏状态，不触发任何GPU模型调用。"""
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch


SPEC = importlib.util.spec_from_file_location(
    'watch_gpu', Path(__file__).resolve().parents[2] / 'scripts/watch_gpu.py')
WATCH = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(WATCH)


class GpuWatchTest(unittest.TestCase):
    def sample(self, used='0', util='0', processes=()):
        return WATCH.parse_snapshot([['0', 'GPU-A', used, '81920', util]], processes, (0,))[0]

    def test_empty_card(self):
        self.assertTrue(WATCH.is_idle(self.sample()))

    def test_memory_is_not_idle_even_if_utilization_zero(self):
        self.assertFalse(WATCH.is_idle(self.sample(used='611')))

    def test_computing_is_not_idle_even_if_memory_zero(self):
        self.assertFalse(WATCH.is_idle(self.sample(util='1')))

    def test_process_blocks_idle(self):
        self.assertFalse(WATCH.is_idle(self.sample(processes=[['GPU-A', '123']])))

    def test_small_residual_is_idle_only_with_explicit_allowance(self):
        self.assertFalse(WATCH.is_idle(self.sample(used='6')))
        self.assertTrue(WATCH.is_idle(self.sample(used='6'),max_memory_mib=16))
        self.assertFalse(WATCH.is_idle(self.sample(used='17'),max_memory_mib=16))
        self.assertFalse(WATCH.is_idle(self.sample(used='6',util='1'),max_memory_mib=16))
        self.assertFalse(WATCH.is_idle(self.sample(used='6',processes=[['GPU-A','123']]),max_memory_mib=16))

    def test_ready_card_list_excludes_busy_gpu_and_accepts_residual_after_two_checks(self):
        rows=[['0','GPU-A','60000','81920','100'],['1','GPU-B','6','81920','0']]
        with patch.object(WATCH,'query',side_effect=[rows,[['GPU-A','123']]]*2), \
                patch.object(WATCH,'log'),patch.object(WATCH.time,'sleep'):
            self.assertEqual(WATCH.wait_for_idle((0,1),max_idle_memory_mib=16,return_ready=True),(1,))

    def test_invalid_allowance_stops_before_query(self):
        for limit in (-1,17,True,6.0):
            with self.subTest(limit=limit), patch.object(WATCH,'query',side_effect=AssertionError('no query')):
                with self.assertRaises(ValueError): WATCH.wait_for_idle(max_idle_memory_mib=limit)

    def test_strict_queue_does_not_start_with_six_mib_residual(self):
        rows=[['0','GPU-A','6','81920','0']]
        with patch.object(WATCH,'query',side_effect=[rows,[]]),patch.object(WATCH,'log'):
            self.assertIsNone(WATCH.wait_for_idle((0,),once=True,max_idle_memory_mib=0))

    def test_unknown_values_stop(self):
        with self.assertRaises(ValueError):
            self.sample(used='[N/A]')

    def test_missing_device_stops(self):
        with self.assertRaises(ValueError):
            WATCH.parse_snapshot([], [], (0,))

    def test_duplicate_identity_stops(self):
        with self.assertRaises(ValueError):
            WATCH.parse_snapshot([['0', 'GPU-A', '0', '81920', '0']] * 2, [], (0,))

    def test_unknown_process_state_stops(self):
        with self.assertRaises(ValueError):
            self.sample(processes=[['GPU-A', '[N/A]']])

    def wait(self, snapshots):
        responses = []
        for rows, processes in snapshots:
            responses.extend([rows, processes])
        with patch.object(WATCH, 'query', side_effect=responses), \
                patch.object(WATCH, 'log'), patch.object(WATCH.time, 'sleep'):
            return WATCH.wait_for_idle((0, 1), interval=30, confirmations=2)

    def test_gpu1_can_be_selected_while_gpu0_is_busy(self):
        rows = [['0', 'GPU-A', '40000', '81920', '80'],
                ['1', 'GPU-B', '0', '81920', '0']]
        self.assertEqual(self.wait([(rows, [['GPU-A', '123']])] * 2), 1)

    def test_both_idle_only_one_card_is_selected(self):
        rows = [['0', 'GPU-A', '0', '81920', '0'],
                ['1', 'GPU-B', '0', '81920', '0']]
        self.assertEqual(self.wait([(rows, [])] * 2), 0)

    def test_busy_sample_resets_idle_confirmation(self):
        first = [['0', 'GPU-A', '0', '81920', '0'],
                 ['1', 'GPU-B', '40000', '81920', '80']]
        later = [['0', 'GPU-A', '40000', '81920', '80'],
                 ['1', 'GPU-B', '0', '81920', '0']]
        self.assertEqual(self.wait([(first, [['GPU-B', '456']]),
                                   (later, [['GPU-A', '123']]),
                                   (later, [['GPU-A', '123']])]), 1)

    def test_dual_wait_does_not_accept_only_one_idle_card(self):
        rows = [['0', 'GPU-A', '40000', '81920', '80'], ['1', 'GPU-B', '0', '81920', '0']]
        with patch.object(WATCH, 'query', side_effect=[rows, [['GPU-A', '123']]]), patch.object(WATCH, 'log'):
            self.assertIsNone(WATCH.wait_for_idle((0, 1), once=True, require_all=True))

    def test_dual_wait_requires_both_cards_to_reach_two_confirmations(self):
        busy = [['0', 'GPU-A', '40000', '81920', '80'], ['1', 'GPU-B', '0', '81920', '0']]
        idle = [['0', 'GPU-A', '0', '81920', '0'], ['1', 'GPU-B', '0', '81920', '0']]
        responses = [busy, [['GPU-A', '123']], busy, [['GPU-A', '123']], idle, [], idle, []]
        with patch.object(WATCH, 'query', side_effect=responses) as query, patch.object(WATCH, 'log'), \
                patch.object(WATCH.time, 'sleep'):
            self.assertEqual(WATCH.wait_for_idle((0, 1), require_all=True), 0)
            self.assertEqual(query.call_count, 8)

    def test_continuous_monitor_does_not_exit_when_idle_then_observes_busy_again(self):
        idle = [['0', 'GPU-A', '0', '81920', '0'], ['1', 'GPU-B', '0', '81920', '0']]
        busy = [['0', 'GPU-A', '8000', '81920', '90'], ['1', 'GPU-B', '0', '81920', '0']]
        responses = [idle, [], idle, [], busy, [['GPU-A', '123']]]
        with patch.object(WATCH, 'query', side_effect=responses) as query, patch.object(WATCH, 'log') as log, \
                patch.object(WATCH.time, 'sleep', side_effect=[None, None, KeyboardInterrupt]):
            with self.assertRaises(KeyboardInterrupt):
                WATCH.wait_for_idle((0,1), continuous=True)
            self.assertEqual(query.call_count,6)
            self.assertTrue(any('继续监测，不退出' in str(call) for call in log.call_args_list))
            self.assertTrue(any('显存=8000' in str(call) for call in log.call_args_list))

    def test_continuous_and_once_conflict_before_query(self):
        with patch.object(WATCH, 'query', side_effect=AssertionError('no query')):
            with self.assertRaises(ValueError): WATCH.wait_for_idle(continuous=True, once=True)

    def test_unlimited_queue_keeps_waiting_and_returns_when_idle(self):
        busy=[['0','GPU-A','40000','81920','80']]
        idle=[['0','GPU-A','0','81920','0']]
        with patch.object(WATCH,'query',side_effect=[busy,[['GPU-A','123']],idle,[],idle,[]]), \
                patch.object(WATCH,'log'), patch.object(WATCH.time,'sleep') as sleep, \
                patch.object(WATCH.time,'monotonic',side_effect=AssertionError('no timeout clock')):
            self.assertEqual(WATCH.wait_for_idle((0,),max_wait_hours=None),0)
            self.assertEqual(sleep.call_count,2)

    def test_finite_wait_still_stops_when_deadline_expires(self):
        busy=[['0','GPU-A','40000','81920','80']]
        with patch.object(WATCH,'query',side_effect=[busy,[['GPU-A','123']]]), \
                patch.object(WATCH,'log'), patch.object(WATCH.time,'monotonic',side_effect=[0,13*3600]):
            with self.assertRaises(TimeoutError): WATCH.wait_for_idle((0,),max_wait_hours=12)
