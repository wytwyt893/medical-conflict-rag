import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from relay27 import Slot


class TestRendezvous(unittest.TestCase):
    def test_existing_primary_result_is_untouched(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"primary";p.write_text("original")
            with self.assertRaises(FileExistsError):Slot(p,Path(d)/"gpu0"/"slot")
            self.assertEqual(p.read_text(),"original")

    def test_primary_arrives_after_publication(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p=root/"primary"
            s=Slot(p,root/"gpu0"/"slot")
            try:
                self.assertTrue(p.exists())
                self.assertFalse(p.is_file())
                r=root/"gpu0"/"raw";r.write_text('{"valid":true}')
                s.publish(r);s.serve()
                self.assertTrue(p.is_file())
                self.assertEqual(p.stat().st_ino,r.stat().st_ino)
                with self.assertRaises(RuntimeError):s.publish(r)
                self.assertEqual(json.loads(p.read_text()),{"valid":True})
            finally:s.close()

    def test_primary_arrives_before_publication(self):
        # Exercise exactly the frozen worker's exists()/read_text() path;
        # larger than the Linux pipe capacity to test partial writes too.
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p=root/"primary";s=Slot(p,root/"gpu0"/"slot")
            out=[]
            reader=threading.Thread(target=lambda:out.append(json.loads(p.read_text())),daemon=True)
            try:
                reader.start();time.sleep(.05)
                obj={"raw_text":"a"*300000};r=root/"raw";r.write_text(json.dumps(obj))
                s.publish(r)
                for _ in range(20):
                    s.serve();reader.join(.05)
                    if out:break
                self.assertEqual(out,[obj])
                self.assertEqual(json.loads(p.read_text()),obj)
            finally:s.close()

    def test_two_owners_cannot_reserve(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p=root/"key";s=Slot(p,root/"a")
            try:
                with self.assertRaises(FileExistsError):Slot(p,root/"b")
                self.assertFalse((root/"b").exists())
            finally:s.close()
