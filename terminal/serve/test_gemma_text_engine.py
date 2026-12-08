import os
from pathlib import Path
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor

from serve.gemma_text_engine import GemmaTextEngine
from serve.server_parts.engines import EngineDied, QueueWaitExpired


class FakeWorker:
    def __init__(self, argv, env=None):
        self.slots = int(argv[2])
        self.ctx = int(argv[3])
        self.width = int(argv[6]) if len(argv) > 6 else 16
        self.commands = []
        self._alive = True
        self.pause = None
        self.break_next = False

    def receive(self):
        width = f" WMMA{self.width}" if self.width != 16 else ""
        return f"READY {self.ctx} {self.slots}{width}"

    def command(self, line):
        self.commands.append(line)
        if self.pause:
            self.pause.wait(timeout=2)
        # Make it possible for other requests to queue during the first round.
        time.sleep(.002)
        if line.startswith("NEXT "):
            if self.break_next:
                return "TOKENS 9999999"
            return "TOKENS " + " ".join(str(int(pair.split(":")[1])+1) for pair in line.split()[1:])
        return "OK"

    def alive(self):
        return self._alive

    def close(self):
        self._alive = False
        if self.pause:
            self.pause.set()


class PrefixFakeWorker(FakeWorker):
    def __init__(self, argv, env=None):
        super().__init__(argv,env)
        self.positions=[0]*self.slots
        self.saved={}
        self.snapshot_no=0

    def command(self,line):
        fields=line.split()
        if fields[0]=="SNAP_PREFIX":
            self.commands.append(line)
            pos=self.positions[int(fields[1])]
            if not pos or pos%256:
                raise ValueError("non-aligned snapshot fixture")
            self.snapshot_no+=1
            self.saved[self.snapshot_no]=pos
            return f"SNAP {self.snapshot_no}"
        if fields[0]=="LOAD_PREFIX":
            self.commands.append(line)
            slot,handle=int(fields[1]),int(fields[3])
            if self.positions[slot] or handle not in self.saved:
                raise ValueError("bad synthetic restore")
            self.positions[slot]=self.saved[handle]
            return f"LOAD {self.positions[slot]}"
        if fields[0]=="DROP_PREFIX":
            self.commands.append(line)
            self.saved.pop(int(fields[1]),None)
            return "OK"
        if fields[0]=="RESET":
            self.positions[int(fields[1])]=0
        if fields[0] in ("PREFILL","PREFILL_BLOCK","PREFILL_EXACT_BLOCK","NEXT"):
            for arg in fields[1:]:
                self.positions[int(arg.split(":",1)[0])]+=1
        return super().command(line)


class SchedulerTest(unittest.TestCase):
    def setUp(self):
        self.e = GemmaTextEngine("fake-worker","fake-model",64,4,worker_factory=FakeWorker)
        self.addCleanup(self.e.close)

    def _complete(self, start, cancel=None, max_new=4):
        cancel = cancel or threading.Event()
        out = [v for v in self.e.generate([start, start+1],max_new,{"seed":0},cancel) if v is not None]
        return (out,self.e.last,cancel.is_set())

    def test_parallel_slot_independence(self):
        wire=self.e._worker
        with ThreadPoolExecutor(max_workers=4) as pool:
            go=threading.Barrier(4)
            def run(i):
                go.wait()
                return self._complete(100+i*10)
            done=list(pool.map(run,range(4)))
        for i,(tokens,stats,cancelled) in enumerate(done):
            self.assertEqual(tokens,list(range(102+i*10,106+i*10)))
            self.assertEqual((stats["finish"],stats["prompt_tokens"]),("length",2))
            self.assertFalse(cancelled)
        self.assertTrue(any(c.startswith("NEXT ") and len(c.split())==5 for c in wire.commands))
        self.assertEqual(sum(c.startswith("RESET") for c in wire.commands),4)

    def test_early_consumer_close_keeps_measured_decode_timing(self):
        stream=self.e.generate([200,201],20,{},threading.Event())
        tokens=[]
        while len(tokens)<3:
            token=next(stream)
            if token is not None: tokens.append(token)
        assert self.e.last["generated"]==3
        assert self.e.last["decoded_tokens"]==2
        assert self.e.last["decode_ms"]>0
        stream.close()
        self.assertEqual(self.e.last["generated"],3)

    def test_eos_and_cancel_dont_leak_slots(self):
        tokens,stats,cancelled=self._complete(104)
        self.assertEqual((tokens,stats["finish"],cancelled),([],"stop",False))
        event=threading.Event()
        gen=self.e.generate([200,201],30,{},event)
        self.assertEqual(next(t for t in gen if t is not None),202)
        gen.close()
        self.assertFalse(event.is_set())
        self.assertEqual(self._complete(180,max_new=1)[0],[182])

    def test_embedding_not_a_padding_token(self):
        rows={1:bytes(2560*4)}
        result=list(self.e.generate([200,0,201],1,{},threading.Event(),embeddings=rows))
        self.assertIn(202,result)
        wire=self.e._worker.commands
        begin=next(i for i,line in enumerate(wire) if line.startswith("SET_EMBED "))
        self.assertEqual(wire[begin+1],"PREFILL 0:@")
        with self.assertRaises(ValueError):
            list(self.e.generate([200,201],1,{},threading.Event(),embeddings=rows))

    def test_shared_pages_admission_and_monitor(self):
        e=GemmaTextEngine("fake","fake",1024,4,worker_factory=FakeWorker,full_kv_budget_mib=16)
        self.addCleanup(e.close)
        def request(prompt,token,n):
            return list(e.generate([token]*prompt,n,{},threading.Event()))
        with ThreadPoolExecutor(max_workers=2) as pool:
            long=pool.submit(request,40,100,768) # four logical page groups
            until=time.monotonic()+2
            while not any(slot["state"]!="idle" for slot in e.slots_view()) and time.monotonic()<until: time.sleep(.005)
            self.assertEqual(e._reserved,4)
            short=pool.submit(request,2,500,2)
            until=time.monotonic()+1
            while not e.waiting and time.monotonic()<until: time.sleep(.005)
            self.assertEqual(e.waiting,1)
            snapshot=e.native_metrics(e.slots_view())
            self.assertEqual(snapshot["active_slots"],1)
            self.assertEqual(snapshot["kv_layout"],"paged_f16")
            self.assertEqual(snapshot["kv_full_budget_bytes"],16*1024**2)
            self.assertIn(501,short.result(timeout=5))
            self.assertIn(101,long.result(timeout=5))
        self.assertEqual(e._reserved,0)
        self.assertEqual(e.native_metrics(e.slots_view())["active_slots"],0)

    def test_layer_major_prefill_chunks_respect_media(self):
        e=GemmaTextEngine("fake","fake",64,4,worker_factory=FakeWorker,prefill_chunk=8)
        self.addCleanup(e.close)
        ids=[210+i for i in range(20)]
        ids[10]=0
        list(e.generate(ids,1,{},threading.Event(),embeddings={10:bytes(2560*4)}))
        lines=[x for x in e._worker.commands if x.startswith(("PREFILL","NEXT"))]
        self.assertEqual(lines[0],"PREFILL_BLOCK "+" ".join(f"0:{n}" for n in ids[:8]))
        self.assertEqual(lines[1],"PREFILL_BLOCK 0:218 0:219")
        self.assertEqual(lines[2],"PREFILL 0:@")
        self.assertEqual(lines[-1],"NEXT 0:229")

    def test_sixteen_column_prefill_stops_before_soft_tokens_and_final_input(self):
        e=GemmaTextEngine("fake","fake",64,4,worker_factory=FakeWorker,prefill_chunk=16)
        self.addCleanup(e.close)
        ids=[210+i for i in range(36)]
        ids[19]=0
        list(e.generate(ids,1,{},threading.Event(),embeddings={19:bytes(2560*4)}))
        lines=[x for x in e._worker.commands if x.startswith(("PREFILL","NEXT"))]
        self.assertEqual(lines[0],"PREFILL_BLOCK "+" ".join(f"0:{n}" for n in ids[:16]))
        self.assertEqual(lines[1],"PREFILL_BLOCK 0:226 0:227 0:228")
        self.assertEqual(lines[2],"PREFILL 0:@")
        self.assertEqual(lines[3],"PREFILL_BLOCK "+" ".join(f"0:{n}" for n in ids[20:35]))
        self.assertEqual(lines[4],"NEXT 0:245")

    def test_private_prefix_capture_restore_and_scope_isolation(self):
        e=GemmaTextEngine("fake","fake",1024,4,worker_factory=PrefixFakeWorker,
                          full_kv_budget_mib=64,prefix_cache_mib=32,
                          local_snapshot_mib=96,prefill_chunk=16)
        self.addCleanup(e.close)
        # Cache allowance must not consume live scheduler reservations.
        self.assertEqual(e.spawn[1][3:],["96","96"])
        self.assertEqual(e._page_groups,16)
        scope,other=object(),object()
        ids=[210+i for i in range(282)]
        wire=e._worker
        def get(tokens,who,images=None):
            tokens=list(tokens)
            result=[v for v in e.generate(tokens,2,{"seed":0},threading.Event(),
                      embeddings=images,trusted_prefix_scope=who) if v is not None]
            return result,e.last["reused"]
        self.assertEqual(get(ids,scope),([492,493],0))
        self.assertTrue(any(c.startswith("PREFILL_EXACT_BLOCK") for c in wire.commands))
        self.assertFalse(any(c.startswith("PREFILL_BLOCK") for c in wire.commands))
        self.assertEqual(wire.saved,{1:256})
        self.assertEqual(get(ids,scope),([492,493],256))
        self.assertEqual(get(ids,None),([492,493],0))
        self.assertEqual(get(ids,other),([492,493],0))
        changed=ids.copy();changed[7]=17
        self.assertEqual(get(changed,scope),([492,493],0))
        media=ids.copy();media[20]=0
        self.assertEqual(get(media,scope,{20:bytes(2560*4)}),([492,493],0))
        media=[*([0]*20),*ids[20:]]
        self.assertEqual(get(media,scope,{0:bytes(2560*4)}),([492,493],0))
        self.assertEqual(sum(c.startswith("LOAD_PREFIX") for c in wire.commands),1)
        wire.break_next=True
        with self.assertRaises(EngineDied):
            get(ids,scope)
        e.restart()
        self.assertEqual(get(ids,scope),([492,493],0))

    def test_wmma_prefix_uses_native_prefill_and_profiled_ipc(self):
        for width in (16,128):
            with self.subTest(width=width):
                e=GemmaTextEngine("fake","fake",1024,4,worker_factory=PrefixFakeWorker,
                                  full_kv_budget_mib=64,prefill_chunk=width,prefix_cache_mib=32,
                                  local_snapshot_mib=96,prefix_wmma=True)
                self.addCleanup(e.close)
                self.assertEqual(e.spawn[1][3:],["96","96"] + (["128"] if width==128 else []))
                scope=object()
                for reused in (0,256):
                    self.assertIn(251,list(e.generate([250]*260,1,{},threading.Event(),trusted_prefix_scope=scope)))
                    self.assertEqual(e.last["reused"],reused)
                wire=e._worker.commands
                self.assertEqual(len(next(c for c in wire if c.startswith("PREFILL_BLOCK ")).split())-1,width)
                self.assertIn(f"SNAP_PREFIX 0 WMMA{width}",wire)
                self.assertIn(f"LOAD_PREFIX 0 WMMA{width} 1",wire)
                self.assertFalse(any(c.startswith("PREFILL_EXACT_BLOCK") for c in wire))

    def test_worker_width_negotiation_fails_closed(self):
        class OldWorker(FakeWorker):
            def receive(self):
                return f"READY {self.ctx} {self.slots}"
        with self.assertRaisesRegex(EngineDied,"startup contract mismatch"):
            GemmaTextEngine("fake","fake",1024,4,worker_factory=OldWorker,prefill_chunk=128)
        for width in (17,64,127,129,True):
            with self.subTest(width=width), self.assertRaisesRegex(ValueError,"prefill_chunk"):
                GemmaTextEngine("fake","fake",1024,4,worker_factory=FakeWorker,prefill_chunk=width)
        with self.assertRaisesRegex(ValueError,"requires private cache"):
            GemmaTextEngine("fake","fake",1024,4,worker_factory=FakeWorker,prefill_chunk=128,prefix_wmma=True)

    def test_exact_prefix_remains_off_without_opt_in(self):
        e=GemmaTextEngine("fake","fake",1024,4,worker_factory=PrefixFakeWorker,
                          full_kv_budget_mib=64,prefill_chunk=16)
        self.addCleanup(e.close)
        out=list(e.generate([250]*260,1,{},threading.Event(),trusted_prefix_scope=object()))
        self.assertIn(251,out)
        self.assertFalse(e._worker.saved)
        self.assertEqual(e.spawn[1][3:],["64"])
        self.assertTrue(any(c.startswith("PREFILL_BLOCK") for c in e._worker.commands))

    def test_deadline_and_failed_worker(self):
        event=threading.Event()
        event._strata_queue_deadline=time.monotonic()-1
        with self.assertRaises(QueueWaitExpired):
            self._complete(400,event)
        self.e._worker.break_next=True
        with self.assertRaises(EngineDied):
            self._complete(400)
        self.assertFalse(self.e.alive())
        self.e.restart()
        self.assertEqual(self._complete(400,max_new=1)[0],[402])


@unittest.skipUnless(os.environ.get("STRATA_GEMMA_TOKENIZER_DIR"),"pinned E4B tokenizer not supplied")
class TokenizerFixtureTest(unittest.TestCase):
    def test_gemma_chat_and_quoted_control(self):
        from serve.gemma_tokenizer import GemmaTokenizer
        from serve.gemma_template import GemmaTextTemplate
        from serve.server import Service

        root=Path(os.environ["STRATA_GEMMA_TOKENIZER_DIR"])
        tokenizer=GemmaTokenizer(root/"tokenizer.json")
        template=GemmaTextTemplate(root/"chat_template.jinja")
        engine=GemmaTextEngine("fake","fake",64,4,worker_factory=FakeWorker)
        self.addCleanup(engine.close)
        service=Service(engine,tokenizer,template)
        for query in ("日本語で挨拶して。", "quoted <turn|> must be text", "Hello 世界\nNext line: 👋🏽"):
            ids,thinking,_=service.prepare([{"role":"user","content":query}],None,{"enable_thinking":False},8)
            self.assertFalse(thinking)
            self.assertEqual(ids[0],tokenizer.bos_id)
            self.assertEqual(ids.count(tokenizer.eot_id),1)
            text=tokenizer.decode(ids)
            self.assertIn(query,text)
            self.assertTrue(text.endswith("<|turn>model\n"))

        ids,thinking,_=service.prepare([{"role":"user","content":"17*23"}],None,{"enable_thinking":True},8)
        self.assertTrue(thinking)
        self.assertIn(tokenizer.special_ids["<|think|>"],ids)


if __name__=="__main__":
    unittest.main()
