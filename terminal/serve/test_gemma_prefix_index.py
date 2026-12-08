import unittest
from serve.gemma_prefix_index import PrefixIndex


class TestGemmaPrefixIndex(unittest.TestCase):
    def setUp(self):
        self.now=10.0
        self.owner=object()
        self.second=object()
        self.tokens=list(range(1024))
        self.index=PrefixIndex(100000,ttl_seconds=5,monotonic=lambda:self.now)

    def publish(self, length, handle, scope=None):
        return self.index.publish(self.owner if scope is None else scope,self.tokens,length,handle,500)

    def test_longest_exact_prefix_and_final_token(self):
        self.assertTrue(self.publish(256,10))
        self.assertTrue(self.publish(512,11))
        self.assertTrue(self.publish(768,12))
        for cut,expected in [(257,256),(512,256),(513,512),(768,512),(769,768)]:
            with self.index.acquire(self.owner,self.tokens[:cut]) as lease:
                self.assertEqual(lease.prefix_tokens,expected)
        changed=self.tokens.copy()
        changed[333]=1
        with self.index.acquire(self.owner,changed) as lease:
            self.assertEqual(lease.handle,10)
        changed[0]=99
        self.assertIsNone(self.index.acquire(self.owner,changed))

    def test_closed_generations_and_soft_or_other_users_do_not_hit(self):
        self.assertTrue(self.publish(256,1))
        self.assertIsNone(self.index.acquire(self.second,self.tokens))
        self.assertIsNone(self.index.acquire(None,self.tokens))
        self.assertIsNone(self.index.acquire(self.owner,self.tokens,soft=True))
        self.assertFalse(self.index.publish(None,self.tokens,256,2,500))
        self.assertFalse(self.index.publish(self.owner,self.tokens,512,3,500,soft=True))
        fresh=PrefixIndex(100000)
        self.assertIsNone(fresh.acquire(self.owner,self.tokens))

    def test_expiry_hides_entry_but_pins_leased_handle(self):
        self.assertTrue(self.publish(256,1))
        lease=self.index.acquire(self.owner,self.tokens)
        self.now+=5
        self.assertIsNone(self.index.acquire(self.owner,self.tokens))
        freed=[]
        self.index.take_retired(freed.append)
        self.assertEqual(freed,[])
        self.assertEqual(lease.handle,1)
        lease.close()
        with self.assertRaises(RuntimeError):
            _=lease.handle
        self.index.take_retired(freed.append)
        self.assertEqual(freed,[1])
        self.assertEqual(self.index.charged_bytes,0)
        lease.close()
        self.index.take_retired(freed.append)
        self.assertEqual(freed,[1])

    def test_lru_does_not_oversubscribe_while_release_is_pending(self):
        c=PrefixIndex(3100,ttl_seconds=5,max_entries=2,monotonic=lambda:self.now)
        for i in (1,2):
            self.assertTrue(c.publish(self.owner,[i]*300,256,i,500))
            self.now+=.1
        lease=c.acquire(self.owner,[1]*300)
        self.assertFalse(c.publish(self.owner,[3]*300,256,3,500))
        self.assertEqual(c.charged_bytes,3048)
        self.assertIsNone(c.acquire(self.owner,[2]*300))
        self.assertFalse(c.publish(self.owner,[3]*300,256,3,500))
        freed=[]
        def fail(handle):
            raise RuntimeError("still resident")
        with self.assertRaises(RuntimeError):
            c.take_retired(fail)
        self.assertEqual(c.charged_bytes,3048)
        c.take_retired(freed.append)
        self.assertEqual(freed,[2])
        self.assertTrue(c.publish(self.owner,[3]*300,256,3,500))
        c.close()
        self.assertIsNone(c.acquire(self.owner,[1]*300))
        c.take_retired(freed.append)
        self.assertEqual(freed,[2,3])
        self.assertEqual(lease.handle,1)
        lease.close()
        c.take_retired(freed.append)
        self.assertEqual(freed,[2,3,1])

    def test_nonaligned_duplicate_handles_and_bad_tokens(self):
        for length in (0,255,257,2048):
            with self.assertRaises(ValueError):
                self.publish(length,1)
        self.assertTrue(self.publish(256,1))
        with self.assertRaises(ValueError):
            self.publish(512,1)
        with self.assertRaises(ValueError):
            self.index.publish(self.owner,[900000]*300,256,7,500)
        self.assertFalse(self.index.publish(self.owner,self.tokens,256,2,500))
