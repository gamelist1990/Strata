import importlib.util
from pathlib import Path
import unittest
from serve.gemma_prefix_scope import VerifiedPrefixScopes
p=Path(__file__).resolve().parents[1]/"ops/a8-mobile-prefix/tailnet-ui.py"
spec=importlib.util.spec_from_file_location("a8_mobile_ui",p)
proxy=importlib.util.module_from_spec(spec)
spec.loader.exec_module(proxy)
class TestLease(unittest.TestCase):
    def test_private_lease_is_bound_to_peer_tab_and_body(self):
        now=[100]
        counter=lambda:now[0]
        key=b"!"*32
        leases=proxy.MobilePrefixLease(key,clock=counter)
        verify=VerifiedPrefixScopes(key,"a8-mobile-ui",clock=counter)
        peer="100.72.3.6"
        path="/v1/chat/completions"
        left=leases.issue(peer);right=leases.issue(peer)
        self.assertNotEqual(left,right)
        self.assertIsNone(leases.proof(left,"100.72.3.7",path,b"a"))
        self.assertIsNone(leases.proof(left,peer,"/v1/responses",b"a"))
        forged=left[:-1]+("a" if left[-1]!="a" else "b")
        self.assertIsNone(leases.proof(forged,peer,path,b"a"))
        markup=lambda lease,b:leases.proof(lease,peer,path,b)
        a=verify.verify(markup(left,b"a"),path,b"a",trusted_peer=True)
        self.assertIsNotNone(a)
        self.assertIs(verify.verify(markup(left,b"b"),path,b"b",trusted_peer=True),a)
        self.assertIsNot(verify.verify(markup(right,b"b"),path,b"b",trusted_peer=True),a)
        self.assertIsNone(verify.verify(markup(left,b"a"),path,b"b",trusted_peer=True))
        now[0]+=21600
        self.assertIsNone(leases.proof(left,peer,path,b"a"))
