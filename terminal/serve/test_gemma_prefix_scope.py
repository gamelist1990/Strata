import hmac
import unittest
from concurrent.futures import ThreadPoolExecutor

from serve.gemma_prefix_scope import VerifiedPrefixScopes, _message


class TestTrustedGemmaScope(unittest.TestCase):
    key=b"K"*32
    principal="a"*64
    conversation="b"*64
    route="/v1/responses"
    audience="Strata-A8-prod"
    body=b'{"input":"synthetic"}'

    def setUp(self):
        self.now=10000
        self.scopes=VerifiedPrefixScopes(self.key,self.audience,clock=lambda:self.now)

    def proof(self,n,*,user=None,session=None,stamp=None,route=None,body=None,key=None):
        p,s=user or self.principal,session or self.conversation
        t,nonce=str(self.now if stamp is None else stamp),f"{n:032x}"
        msg=_message(self.audience,route or self.route,t,nonce,p,s,self.body if body is None else body)
        sig=hmac.digest(key or self.key,msg,"sha256").hex()
        return ".".join(("v1",t,nonce,p,s,sig))

    def test_isolation_preserves_only_verified_same_conversation(self):
        verify=lambda proof:self.scopes.verify(proof,self.route,self.body,trusted_peer=True)
        a=verify(self.proof(1))
        self.assertIsNotNone(a)
        self.assertIs(verify(self.proof(2)),a)
        self.assertIsNot(verify(self.proof(3,user="c"*64)),a)
        self.assertIsNot(verify(self.proof(4,session="d"*64)),a)

    def test_replay_untrusted_peer_tampering_and_expiry_fail_closed(self):
        p=self.proof(1)
        self.assertIsNone(self.scopes.verify(p,self.route,self.body))
        self.assertIsNone(self.scopes.verify(p,self.route,self.body,trusted_peer=1))
        self.assertIsNone(self.scopes.verify(p,self.route,b"other body",trusted_peer=True))
        self.assertIsNone(self.scopes.verify(p,"/v1/chat/completions",self.body,trusted_peer=True))
        self.assertIsNone(self.scopes.verify(self.proof(4,key=b"?"*32),self.route,self.body,trusted_peer=True))
        self.assertIsNone(self.scopes.verify(self.proof(8,stamp=self.now+4),self.route,self.body,trusted_peer=True))
        self.assertIsNotNone(self.scopes.verify(p,self.route,self.body,trusted_peer=True))
        self.assertIsNone(self.scopes.verify(p,self.route,self.body,trusted_peer=True))
        q=self.proof(2)
        self.now+=31
        self.assertIsNone(self.scopes.verify(q,self.route,self.body,trusted_peer=True))

    def test_concurrent_replay_and_bounded_nonces(self):
        scope=VerifiedPrefixScopes(self.key,self.audience,max_nonces=1,clock=lambda:self.now)
        proof=self.proof(33)
        verify=lambda p:scope.verify(p,self.route,self.body,trusted_peer=True)
        with ThreadPoolExecutor(8) as e:
            self.assertEqual(sum(x is not None for x in e.map(verify,[proof]*20)),1)
        self.assertIsNone(verify(self.proof(34)))
        self.now+=31
        self.assertIsNotNone(verify(self.proof(35)))

    def test_scope_capacity_eviction_causes_miss_not_cross_scope(self):
        scope=VerifiedPrefixScopes(self.key,self.audience,max_scopes=1)
        # Use the default verifier's real clock for these fresh proofs.
        import time
        self.now=int(time.time())
        verify=lambda p:scope.verify(p,self.route,self.body,trusted_peer=True)
        a=verify(self.proof(1))
        self.assertIsNotNone(a)
        b=verify(self.proof(2,user="c"*64))
        self.assertIsNotNone(b)
        self.assertIsNot(a,b)
        self.assertIsNot(verify(self.proof(3)),a)


if __name__=="__main__":
    unittest.main()
