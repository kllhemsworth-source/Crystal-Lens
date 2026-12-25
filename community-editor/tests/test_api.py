import json
import re
import threading
import unittest
from urllib.request import Request,urlopen
from urllib.error import HTTPError
from community_editor.server import make_server

class ApiTests(unittest.TestCase):
    def setUp(self):
        self.server=make_server(0)
        self.thread=threading.Thread(target=self.server.serve_forever,daemon=True)
        self.thread.start()
        self.base=f"http://127.0.0.1:{self.server.server_port}"
        with urlopen(self.base) as response: self.page=response.read().decode()
        self.token=re.search(r'const token="([^"]+)"',self.page)[1]
    def tearDown(self):
        self.server.shutdown();self.server.server_close();self.thread.join()
    def post(self,path,data,authorized=True):
        headers={"Content-Type":"application/json"}
        if authorized:headers["X-Editor-Token"]=self.token
        with urlopen(Request(self.base+"/api/"+path,data=json.dumps(data).encode(),headers=headers)) as response:
            return json.load(response)
    def test_http_workflow(self):
        self.assertTrue("Model editor" in self.page)
        with urlopen(self.base+"/api/status") as response: self.assertEqual(json.load(response)["kind"],"demo")
        self.assertEqual(self.post("cell",{"name":"transition.weight","row":8,"col":2})["value"],-3)
        for spec in [{"method":"manual","entries":[[8,2,8]]},{"method":"low_rank","scale":8,"terms":[{"u":[[8,1]],"v":[[2,1]]}]}]:
            self.post("apply",{"name":"transition.weight","spec":spec})
            result=self.post("compare",{"prompts":["Zaren","Velmox","Cobra"],"max_tokens":8})
            self.assertEqual(result["top1_preserved"],2)
            self.assertEqual(result["results"][0]["after"],"snake .")
            self.assertGreater(result["results"][0]["kl"],0)
            self.assertTrue(self.post("rollback",{})["last_rollback"]["exact"])
    def test_reject_missing_auth(self):
        with self.assertRaises(HTTPError) as err:self.post("load",{"kind":"demo"},False)
        self.assertEqual(err.exception.code,403)
    def test_invalid_patch_returns_400(self):
        with self.assertRaises(HTTPError) as err:self.post("apply",{"name":"transition.weight","spec":{"method":"manual","entries":[[999,2,8]]}})
        self.assertEqual(err.exception.code,400)
        self.assertEqual(self.post("cell",{"name":"transition.weight","row":8,"col":2})["value"],-3)
