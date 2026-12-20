import unittest,unicodedata,tempfile,csv
from pathlib import Path
import torch
torch.set_num_threads(1)
from lucbat_v2.corpus import extract,verify
from lucbat_v2.data import recover,recover_numbered_inline,dedup,group_split,stanzas,apply_reviews,content_hash,SPECIAL
from lucbat_v2.poetics import tokenize,rhyme,form_metrics
from lucbat_v2.topics import label,plan,TOPIC_NAMES,route_topic
from lucbat_v2.model import build_model
from lucbat_v2.train import collate
from lucbat_v2.decode import Decoder,GenerationError
from lucbat_v2.semantic import SemanticScorer
from lucbat_v2.common import read_json
ROOT=Path(__file__).resolve().parents[1]
CONFIG=read_json(ROOT/"configs/smoke.json")
class TestData(unittest.TestCase):
    def test_manifest(self):self.assertGreater(len(verify(ROOT/"data/sources.json")),1)
    def test_extract(self):
        raw='<html><meta charset="utf-8"><div id="mw-content-text"><p><span class="OptionText">10</span>Trăm năm trong cõi người ta<sup>1</sup><br>Chữ tài chữ sắc khéo là cợt nhau<br><br>Khác</p></div></html>'
        s=extract(raw.encode());self.assertNotIn("10",s);self.assertNotIn("1",s);self.assertIn("\n\n",s)
    def test_unicode(self):
        self.assertEqual(tokenize(unicodedata.normalize("NFD","Quê nhà")),["quê","nhà"])
        self.assertEqual(rhyme("qua"),rhyme("hoa"));self.assertNotEqual(rhyme("quê"),rhyme("về"))
    def test_recover_and_duplicate(self):
        s="trăm năm trong cõi người ta\nchữ tài chữ sắc khéo là cợt nhau"
        ps,reject=recover(s+"\ninvalid\n"+s,{"id":"s","group":"g"})
        self.assertEqual(len(ps),2);k,d=dedup(ps);self.assertEqual(len(k),1);self.assertEqual(len(d),1)
        self.assertEqual(len(stanzas(ps)),2)
    def test_numbered_inline(self):
        text="1 Trăm năm trong cõi người ta, chữ tài chữ sắc khéo là cợt nhau.\n2 Trăm năm trong cõi người ta, chữ tài chữ sắc khéo là cợt nhau."
        ps,rs=recover_numbered_inline(text,{"id":"x","group":"g"})
        self.assertEqual(len(ps),2);self.assertEqual(len(stanzas(ps)),2);self.assertFalse(rs)
        ps,_=recover_numbered_inline(text.replace(",",""),{"id":"x","group":"g"})
        self.assertFalse(ps)
    def test_near_duplicate(self):
        a={"source":"p","group":"a","line":1,"lines":[["trăm","năm","trong","cõi","người","ta"],["chữ","tài","chữ","sắc","khéo","là","cợt","nhau"]]}
        b={"source":"q","group":"b","line":1,"lines":[a["lines"][0].copy(),a["lines"][1].copy()]};b["lines"][0][0]="ngàn"
        k,d=dedup([a,b]);self.assertEqual(len(k),1);self.assertEqual(d[0]["reason"],"near_duplicate")
    def test_group_leakage(self):
        p=ROOT/"data/processed"
        groups=[{s["group"] for s in read_json(p/f"{k}.json")} for k in ("train","val","test")]
        self.assertFalse(groups[0]&groups[1] or groups[1]&groups[2] or groups[0]&groups[2])
        for g in read_json(p/"stats.json").get("train_reserved_groups",[]):self.assertIn(g,groups[0])
        vocab=set(read_json(p/"vocab.json")[5:])
        train_words={w for s in read_json(p/"train.json") for l in s["lines"] for w in l};self.assertTrue(vocab<=train_words)
    def test_content_hash_ignores_labels_only(self):
        a={"id":"x","source":"a","group":"g","line":1,"tokens":[2,5,3],"topic_id":1}
        b={**a,"topic_id":2}
        self.assertEqual(content_hash([a]),content_hash([b]))
        b["tokens"]=[2,6,3]
        self.assertNotEqual(content_hash([a]),content_hash([b]))
    def test_topic(self):
        self.assertEqual(label("mái nhà làng quê")["topic"],"quê hương")
        self.assertEqual(label("người đi")["topic"],"khác")
        self.assertEqual(route_topic("thiên nhiên"),"thiên nhiên");self.assertEqual(len(plan("thiên nhiên","mùa xuân",[],4)),4)
    def test_review_override(self):
        ss={"train":[{"id":"a","topic":"khác","label":{"status":"abstain"}}],"val":[],"test":[]}
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"r.csv";p.write_text("id,review_status,reviewed_topic\na,verified,gia đình\n",encoding="utf-8")
            apply_reviews(ss,p,True)
        self.assertEqual(ss["train"][0]["topic"],"gia đình")
class TestModel(unittest.TestCase):
    def test_forward_conditioning(self):
        m=build_model(12,len(TOPIC_NAMES),CONFIG);m.eval()
        x=torch.tensor([[2,5,6],[2,5,6]]);t=torch.tensor([1,2])
        y,_=m(x,t);self.assertEqual(tuple(y.shape),(2,3,12));self.assertFalse(torch.allclose(y[0],y[1]))
        y.sum().backward();self.assertIsNotNone(m.topic_embedding.weight.grad)
    def test_vanilla_independence(self):
        m=build_model(12,len(TOPIC_NAMES),CONFIG,False).eval();x=torch.tensor([[2,5],[2,5]])
        y,_=m(x,torch.tensor([1,2]));self.assertTrue(torch.allclose(y[0],y[1]))
    def test_padding(self):
        x,y,t=collate([{"tokens":[2,5,3],"topic_id":1},{"tokens":[2,3],"topic_id":0}]);self.assertEqual(tuple(x.shape),(2,2));self.assertEqual(int(y[1,-1]),0)
    def test_beam_and_rerank(self):
        vocab=SPECIAL+["ta","nhà","là","la","sắc","đẹp","trăng","lòng","đời"]
        m=build_model(len(vocab),len(TOPIC_NAMES),CONFIG).eval();d=Decoder(m,{"vocab":vocab,"topics":TOPIC_NAMES},torch.device("cpu"))
        a=d.beam("quê hương","quê nhà",4,width=4,branch=3)
        self.assertTrue(a);self.assertTrue(all(form_metrics(c.lines,4)["strict"]["passed"] for c in a))
        self.assertEqual(a[0].lines,d.beam("quê hương","quê nhà",4,width=4,branch=3)[0].lines)
        rank=SemanticScorer("lexical").rank(a,"quê hương","quê hương")
        self.assertEqual(len(rank),len(a));self.assertTrue(all(r["candidate"] in a for r in rank))
        with self.assertRaises(GenerationError):d.beam("quê hương","quê đẹp")
if __name__=="__main__":unittest.main()
