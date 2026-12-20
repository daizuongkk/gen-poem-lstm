import unittest,tempfile,json,csv
from pathlib import Path
import torch
from lucbat_v2.common import read_json
from lucbat_v2.data import SPECIAL
from lucbat_v2.poetics import form_metrics
from lucbat_v3.taxonomy import label,route,content_plan,PARENTS,SUBTOPICS,STAGES
from lucbat_v3.model import ControlledLSTM
from lucbat_v3.decode import ControlDecoder
from lucbat_v3.quality import QualityScorer,repetition_features
from lucbat_v3.data import text_hash,weak_keywords
from lucbat_v3.train import TensorDataset,collate,epoch
from lucbat_v3.calibrate import fit
from lucbat_v3.generate import profile_for
ROOT=Path(__file__).resolve().parents[1]
CFG=read_json(ROOT/"configs/reference_cpu.json")
torch.set_num_threads(1)
class DataTests(unittest.TestCase):
    def test_locked_test_and_groups(self):
        p=ROOT/"data/processed";a={k:read_json(p/f"{k}.json") for k in ("train","val","test")}
        self.assertEqual(text_hash(a["test"]),text_hash(read_json(ROOT/"data/v2_locked/test.json")))
        g={k:{r["group"] for r in v} for k,v in a.items()}
        self.assertTrue(len(g["val"])>=3)
        self.assertFalse(g["train"]&g["val"] or g["train"]&g["test"] or g["val"]&g["test"])
        self.assertIn("cadao_02",g["train"]);self.assertIn("tan_da",g["train"])
        for r in a["train"]+a["val"]+a["test"]:
            self.assertEqual(len(r["stage_ids"]),len(r["tokens"])-1)
    def test_topic_and_intent(self):
        z=label([["anh","em","đùm","bọc"]]);self.assertEqual(z["subtopic"],"gia đình/anh chị em")
        self.assertEqual(route("tình cảm anh em"),("gia đình","gia đình/anh chị em"))
        with self.assertRaises(ValueError):route("tình cảm anh em","tình yêu")
        p=content_plan("tình anh em","gia đình","gia đình/anh chị em",[],8);self.assertEqual(len(p),8);self.assertTrue(all("tương tư" not in x["intent"] for x in p))
    def test_abstain_ambiguous(self):
        z=label([["nàng","rằng","một","mình"]]);self.assertEqual(z["status"],"abstain")
    def test_keywords_train_only(self):
        def r(words):return {"lines":[words.split()],"v3_label":{"keywords":[]}}
        rows={"train":[r("dòng sông"),r("dòng sông"),r("dòng sông")]+[r("một ta") for _ in range(20)],"val":[r("dòng sông")],"test":[r("cây xanh")]}
        weak_keywords(rows);self.assertEqual(rows["val"][0]["v3_label"]["keywords"],["dòng sông"]);self.assertFalse(rows["test"][0]["v3_label"]["keywords"])
class ModelTests(unittest.TestCase):
    def setUp(self):
        self.v= SPECIAL+["ta","nhà","là","la","sắc","đẹp","trăng","lòng","đời","anh","em","mây","nay","ngày"]
        self.meta={"schema_version":3,"vocab":self.v,"topics":PARENTS,"subtopics":SUBTOPICS,"stages":STAGES}
    def model(self,mode="hierarchical"):return ControlledLSTM(len(self.v),len(PARENTS),len(SUBTOPICS),len(STAGES),CFG,mode).eval()
    def test_conditions(self):
        m=self.model();x=torch.tensor([[2,5],[2,5]]);p=torch.tensor([3,3]);s=torch.tensor([1,2]);kw=torch.tensor([[5,0],[6,0]]);z=torch.tensor([[1,2],[2,3]])
        y,_=m(x,p,s,kw,z);self.assertEqual(tuple(y.shape),(2,2,len(self.v)));self.assertFalse(torch.allclose(y[0],y[1]))
        y.sum().backward();self.assertIsNotNone(m.keyword.weight.grad);self.assertIsNotNone(m.stage.weight.grad)
    def test_vanilla_ignores(self):
        m=self.model("vanilla");x=torch.tensor([[2,5],[2,5]]);p=torch.tensor([1,2]);y,_=m(x,p);self.assertTrue(torch.allclose(y[0],y[1]))
    def test_hybrid_form_and_seed(self):
        p=content_plan("anh em","gia đình","gia đình/anh chị em",["anh em"],4);d=ControlDecoder(self.model(),self.meta,torch.device("cpu"),"gia đình/anh chị em",["anh em"],p)
        a,info=d.hybrid("gia đình","anh em",4,width=3,samples=8,seed=100)
        b,_=d.hybrid("gia đình","anh em",4,width=3,samples=8,seed=100)
        self.assertEqual([c.lines for c in a],[c.lines for c in b]);self.assertEqual(len(a),len({c.lines for c in a}));self.assertEqual(info["unique_pool"],len(a))
        self.assertTrue(all(form_metrics(c.lines,4)["strict"]["passed"] for c in a));self.assertTrue(all(c.steps==31 for c in a))
    def test_quality_warning_and_repeats(self):
        from lucbat_v2.decode import Candidate
        c=Candidate((("anh","em","anh","em","anh","em"),("anh","em","anh","em","anh","em","anh","em")),0.,1,0.)
        s=QualityScorer("lexical").rank([c],"quê hương","",["dòng sông"],[])[0]
        self.assertIn("high_repetition_proxy",s["warnings"]);self.assertEqual(s["candidate"],c)
        self.assertGreater(repetition_features(c.lines)["repeat"],.12)
    def test_padding_metrics(self):
        m=self.model();r=[{"tokens":[2,5,3],"topic_id":0,"subtopic_id":0,"keyword_ids":[],"stage_ids":[0,0]},{"tokens":[2,6,7,3],"topic_id":0,"subtopic_id":0,"keyword_ids":[6],"stage_ids":[0,0,0]}]
        ds=TensorDataset(r);dl=torch.utils.data.DataLoader(ds,batch_size=2,collate_fn=collate)
        score=epoch(m,dl,torch.device("cpu"),CFG);self.assertEqual(score["targets"],5)
    def test_reject_calibration_from_test(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t);(p/"evaluation.json").write_text(json.dumps({"protocol":{"split":"challenge","backend":"embedding"}}));(p/"human_review_key.json").write_text(json.dumps({"split":"challenge"}))
            with self.assertRaises(ValueError):fit(p,[],p/"profile.json")
